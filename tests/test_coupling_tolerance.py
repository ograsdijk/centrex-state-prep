"""`coupling_tolerance` shrinks the per-point solve without changing the answer."""
import copy

import numpy as np
import pytest

import state_prep.simulator as module
from conftest import CROSS_BACKEND_TOL
from state_prep import Simulator
from state_prep.simulator import (
    _coupled_eigen_blocks,
    _propagate_in_blocks,
    _shift_difference_bounds,
)

# Measured: 1e-8 moves final probabilities by below 1e-8 on SPA2 and the cascade.
TOLERANCE = 1e-8
AGREEMENT = 1e-7


def assert_same_states(actual, expected, infidelity):
    """Compare physical states tightly and tracked-label populations loosely.

    Dense and block slow solves pick different bases for near-degenerate levels,
    so the readout alone differs by about 2e-7 between them.
    """
    overlap = np.sum(actual.psis_final.conj() * expected.psis_final, axis=-1)
    np.testing.assert_allclose(np.abs(overlap) ** 2, 1.0, atol=infidelity, rtol=0)
    np.testing.assert_allclose(actual.probabilities_final, expected.probabilities_final,
                               atol=CROSS_BACKEND_TOL, rtol=0)


def make_simulator(setup):
    return Simulator(setup['trajectory'], setup['electric_field'], setup['magnetic_field'],
                     setup['initial_states'], setup['hamiltonian'], setup['microwave_fields'])


def scan_options(n_fields, n_steps=120, **extra):
    detunings = np.repeat(np.linspace(-1.0e6, 0.5e6, 4)[:, None], n_fields, axis=1)
    return dict(detunings_hz=detunings, intensity_prefactors=np.ones_like(detunings),
                N_steps=n_steps, progress=False, **extra)


def recorded_solves(monkeypatch, run):
    """Run `run()`; return the result, slow `zheevd` sizes and stacked solve shapes."""
    slow, stacked = [], []
    original_zheevd, original_eigh = module.zheevd, np.linalg.eigh

    def zheevd(matrix, *args, **kwargs):
        slow.append(matrix.shape[0])
        return original_zheevd(matrix, *args, **kwargs)

    def eigh(matrix, *args, **kwargs):
        if matrix.ndim > 2:
            stacked.append(matrix.shape)
        return original_eigh(matrix, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(module, 'zheevd', zheevd)
        patch.setattr(np.linalg, 'eigh', eigh)
        result = run()
    return result, slow, stacked


@pytest.mark.parametrize('block_eigh', [False, True])
def test_spa2_matches_full_solve(spa2_setup, block_eigh):
    sim = make_simulator(spa2_setup)
    opts = scan_options(2, block_eigh=block_eigh, monitor_states=spa2_setup['monitor_states'])
    full = sim.run_microwave_scan(**opts)
    reduced = sim.run_microwave_scan(**opts, coupling_tolerance=TOLERANCE)
    np.testing.assert_allclose(reduced.probabilities_final, full.probabilities_final, atol=AGREEMENT)
    np.testing.assert_allclose(reduced.monitor_probabilities_final,
                               full.monitor_probabilities_final, atol=AGREEMENT)
    np.testing.assert_allclose(np.linalg.norm(reduced.psis_final, axis=-1), 1.0, atol=1e-10)


def test_cascade_matches_full_solve(cascade_setup):
    sim = make_simulator(cascade_setup)
    opts = scan_options(2, block_eigh=False)
    full = sim.run_microwave_scan(**opts)
    reduced = sim.run_microwave_scan(**opts, coupling_tolerance=TOLERANCE)
    np.testing.assert_allclose(reduced.probabilities_final, full.probabilities_final, atol=AGREEMENT)


def test_dense_fields_solve_only_the_driven_manifolds(spa2_setup, monkeypatch):
    """With non-collinear DC fields there are no exact blocks, yet J=1,2 still separate."""
    electric_field = spa2_setup['electric_field']
    original_e = electric_field.E_R

    def e_r(position):
        e = original_e(position).copy()
        phase = 2 * np.pi * (position[2] + 0.08) / 0.28
        e[0] = 0.02 * e[2] * np.sin(phase)
        e[1] = 0.01 * e[2] * np.cos(phase)
        return e

    monkeypatch.setattr(electric_field, 'E_R', e_r)
    sim = make_simulator(spa2_setup)
    opts = scan_options(2)
    full = sim.run_microwave_scan(**opts)
    n = full.psis_final.shape[-1]
    reduced, slow, stacked = recorded_solves(
        monkeypatch, lambda: sim.run_microwave_scan(**opts, coupling_tolerance=TOLERANCE))
    np.testing.assert_allclose(reduced.probabilities_final, full.probabilities_final, atol=AGREEMENT)
    # Only the shared slow solves are full size; per-point solves stay near J=1,2.
    assert slow == [n] * (opts['N_steps'] - 1)
    assert stacked and max(shape[-1] for shape in stacked) <= 40


@pytest.mark.parametrize('extra', [{}, dict(coupling_tolerance=TOLERANCE)])
def test_velocity_groups_match_full_solve(spa2_setup, monkeypatch, extra):
    """Interleaved velocity groups keep their order and share each eigensolve."""
    sim = make_simulator(spa2_setup)
    detunings = np.repeat(np.array([0.5e6, -1.0e6, 0.5e6, -1.0e6, 0.5e6])[:, None], 2, axis=1)
    opts = dict(detunings_hz=detunings, intensity_prefactors=np.ones_like(detunings),
                N_steps=120, progress=False, forward_velocities=[150., 184., 230., 160., 184.])
    full = sim.run_microwave_scan(**opts, block_eigh=False)
    reduced, _, stacked = recorded_solves(
        monkeypatch, lambda: sim.run_microwave_scan(**opts, **extra))
    assert_same_states(reduced, full, 1e-9 if extra else 1e-11)
    assert stacked and max(shape[0] for shape in stacked) == 2


def make_multitone(setup, fields):
    return Simulator(setup['trajectory'], setup['electric_field'], setup['magnetic_field'],
                     setup['initial_states'], setup['hamiltonian'], fields)


def multitone_options(**extra):
    # The first two fields share a carrier; the RC source stays put, so the beat
    # frequency differs between points.
    opts = scan_options(3, **extra)
    opts['detunings_hz'][:, 2] = 0.0
    opts['intensity_prefactors'][:, 1:] = np.array([1.0, 2.0, 4.0, 16.0])[:, None]
    return opts


@pytest.mark.parametrize('velocities', [None, [150., 184., 230., 184.]])
def test_multitone_matches_full_solve(spa2_setup, multitone_fields, monkeypatch, velocities):
    sim = make_multitone(spa2_setup, multitone_fields)
    opts = multitone_options(allow_multitone_same_manifold=True, forward_velocities=velocities)
    full = sim.run_microwave_scan(**opts, block_eigh=False)
    reduced, _, stacked = recorded_solves(
        monkeypatch, lambda: sim.run_microwave_scan(**opts, coupling_tolerance=TOLERANCE))
    np.testing.assert_allclose(reduced.probabilities_final, full.probabilities_final, atol=AGREEMENT)
    np.testing.assert_allclose(np.linalg.norm(reduced.psis_final, axis=-1), 1.0, atol=1e-10)
    assert stacked and max(shape[-1] for shape in stacked) <= 40


def test_multitone_exact_blocks_match_full_solve(spa2_setup, monkeypatch):
    """An aligned second tone keeps the exact blocks, which are then stacked."""
    main, background = spa2_setup['microwave_fields']
    tone = copy.copy(background)
    tone.set_frequency(main.muW_freq - 7.4e6)
    sim = make_multitone(spa2_setup, [main, tone])
    opts = scan_options(2, allow_multitone_same_manifold=True)
    opts['detunings_hz'][:, 1] = 0.0
    full = sim.run_microwave_scan(**opts, block_eigh=False)
    blocked, _, stacked = recorded_solves(monkeypatch, lambda: sim.run_microwave_scan(**opts))
    assert_same_states(blocked, full, 1e-11)
    assert stacked and max(shape[-1] for shape in stacked) < full.psis_final.shape[-1]


def test_multitone_workers_agree_with_serial(spa2_setup, multitone_fields):
    sim = make_multitone(spa2_setup, multitone_fields)
    opts = multitone_options(n_steps=40, allow_multitone_same_manifold=True,
                             coupling_tolerance=TOLERANCE)
    serial = sim.run_microwave_scan(**opts)
    parallel = sim.run_microwave_scan(**opts, workers=2)
    np.testing.assert_allclose(parallel.probabilities_final, serial.probabilities_final, atol=AGREEMENT)


def test_workers_agree_with_serial(spa2_setup):
    sim = make_simulator(spa2_setup)
    opts = scan_options(2, n_steps=40, coupling_tolerance=TOLERANCE)
    serial = sim.run_microwave_scan(**opts)
    parallel = sim.run_microwave_scan(**opts, workers=2)
    np.testing.assert_allclose(parallel.probabilities_final, serial.probabilities_final, atol=AGREEMENT)


@pytest.mark.parametrize('bad', [0.0, -1e-6, 1.0, np.nan])
def test_rejects_invalid_tolerance(simulator, bad):
    with pytest.raises(ValueError, match='coupling_tolerance'):
        simulator.run_microwave_scan(**scan_options(2), coupling_tolerance=bad)


def test_rejects_magnus(spa2_setup, multitone_fields):
    opts = dict(propagator='magnus', coupling_tolerance=TOLERANCE)
    with pytest.raises(ValueError, match='frozen'):
        make_simulator(spa2_setup).run_microwave_scan(**scan_options(2), **opts)
    with pytest.raises(ValueError, match='frozen'):
        make_multitone(spa2_setup, multitone_fields).run_microwave_scan(
            **scan_options(3), allow_multitone_same_manifold=True, **opts)


def test_block_detection_keeps_near_resonant_couplings():
    # States 0-1 resonantly coupled, 2 far detuned from both, 3 exactly decoupled
    # and degenerate with 0.
    energies = np.array([0.0, 1.0, 1e9, 0.0])
    coupling = np.zeros((4, 4))
    coupling[0, 1] = coupling[1, 0] = 0.5
    coupling[1, 2] = coupling[2, 1] = 0.5
    zero = np.zeros((4, 4))
    isolated, blocks = _coupled_eigen_blocks(coupling, energies, zero, zero, 1e-6)
    np.testing.assert_array_equal(isolated, [2, 3])
    assert [block.tolist() for block in blocks] == [[0, 1]]
    # A shift range that can bring 2 into resonance with 1 must keep it.
    shifts = np.array([[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, -2e9, 0.0]])
    lo, hi = _shift_difference_bounds(shifts)
    isolated, blocks = _coupled_eigen_blocks(coupling, energies, lo, hi, 1e-6)
    np.testing.assert_array_equal(isolated, [3])
    assert [block.tolist() for block in blocks] == [[0, 1, 2]]


def block_problem(n_rows, seed=3):
    """Random Hermitian blocks {0,3,5} and {1,6,7}, with 2 and 4 isolated."""
    rng = np.random.default_rng(seed)
    n = 8
    blocks = [np.array([0, 3, 5]), np.array([1, 6, 7])]
    upper = np.zeros((n, n), dtype=complex)
    static = np.diag(rng.normal(size=n)).astype(complex)
    for indices in blocks:
        for matrix, triangle in ((upper, True), (static, False)):
            sub = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
            matrix[indices[:, None], indices] += np.triu(sub, 1) if triangle else sub + sub.conj().T
    phases = rng.normal(size=n_rows) * np.exp(1j * rng.uniform(0, 6, n_rows))
    terms = [(rng.normal(size=n_rows), static), (phases, upper), (phases.conj(), upper.conj().T)]
    diagonal = rng.normal(size=(n_rows, n))
    full = np.stack([np.diag(d).astype(complex) for d in diagonal])
    for coefficients, matrix in terms:
        full += coefficients[:, None, None] * matrix
    return rng, np.array([2, 4]), blocks, diagonal, terms, full


def exact_propagation(psis, matrices, dt):
    out = np.empty_like(psis)
    for b, matrix in enumerate(matrices):
        values, vectors = np.linalg.eigh(matrix)
        out[b] = psis[b] @ (vectors * np.exp(-1j * values * dt[b]) @ vectors.conj().T).T
    return out


@pytest.mark.parametrize('grouped', [False, True])
def test_block_propagation_matches_dense_exponential(grouped):
    # Enough rows to need several chunks for two 3 x 3 blocks.
    n_rows = 2**16 // 18 + 5
    rng, isolated, blocks, diagonal, terms, full = block_problem(n_rows)
    groups = rng.permutation(np.r_[np.arange(n_rows), np.arange(7)]) if grouped else None
    batch = n_rows if groups is None else len(groups)
    dt = rng.uniform(0.1, 0.5, batch)
    psis = rng.normal(size=(batch, 2, 8)) + 1j * rng.normal(size=(batch, 2, 8))
    expected = exact_propagation(psis, full if groups is None else full[groups], dt)
    _propagate_in_blocks(psis, isolated, blocks, diagonal, terms, dt, groups)
    np.testing.assert_allclose(psis, expected, atol=1e-11)


def test_unpopulated_blocks_are_not_solved(monkeypatch):
    rng, isolated, blocks, diagonal, terms, full = block_problem(4)
    dt = np.full(4, 0.37)
    psis = np.zeros((4, 2, 8), dtype=complex)
    # A single point with a tiny amplitude is enough to keep the first block.
    psis[2, 1, 3] = 1e-200
    psis[:, 0, 2] = 1.0
    expected = exact_propagation(psis, full, dt)
    _, _, stacked = recorded_solves(
        monkeypatch, lambda: _propagate_in_blocks(psis, isolated, blocks, diagonal, terms, dt))
    assert stacked == [(4, 1, 3, 3)]
    np.testing.assert_allclose(psis, expected, atol=1e-12)
    assert np.any(psis[2, 1, [0, 5]])
