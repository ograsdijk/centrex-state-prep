"""Real eigensolves and field reuse are speedups, not approximations."""
import copy

import numpy as np
import pytest

import state_prep.simulator as module
from state_prep import Simulator
from state_prep.simulator import _find_real_phases, _propagate_in_blocks

Z = (0.0, 0.0, 1.0)
YZ = (0.0, 0.4, 1.0)
XZ = (0.4, 0.0, 1.0)
CIRCULAR = (1.0, 1.0j, 0.0)


def make_simulator(setup, polarization=None, fields=None):
    fields = setup['microwave_fields'] if fields is None else fields
    if polarization is not None:
        fields = [copy.copy(field) for field in fields]
        vectors = polarization if isinstance(polarization, list) else [polarization] * len(fields)
        for field, vector in zip(fields, vectors):
            vector = np.array(vector) / np.linalg.norm(vector)
            field.polarization = copy.copy(field.polarization)
            field.polarization.p_R_main = lambda _R, vector=vector: vector
            if vector[0] != 0:
                # The setup's beam travels along x, which x-polarized light cannot.
                field.polarization.k_vec = None
    return Simulator(setup['trajectory'], setup['electric_field'], setup['magnetic_field'],
                     setup['initial_states'], setup['hamiltonian'], fields)


def options(n_fields=2, points=4, **extra):
    detunings = np.repeat(np.linspace(-1.0e6, 0.5e6, points)[:, None], n_fields, axis=1)
    return dict(detunings_hz=detunings, intensity_prefactors=np.ones_like(detunings),
                N_steps=120, progress=False, **extra)


def run_recorded(monkeypatch, sim, **opts):
    """Run a scan; return the result and the dtype kinds of its eigensolves."""
    kinds = {'slow': set(), 'points': set(), 'rows': 0}
    eigh, zheevd, dsyevd = np.linalg.eigh, module.zheevd, module.dsyevd

    def record_eigh(matrix, *args, **kwargs):
        if matrix.ndim > 2:
            kinds['points'].add(matrix.dtype.kind)
            kinds['rows'] = max(kinds['rows'], matrix.shape[0])
        return eigh(matrix, *args, **kwargs)

    def record(kind, solver):
        def solve(matrix, *args, **kwargs):
            kinds['slow'].add(kind)
            return solver(matrix, *args, **kwargs)
        return solve

    with monkeypatch.context() as patch:
        patch.setattr(np.linalg, 'eigh', record_eigh)
        patch.setattr(module, 'zheevd', record('c', zheevd))
        patch.setattr(module, 'dsyevd', record('f', dsyevd))
        result = sim.run_microwave_scan(**opts)
    return result, kinds


def assert_same(actual, expected):
    """Same states including phase, and the same populations in a common basis.

    `probabilities_final` is not compared: each run projects on its own `V_fin`,
    and levels here lie within 0.1 Hz, so any change of solver (`eig_backend`
    too) rotates such a pair and moves its two labels by up to about 1e-4.
    """
    np.testing.assert_allclose(actual.psis_final, expected.psis_final, atol=1e-6, rtol=0)
    overlap = np.sum(actual.psis_final.conj() * expected.psis_final, axis=-1)
    np.testing.assert_allclose(np.abs(overlap) ** 2, 1.0, atol=1e-11, rtol=0)
    populations = [np.abs(result.psis_final @ expected.V_fin.conj()) ** 2
                   for result in (actual, expected)]
    np.testing.assert_allclose(*populations, atol=1e-7, rtol=0)


@pytest.mark.parametrize('polarization', [Z, YZ, XZ, CIRCULAR], ids=['z', 'yz', 'xz', 'circular'])
@pytest.mark.parametrize('extra', [{}, dict(coupling_tolerance=1e-8), dict(block_eigh=False)],
                         ids=['default', 'tolerance', 'dense'])
def test_real_setups_match_complex_solver(spa2_setup, monkeypatch, polarization, extra):
    sim = make_simulator(spa2_setup, polarization)
    real, kinds = run_recorded(monkeypatch, sim, **options(**extra))
    assert kinds['points'] == {'f'}
    if not extra.get('block_eigh', True):
        assert kinds['slow'] == {'f'}
    reference, kinds = run_recorded(monkeypatch, sim, **options(**extra), real_eigh=False)
    assert 'f' not in kinds['points'] | kinds['slow']
    assert_same(real, reference)


def test_cascade_matches_complex_solver(cascade_setup, monkeypatch):
    sim = make_simulator(cascade_setup, YZ)
    real, kinds = run_recorded(monkeypatch, sim, **options())
    assert kinds['points'] == {'f'}
    assert_same(real, sim.run_microwave_scan(**options(), real_eigh=False))


@pytest.mark.parametrize('extra', [{}, dict(coupling_tolerance=1e-8)])
def test_crossed_polarizations_use_the_complex_solver(spa2_setup, monkeypatch, extra):
    """x and y light together is complex in both bases: identical to `real_eigh=False`."""
    sim = make_simulator(spa2_setup, [XZ, YZ])
    result, kinds = run_recorded(monkeypatch, sim, **options(**extra))
    assert 'f' not in kinds['points'] | kinds['slow']
    reference = sim.run_microwave_scan(**options(**extra), real_eigh=False)
    np.testing.assert_array_equal(result.psis_final, reference.psis_final)


@pytest.mark.parametrize('polarization, axis, real', [(YZ, 1, True), (YZ, 0, False),
                                                      (Z, 0, True), (Z, 1, True)])
def test_stray_dc_field(spa2_setup, monkeypatch, polarization, axis, real):
    electric_field = spa2_setup['electric_field']
    original = electric_field.E_R

    def with_stray(position):
        field = original(position).copy()
        field[axis] += 1e-3
        return field

    monkeypatch.setattr(electric_field, 'E_R', with_stray)
    sim = make_simulator(spa2_setup, polarization)
    result, kinds = run_recorded(monkeypatch, sim, **options())
    assert ('f' in kinds['points'] | kinds['slow']) == real
    assert_same(result, sim.run_microwave_scan(**options(), real_eigh=False))


def test_field_complex_between_probes_falls_back_per_step(spa2_setup, monkeypatch):
    """The phases come from a few probe times; every other step is still checked."""
    sim = make_simulator(spa2_setup, YZ)
    duration = spa2_setup['trajectory'].get_T()
    start = spa2_setup['trajectory'].R_t(0.52 * duration)[2]
    stop = spa2_setup['trajectory'].R_t(0.60 * duration)[2]
    main = sim.microwave_fields[0]
    yz, xz = (np.array(v) / np.linalg.norm(v) for v in (YZ, XZ))
    main.polarization.p_R_main = lambda R: xz if start < R[2] < stop else yz
    result, kinds = run_recorded(monkeypatch, sim, **options())
    assert 'f' in kinds['points']
    assert_same(result, sim.run_microwave_scan(**options(), real_eigh=False))


@pytest.mark.parametrize('polarization', [Z, YZ])
def test_velocity_groups(spa2_setup, monkeypatch, polarization):
    sim = make_simulator(spa2_setup, polarization)
    detunings = np.repeat(np.array([0.5e6, -1.0e6, 0.5e6, -1.0e6, 0.5e6])[:, None], 2, axis=1)
    opts = dict(detunings_hz=detunings, intensity_prefactors=np.ones_like(detunings), N_steps=120,
                progress=False, forward_velocities=[150., 184., 230., 160., 184.])
    result, kinds = run_recorded(monkeypatch, sim, **opts)
    assert kinds['points'] == {'f'}
    assert kinds['rows'] == 2  # five points, two distinct Hamiltonians
    assert_same(result, sim.run_microwave_scan(**opts, real_eigh=False))


def test_multitone_keeps_the_complex_solver(spa2_setup, multitone_fields):
    sim = make_simulator(spa2_setup, fields=multitone_fields)
    opts = options(n_fields=3, allow_multitone_same_manifold=True)
    np.testing.assert_array_equal(sim.run_microwave_scan(**opts).psis_final,
                                  sim.run_microwave_scan(**opts, real_eigh=False).psis_final)


def test_workers_forward_the_option(spa2_setup):
    sim = make_simulator(spa2_setup, YZ)
    for real_eigh in (True, False):
        opts = options(real_eigh=real_eigh)
        np.testing.assert_array_equal(sim.run_microwave_scan(**opts, workers=2).psis_final,
                                      sim.run_microwave_scan(**opts).psis_final)


def test_phases_require_exact_zeros(spa2_setup):
    hamiltonian = spa2_setup['hamiltonian']
    n, times = len(hamiltonian.QN), np.linspace(0.0, 1.0, 20)
    matrix = np.zeros((n, n), dtype=complex)
    matrix[0, 1], matrix[1, 0] = 1.0, 1.0
    find = lambda: _find_real_phases([lambda t: matrix], times, 'mid', hamiltonian.QN)
    np.testing.assert_array_equal(find(), 1)
    matrix[0, 1], matrix[1, 0] = 1.0 + 1e-300j, 1.0 - 1e-300j
    assert find() is None


def test_real_stacks_match_complex_stacks():
    rng = np.random.default_rng(5)
    matrix = rng.normal(size=(6, 6))
    matrix = (matrix + matrix.T).astype(complex)
    psis = rng.normal(size=(40, 2, 6)) + 1j * rng.normal(size=(40, 2, 6))
    diagonal, dt = rng.normal(size=(40, 6)), rng.uniform(0.1, 1.0, 40)
    results = []
    for real in (False, True):
        out = psis.copy()
        _propagate_in_blocks(out, np.empty(0, dtype=int), [np.arange(6)], diagonal,
                             [(np.linspace(0.5, 2.0, 40), matrix)], dt, real=real)
        results.append(out)
    np.testing.assert_allclose(results[1], results[0], atol=1e-12)


@pytest.mark.parametrize('multitone', [False, True])
def test_each_field_is_sampled_once_per_step(spa2_setup, multitone_fields, monkeypatch, multitone):
    fields = multitone_fields if multitone else spa2_setup['microwave_fields']
    sim = make_simulator(spa2_setup, [Z] * len(fields), fields=fields)
    times = {id(field.polarization): [] for field in sim.microwave_fields}
    original = module.MicrowaveField.get_H_t_func
    polarization_type = type(sim.microwave_fields[0].polarization)
    p_R = polarization_type.p_R

    def record(self, R, *args, **kwargs):
        times[id(self)].append(float(R[2]))
        return p_R(self, R, *args, **kwargs)

    monkeypatch.setattr(polarization_type, 'p_R', record)
    opts = options(n_fields=len(fields), allow_multitone_same_manifold=multitone)
    reused = sim.run_microwave_scan(**opts)
    for seen in times.values():
        assert len(seen) == len(set(seen)) == opts['N_steps']

    components = module.MicrowaveField.get_H_t_components_func
    monkeypatch.setattr(module.MicrowaveField, 'get_H_t_func',
                        lambda self, R_t, QN, cache=None: original(self, R_t, QN))
    monkeypatch.setattr(module.MicrowaveField, 'get_H_t_components_func',
                        lambda self, R_t, QN, cache=None: components(self, R_t, QN))
    np.testing.assert_array_equal(sim.run_microwave_scan(**opts).psis_final, reused.psis_final)
