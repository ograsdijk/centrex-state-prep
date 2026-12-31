"""`"beat_averaged"` and `"beat_averaged_6"`: the beat between tones integrated over each step.

References are a closed form, the frozen propagator at short steps, and the other
backends. The frozen propagator itself must not change.
"""

import warnings

import analytic_models as am
import bench_rust_backend as bench
import numpy as np
import pytest
from bench_convergence import build_multitone_setup

from state_prep import rust_available
from state_prep.simulator import (
    Simulator,
    UnresolvedBeatWarning,
    _beat_averaged_hamiltonian,
    _beat_moments,
)

needs_rust = pytest.mark.skipif(not rust_available(), reason="Rust extension not built")
both_orders = pytest.mark.parametrize("propagator", ["beat_averaged", "beat_averaged_6"])
BACKENDS = ["python", pytest.param("rust", marks=needs_rust)]


def simulator_from(setup):
    return Simulator(
        setup["trajectory"],
        setup["electric_field"],
        setup["magnetic_field"],
        setup["initial_states"],
        setup["hamiltonian"],
        setup["microwave_fields"],
    )


@pytest.fixture(scope="module")
def setup():
    """SPA2 with an RC tone 7.4 MHz below the carrier."""
    return build_multitone_setup(bg_fraction=1 / 35, rc_bg_fraction=1 / 35, rc_offset_mhz=-7.4)


@pytest.fixture(scope="module")
def simulator(setup):
    return simulator_from(setup)


@pytest.fixture(scope="module")
def scan(setup):
    fields = len(setup["microwave_fields"])
    detunings = np.zeros((3, fields))
    detunings[:, 0] = [-1e6, 0, 5e5]
    # Fields on one carrier share their detuning.
    first = setup["microwave_fields"][0]
    for j, field in enumerate(setup["microwave_fields"]):
        if field.muW_freq == first.muW_freq:
            detunings[:, j] = detunings[:, 0]
    return dict(
        detunings_hz=detunings,
        intensity_prefactors=np.repeat([[1.0], [2.0], [4.0]], fields, axis=1),
    )


def run(simulator, scan, **options):
    options = dict(propagator="beat_averaged", N_steps=400) | options
    return simulator.run_microwave_scan(
        **scan, progress=False, allow_multitone_same_manifold=True, **options
    )


def assert_same_states(a, b, tolerance=1e-9):
    """Equal up to one phase per state, which the starting eigenvectors leave open."""
    overlap = np.abs((a.psis_final.conj() * b.psis_final).sum(-1))
    np.testing.assert_allclose(overlap, 1, atol=tolerance)


def test_beat_moments_match_the_integrals():
    s, weight = np.polynomial.legendre.leggauss(60)
    s, weight = s / 2, weight / 2  # a step from -1/2 to 1/2
    # Both sides of the switches between a power series and the closed forms.
    for turn in (0.0, 1e-9, -0.019, 0.0201, 0.199, -0.201, 0.5, -3.0, 2 * np.pi, 17.0):
        mean, first, second = _beat_moments(turn)
        wave = np.exp(1j * turn * s)
        assert mean == pytest.approx((weight * wave).sum(), abs=1e-13)
        assert 1j * first == pytest.approx((weight * s * wave).sum(), abs=1e-13)
        legendre = (3 * (2 * s) ** 2 - 1) / 2
        assert second == pytest.approx((weight * legendre * wave).sum(), abs=2e-13)


def test_effective_hamiltonian_is_hermitian():
    rng = np.random.default_rng(1)
    a, m, q = rng.normal(size=(3, 6, 6)) + 1j * rng.normal(size=(3, 6, 6))
    a, m, q = a + a.conj().T, m + m.conj().T, q + q.conj().T
    h = _beat_averaged_hamiltonian(a, m, 0.3)
    np.testing.assert_allclose(h, h.conj().T, atol=1e-13)
    np.testing.assert_allclose(h, a + 0.3j * (a @ m - m @ a), atol=1e-13)
    sixth = _beat_averaged_hamiltonian(a, m, 0.3, q)
    np.testing.assert_allclose(sixth, sixth.conj().T, atol=1e-12)
    assert np.abs(sixth - h).max() > 1e-3


def _model_error(n_steps, propagator, blocks):
    model = am.rotating_coupling()
    psis, *_ = Simulator._time_evolve_mu_batched_shared_slow_multitone(
        am.stub_simulator(model),
        H_slow_t=model.H_slow,
        component_hams=model.beat_components,
        coupling_scales=np.ones((1, 1)),
        D_mu_diag_batch=np.zeros((1, model.n)),
        t_array=np.linspace(0.0, model.T, n_steps + 1),
        static_field_indices=[],
        beat_fields=[(0, np.array([model.beat_omega]))],
        monitor_states=None,
        store_final_probabilities=False,
        store_final_monitor_probabilities=False,
        progress=False,
        eig_backend="zheevd",
        propagator=propagator,
        coupling_tolerance=0.0 if blocks else None,
    )
    return np.abs(np.abs(psis[0]) ** 2 - np.abs(model.exact_states()[0]) ** 2).max()


@pytest.mark.parametrize("blocks", [True, False])
def test_fourth_order_on_a_closed_form(blocks):
    errors = [_model_error(n, "beat_averaged", blocks) for n in (8000, 16000)]
    assert np.log2(errors[0] / errors[1]) > 3.5, errors
    assert errors[1] < _model_error(16000, "frozen", blocks) / 20


@pytest.mark.parametrize("blocks", [True, False])
def test_sixth_order_on_a_closed_form(blocks):
    errors = [_model_error(n, "beat_averaged_6", blocks) for n in (4000, 8000)]
    assert np.log2(errors[0] / errors[1]) > 5.5, errors
    assert errors[1] < _model_error(8000, "beat_averaged", blocks) / 100


@needs_rust
def test_agrees_with_the_frozen_propagator_at_short_steps(simulator, scan):
    point = {name: values[1:2] for name, values in scan.items()}

    def populations(**options):
        result = run(simulator, point, backend="rust", threads=4, **options)
        return np.abs(result.psis_final) ** 2

    exact = populations(propagator="frozen", N_steps=40_001)
    new = np.abs(populations(N_steps=12_001) - exact).max()  # 5.9 rad per step
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UnresolvedBeatWarning)
        frozen = np.abs(populations(propagator="frozen", N_steps=12_001) - exact).max()
    assert new < 5e-3
    assert new < frozen / 10
    sixth = populations(propagator="beat_averaged_6", N_steps=12_001)
    assert np.abs(sixth - exact).max() < 5e-3
    # The two orders converge to the same answer.
    fourth = populations(N_steps=24_001)
    sixth = populations(propagator="beat_averaged_6", N_steps=24_001)
    np.testing.assert_allclose(sixth, fourth, atol=2e-4)


@needs_rust
@pytest.mark.parametrize("options", [{}, {"coupling_tolerance": 1e-8}])
@pytest.mark.parametrize("velocities", [False, True])
@both_orders
def test_rust_matches_python(simulator, scan, propagator, velocities, options):
    options = options | dict(propagator=propagator)
    if velocities:
        options = options | dict(forward_velocities=np.array([150.0, 184.0, 230.0]))
    python = run(simulator, scan, **options)
    rust = run(simulator, scan, backend="rust", **options)
    assert rust.backend == "rust" and rust.propagator == python.propagator == propagator
    assert_same_states(python, rust)
    # The option has an effect at this step length.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UnresolvedBeatWarning)
        frozen = run(simulator, scan, **options | dict(propagator="frozen"))
    assert np.abs((frozen.psis_final.conj() * python.psis_final).sum(-1)).min() < 0.999


@needs_rust
@both_orders
def test_rust_matches_python_with_transverse_fields(propagator):
    simulator = simulator_from(bench.rc_setup())
    points = bench.scan_points("rc", 2)
    options = dict(N_steps=150, propagator=propagator)
    assert_same_states(
        run(simulator, points, **options), run(simulator, points, backend="rust", **options)
    )


@pytest.mark.parametrize("options", [dict(block_eigh=False), dict(workers=2)])
@both_orders
def test_python_options_agree(simulator, scan, propagator, options):
    options = options | dict(propagator=propagator)
    assert_same_states(
        run(simulator, scan, propagator=propagator), run(simulator, scan, **options)
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", ["aligned", "transverse"])
@both_orders
def test_same_as_frozen_without_a_beat(propagator, name, backend):
    simulator = simulator_from(bench.SETUPS[name]())
    points = bench.scan_points(name, 2)
    new = run(simulator, points, N_steps=100, backend=backend, propagator=propagator)
    frozen = run(simulator, points, N_steps=100, backend=backend, propagator="frozen")
    assert new.backend == backend
    np.testing.assert_array_equal(new.psis_final, frozen.psis_final)


def test_no_warning_for_a_fast_beat(simulator, scan):
    with pytest.warns(UnresolvedBeatWarning, match="beat_averaged"):
        run(simulator, scan, propagator="frozen", N_steps=100)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UnresolvedBeatWarning)
        run(simulator, scan, N_steps=100)


@both_orders
def test_needs_midpoint_sampling(simulator, scan, propagator):
    with pytest.raises(ValueError, match="time_sampling"):
        run(simulator, scan, time_sampling="left", propagator=propagator)


@pytest.mark.parametrize("velocities", [None, np.array([150.0, 184.0, 230.0])])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@both_orders
def test_gpu_code_matches_python(setup, simulator, scan, propagator, device, velocities):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from multitone_setup import prepare_multitone_inputs

    from state_prep_gpu import simulate_batched_multitone_shared_slow

    inputs = prepare_multitone_inputs(
        setup, scan["detunings_hz"], scan["intensity_prefactors"], steps=400,
        velocities=velocities, device=device,
    )
    gpu = simulate_batched_multitone_shared_slow(
        **inputs, propagator=propagator, max_eigh_matrices=16
    ).psi_final.cpu().numpy()
    options = {} if velocities is None else dict(forward_velocities=velocities)
    options["propagator"] = propagator
    python = run(simulator, scan, **options)
    np.testing.assert_allclose(np.abs((gpu.conj() * python.psis_final).sum(-1)), 1, atol=1e-7)
    with pytest.raises(ValueError, match="propagator"):
        simulate_batched_multitone_shared_slow(**inputs, propagator="magnus")
