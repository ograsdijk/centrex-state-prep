"""The Rust backend of `run_microwave_scan` must give the results of the Python one."""

import copy
import warnings

import bench_rust_backend as bench
import numpy as np
import pytest

from state_prep import (
    RepeatedInitialStateWarning,
    RustBackendWarning,
    UnresolvedBeatWarning,
    rust_available,
    rust_backend,
)

needs_rust = pytest.mark.skipif(not rust_available(), reason="Rust extension not built")

MULTITONE = dict(allow_multitone_same_manifold=True)
#: Roundoff of eigenvalues near 1e11 Hz.
GAP_TOLERANCE_HZ = 5e-3
STEPS = {"aligned": 1200, "cascade": 800, "transverse": 250, "rc": 250}


@pytest.fixture(scope="module")
def simulators():
    built = {}

    def get(name):
        if name not in built:
            built[name] = bench.simulator_from(bench.SETUPS[name]())
        return built[name]

    return get


def run(simulator, scan, **options):
    with warnings.catch_warnings():
        # Too few timesteps to resolve the beat is fine for comparing two backends.
        warnings.simplefilter("ignore", UnresolvedBeatWarning)
        return simulator.run_microwave_scan(**scan, progress=False, **MULTITONE, **options)


def assert_same_scan(rust, python):
    """Same states, populations of the same levels, tracking and label gaps."""
    assert (rust.backend, python.backend) == ("rust", "python")
    overlap = np.abs((rust.psis_final.conj() * python.psis_final).sum(-1)) ** 2
    assert 1 - overlap.min() < 1e-10
    np.testing.assert_allclose((np.abs(rust.psis_final) ** 2).sum(-1), 1, atol=1e-10)

    # Projected on one set of levels: labels of near-degenerate ones are not unique.
    def levels(result):
        return np.abs(result.psis_final @ python.V_fin.conj()) ** 2

    np.testing.assert_allclose(levels(rust), levels(python), atol=1e-7)
    np.testing.assert_allclose(rust.probabilities_final, python.probabilities_final, atol=1e-5)
    np.testing.assert_array_equal(rust.t_array, python.t_array)

    ours, theirs = rust.label_gaps, python.label_gaps
    assert ours.keys() == theirs.keys()
    np.testing.assert_array_equal(ours["crossings"], theirs["crossings"])
    H_t = rust.hamiltonian.get_H_t_func()
    for gap_key, time_key in (
        ("min_gap_hz", "min_gap_time_s"),
        ("crossing_gap_hz", "crossing_time_s"),
    ):
        gaps, times = ours[gap_key], ours[time_key]
        np.testing.assert_allclose(gaps, theirs[gap_key], atol=GAP_TOLERANCE_HZ)
        # Where a gap is flat, roundoff decides which step is the closest one, so the
        # times of two backends can differ. The gap must occur at the reported time.
        found = np.isfinite(gaps)
        np.testing.assert_array_equal(np.isfinite(times), found)
        for time in np.unique(times[found]):
            energies = np.linalg.eigvalsh(H_t(time)) / (2 * np.pi)
            for gap in gaps[times == time]:
                assert np.abs(np.diff(energies) - gap).min() < GAP_TOLERANCE_HZ


def assert_points_differ(result):
    J = np.array([q.J for q in result.hamiltonian.QN])
    populations = [(np.abs(result.psis_final[..., J == j]) ** 2).sum(-1) for j in set(J)]
    assert np.ptp(populations, axis=1).max() > 0.01


@needs_rust
@pytest.mark.parametrize("tolerance", [None, 1e-8])
@pytest.mark.parametrize("name", STEPS)
def test_matches_python(simulators, name, tolerance):
    simulator = simulators(name)
    scan = bench.scan_points(name, 4) | dict(
        N_steps=STEPS[name], coupling_tolerance=tolerance
    )
    rust = run(simulator, scan, backend="rust")
    assert_same_scan(rust, run(simulator, scan))
    assert_points_differ(rust)


@needs_rust
@pytest.mark.parametrize("name", STEPS)
def test_velocity_scan_matches_python(simulators, name):
    simulator = simulators(name)
    scan = bench.with_velocities(bench.scan_points(name, 3), np.array([160.0, 184.0, 205.0]))
    order = np.random.default_rng(0).permutation(9)  # equal settings not side by side
    scan = {key: value[order] for key, value in scan.items()} | dict(N_steps=STEPS[name] // 2)
    rust = run(simulator, scan, backend="rust")
    assert_same_scan(rust, run(simulator, scan))
    np.testing.assert_array_equal(rust.forward_velocities, scan["forward_velocities"])


@needs_rust
def test_same_microwave_manifold_and_beat_with_detuning(simulators):
    """RC tone detuned differently at every point, so every point has its own beat."""
    simulator = simulators("rc")
    scan = bench.scan_points("rc", 4) | dict(N_steps=400)
    scan["detunings_hz"][:, 4] = np.linspace(-3e5, 3e5, 4)
    scan["intensity_prefactors"][:, 4] = 0.05
    assert_same_scan(run(simulator, scan, backend="rust"), run(simulator, scan))


@needs_rust
@pytest.mark.parametrize(
    "options",
    [
        dict(time_sampling="left"),
        dict(real_eigh=False),
        dict(step_density="auto"),
    ],
    ids=lambda options: next(iter(options)),
)
def test_options_match_python(simulators, options):
    simulator = simulators("aligned")
    scan = bench.scan_points("aligned", 3) | dict(N_steps=600) | options
    rust, python = run(simulator, scan, backend="rust"), run(simulator, scan)
    assert_same_scan(rust, python)
    assert (rust.time_grid, rust.time_sampling) == (python.time_grid, python.time_sampling)


@needs_rust
def test_monitor_states_and_storage_options(simulators):
    simulator = simulators("aligned")
    scan = bench.scan_points("aligned", 3) | dict(N_steps=500)
    monitor = dict(monitor_states=simulator.initial_states_approx)
    rust = run(simulator, scan | monitor, backend="rust")
    python = run(simulator, scan | monitor)
    np.testing.assert_allclose(
        rust.monitor_probabilities_final, python.monitor_probabilities_final, atol=1e-7
    )
    np.testing.assert_allclose(np.abs(rust.V_ini), np.abs(python.V_ini), atol=1e-7)

    bare = run(
        simulator,
        scan | monitor,
        backend="rust",
        store_final_probabilities=False,
        store_final_monitor_probabilities=False,
    )
    assert bare.probabilities_final is None and bare.monitor_probabilities_final is None
    np.testing.assert_array_equal(bare.psis_final, rust.psis_final)


@pytest.fixture
def native_options(monkeypatch):
    """Passes options to the extension that `run_microwave_scan` does not have."""
    options = {}
    if rust_available():
        scan = rust_backend._native.scan

        class Native:
            @staticmethod
            def scan(**arguments):
                return scan(**arguments, **options)

        monkeypatch.setattr(rust_backend, "_native", Native)
    return options


@needs_rust
@pytest.mark.parametrize("velocities", [False, True])
@pytest.mark.parametrize("name", ["cascade", "rc"])
def test_threads_do_not_change_results(simulators, name, velocities):
    simulator = simulators(name)
    scan = bench.scan_points(name, 3)
    if velocities:
        scan = bench.with_velocities(scan, np.array([170.0, 184.0, 200.0]))
    scan |= dict(N_steps=STEPS[name] // 2)
    one, many = (run(simulator, scan, backend="rust", threads=k) for k in (1, 8))
    # The number of threads decides how points share vectors, which changes the rounding.
    np.testing.assert_allclose(one.psis_final, many.psis_final, rtol=0, atol=1e-9)
    np.testing.assert_array_equal(one.V_fin, many.V_fin)
    for key, value in one.label_gaps.items():
        np.testing.assert_array_equal(value, many.label_gaps[key])


@needs_rust
@pytest.mark.parametrize("propagator", ["frozen", "beat_averaged", "beat_averaged_6"])
@pytest.mark.parametrize("velocities", [False, True])
@pytest.mark.parametrize("name", ["cascade", "rc"])
def test_loop_layouts_and_instruction_sets_agree(
    simulators, native_options, name, velocities, propagator
):
    """The same scan with a point or a state in each SIMD lane, on every instruction set."""
    simulator = simulators(name)
    # 11 points do not fill the last vector.
    scan = bench.scan_points(name, 4 if velocities else 11)
    if velocities:
        scan = bench.with_velocities(scan, np.array([160.0, 184.0, 205.0]))
    scan |= dict(N_steps=600)  # fewer make the beat corrections, and so the run times, huge
    results = []
    for cpu in ("portable", "avx2", "avx512"):
        for lanes in (True, False):
            native_options.update(cpu=cpu, lanes=lanes)
            try:
                results.append(run(simulator, scan, backend="rust", propagator=propagator))
            except ValueError as error:  # an older processor
                assert "portable" != cpu and cpu in str(error)
    assert len(results) >= 2
    for result in results[1:]:
        # One extension, one set of starting vectors: the amplitudes agree with their phases.
        np.testing.assert_allclose(result.psis_final, results[0].psis_final, atol=1e-8)


@needs_rust
@pytest.mark.parametrize("lanes", [True, False])
def test_far_too_long_steps_are_an_error(simulators, native_options, lanes):
    native_options.update(lanes=lanes)
    simulator = simulators("cascade")
    scan = bench.scan_points("cascade", 2)
    scan["intensity_prefactors"] = scan["intensity_prefactors"] * 1e14
    with pytest.raises(RuntimeError, match="more steps"):
        run(simulator, scan, N_steps=20, backend="rust")


@needs_rust
def test_repeated_initial_states(simulators):
    simulator = copy.copy(simulators("aligned"))
    state = simulator.initial_states_approx[0]
    simulator.initial_states_approx = [state, state]
    scan = bench.scan_points("aligned", 2) | dict(N_steps=400)
    with pytest.warns(RepeatedInitialStateWarning):
        rust = run(simulator, scan, backend="rust")
    np.testing.assert_array_equal(rust.psis_final[:, 0], rust.psis_final[:, 1])
    assert len(rust.initial_states) == 2


@needs_rust
def test_simulator_state_after_scan(simulators):
    """The attributes a Python scan leaves on the simulator are set too."""
    simulator = simulators("aligned")
    scan = bench.scan_points("aligned", 2) | dict(N_steps=200)
    run(simulator, scan)
    psis, states = simulator.psis, simulator.initial_states
    run(simulator, scan, backend="rust")
    overlap = np.abs((psis.conj() * simulator.psis).sum(-1))
    np.testing.assert_allclose(overlap, 1, atol=1e-10)
    assert len(states) == len(simulator.initial_states)


@needs_rust
@pytest.mark.parametrize(
    "options, reason",
    [
        (dict(propagator="magnus"), "magnus"),
        (dict(block_eigh=False), "block_eigh"),
        (dict(eig_backend="numpy"), "eig_backend"),
    ],
)
def test_unsupported_options_run_in_python(simulators, options, reason):
    simulator = simulators("aligned")
    scan = bench.scan_points("aligned", 2) | dict(N_steps=100) | options
    with pytest.warns(RustBackendWarning, match=reason):
        result = run(simulator, scan, backend="rust")
    assert result.backend == "python"
    np.testing.assert_array_equal(result.psis_final, run(simulator, scan).psis_final)


@needs_rust
def test_customized_hamiltonians_run_in_python(simulators):
    scan = bench.scan_points("aligned", 2) | dict(N_steps=100)
    simulator = copy.copy(simulators("aligned"))
    simulator.hamiltonian = copy.copy(simulator.hamiltonian)
    standard = simulator.hamiltonian.H_R
    shift = 1e6 * np.diag(np.arange(len(simulator.hamiltonian.QN)))
    simulator.hamiltonian.H_R = lambda R: standard(R) + shift
    with pytest.warns(RustBackendWarning, match="slow Hamiltonian"):
        assert run(simulator, scan, backend="rust").backend == "python"

    # Also if the change acts only between the times at which values are compared.
    start, stop = (0.52 * simulator.trajectory.get_T(), 0.55 * simulator.trajectory.get_T())
    z = sorted(float(np.ravel(simulator.trajectory.R_t(t))[2]) for t in (start, stop))
    simulator.hamiltonian.H_R = lambda R: standard(R) + shift * (z[0] < np.ravel(R)[2] < z[1])
    with pytest.warns(RustBackendWarning, match="slow Hamiltonian"):
        assert run(simulator, scan, backend="rust").backend == "python"

    simulator = copy.copy(simulators("aligned"))
    field = copy.copy(simulator.microwave_fields[0])
    original = field.get_H_t_func

    def doubled(*args, **kwargs):
        H = original(*args, **kwargs)
        return lambda t: 2 * H(t)

    field.get_H_t_func = doubled
    simulator.microwave_fields = [field, *simulator.microwave_fields[1:]]
    with pytest.warns(RustBackendWarning, match="microwave field"):
        assert run(simulator, scan, backend="rust").backend == "python"


@needs_rust
def test_errors_and_interrupts_reach_python(simulators, monkeypatch):
    simulator = copy.copy(simulators("aligned"))
    scan = bench.scan_points("aligned", 2) | dict(N_steps=300)

    class Bar:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *error):
            return False

        def update(self, steps):
            raise KeyboardInterrupt

    monkeypatch.setattr("state_prep.simulator.tqdm", Bar)
    with pytest.raises(KeyboardInterrupt):
        simulator.run_microwave_scan(**scan, progress=True, backend="rust")
    monkeypatch.undo()

    simulator.trajectory = copy.copy(simulator.trajectory)
    dark = copy.copy(simulator.microwave_fields[0])
    dark.intensity = copy.copy(dark.intensity)
    dark.intensity.E_R = lambda R, power=None: np.nan
    simulator.microwave_fields = [dark, *simulator.microwave_fields[1:]]
    with pytest.raises(ValueError, match="not finite"):
        run(simulator, scan, backend="rust")


@needs_rust
def test_progress_counts_every_step(simulators, monkeypatch):
    simulator = simulators("aligned")
    seen = []
    native = rust_backend._native.scan

    class Native:
        @staticmethod
        def scan(**inputs):
            inputs["progress"] = seen.append
            return native(**inputs)

    monkeypatch.setattr(rust_backend, "_native", Native)
    run(simulator, bench.scan_points("aligned", 2) | dict(N_steps=700), backend="rust")
    assert sum(seen) == 699 and len(seen) > 1


def test_missing_extension(simulators, monkeypatch):
    monkeypatch.setattr(rust_backend, "_native", None)
    assert not rust_available()
    with pytest.raises(RuntimeError, match="build_native"):
        run(simulators("aligned"), bench.scan_points("aligned", 2), backend="rust")


@pytest.mark.parametrize(
    "options, message",
    [
        (dict(backend="fortran"), "backend must be"),
        (dict(threads=4), "threads is for"),
        (dict(backend="rust", threads=0), "threads must be"),
        (dict(backend="rust", workers=4), "leave workers=1"),
    ],
)
def test_invalid_options(simulators, options, message):
    with pytest.raises(ValueError, match=message):
        run(simulators("aligned"), bench.scan_points("aligned", 2), **options)
