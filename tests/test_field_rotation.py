"""Rotating the axes of a scan to get a real Hamiltonian must not change its results."""

import copy
import warnings

import bench_rust_backend as bench
import numpy as np
import pytest

from state_prep import field_rotation, rust_available
from state_prep import simulator as simulator_module
from state_prep.electric_fields import ElectricField
from state_prep.field_rotation import common_azimuth, find_field_rotation, rotate_about_z
from state_prep.hamiltonians import SlowHamiltonian
from state_prep.magnetic_fields import MagneticField
from state_prep.microwaves import Polarization
from state_prep.utils import find_max_overlap_idx

BACKENDS = [
    "python",
    pytest.param(
        "rust",
        marks=pytest.mark.skipif(not rust_available(), reason="Rust extension not built"),
    ),
]
TILT = np.deg2rad(37.0)


def along(angle, transverse, z):
    return np.array([transverse * np.cos(angle), transverse * np.sin(angle), z])


def build(B=(0.3, 0.3, 1e-3), E_transverse=0.0, E_angle=TILT, polarization=None):
    """The SPA2 setup with other field directions."""
    setup = bench.SETUPS["transverse"]()
    R_t = setup["trajectory"].R_t
    E_R = setup["electric_field"].E_R
    B = np.array(B, dtype=float)
    setup["magnetic_field"] = MagneticField(lambda R: B, R_t=R_t)
    if E_transverse:
        setup["electric_field"] = ElectricField(
            lambda R: np.ravel(E_R(R)) + along(E_angle, E_transverse, 0.0), R_t
        )
    setup["hamiltonian"] = SlowHamiltonian(
        [0, 1, 2, 3], setup["trajectory"], setup["electric_field"], setup["magnetic_field"]
    )
    simulator = bench.simulator_from(setup)
    if polarization is not None:
        field = copy.copy(simulator.microwave_fields[0])
        p = np.asarray(polarization) / np.linalg.norm(polarization)
        field.polarization = Polarization(lambda R: p)
        simulator.microwave_fields = [field, *simulator.microwave_fields[1:]]
    return simulator


SETUPS = {
    "B at 45 degrees": dict(),
    "B at another angle": dict(B=(-0.2, 0.45, 0.1)),
    "B and E along one line": dict(B=along(TILT, 0.3, 0.01), E_transverse=2.0),
    "opposite sides of one line": dict(
        B=along(TILT, 0.3, 0.01), E_transverse=2.0, E_angle=TILT + np.pi
    ),
    "B and microwaves along one line": dict(
        B=along(TILT, 0.3, 0.01), polarization=along(TILT, 0.4, 0.9)
    ),
}
NOT_ROTATED = {
    "microwaves in another direction": dict(polarization=(0.4, 0.0, 0.9)),
    "electric field in another direction": dict(E_transverse=2.0),
    "circular microwaves": dict(polarization=(1.0, 1.0j, 0.0)),
}


@pytest.fixture
def rotations(monkeypatch):
    """The rotation found by each scan that looked for one."""
    found = []

    def spy(*args, **kwargs):
        found.append(find_field_rotation(*args, **kwargs))
        return found[-1]

    monkeypatch.setattr(simulator_module, "find_field_rotation", spy)
    return found


def scan(simulator, points=3, N_steps=300, **options):
    options = bench.scan_points("transverse", points) | dict(N_steps=N_steps) | options
    return simulator.run_microwave_scan(**options, progress=False)


def assert_same(result, reference, simulator):
    # The eigensolver chooses the phase of each initial state; nothing else may differ.
    start = [
        find_max_overlap_idx(s.state_vector(simulator.hamiltonian.QN), reference.V_ini)
        for s in simulator.initial_states_approx
    ]
    phases = (reference.V_ini.conj() * result.V_ini).sum(0)[start]
    np.testing.assert_allclose(np.abs(phases), 1, atol=1e-9)
    np.testing.assert_allclose(
        result.psis_final, phases[:, None] * reference.psis_final, atol=1e-6
    )
    overlap = np.abs((result.psis_final.conj() * reference.psis_final).sum(-1)) ** 2
    assert 1 - overlap.min() < 1e-10

    def levels(r):
        return np.abs(r.psis_final @ reference.V_fin.conj()) ** 2

    np.testing.assert_allclose(levels(result), levels(reference), atol=1e-7)
    np.testing.assert_allclose(
        result.probabilities_final, reference.probabilities_final, atol=1e-5
    )
    np.testing.assert_array_equal(
        result.label_gaps["crossings"], reference.label_gaps["crossings"]
    )


def assert_eigenvectors_in_original_axes(simulator, result):
    H_t = simulator.hamiltonian.get_H_t_func()
    H = H_t(result.t_array[0])
    V = result.V_ini
    energies = (V.conj() * (H @ V)).sum(0).real
    assert np.abs(H @ V - V * energies).max() < 1e-12 * np.abs(H).max()


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", SETUPS)
def test_same_results_as_without_rotation(rotations, name, backend):
    simulator = build(**SETUPS[name])
    result = scan(simulator, backend=backend)
    assert result.backend == backend
    assert len(rotations) == 1 and rotations[0] is not None

    reference = scan(simulator, real_eigh=False)
    assert len(rotations) == 1
    assert_same(result, reference, simulator)
    assert_eigenvectors_in_original_axes(simulator, result)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", NOT_ROTATED)
def test_no_rotation_without_a_common_direction(rotations, name, backend):
    simulator = build(**NOT_ROTATED[name])
    result = scan(simulator, N_steps=100, backend=backend)
    assert rotations == [None]
    reference = scan(simulator, N_steps=100, backend=backend, real_eigh=False)
    if backend == "python":
        np.testing.assert_array_equal(result.psis_final, reference.psis_final)
    else:  # solves the slow Hamiltonian as real, even if the microwaves are complex
        assert_same(result, reference, simulator)


@pytest.mark.parametrize("backend", BACKENDS)
def test_real_hamiltonians_are_not_rotated(rotations, backend):
    for B in ((0.3, 0.0, 1e-3), (0.0, 0.3, 1e-3), (0.0, 0.0, 0.3)):
        scan(build(B=B), N_steps=20, backend=backend)
    assert rotations == []


@pytest.mark.parametrize(
    "options",
    [
        dict(forward_velocities=np.array([170.0, 184.0, 200.0])),
        dict(coupling_tolerance=1e-10),
        dict(time_sampling="left"),
        dict(step_density="auto"),
        dict(workers=2),
        dict(block_eigh=False),
    ],
    ids=lambda options: next(iter(options)),
)
@pytest.mark.parametrize("backend", BACKENDS)
def test_scan_options(options, backend):
    if backend == "rust" and ("workers" in options or "block_eigh" in options):
        pytest.skip("runs in Python")
    simulator = build()
    result = scan(simulator, N_steps=200, backend=backend, **options)
    reference = scan(simulator, N_steps=200, real_eigh=False, **options)
    assert_same(result, reference, simulator)


@pytest.mark.parametrize("backend", BACKENDS)
def test_monitor_states(backend):
    simulator = build()
    monitor = simulator.initial_states_approx[:2]
    options = dict(monitor_states=monitor, store_final_monitor_probabilities=True)
    result = scan(simulator, backend=backend, **options)
    reference = scan(simulator, real_eigh=False, **options)
    np.testing.assert_allclose(
        result.monitor_probabilities_final, reference.monitor_probabilities_final, atol=1e-5
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_field_that_leaves_the_line_between_the_checked_times(rotations, backend):
    """The rotation is exact for any field; those timesteps are solved as complex."""
    simulator = build()
    R_t = simulator.trajectory.R_t
    T = simulator.trajectory.get_T()
    z = sorted(float(np.ravel(R_t(q * T))[2]) for q in (0.52, 0.55))

    def B_R(R):
        inside = z[0] < np.ravel(R)[2] < z[1]
        return np.array([-0.3 if inside else 0.3, 0.3, 1e-3])

    simulator.hamiltonian.magnetic_field = MagneticField(B_R, R_t=R_t)
    result = scan(simulator, backend=backend)
    assert rotations[0] is not None
    assert_same(result, scan(simulator, real_eigh=False), simulator)


def test_customized_hamiltonians_are_not_rotated(rotations):
    simulator = build()
    hamiltonian = simulator.hamiltonian = copy.copy(simulator.hamiltonian)
    standard = hamiltonian.H_R
    scan(simulator, N_steps=20)
    assert rotations.pop() is not None

    hamiltonian.H_R = lambda R: standard(R)
    scan(simulator, N_steps=20)
    assert rotations.pop() is None

    class Subclass(SlowHamiltonian):
        def get_H_t_func(self):
            return super().get_H_t_func()

    h = build().hamiltonian
    simulator.hamiltonian = Subclass(h.Js, h.trajectory, h.electric_field, h.magnetic_field)
    scan(simulator, N_steps=20)
    assert rotations.pop() is None

    simulator = build()
    field = copy.copy(simulator.microwave_fields[0])
    field.get_H_t_func = field.get_H_t_func
    simulator.microwave_fields = [field, *simulator.microwave_fields[1:]]
    scan(simulator, N_steps=20)
    assert rotations.pop() is None


def test_common_azimuth():
    line = np.array([along(TILT, x, z) for x, z in ((1.0, 0.0), (-3.0, 2.0), (0.0, 5.0))])
    angle = common_azimuth(line)
    assert np.isclose(np.tan(angle), np.tan(TILT))
    assert not rotate_about_z(line, angle)[:, 1].any()
    assert common_azimuth(np.array([[0.0, 0.0, 1.0]])) is None
    assert common_azimuth(np.vstack((line, [1.0, 0.0, 0.0]))) is None
    # A small field off the line is a field, not roundoff.
    assert common_azimuth(np.vstack((line, [1e-9, 0.0, 0.0]))) is None
    assert common_azimuth(line * (1 + 0j)) == angle
    assert common_azimuth(line * 1j) is None
    assert field_rotation.ALIGNMENT_TOLERANCE < 1e-9
