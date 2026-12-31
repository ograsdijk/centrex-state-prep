"""Field component along a microwave beam of finite width."""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import constants

from state_prep import SPB_AXES, BeamPolarization, MicrowaveField, Polarization, Simulator, Trajectory
from state_prep import approximate_states as approx
from state_prep.electric_fields import ElectricField
from state_prep.hamiltonians import SlowHamiltonian
from state_prep.intensity_profiles import BackgroundField, GaussianBeam
from state_prep.magnetic_fields import MagneticField
from state_prep.utils import calculate_transition_frequency

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
SIGMA = 10.8e-3
X, Y, Z = np.eye(3)


def beam(k, freq, centre=np.zeros(3)):
    return GaussianBeam(1.0, SIGMA, centre, k, freq)


def exact_ratio(freq, z):
    """|E_along / E_main| in the focal plane, from plane waves that each satisfy k . E = 0."""
    k = 2 * np.pi * freq / constants.c
    q = np.linspace(-3 / SIGMA, 3 / SIGMA, 601)
    ky, kz = np.meshgrid(q, q)
    travels = ky**2 + kz**2 < k**2  # leaves out evanescent waves
    kx = np.sqrt(np.where(travels, k**2 - ky**2 - kz**2, 1))
    main = travels * np.exp(-(SIGMA**2) * (ky**2 + kz**2)) * np.exp(1j * kz * z)
    return abs((kz / kx * main).sum() / main.sum())


@pytest.mark.parametrize("freq, tolerance", [(26.67e9, 0.03), (13.34e9, 0.14)])
@pytest.mark.parametrize("sigmas", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("k", [X, Y])
def test_matches_maxwell(freq, tolerance, sigmas, k):
    p = BeamPolarization(Z, k).p_R(sigmas * SIGMA * Z, beam(k, freq), freq)
    assert abs(p @ k) == pytest.approx(exact_ratio(freq, sigmas * SIGMA), rel=tolerance)
    assert p[2] == 1
    assert p @ np.cross(k, Z) == 0


def test_phase_symmetry_and_off_axis_positions():
    freq = 26.67e9
    centre = np.array([0.0, 0.0, 0.0286])
    ip = beam(Y, freq, centre)
    p = lambda *offset: BeamPolarization(Z, Y).p_R(centre + np.array(offset), ip, freq)[1]
    k = 2 * np.pi * freq / constants.c
    assert abs(p(0, 0, 0)) < 1e-9
    # Away from the axis only the gradient along the polarization counts.
    assert abs(p(4.5e-3, 0, 0)) < 1e-9
    expected = -1j * SIGMA / (2 * SIGMA**2 * k)
    np.testing.assert_allclose([p(0, 0, SIGMA), p(0, 0, -SIGMA), p(4.5e-3, 0, SIGMA)],
                               [expected, -expected, expected], rtol=1e-4)


def test_agrees_with_polarization_in_spb_axes_apart_from_the_scaling():
    freq = 26.67e9
    ip, circular = beam(X, freq), np.array([1, -1j, 0]) / np.sqrt(2)
    R = np.array([0.0, 2e-3, 8e-3])
    old = Polarization(lambda R: circular, X, dir_long=Z).get_long_pol(R, ip, freq)
    new = BeamPolarization(circular, X, lab_to_solver=SPB_AXES).p_R(R, ip, freq) - circular
    np.testing.assert_allclose(new, old * ip.E_R(np.zeros(3)) / ip.E_R(R), atol=1e-9)
    assert abs(new[2]) > 0.02


def test_invalid_directions_and_cases_without_the_component():
    freq = 26.67e9
    with pytest.raises(ValueError, match="unit vector"):
        BeamPolarization(Z, 2 * X)
    with pytest.raises(ValueError, match="rotation"):
        BeamPolarization(Z, X, lab_to_solver=2 * np.eye(3))
    with pytest.raises(ValueError, match="perpendicular"):
        BeamPolarization(X, X).p_R(SIGMA * Z, beam(X, freq), freq)
    uniform = BackgroundField([(-1.0, 1.0)] * 3, intensity=1.0)
    np.testing.assert_array_equal(BeamPolarization(Z, X).p_R(SIGMA * Z, uniform, freq), Z)
    np.testing.assert_array_equal(BeamPolarization(Z, X).p_R(2 * Z, uniform, freq), Z)
    np.testing.assert_array_equal(BeamPolarization(Z, X, f_long=0).p_R(SIGMA * Z, beam(X, freq), freq), Z)


@pytest.fixture(scope="module")
def setup():
    trajectory = Trajectory(np.array([0, 0, -30e-3]), np.array([0, 0, 200.0]), zfin=30e-3)
    electric = ElectricField(lambda R: np.array([0, 0, 170.0]), trajectory.R_t)
    magnetic = MagneticField(lambda R: np.array([0, 0, 1e-3]), trajectory.R_t)
    hamiltonian = SlowHamiltonian([0, 1, 2], trajectory, electric, magnetic)
    resonance = calculate_transition_frequency(
        approx.J0_triplet_0, approx.J1_triplet_0, hamiltonian.H_R(np.zeros(3)), hamiltonian.QN)

    def field(polarization, k=X):
        ip = GaussianBeam(5e-5, SIGMA, np.zeros(3), k, resonance)
        # On the J = 1, mJ = +-1 lines, which z-polarized light does not drive.
        return MicrowaveField(0, 1, ip, polarization, resonance - 3e6, hamiltonian.QN)

    return dict(trajectory=trajectory, electric_field=electric, magnetic_field=magnetic,
                hamiltonian=hamiltonian, initial_states=[approx.J0_triplet_0], field=field)


def final_states(setup, field, scan=False, N_steps=800):
    simulator = Simulator(setup["trajectory"], setup["electric_field"], setup["magnetic_field"],
                          setup["initial_states"], setup["hamiltonian"], [field])
    if scan:
        return simulator.run_microwave_scan(
            detunings_hz=np.zeros((1, 1)), intensity_prefactors=np.ones((1, 1)), N_steps=N_steps,
            progress=False).psis_final[0]
    return simulator.run(N_steps=N_steps, progress=False).psis[-1]


def populations_by_J(setup, psi):
    """Populations of the field-dressed levels, summed over each J."""
    V = np.linalg.eigh(setup["hamiltonian"].get_H_t_func()(setup["trajectory"].get_T()))[1]
    J = np.array([q.J for q in setup["hamiltonian"].QN])
    level_J = np.round((abs(V) ** 2 * J[:, None]).sum(0))
    p = abs(psi @ V.conj()) ** 2
    return np.stack([p[:, level_J == j].sum(1) for j in range(3)], axis=1)


def test_drives_other_mJ_levels_and_run_matches_scan(setup):
    without = final_states(setup, setup["field"](BeamPolarization(Z, X, f_long=0)))
    old = final_states(setup, setup["field"](Polarization(lambda R: Z, X)))
    np.testing.assert_allclose(without, old, atol=1e-9)

    field = setup["field"](BeamPolarization(Z, X))
    along_x = final_states(setup, field)
    J1 = lambda psi: populations_by_J(setup, psi)[0, 1]
    assert J1(along_x) - J1(without) > 0.02
    # State vectors, because J = 0 levels a few Hz apart are mixed differently by each eigensolver.
    np.testing.assert_allclose(final_states(setup, field, scan=True), along_x, atol=1e-6)
    # x and y are equivalent when the static fields are along z.
    along_y = final_states(setup, setup["field"](BeamPolarization(Z, Y), Y))
    assert J1(along_y) == pytest.approx(J1(along_x), abs=1e-6)


def test_gpu_matches_run(setup):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from multitone_setup import prepare_multitone_inputs
    from state_prep_gpu import simulate_batched_multitone_shared_slow

    field = setup["field"](BeamPolarization(Z, X))
    inputs = prepare_multitone_inputs(dict(setup, microwave_fields=[field]), np.zeros((1, 1)),
                                      np.ones((1, 1)), steps=300)
    gpu = simulate_batched_multitone_shared_slow(**inputs).psi_final[0].cpu().numpy()
    cpu = final_states(setup, field, N_steps=300)
    np.testing.assert_allclose(populations_by_J(setup, gpu), populations_by_J(setup, cpu), atol=1e-6)
