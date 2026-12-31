"""Microwaves acting on states whose J is mixed by the DC field, against exact results.

Two effects matter. While the DC field changes, the eigenstates of one J pick up parts of
another J; in the rotating frame that link turns at the carrier and averages out, so it
must not move population between the manifolds. And the small admixtures of other J in the
two driven states add to their coupling. Without either, populations are wrong by up to
about 1e-3 in the examples.
"""
import numpy as np
import pytest
import scipy.linalg
from centrex_tlf.constants import XConstants

from state_prep import MicrowaveField, Polarization, Simulator, Trajectory, rust_available
from state_prep import approximate_states as approx
from state_prep.electric_fields import ElectricField
from state_prep.hamiltonians import SlowHamiltonian
from state_prep.intensity_profiles import BackgroundField
from state_prep.magnetic_fields import MagneticField
from state_prep.simulator import _basis_change
from state_prep.utils import calculate_transition_frequency

BACKENDS = ["python", "rust", "gpu", "run"]
MAGNETIC_FIELD = np.array([0.02, 0.01, 0.03])


def _setup(E_z, polarization, intensity, speed, length):
    trajectory = Trajectory(np.zeros(3), np.array([0.0, 0.0, speed]), zfin=length)
    electric = ElectricField(lambda R: np.array([0.0, 0.0, E_z(R[2])]), trajectory.R_t)
    magnetic = MagneticField(lambda R: MAGNETIC_FIELD, trajectory.R_t)
    hamiltonian = SlowHamiltonian([0, 1, 2], trajectory, electric, magnetic)
    frequency = calculate_transition_frequency(
        approx.J1_triplet_0, approx.J2_triplet_0,
        hamiltonian.H_R(np.array([0.0, 0.0, length])), hamiltonian.QN,
    )
    p = np.array(polarization) / np.linalg.norm(polarization)
    field = MicrowaveField(1, 2, BackgroundField([(-1.0, 1.0)] * 3, intensity=intensity),
                           Polarization(lambda R: p), frequency, hamiltonian.QN)
    return dict(trajectory=trajectory, electric_field=electric, magnetic_field=magnetic,
                initial_states=[approx.J1_singlet, approx.J1_triplet_0],
                hamiltonian=hamiltonian, microwave_fields=[field])


def _final_states(setup, backend, steps):
    """States after the flight, `(initial state, basis state)`."""
    if backend == "gpu":
        torch = pytest.importorskip("torch")
        if not torch.cuda.is_available():
            pytest.skip("CUDA unavailable")
        from multitone_setup import prepare_multitone_inputs
        from state_prep_gpu import simulate_batched_multitone_shared_slow

        inputs = prepare_multitone_inputs(setup, np.zeros((1, 1)), np.ones((1, 1)), steps=steps)
        return simulate_batched_multitone_shared_slow(**inputs).psi_final[0].cpu().numpy()
    if backend == "rust" and not rust_available():
        pytest.skip("Rust extension not built")
    simulator = Simulator(
        setup["trajectory"], setup["electric_field"], setup["magnetic_field"],
        setup["initial_states"], setup["hamiltonian"], setup["microwave_fields"],
    )
    if backend == "run":
        return simulator.run(N_steps=steps, progress=False).psis[-1]
    return simulator.run_microwave_scan(
        detunings_hz=0.0, intensity_prefactors=1.0, N_steps=steps, progress=False, backend=backend
    ).psis_final[0]


@pytest.mark.parametrize("backend", BACKENDS)
def test_changing_field_alone_keeps_population_in_its_manifold(backend):
    setup = _setup(lambda z: 300.0 * np.sin(np.pi * z / 0.02) ** 2, [0, 0, 1], 0.0, 1000.0, 0.01)
    psi = _final_states(setup, backend, 400)
    hamiltonian = setup["hamiltonian"]
    vectors = np.linalg.eigh(hamiltonian.H_R(np.array([0.0, 0.0, 0.01])))[1]
    J = np.array([q.J for q in hamiltonian.QN])
    in_J1 = (np.abs(vectors) ** 2)[J == 1].sum(0) > 0.5
    assert in_J1.sum() == 12
    populations = np.abs(psi @ vectors.conj()) ** 2
    np.testing.assert_allclose(populations.sum(-1), 1, atol=1e-10)
    assert populations[:, ~in_J1].sum(-1).max() < 1e-12


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("polarization", [[0, 0, 1], [1, 0.8j, 0.6]], ids=["z", "elliptical"])
def test_constant_field_matches_the_laboratory_frame(polarization, backend):
    # Whole number of microwave periods, so the exact propagator is that of one period.
    # The drive is weak (0.15 MHz) because the rotating-wave approximation itself is
    # wrong by 2e-4 at 1 MHz.
    draft = _setup(lambda z: 300.0, polarization, 1.0, 1000.0, 0.01)
    period = 1 / draft["microwave_fields"][0].muW_freq
    periods = round(120e-6 / period)
    setup = _setup(lambda z: 300.0, polarization, 1.0, 0.01 / (periods * period), 0.01)
    field, hamiltonian = setup["microwave_fields"][0], setup["hamiltonian"]

    position = np.array([0.0, 0.0, 0.005])
    H0 = hamiltonian.H_R(position)
    n = len(H0)
    H0 = H0 - np.trace(H0).real / n * np.eye(n)
    amplitude = 2 * np.pi * XConstants.D_TlF * field.intensity.E_R(position)
    p = field.polarization.p_R(position, field.intensity, field.muW_freq)
    # Field along Re(p exp(-i w t)).
    cosine = amplitude * sum(q.real * h for q, h in zip(p, field.H_list))
    sine = amplitude * sum(q.imag * h for q, h in zip(p, field.H_list))

    def one_period(slices):
        dt, U = period / slices, np.eye(n)
        for k in range(slices):  # fourth-order steps, two exponentials each
            phases = [2 * np.pi * (k + 0.5 + s * np.sqrt(3) / 6) / slices for s in (-1, 1)]
            first, second = [np.cos(x) * cosine + np.sin(x) * sine for x in phases]
            a, b = 0.25 + np.sqrt(3) / 6, 0.25 - np.sqrt(3) / 6
            for H in (a * first + b * second, b * first + a * second):
                U = scipy.linalg.expm(-1j * dt * (0.5 * H0 + H)) @ U
        return U

    exact = np.linalg.matrix_power(one_period(96), periods)
    check = np.linalg.matrix_power(one_period(64), periods)
    vectors = np.linalg.eigh(H0)[1]
    start = np.stack([
        vectors[:, np.argmax(np.abs(vectors.conj().T @ state.state_vector(hamiltonian.QN)))]
        for state in setup["initial_states"]
    ])

    def populations(psi):
        return np.abs(psi @ vectors.conj()) ** 2

    expected = populations(start @ exact.T)
    assert np.abs(expected - populations(start @ check.T)).max() < 5e-6
    assert (1 - expected.max(-1)).max() > 0.1, "the drive must move population"
    psi = _final_states(setup, backend, 400)
    np.testing.assert_allclose(populations(psi), expected, atol=5e-5)


def test_basis_change_is_unitary_and_stays_within_manifolds():
    rng = np.random.default_rng(3)
    A, B = rng.normal(size=(2, 9, 9)) + 1j * rng.normal(size=(2, 9, 9))
    old = np.linalg.qr(A)[0]
    columns = np.array([0, 0, 1, 1, 1, 2, 2, 2, 2])
    for size in (1e-6, 1e-2, 3.0):  # a large one takes the SVD route
        new = old @ scipy.linalg.expm(size * (B - B.conj().T) / 10)
        order = rng.permutation(9)
        change = _basis_change(new[:, order], columns[order], old, columns)
        np.testing.assert_allclose(change @ change.conj().T, np.eye(9), atol=1e-13)
        assert not change[columns[order][:, None] != columns].any()
        full = _basis_change(new[:, order], None, old, None)
        np.testing.assert_array_equal(full, new[:, order].conj().T @ old)
