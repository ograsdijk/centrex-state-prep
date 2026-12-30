"""State helpers used by the example notebooks."""

import numpy as np

import state_prep.approximate_states as ap
from centrex_tlf.states import generate_uncoupled_states_ground
from state_prep.utils import (
    flip_projections,
    matrix_to_states,
    print_state,
    vector_to_state,
)

QN = list(generate_uncoupled_states_ground([0, 1, 2]))


def test_matrix_to_states_round_trip():
    rng = np.random.default_rng(1)
    matrix = rng.normal(size=(len(QN), 3)) + 1j * rng.normal(size=(len(QN), 3))
    matrix /= np.linalg.norm(matrix, axis=0)
    for column, state in zip(matrix.T, matrix_to_states(matrix, QN)):
        vector = state.state_vector(QN)
        largest = vector[np.argmax(abs(vector))]
        assert abs(largest.imag) < 1e-12 and largest.real > 0
        assert abs(np.vdot(vector, column)) > 1 - 1e-12


def test_flip_projections_reverses_every_projection():
    state = vector_to_state(ap.J1_triplet_p.state_vector(QN), QN)
    flipped = flip_projections(state).state_vector(QN)
    np.testing.assert_allclose(flipped, ap.J1_triplet_m.state_vector(QN), atol=1e-15)
    twice = flip_projections(flip_projections(ap.J2_singlet)).state_vector(QN)
    np.testing.assert_allclose(twice, ap.J2_singlet.state_vector(QN), atol=1e-15)


def test_print_state_probabilities(capsys):
    print_state(1j * ap.J1_singlet, probabilities=True)
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2 and all(line.startswith("0.5000 x ") for line in lines)


def _hamiltonian_at_150_v_per_cm():
    from state_prep.electric_fields import ElectricField
    from state_prep.hamiltonians import SlowHamiltonian
    from state_prep.magnetic_fields import MagneticField
    from state_prep.trajectory import Trajectory

    trajectory = Trajectory(np.zeros(3), np.array([0.0, 0.0, 184.0]), zfin=0.01)
    return SlowHamiltonian(
        [0, 1, 2, 3],
        trajectory,
        ElectricField(lambda R: np.array([0.0, 0.0, 150.0]), trajectory.R_t),
        MagneticField(lambda R: np.array([0.0, 0.0, 1e-3]), R_t=trajectory.R_t),
    )


def test_transition_frequency_does_not_depend_on_state_order():
    from state_prep.utils import calculate_transition_frequency

    hamiltonian = _hamiltonian_at_150_v_per_cm()
    H, basis = hamiltonian.H_R(np.zeros(3)), hamiltonian.QN
    up = calculate_transition_frequency(ap.J1_singlet, ap.J2_singlet, H, basis)
    down = calculate_transition_frequency(ap.J2_singlet, ap.J1_singlet, H, basis)
    assert up == down
    assert 26.6e9 < up < 26.7e9


def test_rabi_rate_matches_the_hamiltonian_for_circular_light():
    from state_prep.intensity_profiles import GaussianBeam
    from state_prep.microwaves import MicrowaveField, Polarization

    basis = list(QN)
    k = np.array([1.0, 0.0, 0.0])
    beam = GaussianBeam(power=1e-3, sigma=0.01, R0=np.zeros(3), k=k, freq=26.67e9)
    states = [next(q for q in basis if (q.J, q.mJ, q.m1, q.m2) == (1, mJ, -0.5, 0.5)) for mJ in (-1, 1)]
    rates = []
    for vector in (np.array([1, -1j, 0]), np.array([1, 1j, 0])):
        polarization = Polarization(lambda R, p=vector / np.sqrt(2): p)
        field = MicrowaveField(1, 2, beam, polarization, 26.67e9, QN=basis)
        H = field.get_H_t_func(lambda t: np.zeros(3), basis)(0.0)
        for lower in (1 * state for state in states):
            upper = ap.J2_singlet
            coupling = np.vdot(lower.state_vector(basis), H @ upper.state_vector(basis))
            rate = field.calculate_rabi_rate(lower, upper, 1e-3, np.zeros(3))
            np.testing.assert_allclose(rate, abs(coupling), rtol=1e-6, atol=1e-6)
            assert rate == field.calculate_rabi_rate(upper, lower, 1e-3, np.zeros(3))
            rates.append(rate)
    # Each handedness drives exactly one of mJ = -1, +1.
    assert [rate > 1e3 for rate in rates] in ([True, False, False, True], [False, True, True, False])
