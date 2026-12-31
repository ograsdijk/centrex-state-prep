"""The microwave couplings must be those of a field in the same axes as E and B.

Nothing here uses the formulas of `state_prep.microwaves`: the references are the angular
momentum operators, the Stark Hamiltonian and Maxwell's equations.
"""

import itertools

import numpy as np
import pytest
from centrex_tlf.states import generate_uncoupled_states_ground
from scipy import constants

from state_prep import approximate_states as ap
from state_prep.hamiltonians import SlowHamiltonian
from state_prep.electric_fields import ElectricField
from state_prep.intensity_profiles import BackgroundField, GaussianBeam
from state_prep.magnetic_fields import MagneticField
from state_prep.microwaves import BeamPolarization, MicrowaveField, Polarization
from state_prep.trajectory import Trajectory

FREQ = {(0, 1): 13.33e9, (1, 2): 26.67e9}
UNIFORM = BackgroundField([(-1.0, 1.0)] * 3, intensity=1.0)
ORIGIN = np.zeros(3)


@pytest.fixture(scope="module")
def slow():
    trajectory = Trajectory(np.array([0, 0, 0.0]), np.array([0, 0, 200.0]), zfin=0.1)
    zero = lambda R: np.zeros(3)
    return SlowHamiltonian(
        [0, 1, 2],
        trajectory,
        ElectricField(zero, trajectory.R_t),
        MagneticField(zero, R_t=trajectory.R_t),
    )


def field(slow, p, transition=(1, 2)):
    p = np.asarray(p, dtype=complex)
    return MicrowaveField(
        *transition, UNIFORM, Polarization(lambda R: p), FREQ[transition], QN=slow.QN
    )


def hamiltonian(slow, p, transition=(1, 2)):
    return field(slow, p, transition).get_H_t_func(lambda t: ORIGIN, slow.QN)(0.0)


def between(slow, transition):
    J = np.array([q.J for q in slow.QN])
    low, high = J == transition[0], J == transition[1]
    return np.outer(low, high) | np.outer(high, low)


def angular_momentum(slow):
    index = {(q.J, q.mJ, q.m1, q.m2): i for i, q in enumerate(slow.QN)}
    raising = np.zeros((len(index),) * 2, dtype=complex)
    for (J, m, m1, m2), i in index.items():
        if m < J:
            raising[index[J, m + 1, m1, m2], i] = np.sqrt(J * (J + 1) - m * (m + 1))
    lowering = raising.conj().T
    return (raising + lowering) / 2, (raising - lowering) / 2j, np.diag([q.mJ for q in slow.QN])


@pytest.mark.parametrize("transition", FREQ)
def test_couplings_turn_like_a_vector(slow, transition):
    J = angular_momentum(slow)
    V = field(slow, (0, 0, 1), transition).H_list
    size = np.abs(V[2]).max()
    for a, b in itertools.product(range(3), repeat=2):
        expected = sum(1j * np.linalg.det(np.eye(3)[[a, b, c]]) * V[c] for c in range(3))
        # Couplings below 1e-3 of the largest are dropped.
        np.testing.assert_allclose(J[a] @ V[b] - V[b] @ J[a], expected, atol=3e-3 * size)


@pytest.mark.parametrize("transition", FREQ)
def test_linear_polarization_couples_like_a_static_field(slow, transition):
    mask = between(slow, transition)
    static = lambda p: (slow.H_EB(np.array(p), ORIGIN) - slow.H_EB(ORIGIN, ORIGIN)) * mask
    reference = static((0, 0, 1.0))
    scale = np.vdot(reference, hamiltonian(slow, (0, 0, 1), transition)) / np.vdot(
        reference, reference
    )
    for p in ((1, 0, 0), (0, 1, 0), (0.6, 0.8, 0), (0.6, 0, 0.8), (-0.5, 0.5, 0.7)):
        H = hamiltonian(slow, p, transition)
        np.testing.assert_allclose(H, scale * static(p), atol=3e-3 * np.abs(H).max())


@pytest.mark.parametrize("p, change", [((1, 1j, 0), 1), ((1, -1j, 0), -1)])
def test_circular_polarization(slow, p, change):
    H = hamiltonian(slow, p)
    J, mJ = np.array([(q.J, q.mJ) for q in slow.QN]).T
    upper, lower = np.nonzero(H)
    up = J[upper] > J[lower]
    assert set(mJ[upper[up]] - mJ[lower[up]]) == {change}
    np.testing.assert_allclose(H, H.conj().T, atol=1e-12 * np.abs(H).max())


def test_components_are_the_field_at_negative_frequency(slow):
    """`Re(p exp(-i omega t))` drives J upwards with p and downwards with its conjugate."""
    p = np.array([0.3 - 0.2j, 0.5j, 0.8 + 0.1j])
    V = field(slow, p).H_list
    upper, lower = field(slow, p).get_H_t_components_func(lambda t: ORIGIN, slow.QN)(0.0)
    absorption = sum(a * v for a, v in zip(p, V)) * np.tril(np.ones_like(lower, dtype=float))
    np.testing.assert_allclose(lower / np.abs(lower).max(), absorption / np.abs(absorption).max(), atol=1e-12)
    np.testing.assert_allclose(upper, lower.conj().T, atol=1e-12 * np.abs(lower).max())


def test_rabi_rate_for_any_polarization(slow):
    rng = np.random.default_rng(3)
    lower_states = [1 * q for q in slow.QN if q.J == 1]
    upper = ap.J2_singlet
    for _ in range(4):
        p = rng.normal(size=3) + 1j * rng.normal(size=3)
        p /= np.linalg.norm(p)
        mw = field(slow, p)
        H = mw.get_H_t_func(lambda t: ORIGIN, slow.QN)(0.0)
        expected = [abs(np.vdot(s.state_vector(slow.QN), H @ upper.state_vector(slow.QN))) for s in lower_states]
        rates = [mw.calculate_rabi_rate(s, upper, None, ORIGIN) for s in lower_states]
        np.testing.assert_allclose(rates, expected, atol=3e-3 * max(expected))


@pytest.mark.parametrize("k_vec, p", [((1, 0, 0), (0, 0, 1)), ((0, 1, 0), (0, 0, 1)), ((0, 0, 1), (0.6, 0.8j, 0))])
def test_beam_has_no_divergence(k_vec, p):
    """The field `p(R) E(R) exp(i k . R)` of a beam has zero divergence to leading order."""
    freq, sigma = 26.67e9, 10.8e-3
    k_vec, p = np.array(k_vec, dtype=float), np.array(p, dtype=complex)
    k = 2 * np.pi * freq / constants.c
    beam = GaussianBeam(1.0, sigma, ORIGIN, k_vec, freq)

    def vector_field(polarization, R):
        amplitude = beam.E_R(R) * np.exp(1j * k * (k_vec @ R))
        return polarization.p_R(R, beam, freq) * amplitude

    def divergence(polarization, R, step=2e-5):
        return sum(
            (vector_field(polarization, R + d)[i] - vector_field(polarization, R - d)[i]) / (2 * step)
            for i, d in enumerate(step * np.eye(3))
        )

    R = np.array([6e-3, 5e-3, 7e-3]) * (1 - k_vec)
    without = abs(divergence(BeamPolarization(p, k_vec, f_long=0), R))
    assert abs(divergence(BeamPolarization(p, k_vec), R)) < 0.02 * without


@pytest.mark.parametrize("transition", [(0, 1), (1, 2), (2, 3)])
def test_couplings_are_direction_cosines(transition):
    """z has the textbook elements of cos(theta), and x and y follow from it by rotation."""
    basis = list(generate_uncoupled_states_ground([0, 1, 2, 3]))
    beam = GaussianBeam(1.0, 0.01, ORIGIN, np.array([1.0, 0, 0]), 1e10)
    x, y, z = MicrowaveField(*transition, beam, Polarization(lambda R: R), 1e10, basis).H_list
    j = transition[0]
    expected = np.zeros((len(basis), len(basis)))
    for a, lower in enumerate(basis):
        for b, upper in enumerate(basis):
            if (lower.J, upper.J) == transition and (lower.mJ, lower.m1, lower.m2) == (upper.mJ, upper.m1, upper.m2):
                expected[a, b] = expected[b, a] = np.sqrt(((j + 1) ** 2 - lower.mJ**2) / ((2 * j + 1) * (2 * j + 3)))
    np.testing.assert_allclose(abs(z), expected, atol=1e-12)
    mJ = np.array([state.mJ for state in basis])
    rotate = lambda V: (mJ[:, None] - mJ) * V  # commutator with J_z
    np.testing.assert_allclose(rotate(x), 1j * y, atol=1e-12)
    np.testing.assert_allclose(rotate(y), -1j * x, atol=1e-12)
    # x^2 + y^2 + z^2 summed over the upper level is the same for every lower state
    strength = sum(abs(V) ** 2 for V in (x, y, z))[[s.J == j for s in basis]].sum(axis=1)
    np.testing.assert_allclose(strength, (j + 1) / (2 * j + 1))
