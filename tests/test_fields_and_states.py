"""Field arithmetic, beam profiles, trajectories and starting states."""
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy.integrate import quad

from state_prep import RepeatedInitialStateWarning, Simulator
from state_prep.approximate_states import J0_singlet, J0_triplet_0, J0_triplet_m, J0_triplet_p
from state_prep.electric_fields import E_field_lens, ElectricField, lens_Ez
from state_prep.hamiltonians import SlowHamiltonian
from state_prep.intensity_profiles import BesselGaussianBeam, GaussianBeam, MeasuredBeam
from state_prep.magnetic_fields import MagneticField
from state_prep.microwaves import Polarization
from state_prep.trajectory import Trajectory
from state_prep.utils import reorder_evecs, vector_to_state

J0_STATES = [J0_singlet, J0_triplet_m, J0_triplet_0, J0_triplet_p]
X_AXIS = np.array([1.0, 0.0, 0.0])
TRAJECTORY = Trajectory(np.array([0.0, 0.0, -0.1]), np.array([0.0, 0.0, 200.0]), 0.1)


@pytest.mark.parametrize("cls, name", [(MagneticField, "B_R"), (ElectricField, "E_R")])
def test_field_arithmetic(cls, name):
    a, b = cls(lambda R: np.array([1.0, 2.0, 3.0])), cls(lambda R: np.array([0.5, 0.0, 1.0]))
    value = lambda field: getattr(field, name)(np.zeros(3))
    np.testing.assert_array_equal(value(a + b), [1.5, 2, 4])
    np.testing.assert_array_equal(value(a - b), [0.5, 2, 2])
    np.testing.assert_array_equal(value(-a), [-1, -2, -3])
    np.testing.assert_array_equal(value(2 * a), value(a * 2))


def test_electric_and_magnetic_fields_do_not_add():
    with pytest.raises(TypeError):
        ElectricField(lambda R: R) + MagneticField(lambda R: R)


def test_shared_field_behaviour():
    for cls, symbol in ((MagneticField, "B"), (ElectricField, "E")):
        field = cls(lambda R: np.array([R[2], 1.0, 2.0]), TRAJECTORY.R_t)
        R = TRAJECTORY.R_t(1e-4)
        np.testing.assert_array_equal(getattr(field, f"{symbol}_t")(1e-4), field.get_value(R))
        np.testing.assert_array_equal(getattr(field, f"get_{symbol}_r")(R), [2.0, -1.0, R[2]])
        assert field != cls(lambda R: np.zeros(3))
        for position in (False, True):
            _, axes = plt.subplots()
            x, values, axes = field.plot(TRAJECTORY, ax=axes, position=position)
            assert values.shape == (len(x), 3) and axes.get_ylabel().startswith(field._name)
            plt.close(axes.figure)


def test_circular_lens_field_adds_to_other_fields():
    R = np.array([2e-3, 1e-3, 0.0])
    lens = ElectricField(E_field_lens)
    np.testing.assert_allclose(lens.E_R(R)[:2] / lens.E_R(R)[1], [-0.5, 1.0])
    offset = np.array([0.0, 0.0, 100.0])
    np.testing.assert_allclose((lens + ElectricField(lambda R: offset)).E_R(R), lens.E_R(R) + offset)
    positions = np.stack([R, 2 * R], axis=1)
    np.testing.assert_allclose(E_field_lens(positions)[:, 1], E_field_lens(2 * R))


def test_lens_field_on_and_off_axis():
    np.testing.assert_array_equal(lens_Ez(np.zeros(3), 0, 0.6), np.zeros(3))
    x, y, z = 2e-3, 1e-3, -0.3
    r2 = x**2 + y**2
    expected = (13673437.6 * r2 + 9.4893e09 * r2**2) * 2 * x * y / r2
    np.testing.assert_allclose(lens_Ez(np.array([x, y, z]), 0, 0.6), [0, 0, expected], rtol=1e-12)


@pytest.mark.parametrize("times", [[0.0], [0.0, 1e-4, 2e-4], np.linspace(0, 1e-3, 4)])
def test_positions_for_an_array_of_times(times):
    times = np.asarray(times)
    expected = np.stack([TRAJECTORY.R_t(float(t)) for t in times], axis=1)
    np.testing.assert_array_equal(TRAJECTORY.R_t(times), expected)


@pytest.mark.parametrize("make", [
    lambda R0, k: GaussianBeam(2.0, 0.01, R0, k, 26.7e9),
    lambda R0, k: MeasuredBeam(2.0, 0.01, R0, k, 13.3e9),
    lambda R0, k: BesselGaussianBeam(2.0, 0.02, 150.0, R0, k, 26.7e9),
])
@pytest.mark.parametrize("R0, k, across", [
    (np.zeros(3), X_AXIS, np.array([0, 1.0, 0])),
    (np.array([0, 0, 0.0286]), X_AXIS, np.array([0, 1.0, 0])),
    (np.array([0.01, 0.03, 0]), np.array([0, 0, 1.0]), X_AXIS),
])
def test_beams_carry_their_nominal_power(make, R0, k, across):
    beam = make(R0, k)
    total = 2 * np.pi * quad(lambda r: r * beam.I_R(R0 + r * across), 0, 0.3, limit=400,
                             points=[0.01, 0.03, 0.06])[0]
    assert total == pytest.approx(2.0, rel=1e-6)
    assert beam.I_R(R0, power=0) == 0
    assert beam.E_R(R0, power=0) == 0


def test_oblique_unit_k_vectors_are_accepted():
    for k in ([1, 1, 0], [1, 1, 1], [1, 2, 3]):
        Polarization(lambda R: X_AXIS, np.array(k) / np.linalg.norm(k))
    with pytest.raises(AssertionError):
        Polarization(lambda R: X_AXIS, np.array([1.0, 1.0, 0.0]))


def test_unknown_basis_is_rejected():
    field = ElectricField(lambda R: np.zeros(3)), MagneticField(lambda R: np.zeros(3))
    with pytest.raises(NotImplementedError):
        SlowHamiltonian([0], TRAJECTORY, *field, basis="coupled")


def test_reordering_without_overlap_stays_finite():
    V_ref = np.array([[1, 0], [0, 0], [0, 0]], dtype=complex)
    V = np.array([[1, 0], [0, 1], [0, 0]], dtype=complex)
    assert np.isfinite(reorder_evecs(V, np.arange(2.0), V_ref)[1]).all()


def simulator(B, states=J0_STATES):
    e = ElectricField(lambda R: np.array([0, 0, 1.0]), TRAJECTORY.R_t)
    b = MagneticField(lambda R: np.array(B), TRAJECTORY.R_t)
    return Simulator(TRAJECTORY, e, b, states, SlowHamiltonian([0, 1], TRAJECTORY, e, b), None)


def test_repeated_starting_eigenstate_warns_and_distinct_ones_do_not():
    sim = simulator([0.2, 0.45, 0.1])  # Transverse field: the triplet labels are mixed.
    with pytest.warns(RepeatedInitialStateWarning) as caught:
        sim.run(N_steps=10, progress=False)
    assert [w.filename for w in caught if w.category is RepeatedInitialStateWarning] == [__file__]

    H = sim.hamiltonian
    V = np.linalg.eigh(H.H_R(TRAJECTORY.Rini))[1]
    levels = [vector_to_state(V[:, i], H.QN) for i in range(4)]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RepeatedInitialStateWarning)
        result = simulator([0.2, 0.45, 0.1], levels).run(N_steps=10, progress=False)
        simulator([0, 0, 0.45]).run(N_steps=10, progress=False)
    # Complex eigenvectors are looked up correctly, by either representation.
    assert [result._resolve_initial_state_index(s) for s in levels] == [0, 1, 2, 3]
    np.testing.assert_allclose(result.psis[0].conj() @ result.psis[0].T, np.eye(4), atol=1e-12)


def test_no_false_mF_warning_in_a_transverse_field():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RepeatedInitialStateWarning)
        result = simulator([0.2, 0.45, 0.1]).run(N_steps=10, progress=False)
        warnings.filterwarnings("error", message=".*exactly conserved.*")
        result.get_state_probability(J0_triplet_p, J0_triplet_p)
