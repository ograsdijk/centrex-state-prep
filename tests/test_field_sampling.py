"""Array sampling of the fields must equal the one-position-at-a-time methods."""

import numpy as np
import pytest

from state_prep.field_sampling import beam_amplitude, beam_polarization, sample_microwaves
from state_prep.intensity_profiles import (
    BackgroundField,
    GaussianBeam,
    MeasuredBeam,
)
from state_prep.microwaves import SPB_AXES, BeamPolarization, Polarization

FREQ = 26.7e9
X, Y, Z = np.eye(3)
GAUSS = GaussianBeam(power=1e-3, sigma=1.08e-2, R0=np.array([0, 0, 0.02]), k=X, freq=FREQ)


class WeakerBeam(GaussianBeam):
    def I_R(self, R, power=None):
        return 0.5 * super().I_R(R, power)


def patched_beam():
    beam = GaussianBeam(power=1e-3, sigma=1e-2, R0=np.zeros(3), k=Y, freq=FREQ)
    beam.E_R = lambda R, power=None: 3.0 + R[2]
    return beam


BEAMS = {
    "gauss": GAUSS,
    "tilted": GaussianBeam(1e-3, 1e-2, np.array([1e-3, 0, 0]), np.array([0.6, 0.8, 0]), FREQ),
    "measured": MeasuredBeam(1e-3, 1e-2, np.zeros(3), X, FREQ),
    "background": BackgroundField([(-1, 1), (-1, 1), (-0.01, 0.03)], intensity=0.4),
    "subclass": WeakerBeam(1e-3, 1e-2, np.zeros(3), X, FREQ),
    "patched": patched_beam(),
}

POLARIZATIONS = {
    "plain": Polarization(lambda R: Z),
    "complex": Polarization(lambda R: np.array([1, 1j, 0]) / np.sqrt(2)),
    "longitudinal": Polarization(lambda R: Z, k_vec=X),
    "direction": Polarization(lambda R: Z, k_vec=X, f_long=0.5, dir_long=Y),
    "varying": Polarization(lambda R: np.array([0, np.sin(9 * R[2]), np.cos(9 * R[2])]), k_vec=X),
    "beam": BeamPolarization(Z, X),
    "beam varying": BeamPolarization(lambda R: np.array([0, R[2], 1.0]), X, f_long=0.7),
    "beam spb": BeamPolarization(X, X, lab_to_solver=SPB_AXES),
    "beam off": BeamPolarization(Z, X, f_long=0),
}


@pytest.fixture(params=["on axis", "off axis"])
def positions(request):
    z = np.linspace(-0.06, 0.08, 41)
    offset = (0, 0) if request.param == "on axis" else (3e-3, -4e-3)
    return np.column_stack((np.full(41, offset[0]), np.full(41, offset[1]), z))


@pytest.mark.parametrize("name", BEAMS)
def test_amplitude(name, positions):
    expected = [BEAMS[name].E_R(r) for r in positions]
    np.testing.assert_allclose(beam_amplitude(BEAMS[name], positions), expected, rtol=1e-12)


@pytest.mark.parametrize("name", POLARIZATIONS)
@pytest.mark.parametrize("freq", [FREQ, 0.0])
def test_polarization(name, freq, positions):
    pol = POLARIZATIONS[name]
    expected = np.array([pol.p_R(r, GAUSS, freq) for r in positions])
    np.testing.assert_allclose(
        beam_polarization(pol, positions, GAUSS, freq), expected, rtol=0, atol=1e-11
    )
    if freq and name == "longitudinal" and positions[0, 0]:
        assert abs(expected[:, 0]).max() > 1e-5  # the component along the beam is tested


def test_beam_polarization_keeps_main_field_in_the_dark(positions):
    dark = BEAMS["background"]
    pol = POLARIZATIONS["beam"]
    assert (beam_amplitude(dark, positions) == 0).any()
    expected = np.array([pol.p_R(r, dark, FREQ) for r in positions])
    np.testing.assert_allclose(beam_polarization(pol, positions, dark, FREQ), expected, atol=1e-11)


def test_wrong_axes_raise(positions):
    with pytest.raises(ValueError, match="perpendicular"):
        beam_polarization(BeamPolarization(X, X), positions, GAUSS, FREQ)


def test_setup_fields_match(simulator, cascade_setup):
    for trajectory, fields in (
        (simulator.trajectory, simulator.microwave_fields),
        (cascade_setup["trajectory"], cascade_setup["microwave_fields"]),
    ):
        R = trajectory.R_t(np.linspace(0, trajectory.get_T(), 60)).T
        samples = sample_microwaves(fields, R)
        for j, field in enumerate(fields):
            for i, r in enumerate(R):
                np.testing.assert_allclose(samples[i, j, 0], field.intensity.E_R(r), rtol=1e-12)
                expected = field.polarization.p_R(r, field.intensity, field.muW_freq)
                np.testing.assert_allclose(samples[i, j, 1:], expected, rtol=0, atol=1e-11)
