"""Fields at many positions at once, for the Rust scan backend.

The built-in beams are evaluated on arrays, which is much faster than one call per
timestep. Everything else (other beams, subclasses, user functions) is called one
position at a time, so any field that works in a Python scan works here too.
"""

import numpy as np
from centrex_tlf.utils.rabi import intensity_to_electric_field
from scipy import constants

from .intensity_profiles import BackgroundField, GaussianBeam, Intensity
from .microwaves import BeamPolarization, Polarization


def _is_builtin(obj, kind: type, *methods: str) -> bool:
    """Whether `obj` is exactly a `kind` whose `methods` were not replaced on the object."""
    return type(obj) is kind and not any(name in vars(obj) for name in methods)


def beam_amplitude(intensity: Intensity, R: np.ndarray) -> np.ndarray:
    """`intensity.E_R` in V/cm at positions `R` of shape (N, 3)."""
    if _is_builtin(intensity, BackgroundField, "E_R", "I_R"):
        inside = np.ones(len(R), dtype=bool)
        for axis, (low, high) in enumerate(intensity.lims):
            inside &= (low < R[:, axis]) & (R[:, axis] < high)
        power_density = np.where(inside, intensity.intensity, 0.0)
    elif _is_builtin(intensity, GaussianBeam, "E_R", "I_R", "profile_R"):
        k, R0, sigma = intensity.k, intensity.R0, intensity.sigma
        z = R @ k - np.dot(k, R0)
        offset = (R - (R @ k)[:, None] * k) - (R0 - np.dot(k, R0) * k)
        z_R = 4 * np.pi * sigma**2 / (constants.c / intensity.freq)
        spread = 1 + (z / z_R) ** 2
        power_density = (
            intensity.power
            / (2 * np.pi * sigma**2)
            / spread
            * np.exp(-np.sum(offset**2, axis=1) / (2 * sigma**2 * spread))
        )
    else:
        return np.array([float(intensity.E_R(r)) for r in R])
    return intensity_to_electric_field(power_density) / 100


def _amplitude_gradient(intensity: Intensity, R: np.ndarray) -> np.ndarray:
    """Central differences of the amplitude along each lab axis, shape (N, 3)."""
    step = 1e-5
    return np.stack(
        [
            (beam_amplitude(intensity, R + d) - beam_amplitude(intensity, R - d)) / step
            for d in step / 2 * np.eye(3)
        ],
        axis=1,
    )


def _main_polarization(polarization, R: np.ndarray) -> np.ndarray:
    return np.array([np.ravel(polarization.p_R_main(r)) for r in R], dtype=complex)


def beam_polarization(
    polarization, R: np.ndarray, intensity: Intensity, freq: float
) -> np.ndarray:
    """`polarization.p_R(R, intensity, freq)` at positions `R` of shape (N, 3)."""
    if _is_builtin(polarization, Polarization, "p_R", "get_long_pol"):
        p = _main_polarization(polarization, R)
        if not intensity or polarization.k_vec is None:
            return p
        k = 2 * np.pi * freq / constants.c
        if k != 0:
            rotated = p @ np.asarray(polarization.basis_conversion, dtype=float).T
            gradient = _amplitude_gradient(intensity, R) / intensity.E_R(intensity.R0)
            divergence = np.sum(gradient * rotated, axis=1)
            direction = (
                polarization.k_vec if polarization.dir_long is None else polarization.dir_long
            )
            p = p + (-polarization.f_long * divergence / (1j * k))[:, None] * direction
        return p / np.sqrt(np.sum(np.abs(p) ** 2, axis=1))[:, None]

    if _is_builtin(polarization, BeamPolarization, "p_R"):
        p = _main_polarization(polarization, R)
        if intensity is None or not freq or not polarization.f_long:
            return p
        p_lab = p @ polarization.lab_to_solver  # rows of lab_to_solver.T @ p
        k_vec = polarization.k_vec
        if np.any(np.abs(p_lab @ k_vec) > 1e-6 * np.linalg.norm(p_lab, axis=1)):
            raise ValueError(
                "The main polarization must be perpendicular to k_vec. Check that both use "
                "the same axes, or set lab_to_solver."
            )
        E = beam_amplitude(intensity, R)
        lit = E != 0  # a dark position keeps the main polarization
        k = 2 * np.pi * freq / constants.c
        gradient = _amplitude_gradient(intensity, R[lit])
        p_long = -polarization.f_long * np.sum(p_lab[lit] * gradient, axis=1) / (1j * k * E[lit])
        p[lit] += p_long[:, None] * (polarization.lab_to_solver @ k_vec)
        return p

    return np.array([np.ravel(polarization.p_R(r, intensity, freq)) for r in R], dtype=complex)


def sample_static_fields(electric_field, magnetic_field, R: np.ndarray) -> np.ndarray:
    """`(Ex, Ey, Ez, Bx, By, Bz)` at positions `R`, shape (N, 6)."""
    return np.array(
        [
            np.concatenate((np.ravel(electric_field.E_R(r)), np.ravel(magnetic_field.B_R(r))))
            for r in R
        ],
        dtype=float,
    )


def sample_microwaves(microwave_fields, R: np.ndarray) -> np.ndarray:
    """Amplitude (V/cm) and polarization of every field, shape (N, M, 4), complex."""
    samples = np.empty((len(R), len(microwave_fields), 4), dtype=complex)
    for j, field in enumerate(microwave_fields):
        samples[:, j, 0] = beam_amplitude(field.intensity, R)
        samples[:, j, 1:] = beam_polarization(
            field.polarization, R, field.intensity, field.muW_freq
        )
    return samples
