"""Rotation of the axes about z that makes a scan's Hamiltonian real.

With all fields in the x-z plane the TlF Hamiltonian is real, and real matrices are
faster to diagonalize. Fields whose transverse (x, y) parts all point along one other
direction only need a rotation about z to get there. In the basis used here that is a
phase `exp(i angle mF)` per state, so it is exact and easily undone.
"""

from dataclasses import dataclass
from functools import partial
from typing import Callable, List, Optional

import numpy as np

from .hamiltonians import SlowHamiltonian
from .microwaves import MicrowaveField

#: Transverse components off the common direction by less than this fraction of the
#: transverse field are roundoff of the rotation and are set to zero.
ALIGNMENT_TOLERANCE = 1e-12


def rotate_about_z(vectors: np.ndarray, angle: float) -> np.ndarray:
    """Rotate `(..., 3)` vectors by `-angle`, removing roundoff from the y component."""
    vectors = np.asarray(vectors)
    x, y, z = np.moveaxis(vectors, -1, 0)
    along = np.cos(angle) * x + np.sin(angle) * y
    across = np.cos(angle) * y - np.sin(angle) * x
    size = np.sqrt(np.abs(x) ** 2 + np.abs(y) ** 2)
    across = np.where(np.abs(across) <= ALIGNMENT_TOLERANCE * size, 0, across)
    return np.stack((along, across, z), axis=-1)


def common_azimuth(vectors: np.ndarray) -> Optional[float]:
    """Azimuth shared by the transverse parts of all vectors `(N, 3)`, up to sign.

    `None` if they have no common direction, if one is complex, or if all are along z.
    """
    transverse = np.asarray(vectors)[:, :2]
    if np.iscomplexobj(transverse):
        if transverse.imag.any():
            return None
        transverse = transverse.real
    size = np.hypot(*transverse.T)
    if not size.any():
        return None
    x, y = transverse[np.argmax(size)]
    angle = float(np.arctan2(y, x))
    rotated = rotate_about_z(np.asarray(vectors).real, angle)
    return None if rotated[:, 1].any() else angle


@dataclass
class FieldRotation:
    """A rotation with the scan's Hamiltonian functions in the rotated axes.

    `phases` turns a state vector `v` into `phases * v`, its form in the rotated axes.
    """

    angle: float
    phases: np.ndarray
    H_slow_t: Callable[[float], np.ndarray]
    muw_hams: List[Callable[[float], np.ndarray]]
    resonant_hams: List[Callable[[float], np.ndarray]]

    def restore(self, vectors: np.ndarray, axis: int) -> np.ndarray:
        """Vectors in the original axes, with the basis states along `axis`."""
        shape = [1] * vectors.ndim
        shape[axis] = -1
        return self.phases.conj().reshape(shape) * vectors


def standard_field_source(hamiltonian) -> Optional[SlowHamiltonian]:
    """The object whose fields `hamiltonian` uses, or `None` if it is customized.

    Looks at what the functions are. Comparing values at some times would miss a
    change that acts only in between. A copy made with `copy` still uses the fields of
    the original, because `H_R` was made for that one.
    """
    if (
        getattr(type(hamiltonian), "get_H_t_func", None) is not SlowHamiltonian.get_H_t_func
        or "get_H_t_func" in vars(hamiltonian)
    ):
        return None
    H_R = hamiltonian.H_R
    if (
        getattr(H_R, "__module__", None) != SlowHamiltonian.__module__
        or getattr(H_R, "__qualname__", None) != "SlowHamiltonian.__post_init__.<locals>.<lambda>"
    ):
        return None
    cells = dict(zip(H_R.__code__.co_freevars, H_R.__closure__))
    source = cells["self"].cell_contents
    H_EB = source.H_EB
    if not isinstance(H_EB, partial) or not H_EB.func.__module__.startswith("centrex_tlf."):
        return None
    return source


def uses_standard_couplings(field: MicrowaveField) -> bool:
    return (
        type(field).get_H_t_func is MicrowaveField.get_H_t_func
        and "get_H_t_func" not in vars(field)
    )


def find_field_rotation(
    simulator,
    H_slow_t: Callable[[float], np.ndarray],
    muw_hams: List[Callable[[float], np.ndarray]],
    times: np.ndarray,
    field_caches: Optional[List[dict]] = None,
) -> Optional[FieldRotation]:
    """Find a rotation that brings all fields into the x-z plane, or `None`.

    Only `times` are looked at. That is safe: a constant rotation is exact whatever
    the fields do in between, and the scan checks every timestep for real matrices.
    Customized Hamiltonians are left alone. As a safeguard the rotated Hamiltonian is
    compared with the original one at the same times.
    """
    hamiltonian, fields = simulator.hamiltonian, simulator.microwave_fields
    source = standard_field_source(hamiltonian)
    if source is None or not all(uses_standard_couplings(field) for field in fields):
        return None
    mF = np.array([float(q.mJ + q.m1 + q.m2) for q in hamiltonian.QN])
    H_EB, electric, magnetic = source.H_EB, source.electric_field, source.magnetic_field
    slow_position = hamiltonian.trajectory.R_t

    R_t = simulator.trajectory.R_t
    vectors = []
    for t in times:
        vectors += [np.ravel(f(slow_position(t))) for f in (electric.E_R, magnetic.B_R)]
        vectors += [
            np.ravel(f.polarization.p_R(R_t(t), f.intensity, f.muW_freq)) for f in fields
        ]
    angle = common_azimuth(np.array(vectors))
    if angle is None:
        return None

    def rotated_slow(t: float) -> np.ndarray:
        R = slow_position(t)
        return H_EB(
            rotate_about_z(np.ravel(electric.E_R(R)), angle),
            rotate_about_z(np.ravel(magnetic.B_R(R)), angle),
        )

    caches = [None] * len(fields) if field_caches is None else field_caches
    rotated_microwaves = [
        field.get_H_t_func(R_t, hamiltonian.QN, cache=cache, azimuth=angle)
        for field, cache in zip(fields, caches)
    ]
    resonant = [
        field.get_resonant_t_func(R_t, cache=cache, azimuth=angle)
        for field, cache in zip(fields, caches)
    ]
    phases = np.exp(1j * angle * mF)
    for original, rotated in zip(
        [H_slow_t, *muw_hams], [rotated_slow, *rotated_microwaves]
    ):
        for t in times:
            expected = phases[:, None] * original(t) * phases.conj()
            if np.abs(rotated(t) - expected).max() > 1e-12 * np.abs(expected).max():
                return None
    return FieldRotation(angle, phases, rotated_slow, rotated_microwaves, resonant)
