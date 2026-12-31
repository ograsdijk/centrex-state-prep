"""Rust backend of `Simulator.run_microwave_scan`.

Python samples the fields and prepares the inputs here; the time loop runs in the
extension module `state_prep._native` (sources in `native/`), on threads.
"""

import ctypes
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Callable, List, Optional

import numpy as np
from centrex_tlf.constants import XConstants
from joblib import cpu_count
from scipy.sparse.csgraph import connected_components

from .field_rotation import (
    rotate_about_z,
    standard_field_source,
    uses_standard_couplings,
)
from .field_sampling import sample_microwaves, sample_static_fields

try:
    from . import _native
except ImportError:
    _native = None

_STATIC_TERMS = ("Hff", "HSx", "HSy", "HSz", "HZx", "HZy", "HZz")


#: Propagators the extension has, and its names for them.
METHODS = {"frozen": "frozen", "beat_averaged": "fourth", "beat_averaged_6": "sixth"}


class RustBackendWarning(UserWarning):
    """A scan asked for the Rust backend but runs in Python."""


def rust_available() -> bool:
    """Whether the Rust extension is installed."""
    return _native is not None


def require_extension() -> None:
    if _native is None:
        raise RuntimeError(
            "backend='rust' needs the compiled extension state_prep._native, which is not "
            "installed. In a source checkout build it with `python scripts/build_native.py` "
            "(needs a Rust compiler), or use backend='python'."
        )


@lru_cache(maxsize=None)
def _lapack_address(name: str, arguments: int, integers: int) -> int:
    """Address of a LAPACK routine of SciPy's, published for compiled callers.

    `arguments` and `integers` are the numbers of all and of `int *` arguments that it
    must have.
    """
    from scipy.linalg import cython_lapack

    get_name = ctypes.pythonapi.PyCapsule_GetName
    get_name.restype, get_name.argtypes = ctypes.c_char_p, [ctypes.py_object]
    get_pointer = ctypes.pythonapi.PyCapsule_GetPointer
    get_pointer.restype = ctypes.c_void_p
    get_pointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
    capsule = cython_lapack.__pyx_capi__[name]
    signature = get_name(capsule)
    found = [a.strip() for a in signature.decode().partition("(")[2].rstrip(")").split(",")]
    if len(found) != arguments or found.count("int *") != integers:
        raise RuntimeError(f"SciPy publishes an unexpected {name}: {signature.decode()}")
    return get_pointer(capsule, signature)


def unsupported_option(*, propagator: str, block_eigh: bool, eig_backend: str) -> Optional[str]:
    """The first option that only the Python backend implements, or `None`."""
    if propagator not in METHODS:
        return f"propagator={propagator!r}"
    if not block_eigh:
        return "block_eigh=False"
    if eig_backend != "zheevd":
        return f"eig_backend={eig_backend!r}"
    return None


@dataclass
class ScanTerms:
    """The Hamiltonian as constant matrices times sampled fields."""

    static_terms: np.ndarray  # (7, n, n), rad/s per field unit
    couplings: np.ndarray  # (M, 6, n, n), upper then lower triangle of x, y, z
    static_fields: np.ndarray  # (T + 1, 6), first at the start of the trajectory
    microwaves: np.ndarray  # (T + 1, M, 4), amplitude and polarization

    def static_hamiltonian(self, i: int) -> np.ndarray:
        return self.static_terms[0] + np.tensordot(
            self.static_fields[i], self.static_terms[1:], 1
        )

    def microwave_hamiltonian(self, i: int, field: int) -> np.ndarray:
        amplitude, *p_conj = self.microwaves[i, field]
        return amplitude * np.tensordot([*p_conj, *np.conj(p_conj)], self.couplings[field], 1)

    def rotated(self, angle: float) -> "ScanTerms":
        """The same terms in axes rotated about z; see `field_rotation`."""
        fields, microwaves = self.static_fields.copy(), self.microwaves.copy()
        fields[:, :3] = rotate_about_z(fields[:, :3], angle)
        fields[:, 3:] = rotate_about_z(fields[:, 3:], angle)
        microwaves[..., 1:] = rotate_about_z(microwaves[..., 1:], angle)
        return replace(self, static_fields=fields, microwaves=microwaves)

    def blocks(self) -> np.ndarray:
        """Block number of each basis state, for blocks no sampled field connects."""
        n = self.static_terms.shape[1]
        connected = self.static_terms[0] != 0
        for k in range(6):
            if self.static_fields[:, k].any():
                connected |= self.static_terms[k + 1] != 0
        for j, matrices in enumerate(self.couplings):
            lit = self.microwaves[:, j, 0] != 0
            for axis in range(3):
                if self.microwaves[lit, j, 1 + axis].any():
                    connected |= (matrices[axis] != 0) | (matrices[3 + axis] != 0)
        count, labels = connected_components(connected, directed=False)
        # Same rule as `_find_exact_hamiltonian_blocks`: only split if it saves work.
        if count == 1 or np.sum(np.bincount(labels) ** 3) >= 0.8 * n**3:
            return np.zeros(n, dtype=np.int64)
        return labels.astype(np.int64)


def build_terms(
    simulator,
    H_slow_t: Callable[[float], np.ndarray],
    muw_hams: List[Callable[[float], np.ndarray]],
    times: np.ndarray,
) -> tuple[Optional[ScanTerms], Optional[str]]:
    """Express the simulator's Hamiltonian as `ScanTerms`, sampled at `times`.

    Returns `(terms, None)`, or `(None, reason)` if the Hamiltonian does not have the
    form the Rust loop assumes. Customized Hamiltonians and couplings are recognized by
    their functions, and the result is compared with those at a few times as a safeguard.
    """
    hamiltonian = simulator.hamiltonian
    source = standard_field_source(hamiltonian)
    if source is None:
        return None, "a slow Hamiltonian other than an unmodified SlowHamiltonian"
    H = source.H_EB.keywords.get("H")
    if H is None or not all(hasattr(H, name) for name in _STATIC_TERMS):
        return None, "a Hamiltonian other than SlowHamiltonian"
    if any(not hasattr(q, "J") for q in hamiltonian.QN):
        return None, "a basis without J"

    n = len(hamiltonian.QN)
    factor = 2 * np.pi * XConstants.D_TlF / 2
    fields = simulator.microwave_fields
    for j, field in enumerate(fields):
        if field.Jg >= field.Je:
            return None, f"a microwave field with Je <= Jg (number {j})"
        if not uses_standard_couplings(field):
            return None, f"a customized microwave field (number {j})"
    halves = [[half(M) for half in (np.triu, np.tril) for M in f.H_list] for f in fields]
    terms = ScanTerms(
        static_terms=2 * np.pi * np.array([getattr(H, k) for k in _STATIC_TERMS], dtype=complex),
        couplings=factor * np.array(halves, dtype=complex).reshape(len(fields), 6, n, n),
        static_fields=sample_static_fields(
            source.electric_field,
            source.magnetic_field,
            hamiltonian.trajectory.R_t(times).T,
        ),
        microwaves=sample_microwaves(fields, simulator.trajectory.R_t(times).T),
    )
    # The upper triangle contains the conjugate polarization; see `MicrowaveField`.
    terms.microwaves[..., 1:] = np.conj(terms.microwaves[..., 1:])
    if not (np.isfinite(terms.static_fields).all() and np.isfinite(terms.microwaves).all()):
        raise ValueError("the sampled fields contain values that are not finite")

    last = len(times) - 1
    for i in (0, last // 3, last // 2, last):
        expected = H_slow_t(times[i])
        error = np.abs(terms.static_hamiltonian(i) - expected).max()
        if error > 1e-12 * np.abs(expected).max():
            return None, "a customized slow Hamiltonian"
    for j, muw_ham in enumerate(muw_hams):
        strongest = int(np.argmax(terms.microwaves[:, j, 0].real))
        for i in (strongest, last // 2):
            expected = muw_ham(times[i])
            error = np.abs(terms.microwave_hamiltonian(i, j) - expected).max()
            if error > 1e-9 * np.abs(expected).max():
                return None, f"a customized microwave field (number {j})"
    return terms, None


def _group_points(
    scales: np.ndarray, shifts: np.ndarray, share: bool, threads: int
) -> List[np.ndarray]:
    """Points with equal microwave settings, which can share their solves.

    With fewer groups than threads, groups are cut instead of leaving threads idle.
    """
    if not share:
        return [np.array([b]) for b in range(len(scales))]
    _, inverse = np.unique(np.concatenate((scales, shifts), 1), axis=0, return_inverse=True)
    inverse = inverse.ravel()
    groups = [np.flatnonzero(inverse == g) for g in range(inverse.max() + 1)]
    while len(groups) < min(threads, len(scales)):
        groups.sort(key=len)
        groups += np.array_split(groups.pop(), 2)
    groups.sort(key=len, reverse=True)
    return groups


def propagate(
    terms: ScanTerms,
    *,
    times: np.ndarray,
    dt: np.ndarray,
    scales: np.ndarray,
    shifts: np.ndarray,
    time_scales: Optional[np.ndarray],
    beat_fields: list[tuple[int, np.ndarray]],
    manifolds: np.ndarray,
    pairs: List[tuple[int, int]],
    real: bool,
    phases: Optional[np.ndarray],
    blocks: np.ndarray,
    initial_vectors: np.ndarray,
    initial_levels: List[int],
    tolerance: float,
    threads: Optional[int],
    propagator: str,
    progress: Optional[Callable[[int], object]],
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Run the time loop. `terms` starts one sample before the first step.

    `pairs` lists the lower and higher `J` of each microwave field. With `real`, matrices
    that basis phases can make real are solved as real; `phases` gives phases that also
    make the microwave couplings real, if there are any.

    Returns the final states, the final tracked eigenvectors and the label gaps.
    """
    points, n_fields = scales.shape
    threads = cpu_count(only_physical_cores=True) if threads is None else threads
    beating = [False] * n_fields
    beats = np.zeros((points, n_fields))
    for field, frequency in beat_fields:
        beating[field] = True
        beats[:, field] = frequency
    # A beat phase depends on the velocity, so those points cannot share solves.
    share = time_scales is not None and not beat_fields
    groups = _group_points(scales, shifts, share, threads)
    contiguous = np.ascontiguousarray
    psis, vectors, gaps = _native.scan(
        zheevd=_lapack_address("zheevd", 13, 7),
        dsyevd=_lapack_address("dsyevd", 11, 6),
        threads=threads,
        tolerance=tolerance,
        static_terms=terms.static_terms,
        couplings=terms.couplings,
        static_fields=contiguous(terms.static_fields[1:]),
        microwaves=contiguous(terms.microwaves[1:]),
        times=contiguous(times, dtype=float),
        dt=contiguous(dt, dtype=float),
        scales=contiguous(scales, dtype=float),
        shifts=contiguous(shifts, dtype=float),
        time_scales=np.ones(points) if time_scales is None else contiguous(time_scales),
        beating=beating,
        method=METHODS[propagator],
        beats=beats,
        manifolds=contiguous(manifolds, dtype=np.int64),
        pairs=[(int(lower), int(higher)) for lower, higher in pairs],
        real=real,
        phases=None if phases is None else contiguous(phases, dtype=complex),
        block_of_state=blocks.tolist(),
        initial_vectors=contiguous(initial_vectors, dtype=complex),
        initial_levels=[int(level) for level in initial_levels],
        group_starts=np.concatenate(([0], np.cumsum([len(g) for g in groups]))).tolist(),
        group_points=np.concatenate(groups).astype(np.int64),
        progress=progress,
    )
    crossings, min_gap, min_time, crossing_gap, crossing_time = gaps
    return psis, vectors, {
        "crossings": crossings,
        "min_gap_hz": min_gap / (2 * np.pi),
        "min_gap_time_s": min_time,
        "crossing_gap_hz": crossing_gap / (2 * np.pi),
        "crossing_time_s": crossing_time,
    }
