from typing import Sequence

import numpy as np
import numpy.typing as npt
from centrex_tlf.hamiltonian import matrix_to_states  # noqa: F401 (part of this module)
from centrex_tlf.states import (
    CoupledBasisState,
    CoupledState,
    UncoupledBasisState,
    UncoupledState,
    eigenstate_quantum_numbers,  # noqa: F401 (part of this module)
    find_closest_vector_idx,
)
from centrex_tlf.states import reorder_evecs as _reorder_evecs


def vector_to_state(
    state_vector: npt.NDArray[np.complex128],
    QN: Sequence[CoupledBasisState | UncoupledBasisState],
    E=None,
) -> UncoupledState | CoupledState:
    # Check if QN contains UncoupledBasisState or CoupledBasisState and return appropriate type
    if len(QN) > 0:
        if isinstance(QN[0], UncoupledBasisState):
            state = UncoupledState([])
        elif isinstance(QN[0], CoupledBasisState):
            state = CoupledState([])
        else:
            raise ValueError(
                "QN list must contain UncoupledBasisState or CoupledBasisState objects."
            )
    else:
        raise ValueError("QN list is empty, cannot determine state type.")

    # Get data in correct format for initializing state object
    for j, amp in enumerate(state_vector):
        state += amp * QN[j]

    return state


def flip_projections(state: UncoupledState) -> UncoupledState:
    """
    Return `state` with the sign of mJ, m1 and m2 reversed in every component.

    The amplitudes are kept as they are. This is time reversal without its
    m-dependent phases, so for a superposition it is not the time-reversed state.
    """
    return UncoupledState(
        [
            (
                amp,
                UncoupledBasisState(
                    J=b.J,
                    mJ=-b.mJ,
                    I1=b.I1,
                    m1=-b.m1,
                    I2=b.I2,
                    m2=-b.m2,
                    Omega=b.Omega,
                    P=b.P,
                    electronic_state=b.electronic_state,
                    v=b.v,
                ),
            )
            for amp, b in state.data
        ]
    )


def print_state(state, tol: float = 0.1, probabilities: bool = False) -> None:
    """
    Print the components of `state` with an amplitude above `tol`, largest first.

    The overall phase is chosen so that the largest amplitude is real and positive.
    """
    data = sorted(state.data, key=lambda item: -abs(item[0]))
    if not data:
        return
    phase = np.conj(data[0][0]) / abs(data[0][0])
    for amp, basis_state in data:
        if abs(amp) > tol:
            value = f"{abs(amp) ** 2:.4f}" if probabilities else f"{complex(amp * phase):+.4f}"
            print(f"{value} x {basis_state.state_string()}")


#: Index of the eigenvector (column) with the largest overlap with a state vector.
find_max_overlap_idx = find_closest_vector_idx


def reorder_evecs(
    V_in: np.ndarray, E_in: np.ndarray, V_ref: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Reorder eigenvectors so that overlaps with V_ref are maximized, with the phase of
    each one aligned to its reference.
    """
    return _reorder_evecs(V_in, E_in, V_ref, align_phases=True)


# --- Identifying eigenstates by quantum numbers -----------------------------
#
# `reorder_evecs` above carries a label from one timestep to the next by overlap,
# which is *adiabatic* labelling. That is not always the physical mapping. In
# TlF the mF=0 levels of a manifold can cross exactly when B is perpendicular to
# E, and a small B parallel to E opens only a tiny gap, about 1620 Hz/G.
# Such a crossing is traversed diabatically, so the population stays on one
# branch while the adiabatic *label* follows the other.
#
# Measured for the SPA2 setup: the initial state meets its F=1 partner at
# t/T = 0.691 with a 3.2 Hz gap against a 657 Hz Fourier width, giving a
# Landau-Zener P_diabatic of 0.999997. With the microwaves off, F=2/mF=0 holds
# 0.99999 of the population at every N_steps from 2000 to 160000 while the
# eigenstate *index* of that state moves from 14 to 15 at 160000. The physics is
# stable; the label is not. Note the direction: a finer timestep resolves the
# crossing and so makes the adiabatic label *more* likely to be wrong.
#
# These helpers identify a state by what it is rather than by where it sits in
# an array, which is immune to that whole class of failure. Use them in
# preference to a tracked index whenever an observable depends on the answer.
#
# `eigenstate_quantum_numbers` comes from centrex_tlf. Check its `*_spread` values:
# in a strong Stark field F is badly mixed (the SPA2 "triplet" states have
# F = 2.372 +- 4.899) and only becomes good once the field has ramped off. Pass the
# final-time eigenvectors (`V_fin`) when identifying states that populations are
# reported against; `probabilities_final[..., k]` is the population in `V_fin[:, k]`.

def select_eigenstate(
    table: dict[str, np.ndarray],
    identity: dict[str, float],
    *,
    tolerance: float = 1e-3,
) -> int:
    """Index of the single eigenstate in ``table`` carrying ``identity``'s quantum numbers.

    ``table`` comes from `eigenstate_quantum_numbers`; ``identity`` supplies any
    subset of ``J``, ``F1``, ``F`` and ``mF``. Unlike an index tracked from t=0,
    this does not depend on the adiabatic labelling having survived a crossing --
    it reads what the eigenvectors actually are.

    Raises:
        ValueError: if the quantum numbers do not pick out exactly one state,
            which means the label is incomplete (or the tolerance is wrong)
            rather than that the caller should guess.
    """
    keys = [key for key in ("J", "F1", "F", "mF") if key in identity]
    if not keys:
        raise ValueError("identity must specify at least one of J, F1, F, mF")

    match = np.ones(table["J"].shape, dtype=bool)
    for key in keys:
        match &= np.abs(table[key] - identity[key]) < tolerance
    matches = np.flatnonzero(match)

    if matches.size != 1:
        wanted = ", ".join(f"{key}={identity[key]:+.3f}" for key in keys)
        raise ValueError(
            f"expected exactly one eigenstate with {wanted}; found {matches.size} "
            f"at tolerance {tolerance}. Note that (J, F, mF) alone is not unique "
            f"for J=1, which has two F=1 levels -- specify F1 as well."
        )
    return int(matches[0])


class LabelGapTracker:
    """Counts level crossings seen by each adiabatically tracked label.

    `reorder_evecs` carries a label from step to step by overlap, which is the
    *adiabatic* convention. Where two levels cross, the population stays on its
    diabatic branch while the label follows the adiabatic one, and the
    disagreement is silent -- the reported number looks ordinary.

    A crossing is detected as a change in a label's energy *rank*, which is a
    discrete event and therefore robust. Thresholding on the bare gap instead
    does not work: every level in a Stark-ramped trajectory ends up nearly
    degenerate once the field is off, so a gap threshold flags essentially all
    of them. Neither does a Landau-Zener estimate built from finite differences
    of the nearest-neighbour gap -- which neighbour is nearest changes from step
    to step, so the implied sweep rate is noise-dominated.

    Measured on the SPA2 setup, this is not a rare event: 56 of 64 labels cross
    something, almost all between t/T = 0.90 and 0.96 as the Stark field
    collapses and the hyperfine structure folds together. Adiabatic labels in
    this system are broadly unreliable rather than exceptionally so, which is
    the argument for identifying states by quantum numbers
    (`eigenstate_quantum_numbers`) rather than by a carried index.

    Caveats: crossings recorded with gaps at or below roughly 1e-5 Hz here sit
    close to float64 resolution on a ~10 GHz absolute energy and may be jitter
    rather than physics; and the rank is only as meaningful as the tracking that
    produced it. This is a diagnostic, not an observable.

    Costs O(n log n) per timestep, negligible beside the O(n^3) eigensolve.
    """

    def __init__(self, n: int) -> None:
        self.crossings = np.zeros(n, dtype=int)
        self.min_gap = np.full(n, np.inf)
        self.at_time = np.full(n, np.nan)
        self.crossing_gap = np.full(n, np.inf)
        self.crossing_time = np.full(n, np.nan)
        self._prev_rank: np.ndarray | None = None

    @staticmethod
    def _nearest_gaps(energies: np.ndarray) -> np.ndarray:
        """Distance from each level to its nearest neighbour, in label order."""
        n = energies.size
        order = np.argsort(energies)
        d = np.diff(energies[order])
        nearest = np.empty(n)
        nearest[0] = d[0]
        nearest[-1] = d[-1]
        if n > 2:
            nearest[1:-1] = np.minimum(d[:-1], d[1:])
        gaps = np.empty(n)
        gaps[order] = nearest
        return gaps

    def update(self, energies: np.ndarray, t: float) -> None:
        """Fold one timestep's eigenvalues, in tracked-label order, into the statistics."""
        n = energies.size
        if n < 2:
            return

        gaps = self._nearest_gaps(energies)
        improved = gaps < self.min_gap
        self.min_gap[improved] = gaps[improved]
        self.at_time[improved] = t

        rank = np.empty(n, dtype=int)
        rank[np.argsort(energies)] = np.arange(n)
        if self._prev_rank is not None:
            moved = rank != self._prev_rank
            if moved.any():
                self.crossings += moved
                closer = moved & (gaps < self.crossing_gap)
                self.crossing_gap[closer] = gaps[closer]
                self.crossing_time[closer] = t
        self._prev_rank = rank

    def summary(self, transit_time_s: float) -> dict:
        """Diagnostic arrays, with gaps converted to Hz for reporting."""
        two_pi = 2 * np.pi
        return {
            "crossings": self.crossings,
            "min_gap_hz": self.min_gap / two_pi,
            "min_gap_time_s": self.at_time,
            "crossing_gap_hz": self.crossing_gap / two_pi,
            "crossing_time_s": self.crossing_time,
            "fourier_width_hz": 1.0 / float(transit_time_s),
        }


def calculate_transition_frequency(
    state1: UncoupledState,
    state2: UncoupledState,
    ham: npt.NDArray[np.complex128],
    QN: Sequence[UncoupledBasisState],
) -> float:
    """
    Transition frequency in Hz between the eigenstates of `ham` closest to the two
    states. Always positive, whichever state is passed first.
    """
    D, V = np.linalg.eigh(ham)
    svec1 = state1.state_vector(QN)
    svec2 = state2.state_vector(QN)
    id1 = find_closest_vector_idx(svec1, V)
    id2 = find_closest_vector_idx(svec2, V)
    return abs(D[id2] - D[id1]) / (2 * np.pi)
