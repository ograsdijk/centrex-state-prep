from __future__ import annotations

from dataclasses import dataclass
from operator import index
from typing import Any, Optional

from ._torch import torch as get_torch
from ._frame import (
    basis_change,
    coupled_states,
    field_couplings,
    make_drives,
    manifold_labels,
    raising_matrices,
    rotating_frame_basis,
    total_coupling,
)
from ._reorder import reorder_evecs_batched
from .slow_hamiltonian import BatchedSlowHamiltonianTerms, slow_hamiltonian_batch


@dataclass(frozen=True)
class BatchedSimulationOutput:
    psi_final: Any
    probabilities_final: Optional[Any]
    monitor_probabilities_final: Optional[Any]
    last_evecs: Any
    psi_history: Optional[Any] = None
    history_indices: Optional[Any] = None


def _validate_store_every(store_every: Optional[int]) -> Optional[int]:
    if store_every is None:
        return None
    if isinstance(store_every, bool) or int(store_every) != store_every or store_every < 1:
        raise ValueError("store_every must be None or a positive integer")
    return int(store_every)


def _new_history(torch: Any, psi: Any, T: int, store_every: Optional[int]):
    if store_every is None:
        return None, None, 0
    indices = list(range(0, T, store_every))
    if indices[-1] != T - 1:
        indices.append(T - 1)
    history = torch.empty(
        (len(indices), *psi.shape), dtype=psi.dtype, device=psi.device
    )
    history[0] = psi
    return history, indices, 1


def _store_history(history: Any, indices: Optional[list[int]], cursor: int,
                   step: int, psi: Any) -> int:
    if indices is not None and cursor < len(indices) and indices[cursor] == step:
        history[cursor] = psi
        return cursor + 1
    return cursor


def _normalize_dt(torch: Any, dt: Any, T: int, batch: int, device: Any) -> Any:
    dt_arr = torch.as_tensor(dt, dtype=torch.float64, device=device)
    if dt_arr.ndim == 0:
        return torch.full((T - 1,), float(dt_arr.item()), dtype=torch.float64, device=device)
    if dt_arr.shape not in ((T - 1,), (T - 1, batch)):
        raise ValueError("dt must be scalar, (T-1,), or (T-1,B)")
    return dt_arr


def _dt_for_step(dt_arr: Any, step: int) -> Any:
    return dt_arr[step] if dt_arr.ndim == 1 else dt_arr[step, :, None]


def _initial_field_batch(torch: Any, field: Any, fallback: Any, batch: int) -> Any:
    values = torch.as_tensor(
        fallback if field is None else field, device=fallback.device
    )
    if values.shape == (3,):
        return torch.broadcast_to(values[None, :], (batch, 3))
    if values.shape != (batch, 3):
        raise ValueError("initial field must have shape (3,) or (B,3)")
    return values


def simulate_batched_compact_microwaves(
    *,
    terms: BatchedSlowHamiltonianTerms,
    E_t: Any,
    B_t: Any,
    psi0: Any,
    dt: float | Any,
    Hu: Any,
    Hl: Any,
    coeff_u_t: Any,
    coeff_l_t: Any,
    coupling_scales: Any,
    D_mu_diag_batch: Any,
    manifolds: Optional[Any] = None,
    monitor_state_vectors: Optional[Any] = None,
    return_final_probabilities: bool = True,
) -> BatchedSimulationOutput:
    """Batched GPU time evolution with microwaves (compact representation).

    This avoids constructing a dense `H_mu_t` array with shape (T-1,B,n,n).
    Instead, the microwave Hamiltonian for each field is built on-GPU each step:

        H_mu(field, t) = sum_k coeff_u[t, field, k] * Hu[field, k]
                      + sum_k coeff_l[t, field, k] * Hl[field, k]

    and then combined per batch point via `coupling_scales[b, field]`. `Hu` and `Hl` are
    the upper and lower triangles, and `coeff_l_t` the conjugate of `coeff_u_t`. Between
    the dressed states, `coeff_u_t` with `Hu + Hl` gives the coupling from the higher to
    the lower J, and the adjoint is added.

    Shapes
    ------
    - E_t, B_t: (T,B,3) or (T,3)
    - psi0: (B,S,n)
    - Hu, Hl: (M,3,n,n)
    - coeff_u_t, coeff_l_t: (T-1,M,3)
    - coupling_scales: (B,M)
    - D_mu_diag_batch: (B,n)
    - manifolds: optional (n,) rotational J of each basis state. Couplings that the
      DC field creates outside a microwave field's own pair of manifolds are
      dropped, because they rotate at the carrier. Inferred from the frame shifts
      when omitted; pass zeros to keep every element (no manifold structure).

    Notes
    -----
    `D_mu_diag_batch` is added to the *diagonal of the rotating-frame Hamiltonian*
    (matching the CPU batched scan semantics).
    """

    torch = get_torch()

    E_t = torch.as_tensor(E_t, device=terms.Hff.device)
    B_t = torch.as_tensor(B_t, device=terms.Hff.device)

    if E_t.ndim == 2:
        # (T,3) -> (T,B,3)
        if E_t.shape[-1] != 3:
            raise ValueError("E_t must have shape (T,3) or (T,B,3)")
        if B_t.ndim != 2 or B_t.shape != E_t.shape:
            raise ValueError("If E_t is (T,3), B_t must also be (T,3)")
        psi_probe = torch.as_tensor(psi0, device=terms.Hff.device)
        if psi_probe.ndim != 3:
            raise ValueError("psi0 must have shape (B,S,n)")
        batch = int(psi_probe.shape[0])
        E_t = torch.broadcast_to(E_t[:, None, :], (E_t.shape[0], batch, 3))
        B_t = torch.broadcast_to(B_t[:, None, :], (B_t.shape[0], batch, 3))

    psi = _as_torch_complex(psi0, dtype=terms.Hff.dtype, device=terms.Hff.device)

    if E_t.ndim != 3 or B_t.ndim != 3 or E_t.shape[-1] != 3 or B_t.shape[-1] != 3:
        raise ValueError("E_t and B_t must have shape (T, B, 3)")

    T, batch, _ = E_t.shape
    if B_t.shape[0] != T or B_t.shape[1] != batch:
        raise ValueError("B_t must have the same (T,B,3) shape as E_t")

    if psi.ndim != 3 or psi.shape[0] != batch:
        raise ValueError("psi0 must have shape (B, S, n)")

    n = terms.n
    if psi.shape[-1] != n:
        raise ValueError(f"psi0 last dimension must be n={n}")

    if isinstance(dt, (float, int)):
        dt_arr = torch.full((T - 1,), float(dt), dtype=torch.float64, device=psi.device)
    else:
        dt_arr = torch.as_tensor(dt, dtype=torch.float64, device=psi.device)
        if dt_arr.shape != (T - 1,):
            raise ValueError("dt must be a scalar or have shape (T-1,)")

    Hu = _as_torch_complex(Hu, dtype=terms.Hff.dtype, device=terms.Hff.device)
    Hl = _as_torch_complex(Hl, dtype=terms.Hff.dtype, device=terms.Hff.device)
    if Hu.shape != Hl.shape or Hu.ndim != 4 or Hu.shape[1] != 3 or Hu.shape[2] != n or Hu.shape[3] != n:
        raise ValueError("Hu and Hl must both have shape (M,3,n,n)")
    M = int(Hu.shape[0])

    coeff_u_t = _as_torch_complex(coeff_u_t, dtype=terms.Hff.dtype, device=terms.Hff.device)
    coeff_l_t = _as_torch_complex(coeff_l_t, dtype=terms.Hff.dtype, device=terms.Hff.device)
    if coeff_u_t.shape != (T - 1, M, 3) or coeff_l_t.shape != (T - 1, M, 3):
        raise ValueError("coeff_u_t and coeff_l_t must have shape (T-1,M,3)")

    coupling_scales = torch.as_tensor(coupling_scales, dtype=torch.float64, device=psi.device)
    if coupling_scales.shape != (batch, M):
        raise ValueError("coupling_scales must have shape (B,M)")

    D_mu_diag_batch = torch.as_tensor(D_mu_diag_batch, device=psi.device)
    if D_mu_diag_batch.shape != (batch, n):
        raise ValueError("D_mu_diag_batch must have shape (B,n)")

    manifolds = manifold_labels(torch, manifolds, D_mu_diag_batch)

    # Initial slow Hamiltonian and reference eigenvectors (for adiabatic tracking)
    H0 = slow_hamiltonian_batch(terms, E_t[0], B_t[0])  # (B,n,n)
    D0, V0 = torch.linalg.eigh(H0)
    V_ref = V0
    V_ref_ini = V0

    # Monitor index mapping at t=0 (closest eigenstate)
    monitor_idx = None
    if monitor_state_vectors is not None:
        mv = _as_torch_complex(monitor_state_vectors, dtype=V_ref_ini.dtype, device=psi.device)
        if mv.ndim == 2:
            mv = torch.broadcast_to(mv[None, :, :], (batch, mv.shape[0], mv.shape[1]))
        if mv.shape[0] != batch or mv.shape[-1] != n:
            raise ValueError("monitor_state_vectors must have shape (M,n) or (B,M,n)")

        overlap = torch.abs(
            torch.matmul(
                torch.conj(torch.swapaxes(V_ref_ini, -2, -1)),
                torch.swapaxes(mv, -2, -1),
            )
        )
        monitor_idx = torch.argmax(overlap, dim=1).to(torch.int64)

    diag_idx = torch.arange(n, device=psi.device)

    H_axes = Hu + Hl
    drives, manifolds = make_drives(torch, manifolds, H_axes.abs().sum(1).to(H_axes.dtype))
    weights = coupling_scales.to(dtype=H_axes.dtype)
    psi_slow = psi @ V_ref.conj()
    V_old, columns_old = V_ref, manifolds

    last_evecs = V_ref
    for i in range(T - 1):
        H_slow = slow_hamiltonian_batch(terms, E_t[i], B_t[i])  # (B,n,n)
        D, V = torch.linalg.eigh(H_slow)

        # Track eigenvectors (for reporting/probabilities/monitor states)
        E_tracked, evecs_tracked = reorder_evecs_batched(V, D, V_ref)
        last_evecs = evecs_tracked

        # Part of each field that oscillates as exp(+i omega t), on GPU (M,n,n)
        drives.matrices = raising_matrices(
            torch, (coeff_u_t[i][..., None, None] * H_axes).sum(1), drives.general
        )

        # Rotating-frame Hamiltonian in slow-eigenbasis
        order = torch.argsort(E_tracked, dim=-1, stable=True)
        columns = manifolds[order]
        H_rot = total_coupling(torch, drives, weights, V, (manifolds, columns))
        # Add diagonal shifts: slow energies + detuning shifts (CPU batched semantics)
        H_rot[:, diag_idx, diag_idx] += D
        H_rot[:, diag_idx, diag_idx] += torch.gather(D_mu_diag_batch, -1, order)

        D_rot, V_rot = torch.linalg.eigh(H_rot)
        psi_slow = psi_slow @ basis_change(torch, V, columns, V_old, columns_old).mT
        V_old, columns_old = V, columns
        tmp = psi_slow @ V_rot.conj()
        tmp *= torch.exp(-1j * D_rot * dt_arr[i])[:, None, :]
        psi_slow = tmp @ V_rot.mT

        V_ref = evecs_tracked

    psi = psi_slow @ V_old.mT
    probabilities_final = None
    if return_final_probabilities:
        probabilities_final = _batched_probabilities(psi, last_evecs)

    monitor_probabilities_final = None
    if monitor_idx is not None:
        probs_all = _batched_probabilities(psi, last_evecs)  # (B,S,n)
        monitor_probabilities_final = torch.gather(probs_all, -1, monitor_idx[:, None, :].expand(-1, probs_all.shape[1], -1))

    return BatchedSimulationOutput(
        psi_final=psi,
        probabilities_final=probabilities_final,
        monitor_probabilities_final=monitor_probabilities_final,
        last_evecs=last_evecs,
    )


def simulate_batched_scalar_microwaves(
    *,
    terms: BatchedSlowHamiltonianTerms,
    E_t: Any,
    B_t: Any,
    psi0: Any,
    dt: float | Any,
    H_mu_base_fields: Any,
    amp_t: Any,
    coupling_scales: Any,
    D_mu_diag_batch: Any,
    manifolds: Optional[Any] = None,
    E0: Optional[Any] = None,
    B0: Optional[Any] = None,
    monitor_state_vectors: Optional[Any] = None,
    return_final_probabilities: bool = True,
    store_every: Optional[int] = None,
) -> BatchedSimulationOutput:
    """Batched GPU time evolution with microwaves (scalar envelope).

    Assumes polarization (and all other microwave matrix structure) is fixed for
    each microwave field across the full evolution. Then for each field j:

        H_mu_j(t) = amp_t[t, j] * H_mu_base_fields[j]

    and for each batch point b:

        H_mu(t)[b] = sum_j coupling_scales[b, j] * H_mu_j(t)

    Shapes
    ------
    - E_t, B_t: (T,B,3) or (T,3)
    - psi0: (B,S,n)
    - H_mu_base_fields: (M,n,n)
    - amp_t: (T-1,M) or (T-1,B,M)
    - coupling_scales: (B,M)
    - D_mu_diag_batch: (B,n)
    - manifolds: optional (n,) rotational J of each basis state. Couplings that the
      DC field creates outside a microwave field's own pair of manifolds are
      dropped, because they rotate at the carrier. Inferred from the frame shifts
      when omitted; pass zeros to keep every element (no manifold structure).
    - dt: scalar, (T-1,), or per-point (T-1,B)
    - E0, B0: optional true initial fields, shape (3,) or (B,3). When omitted,
      the first entries of E_t/B_t are also used for initialization.
    - store_every: optional stride for retaining state vectors, including the
      initial and final states. `None` keeps final-only storage.
    """

    torch = get_torch()

    E_t = torch.as_tensor(E_t, device=terms.Hff.device)
    B_t = torch.as_tensor(B_t, device=terms.Hff.device)

    if E_t.ndim == 2:
        if E_t.shape[-1] != 3:
            raise ValueError("E_t must have shape (T,3) or (T,B,3)")
        if B_t.ndim != 2 or B_t.shape != E_t.shape:
            raise ValueError("If E_t is (T,3), B_t must also be (T,3)")
        psi_probe = torch.as_tensor(psi0, device=terms.Hff.device)
        if psi_probe.ndim != 3:
            raise ValueError("psi0 must have shape (B,S,n)")
        batch = int(psi_probe.shape[0])
        E_t = torch.broadcast_to(E_t[:, None, :], (E_t.shape[0], batch, 3))
        B_t = torch.broadcast_to(B_t[:, None, :], (B_t.shape[0], batch, 3))

    psi = _as_torch_complex(psi0, dtype=terms.Hff.dtype, device=terms.Hff.device)

    if E_t.ndim != 3 or B_t.ndim != 3 or E_t.shape[-1] != 3 or B_t.shape[-1] != 3:
        raise ValueError("E_t and B_t must have shape (T, B, 3)")

    T, batch, _ = E_t.shape
    if B_t.shape[0] != T or B_t.shape[1] != batch:
        raise ValueError("B_t must have the same (T,B,3) shape as E_t")

    if psi.ndim != 3 or psi.shape[0] != batch:
        raise ValueError("psi0 must have shape (B, S, n)")

    n = terms.n
    if psi.shape[-1] != n:
        raise ValueError(f"psi0 last dimension must be n={n}")

    store_every = _validate_store_every(store_every)

    dt_arr = _normalize_dt(torch, dt, T, batch, psi.device)

    H_mu_base_fields = _as_torch_complex(H_mu_base_fields, dtype=terms.Hff.dtype, device=terms.Hff.device)
    if H_mu_base_fields.ndim != 3 or H_mu_base_fields.shape[1] != n or H_mu_base_fields.shape[2] != n:
        raise ValueError("H_mu_base_fields must have shape (M,n,n)")
    M = int(H_mu_base_fields.shape[0])

    amp_t = _as_torch_complex(amp_t, dtype=terms.Hff.dtype, device=terms.Hff.device)
    if amp_t.shape not in ((T - 1, M), (T - 1, batch, M)):
        raise ValueError("amp_t must have shape (T-1,M) or (T-1,B,M)")

    coupling_scales = torch.as_tensor(coupling_scales, dtype=torch.float64, device=psi.device)
    if coupling_scales.shape != (batch, M):
        raise ValueError("coupling_scales must have shape (B,M)")

    D_mu_diag_batch = torch.as_tensor(D_mu_diag_batch, device=psi.device)
    if D_mu_diag_batch.shape != (batch, n):
        raise ValueError("D_mu_diag_batch must have shape (B,n)")

    manifolds = manifold_labels(torch, manifolds, D_mu_diag_batch)

    # Initial slow Hamiltonian and reference eigenvectors (for adiabatic tracking)
    E_initial = _initial_field_batch(torch, E0, E_t[0], batch)
    B_initial = _initial_field_batch(torch, B0, B_t[0], batch)
    H0 = slow_hamiltonian_batch(terms, E_initial, B_initial)  # (B,n,n)
    _, V0 = torch.linalg.eigh(H0)
    V_ref = V0
    V_ref_ini = V0

    monitor_idx = None
    if monitor_state_vectors is not None:
        mv = _as_torch_complex(monitor_state_vectors, dtype=V_ref_ini.dtype, device=psi.device)
        if mv.ndim == 2:
            mv = torch.broadcast_to(mv[None, :, :], (batch, mv.shape[0], mv.shape[1]))
        if mv.shape[0] != batch or mv.shape[-1] != n:
            raise ValueError("monitor_state_vectors must have shape (M,n) or (B,M,n)")

        overlap = torch.abs(
            torch.matmul(
                torch.conj(torch.swapaxes(V_ref_ini, -2, -1)),
                torch.swapaxes(mv, -2, -1),
            )
        )
        monitor_idx = torch.argmax(overlap, dim=1).to(torch.int64)

    diag_idx = torch.arange(n, device=psi.device)

    psi_history, history_indices, history_cursor = _new_history(
        torch, psi, T, store_every
    )

    drives, manifolds = make_drives(torch, manifolds, H_mu_base_fields)
    psi_slow = psi @ V_ref.conj()
    V_old, columns_old = V_ref, manifolds
    last_evecs = V_ref
    for i in range(T - 1):
        H_slow = slow_hamiltonian_batch(terms, E_t[i], B_t[i])  # (B,n,n)
        D, V = torch.linalg.eigh(H_slow)

        E_tracked, evecs_tracked = reorder_evecs_batched(V, D, V_ref)
        last_evecs = evecs_tracked

        # weights: (B,M) complex
        amp_i = amp_t[i][None, :] if amp_t.ndim == 2 else amp_t[i]
        weights = coupling_scales * amp_i
        weights = _as_torch_complex(weights, dtype=terms.Hff.dtype, device=terms.Hff.device)

        order = torch.argsort(E_tracked, dim=-1, stable=True)
        columns = manifolds[order]
        H_rot = total_coupling(torch, drives, weights, V, (manifolds, columns))
        H_rot[:, diag_idx, diag_idx] += D
        H_rot[:, diag_idx, diag_idx] += torch.gather(D_mu_diag_batch, -1, order)

        D_rot, V_rot = torch.linalg.eigh(H_rot)
        psi_slow = psi_slow @ basis_change(torch, V, columns, V_old, columns_old).mT
        V_old, columns_old = V, columns
        tmp = psi_slow @ V_rot.conj()
        tmp *= torch.exp(-1j * D_rot * _dt_for_step(dt_arr, i))[:, None, :]
        psi_slow = tmp @ V_rot.mT
        psi = psi_slow @ V.mT

        history_cursor = _store_history(
            psi_history, history_indices, history_cursor, i + 1, psi
        )

        V_ref = evecs_tracked

    probabilities_final = None
    if return_final_probabilities:
        probabilities_final = _batched_probabilities(psi, last_evecs)

    monitor_probabilities_final = None
    if monitor_idx is not None:
        probs_all = _batched_probabilities(psi, last_evecs)
        monitor_probabilities_final = torch.gather(probs_all, -1, monitor_idx[:, None, :].expand(-1, probs_all.shape[1], -1))

    return BatchedSimulationOutput(
        psi_final=psi,
        probabilities_final=probabilities_final,
        monitor_probabilities_final=monitor_probabilities_final,
        last_evecs=last_evecs,
        psi_history=psi_history,
        history_indices=(torch.tensor(history_indices, dtype=torch.int64, device=psi.device) if history_indices is not None else None),
    )


def simulate_batched_scalar_microwaves_shared_slow(
    *,
    terms: BatchedSlowHamiltonianTerms,
    E_t: Any,
    B_t: Any,
    psi0: Any,
    dt: float | Any,
    H_mu_base_fields: Any,
    amp_t: Any,
    coupling_scales: Any,
    D_mu_diag_batch: Any,
    manifolds: Optional[Any] = None,
    E0: Optional[Any] = None,
    B0: Optional[Any] = None,
    monitor_state_vectors: Optional[Any] = None,
    return_final_probabilities: bool = True,
    store_every: Optional[int] = None,
    profile_timings: Optional[dict[str, list[float]]] = None,
    profile_step_stride: int = 25,
    block_eigh: bool | str = "auto",
    slow_eigh_chunk_size: Optional[int] = None,
    rotating_eigh_chunk_size: Optional[int] = None,
    forward_velocities: Optional[Any] = None,
    reference_forward_velocity: Optional[float] = None,
) -> BatchedSimulationOutput:
    """GPU time evolution for microwave scans with a *shared* slow Hamiltonian.

    This matches the CPU batched-scan idea: H_slow(t) is identical for all scan
    points, so we diagonalize it only once per timestep.

    Expected shapes
    ---------------
    - E_t, B_t: (T,3) (shared across batch)
    - psi0: (B,S,n)
    - H_mu_base_fields: (M,n,n)
    - amp_t: (T-1,M) or (T-1,B,M)
    - coupling_scales: (B,M)
    - D_mu_diag_batch: (B,n)
    - manifolds: optional (n,) rotational J of each basis state. Couplings that the
      DC field creates outside a microwave field's own pair of manifolds are
      dropped, because they rotate at the carrier. Inferred from the frame shifts
      when omitted; pass zeros to keep every element (no manifold structure).
    - monitor_state_vectors: (K,n) optional (shared)
    - dt: scalar, (T-1,), or per-point (T-1,B)
    - E0, B0: optional true initial fields, each shape (3,)
    - store_every: optional stride for retaining state vectors, including the
      initial and final states. `None` keeps final-only storage.
    - profile_timings: optional dict populated with sampled CUDA-event timings
      for propagation stages. Profiling synchronizes once at the end. With
      tiles, slow_eigh records construction/solve time amortized over each
      covered timestep; every tile is measured, including the partial tail.
    - profile_step_stride: sample other stages every this many steps; the
      size-one slow-solve route uses this stride too.
    - block_eigh: "auto" uses exact blocks for batches of at least 250 points;
      smaller batches use dense solves to avoid small-solver launch overhead.
      True forces detection at any batch size; False forces dense solves.
    - slow_eigh_chunk_size: number of independent slow eigensystems solved
      together across time. None uses 128 on CUDA and 1 on CPU tensors; 1
      selects the original per-step solve. Tracking and propagation remain
      sequential. Only the current tile is retained, with no cross-call cache.
    - rotating_eigh_chunk_size: number of timesteps whose dense microwave
      eigensystems are solved together. None uses up to 8 on CUDA, fewer when
      more than 256 distinct points would need over 2,048 matrices at once, and
      1 on CPU tensors. States are still propagated
      one step at a time, so this does not change the method.
    - forward_velocities: optional positive scalar or (B,) forward speeds in
      m/s. E_t/B_t and amp_t must sample one common spatial path. dt describes
      the reference_forward_velocity and is scaled by reference speed / speed.
      The caller must preserve the spatial path, including transverse slope.
      Identical coupling, shift and complete envelope rows share a microwave
      eigensolve and, for equal-sized groups, one state update; different per-point envelopes retain separate solves. This
      scalar-envelope API does not model same-manifold carrier beat phases.
    """

    torch = get_torch()

    E_t = torch.as_tensor(E_t, device=terms.Hff.device)
    B_t = torch.as_tensor(B_t, device=terms.Hff.device)
    psi = _as_torch_complex(psi0, dtype=terms.Hff.dtype, device=terms.Hff.device)

    if E_t.ndim != 2 or B_t.ndim != 2 or E_t.shape[-1] != 3 or B_t.shape[-1] != 3:
        raise ValueError("E_t and B_t must have shape (T,3) for shared-slow evolution")
    if E_t.shape != B_t.shape:
        raise ValueError("E_t and B_t must have identical shape (T,3)")

    if psi.ndim != 3:
        raise ValueError("psi0 must have shape (B,S,n)")
    batch = int(psi.shape[0])

    if slow_eigh_chunk_size is None:
        slow_eigh_chunk_size = 128 if psi.device.type == "cuda" else 1
    else:
        try:
            if isinstance(slow_eigh_chunk_size, bool):
                raise TypeError
            slow_eigh_chunk_size = index(slow_eigh_chunk_size)
        except TypeError:
            raise ValueError("slow_eigh_chunk_size must be None or a positive integer") from None
        if slow_eigh_chunk_size < 1:
            raise ValueError("slow_eigh_chunk_size must be None or a positive integer")

    if rotating_eigh_chunk_size is not None:
        try:
            if isinstance(rotating_eigh_chunk_size, bool):
                raise TypeError
            rotating_eigh_chunk_size = index(rotating_eigh_chunk_size)
        except TypeError:
            raise ValueError("rotating_eigh_chunk_size must be None or a positive integer") from None
        if rotating_eigh_chunk_size < 1:
            raise ValueError("rotating_eigh_chunk_size must be None or a positive integer")

    n = terms.n
    if psi.shape[-1] != n:
        raise ValueError(f"psi0 last dimension must be n={n}")

    store_every = _validate_store_every(store_every)

    T = int(E_t.shape[0])
    if T < 2:
        raise ValueError("E_t/B_t must have T>=2")

    dt_arr = _normalize_dt(torch, dt, T, batch, psi.device)
    if forward_velocities is not None:
        velocities = torch.as_tensor(forward_velocities, dtype=torch.float64, device=psi.device)
        if velocities.ndim > 1 or velocities.numel() not in (1, batch):
            raise ValueError("forward_velocities must be scalar or have shape (B,)")
        if not bool(torch.all(torch.isfinite(velocities) & (velocities > 0))):
            raise ValueError("forward_velocities must be finite and positive")
        reference = torch.as_tensor(reference_forward_velocity if reference_forward_velocity is not None else float('nan'),
                                    dtype=torch.float64, device=psi.device)
        if reference.ndim != 0 or not bool(torch.isfinite(reference) & (reference > 0)):
            raise ValueError("reference_forward_velocity must be finite and positive for velocity scans")
        scales = reference / velocities.reshape(-1).expand(batch)
        dt_arr = (dt_arr[:, None] if dt_arr.ndim == 1 else dt_arr) * scales[None, :]
    elif reference_forward_velocity is not None:
        raise ValueError("reference_forward_velocity requires forward_velocities")

    H_mu_base_fields = _as_torch_complex(H_mu_base_fields, dtype=terms.Hff.dtype, device=terms.Hff.device)
    if H_mu_base_fields.ndim != 3 or H_mu_base_fields.shape[1] != n or H_mu_base_fields.shape[2] != n:
        raise ValueError("H_mu_base_fields must have shape (M,n,n)")
    M = int(H_mu_base_fields.shape[0])

    amp_t = _as_torch_complex(amp_t, dtype=terms.Hff.dtype, device=terms.Hff.device)
    if amp_t.shape not in ((T - 1, M), (T - 1, batch, M)):
        raise ValueError("amp_t must have shape (T-1,M) or (T-1,B,M)")

    coupling_scales = torch.as_tensor(coupling_scales, dtype=torch.float64, device=psi.device)
    if coupling_scales.shape != (batch, M):
        raise ValueError("coupling_scales must have shape (B,M)")

    D_mu_diag_batch = torch.as_tensor(D_mu_diag_batch, device=psi.device)
    if D_mu_diag_batch.shape != (batch, n):
        raise ValueError("D_mu_diag_batch must have shape (B,n)")

    manifolds = manifold_labels(torch, manifolds, D_mu_diag_batch)

    solve_indices = solve_inverse = None
    group_order = restore_order = None
    group_count = batch
    if forward_velocities is not None:
        # Group exact inputs once, including the entire per-point envelope.
        # Never infer equivalence just from detuning/power when envelopes differ.
        shift_features = (torch.view_as_real(D_mu_diag_batch.resolve_conj()).flatten(1)
                          if torch.is_complex(D_mu_diag_batch) else D_mu_diag_batch)
        features = [coupling_scales, shift_features]
        if amp_t.ndim == 3:
            features.append(torch.view_as_real(amp_t.transpose(0, 1).contiguous()).flatten(1))
        unique, inverse = torch.unique(torch.cat(features, dim=1), dim=0, return_inverse=True)
        group_count = int(unique.shape[0])
        if group_count < batch:
            counts = torch.bincount(inverse)
            if bool((counts == counts[0]).all()):
                group_order = torch.argsort(inverse, stable=True)
                restore_order = torch.argsort(group_order)
            solve_indices = torch.full((group_count,), batch, dtype=torch.int64, device=psi.device)
            solve_indices.scatter_reduce_(0, inverse, torch.arange(batch, device=psi.device), reduce="amin")
            solve_inverse = inverse
        del features, shift_features, unique, inverse

    # Initial slow Hamiltonian and reference eigenvectors (for adiabatic tracking)
    E_initial = E_t[0] if E0 is None else torch.as_tensor(E0, device=psi.device)
    B_initial = B_t[0] if B0 is None else torch.as_tensor(B0, device=psi.device)
    if E_initial.shape != (3,) or B_initial.shape != (3,):
        raise ValueError("E0 and B0 must each have shape (3,) for shared-slow evolution")
    H0 = slow_hamiltonian_batch(terms, E_initial, B_initial)  # (n,n)
    from ._blocks import shared_slow_blocks, eigh_in_blocks

    if block_eigh not in (True, False, "auto"):
        raise ValueError("block_eigh must be True, False or 'auto'")
    use_blocks = batch >= 250 if block_eigh == "auto" else block_eigh
    blocks = shared_slow_blocks(
        terms, E_t, B_t, E_initial, B_initial, H_mu_base_fields
    ) if use_blocks else None
    # Sort slow eigenvectors by exact block, with those that no microwave field
    # couples last. The layout is then the same at every timestep and scan point,
    # and only the first `n_coupled` columns need per-point eigensolves.
    coupled = coupled_states(torch, manifolds, H_mu_base_fields)
    n_coupled = int(coupled.sum())
    n_blocks = 1 if blocks is None else len(blocks)
    block_of_state = torch.zeros(n, dtype=torch.int64, device=psi.device)
    for block_id, members in enumerate(blocks or []):
        block_of_state[members] = block_id
    column_keys = torch.where(coupled, block_of_state, n_blocks).sort().values
    layout_changed = torch.zeros((), dtype=torch.bool, device=psi.device)
    rotating_blocks = None
    if blocks is not None:
        widths = torch.bincount(column_keys[:n_coupled], minlength=n_blocks).tolist()
        rotating_blocks = [
            part for part in torch.arange(n_coupled, device=psi.device).split(widths) if len(part)
        ]
    if rotating_eigh_chunk_size is None:
        rotating_eigh_chunk_size = (
            min(8, max(1, 2048 // group_count)) if psi.device.type == "cuda" else 1
        )
    if blocks is None:
        _, V0 = torch.linalg.eigh(H0)
    else:
        _, V0, _ = eigh_in_blocks(H0, blocks)
    V_ref = V0
    V_ref_ini = V0

    monitor_idx = None
    if monitor_state_vectors is not None:
        mv = _as_torch_complex(monitor_state_vectors, dtype=V_ref_ini.dtype, device=psi.device)
        if mv.ndim != 2 or mv.shape[-1] != n:
            raise ValueError("monitor_state_vectors must have shape (K,n)")
        # overlap[i,k] = | <v_i | m_k> |
        overlap = torch.abs(torch.matmul(torch.conj(V_ref_ini.T), mv.T))  # (n,K)
        monitor_idx = torch.argmax(overlap, dim=0).to(torch.int64)  # (K,)

    drives, manifolds = make_drives(torch, manifolds, H_mu_base_fields)
    psi_slow = psi @ V_ref.conj()
    V_old, labels_old = V_ref, manifolds
    diag_idx = torch.arange(n_coupled, device=psi.device)
    if profile_step_stride < 1:
        raise ValueError("profile_step_stride must be >= 1")
    if profile_timings is not None and psi.device.type != "cuda":
        raise ValueError("profile_timings requires CUDA tensors")
    profile_events: list[tuple[str, Any, Any, int]] = []

    psi_history, history_indices, history_cursor = _new_history(
        torch, psi, T, store_every
    )

    def begin(active: bool) -> Any:
        if not active:
            return None
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def finish(name: str, start: Any, width: int = 1) -> None:
        if start is not None:
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            profile_events.append((name, start, end, width))

    profiling = profile_timings is not None
    shifts = D_mu_diag_batch if solve_indices is None else D_mu_diag_batch[solve_indices]
    scales = coupling_scales if solve_indices is None else coupling_scales[solve_indices]
    last_evecs = V_ref
    for slow_start in range(0, T - 1, slow_eigh_chunk_size):
        slow_end = min(slow_start + slow_eigh_chunk_size, T - 1)
        sampled = profiling and (
            slow_eigh_chunk_size > 1 or slow_start % profile_step_stride == 0
        )
        stamp = begin(sampled)
        slow_labels = None
        if slow_eigh_chunk_size == 1:
            # A size-one chunk keeps the original unbatched solver route.
            H_slow = slow_hamiltonian_batch(terms, E_t[slow_start], B_t[slow_start])
        else:
            H_slow = slow_hamiltonian_batch(
                terms, E_t[slow_start:slow_end], B_t[slow_start:slow_end]
            )
        if blocks is None:
            slow_values, slow_vectors = torch.linalg.eigh(H_slow)
        else:
            slow_values, slow_vectors, slow_labels = eigh_in_blocks(H_slow, blocks)
        del H_slow
        if slow_eigh_chunk_size == 1:
            slow_values, slow_vectors = slow_values[None], slow_vectors[None]
            if slow_labels is not None:
                slow_labels = slow_labels[None]
        finish("slow_eigh", stamp, slow_end - slow_start)

        # Track eigenvectors for output/monitor semantics and to assign each
        # eigenvector to its manifold. Independent of the propagated states.
        tracked_energies = torch.empty_like(slow_values)
        for offset in range(slow_end - slow_start):
            stamp = begin(profiling and (slow_start + offset) % profile_step_stride == 0)
            energies, tracked = reorder_evecs_batched(
                slow_vectors[offset][None], slow_values[offset][None], V_ref[None]
            )
            tracked_energies[offset] = energies[0]
            V_ref = tracked[0]
            finish("track_slow_eigenvectors", stamp)
        last_evecs = V_ref

        for tile_start in range(slow_start, slow_end, rotating_eigh_chunk_size):
            tile_end = min(tile_start + rotating_eigh_chunk_size, slow_end)
            width = tile_end - tile_start
            local = slice(tile_start - slow_start, tile_end - slow_start)
            sampled = profiling and (width > 1 or tile_start % profile_step_stride == 0)

            # V is shared across scan points. Rotate each microwave field once,
            # then combine the rotated fields per point. Rotating a combined
            # (B,n,n) Hamiltonian would repeat two dense n x n multiplies B times.
            stamp = begin(sampled)
            order = torch.argsort(tracked_energies[local], dim=-1, stable=True)
            keys = coupled[order]
            if slow_labels is None:
                keys = torch.where(keys, 0, n_blocks)
            else:
                keys = torch.where(keys, slow_labels[local], n_blocks)
            keys, columns = torch.sort(keys, dim=-1, stable=True)
            layout_changed |= (keys != column_keys).any()
            gather = columns[:, None, :].expand(-1, n, -1)
            V_sorted = torch.gather(slow_vectors[local], -1, gather)
            level_labels = torch.gather(manifolds[order], -1, columns)
            changes = basis_change(
                torch, V_sorted, level_labels,
                torch.cat((V_old[None], V_sorted[:-1])),
                torch.cat((labels_old[None], level_labels[:-1])),
            )
            V_old, labels_old = V_sorted[-1].clone(), level_labels[-1].clone()
            # k = n_coupled below
            rotated = field_couplings(
                torch, drives, V_sorted[..., :n_coupled], (manifolds, level_labels[..., :n_coupled])
            )  # (W,M,k,k), raising half
            if amp_t.ndim == 2:
                envelope = amp_t[tile_start:tile_end, None]
            else:
                envelope = amp_t[tile_start:tile_end]
                if solve_indices is not None:
                    envelope = envelope[:, solve_indices]
            weights = _as_torch_complex(
                scales[None] * envelope, dtype=terms.Hff.dtype, device=terms.Hff.device
            )  # (W,G,M)
            H_rot = (weights @ rotated.flatten(2)).reshape(-1, n_coupled, n_coupled)
            H_rot = H_rot + H_rot.mH
            diagonal = (
                torch.gather(slow_values[local], -1, columns)[:, None]
                + shifts[:, torch.gather(order, -1, columns)].transpose(0, 1)
            )  # (W,G,n)
            H_rot[:, diag_idx, diag_idx] += diagonal[..., :n_coupled].reshape(-1, n_coupled)
            finish("microwave_rotate_and_assemble", stamp, width)

            stamp = begin(sampled)
            if blocks is None:
                rot_values, rot_vectors = torch.linalg.eigh(H_rot)
            else:
                rot_values, rot_vectors, _ = eigh_in_blocks(H_rot, rotating_blocks)
            # Uncoupled columns keep their own energies.
            rot_values = torch.cat(
                (rot_values.reshape(width, -1, n_coupled), diagonal[..., n_coupled:].real), dim=-1
            )
            rot_vectors = rot_vectors.reshape(width, -1, n_coupled, n_coupled)
            del H_rot, rotated, weights, envelope, diagonal, gather, keys, columns
            finish("batched_rotating_eigh", stamp, width)

            for offset in range(width):
                step = tile_start + offset
                stamp = begin(profiling and step % profile_step_stride == 0)
                V = V_sorted[offset]
                D_rot, V_rot = rot_values[offset], rot_vectors[offset]
                step_dt = _dt_for_step(dt_arr, step)
                # Factor A = V @ V_rot in the state update. This avoids constructing
                # one dense A matrix per scan point and matches the CPU shared-basis
                # update: transform the states into the shared slow basis, propagate
                # with V_rot, then transform back once for all scan points.
                psi_slow = psi_slow @ changes[offset].T
                if group_order is not None:
                    # Equal-sized groups share V_rot, so their states are packed
                    # into one multiplication and only the phases stay per point.
                    if step_dt.ndim == 0:
                        step_dt = step_dt.expand(batch, 1)
                    tmp = psi_slow[group_order].reshape(group_count, -1, n)
                    tmp[..., :n_coupled] = tmp[..., :n_coupled] @ V_rot.conj()
                    phases = torch.exp(
                        -1j * D_rot[:, None, None]
                        * step_dt[group_order].reshape(group_count, -1, 1, 1)
                    ).to(psi.dtype)
                    tmp = tmp.reshape(group_count, -1, psi.shape[1], n) * phases
                    tmp = tmp.reshape(group_count, -1, n)
                    tmp[..., :n_coupled] = tmp[..., :n_coupled] @ V_rot.mT
                    psi_slow = tmp.reshape(psi.shape)[restore_order]
                else:
                    if solve_inverse is not None:
                        D_rot, V_rot = D_rot[solve_inverse], V_rot[solve_inverse]
                    tmp = psi_slow[..., :n_coupled] @ V_rot.conj()
                    phases = torch.exp(-1j * D_rot * step_dt)[:, None, :].to(psi.dtype)
                    psi_slow[..., :n_coupled] = (tmp * phases[..., :n_coupled]) @ V_rot.mT
                    psi_slow[..., n_coupled:] *= phases[..., n_coupled:]
                if psi_history is not None:
                    history_cursor = _store_history(
                        psi_history, history_indices, history_cursor, step + 1, psi_slow @ V.T
                    )
                finish("state_update", stamp)
            # Release this tile's views before allocating the next one.
            del rot_values, rot_vectors, D_rot, V_rot, tmp, V, V_sorted, changes
        del slow_values, slow_vectors, slow_labels, tracked_energies

    psi = psi_slow @ V_old.T
    if blocks is not None and bool(layout_changed):
        raise RuntimeError(
            "Eigenvector tracking moved a level between exact blocks; use block_eigh=False"
        )
    if profile_timings is not None:
        torch.cuda.synchronize(terms.Hff.device)
        profile_timings.clear()
        # Amortize every tile over its covered steps, weighting a partial final
        # tile correctly. Existing mean-per-step consumers work.
        for name, start, end, width in profile_events:
            profile_timings.setdefault(name, []).extend(
                [start.elapsed_time(end) / (1000.0 * width)] * width
            )

    probabilities_final = None
    if return_final_probabilities:
        amps = torch.matmul(psi, torch.conj(last_evecs))  # (B,S,n) @ (n,n)
        probabilities_final = torch.abs(amps) ** 2

    monitor_probabilities_final = None
    if monitor_idx is not None:
        amps = torch.matmul(psi, torch.conj(last_evecs))
        probs_all = torch.abs(amps) ** 2
        monitor_probabilities_final = probs_all[:, :, monitor_idx]

    return BatchedSimulationOutput(
        psi_final=psi,
        probabilities_final=probabilities_final,
        monitor_probabilities_final=monitor_probabilities_final,
        last_evecs=last_evecs,
        psi_history=psi_history,
        history_indices=(torch.tensor(history_indices, dtype=torch.int64, device=psi.device) if history_indices is not None else None),
    )


def _as_torch_complex(x: Any, *, dtype: Any, device: Any) -> Any:
    torch = get_torch()
    return torch.as_tensor(x, dtype=dtype, device=device)


def _batched_probabilities(psi: Any, evecs: Any) -> Any:
    """|<evec | psi>|^2 with batch support.

    psi: (B, S, n)
    evecs: (B, n, n) columns are eigenvectors
    returns: (B, S, n)
    """

    torch = get_torch()
    amps = torch.matmul(psi, torch.conj(evecs))  # (B,S,n) @ (B,n,n) -> (B,S,n)
    return torch.abs(amps) ** 2


def simulate_batched(
    *,
    terms: BatchedSlowHamiltonianTerms,
    E_t: Any,
    B_t: Any,
    psi0: Any,
    dt: float | Any,
    H_mu_t: Optional[Any] = None,
    D_mu: Optional[Any] = None,
    manifolds: Optional[Any] = None,
    E0: Optional[Any] = None,
    B0: Optional[Any] = None,
    monitor_state_vectors: Optional[Any] = None,
    return_final_probabilities: bool = True,
    store_every: Optional[int] = None,
) -> BatchedSimulationOutput:
    """Batched GPU time evolution.

    This is a minimal, functional GPU mirror of `state_prep.simulator.Simulator`.

    Inputs are *precomputed arrays* to keep the GPU path disentangled from the
    original code's nested OOP structure.

    Parameters
    ----------
    terms:
        Slow Hamiltonian term matrices (PyTorch tensors).
    E_t, B_t:
        Electric/magnetic field vectors with shape (T, B, 3).
    psi0:
        Initial state vectors with shape (B, S, n) in the QN basis.
    dt:
        Scalar, shared array (T-1,), or per-point array (T-1,B).
    E0, B0:
        Optional true initial field vectors, each shape (3,) or (B,3). If
        omitted, the first E_t/B_t samples are used for initialization.
    H_mu_t:
        Optional microwave Hamiltonian in the QN basis with shape (T-1, B, n, n).
        The fields are already summed here, so the part of each coupling that comes
        from J mixing by the DC field cannot be assigned to a carrier and is left out.
        That changes Rabi rates by 1e-5 to 1e-3 at 50 to 300 V/cm; the other entry
        points include it.
        If omitted, evolves only under H_slow.
    D_mu:
        Optional detuning/rotating-frame diagonal shift.
        Shape can be (n, n) or (B, n, n). Only used if H_mu_t is provided.
    manifolds:
        Optional rotational J of each basis state, shape (n,). Couplings that the
        DC field creates outside a microwave field's own pair of manifolds are
        dropped, because they rotate at the carrier. Inferred from the diagonal
        of D_mu when omitted; pass zeros to keep every element.
    monitor_state_vectors:
        Optional monitor vectors in the QN basis. Shape (M, n) or (B, M, n).
        Populations are returned in the *adiabatically tracked eigenbasis* (same
        semantics as CPU monitor states), mapped at t=0 and tracked via reordering.
    return_final_probabilities:
        If True, returns probabilities in the final tracked eigenbasis.
    store_every:
        Optional stride for retaining states, including the initial and final
        states. None keeps final-only storage.

    Returns
    -------
    BatchedSimulationOutput
    """

    torch = get_torch()

    E_t = torch.as_tensor(E_t, device=terms.Hff.device)
    B_t = torch.as_tensor(B_t, device=terms.Hff.device)
    psi = _as_torch_complex(psi0, dtype=terms.Hff.dtype, device=terms.Hff.device)

    if E_t.ndim != 3 or B_t.ndim != 3 or E_t.shape[-1] != 3 or B_t.shape[-1] != 3:
        raise ValueError("E_t and B_t must have shape (T, B, 3)")

    T, batch, _ = E_t.shape
    if B_t.shape[0] != T or B_t.shape[1] != batch:
        raise ValueError("B_t must have the same (T,B,3) shape as E_t")

    if psi.ndim != 3 or psi.shape[0] != batch:
        raise ValueError("psi0 must have shape (B, S, n)")

    n = terms.n
    if psi.shape[-1] != n:
        raise ValueError(f"psi0 last dimension must be n={n}")

    store_every = _validate_store_every(store_every)

    dt_arr = _normalize_dt(torch, dt, T, batch, psi.device)

    if H_mu_t is not None:
        H_mu_t_arr = _as_torch_complex(H_mu_t, dtype=terms.Hff.dtype, device=terms.Hff.device)
        if H_mu_t_arr.shape != (T - 1, batch, n, n):
            raise ValueError("H_mu_t must have shape (T-1, B, n, n)")

        if D_mu is None:
            raise ValueError("D_mu must be provided when H_mu_t is provided")

        D_mu_arr = _as_torch_complex(D_mu, dtype=terms.Hff.dtype, device=terms.Hff.device)
        if D_mu_arr.shape == (n, n):
            D_mu_arr = torch.broadcast_to(D_mu_arr, (batch, n, n))
        elif D_mu_arr.shape != (batch, n, n):
            raise ValueError("D_mu must have shape (n,n) or (B,n,n)")
        D_mu = D_mu_arr
        H_mu_t = H_mu_t_arr
        manifolds = manifold_labels(torch, manifolds, torch.diagonal(D_mu, dim1=-2, dim2=-1))

    # Initial slow Hamiltonian and reference eigenvectors (for adiabatic tracking)
    E_initial = _initial_field_batch(torch, E0, E_t[0], batch)
    B_initial = _initial_field_batch(torch, B0, B_t[0], batch)
    H0 = slow_hamiltonian_batch(terms, E_initial, B_initial)  # (B,n,n)
    D0, V0 = torch.linalg.eigh(H0)
    V_ref = V0
    V_ref_ini = V0

    # Monitor index mapping at t=0 (closest eigenstate)
    monitor_idx = None
    if monitor_state_vectors is not None:
        mv = _as_torch_complex(monitor_state_vectors, dtype=V_ref_ini.dtype, device=psi.device)
        if mv.ndim == 2:
            mv = torch.broadcast_to(mv[None, :, :], (batch, mv.shape[0], mv.shape[1]))
        if mv.shape[0] != batch or mv.shape[-1] != n:
            raise ValueError("monitor_state_vectors must have shape (M,n) or (B,M,n)")

        # overlap[b, i, m] = | <v_i | m> |
        overlap = torch.abs(torch.matmul(torch.conj(torch.swapaxes(V_ref_ini, -2, -1)), torch.swapaxes(mv, -2, -1)))
        # overlap shape: (B, n, M) -> take argmax over i
        monitor_idx = torch.argmax(overlap, dim=1).to(torch.int64)

    psi_history, history_indices, history_cursor = _new_history(
        torch, psi, T, store_every
    )

    psi_slow = psi @ V_ref.conj()
    V_old, columns_old = V_ref, manifolds
    # Evolve
    last_evecs = V_ref
    for i in range(T - 1):
        H_slow = slow_hamiltonian_batch(terms, E_t[i], B_t[i])  # (B,n,n)
        D, V = torch.linalg.eigh(H_slow)

        # Track eigenvectors (for reporting/probabilities/monitor states)
        E_tracked, evecs_tracked = reorder_evecs_batched(V, D, V_ref)
        last_evecs = evecs_tracked

        if H_mu_t is None:
            phases = torch.exp(-1j * D * _dt_for_step(dt_arr, i))  # (B,n)
            tmp = torch.matmul(psi, torch.conj(V))
            tmp *= phases[:, None, :]
            psi = torch.matmul(tmp, torch.swapaxes(V, -2, -1))
        else:
            H_mu = H_mu_t[i]
            V_mu, order = rotating_frame_basis(torch, V, E_tracked, manifolds)
            columns = manifolds[order]
            points = torch.arange(batch, device=psi.device)[:, None, None]
            H_rot = torch.matmul(V_mu.mH, torch.matmul(H_mu, V_mu))
            H_rot = H_rot + D_mu[points, order[:, :, None], order[:, None, :]]
            diag_idx = torch.arange(n, device=psi.device)
            H_rot[:, diag_idx, diag_idx] += D

            D_rot, V_rot = torch.linalg.eigh(H_rot)
            psi_slow = psi_slow @ basis_change(torch, V, columns, V_old, columns_old).mT
            V_old, columns_old = V, columns
            tmp = psi_slow @ V_rot.conj()
            tmp *= torch.exp(-1j * D_rot * _dt_for_step(dt_arr, i))[:, None, :]
            psi_slow = tmp @ V_rot.mT
            psi = psi_slow @ V.mT

        history_cursor = _store_history(
            psi_history, history_indices, history_cursor, i + 1, psi
        )

        V_ref = evecs_tracked

    probabilities_final = None
    if return_final_probabilities:
        probabilities_final = _batched_probabilities(psi, last_evecs)

    monitor_probabilities_final = None
    if monitor_idx is not None:
        # Compute amplitudes onto tracked eigenvectors, then pick monitor indices
        probs_all = _batched_probabilities(psi, last_evecs)  # (B,S,n)
        monitor_probabilities_final = torch.gather(probs_all, -1, monitor_idx[:, None, :].expand(-1, probs_all.shape[1], -1))

    return BatchedSimulationOutput(
        psi_final=psi,
        probabilities_final=probabilities_final,
        monitor_probabilities_final=monitor_probabilities_final,
        last_evecs=last_evecs,
        psi_history=psi_history,
        history_indices=(torch.tensor(history_indices, dtype=torch.int64, device=psi.device) if history_indices is not None else None),
    )
