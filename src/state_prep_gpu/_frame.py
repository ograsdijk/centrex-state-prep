"""Manifold assignment of slow eigenvectors for rotating microwave couplings.

The PyTorch counterpart of `state_prep.simulator._rotating_frame_basis`, where the
reason for removing the other components is explained.
"""
from __future__ import annotations

from typing import Any, Optional


def manifold_labels(torch: Any, manifolds: Optional[Any], shifts: Any) -> Any:
    """Integer manifold label of each basis state, shape `(n,)`.

    Pass `J` explicitly where it is known. Otherwise basis states with the same
    rotating-frame shift at every scan point form one manifold; that separates the
    two manifolds of every microwave field, since a field's frame shifts them
    differently. Manifolds that no field shifts are then lumped together, which
    only keeps couplings that are off resonance by a rotational splitting.
    """
    n = shifts.shape[-1]
    if manifolds is not None:
        labels = torch.as_tensor(manifolds, device=shifts.device).round().to(torch.int64) \
            if torch.as_tensor(manifolds).is_floating_point() \
            else torch.as_tensor(manifolds, dtype=torch.int64, device=shifts.device)
        if labels.shape != (n,):
            raise ValueError("manifolds must have shape (n,)")
        return labels
    shifts = shifts.reshape(-1, n)
    if torch.is_complex(shifts):
        shifts = shifts.real
    return torch.unique(shifts, dim=1, return_inverse=True)[1]


def rotating_frame_basis(torch: Any, V: Any, tracked_energies: Any, manifolds: Any) -> tuple[Any, Any]:
    """Return `V` restricted to each eigenvector's own manifold, and the frame order.

    `order[c]` is the starting index of sorted column `c`; frame shifts must be
    gathered with it, so that levels of different manifolds may cross in energy.
    Supports leading batch dimensions.
    """
    order = torch.argsort(tracked_energies, dim=-1, stable=True)
    own = manifolds[:, None] == manifolds[order][..., None, :]
    return V * own, order


def coupled_states(torch: Any, manifolds: Any, couplings: Any) -> Any:
    """Mask of basis states in manifolds that any of the `(M, n, n)` couplings touches.

    Eigenvectors assigned to the other manifolds have exactly zero microwave
    coupling. They only acquire a phase and stay out of the per-point eigensolves.
    """
    support = (couplings != 0).any(dim=0)
    touched = support.any(dim=0) | support.any(dim=1)
    return (manifolds[:, None] == manifolds[touched][None, :]).any(dim=1)
