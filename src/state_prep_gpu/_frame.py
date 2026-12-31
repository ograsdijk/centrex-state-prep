"""Manifold assignment of slow eigenvectors for rotating microwave couplings.

The PyTorch counterpart of `state_prep.simulator._rotating_frame_basis`, where the
reason for removing the other components is explained.
"""
from __future__ import annotations

from dataclasses import dataclass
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


def basis_change(torch: Any, V: Any, columns: Any, V_old: Any, columns_old: Any) -> Any:
    """`<new|old>` between the slow eigenvectors of two steps, within each manifold only.

    The counterpart of `state_prep.simulator._basis_change`, where the reason is given.
    `columns` are the manifold labels of the eigenvectors. Supports batch dimensions.
    """
    within = columns[..., :, None] == columns_old[..., None, :]
    change = (V.mH @ V_old) * within
    identity = torch.eye(V.shape[-1], dtype=change.dtype, device=change.device)
    gram = change.mH @ change
    if bool((gram - identity).abs().max() > 0.5):
        left, _, right = torch.linalg.svd(change)
        return (left @ right) * within
    for _ in range(6):  # the error goes to about its square every time
        change = 1.5 * change - 0.5 * (change @ gram)
        gram = change.mH @ change
    return change


@dataclass
class Drives:
    """Microwave coupling matrices prepared for `field_couplings` and `total_coupling`."""

    matrices: Any  # (M, n, n)
    pairs: Any  # (M, L, L): whether a field couples manifold a (row) to b (column)
    general: Any  # (M,): fields that do not connect two distinct manifolds
    any_general: bool
    groups: list  # fields with equal `pairs` and `general`


def raising_matrices(torch: Any, couplings: Any, general: Any, diagonal: float = 0.5) -> Any:
    """`couplings`, except the upper half (with `diagonal` times the diagonal) if general."""
    half = torch.triu(couplings, 1) + diagonal * torch.diag_embed(
        torch.diagonal(couplings, dim1=-2, dim2=-1)
    )
    return torch.where(general[:, None, None], half, couplings)


def make_drives(
    torch: Any, manifolds: Any, couplings: Any, diagonal: float = 0.5
) -> tuple[Drives, Any]:
    """Prepare `(M, n, n)` couplings; also returns `manifolds` renumbered from 0.

    The upper triangle of each matrix (`<lower J|H|higher J>`) says which manifolds the
    field connects. Its adjoint is always added, so only the raising half is used. The
    lower triangle matters for states that the DC field mixes: for these the matrix
    should have the conjugate polarization in both triangles, as the functions in
    `microwave_factors` return it. With zeros there, or a Hermitian matrix for a complex
    polarization, a correction of second order in the mixing is missing or inexact.
    """
    values, labels = torch.unique(manifolds, return_inverse=True)
    count = len(values)
    member = torch.nn.functional.one_hot(labels, count).to(torch.float64)
    support = (torch.triu(couplings, 1) != 0).to(torch.float64)
    on_diagonal = torch.diagonal(couplings, dim1=-2, dim2=-1) != 0
    pairs = (member.T @ support @ member) > 0
    general = (pairs & pairs.mT).any(-1).any(-1) | on_diagonal.any(-1)
    # Such fields keep their elements as given: the upper triangle and its adjoint.
    matrices = raising_matrices(torch, couplings, general, diagonal)
    keys = torch.cat((pairs.flatten(1), general[:, None]), 1).to(torch.int64)
    group = torch.unique(keys, dim=0, return_inverse=True)[1]
    groups = [torch.nonzero(group == g).ravel() for g in range(int(group.max()) + 1)]
    return Drives(matrices, pairs, general, bool(general.any()), groups), labels


def field_couplings(torch: Any, drives: Drives, V: Any, labels: Any) -> Any:
    """Raising half of each field between slow eigenvectors: `(W, M, k, k)`.

    `V` is `(W, n, k)` and `labels` `(W, n)` for the basis states' own labels plus the
    `(W, k)` labels of the eigenvectors, given as the pair `(basis, columns)`.
    """
    basis, columns = labels
    rotated = V.mH[:, None] @ (drives.matrices[None] @ V[:, None])
    allowed = drives.pairs[:, columns[:, :, None], columns[:, None, :]].transpose(0, 1)
    if not drives.any_general:
        return rotated * allowed
    own = V * (basis[:, None] == columns[:, None, :])
    plain = own.mH[:, None] @ (drives.matrices[None] @ own[:, None])
    return torch.where(drives.general[None, :, None, None], plain, rotated * allowed)


def total_coupling(torch: Any, drives: Drives, weights: Any, V: Any, labels: Any) -> Any:
    """Hermitian coupling `(B, n, n)` for `(B, M)` weights and one basis per point."""
    basis, columns = labels
    total = 0
    for members in drives.groups:
        first = members[0]
        matrix = torch.tensordot(weights[:, members], drives.matrices[members], dims=([1], [0]))
        if bool(drives.general[first]):
            own = V * (basis[:, None] == columns[:, None, :])
            raising = own.mH @ (matrix @ own)
        else:
            raising = V.mH @ (matrix @ V)
            raising = raising * drives.pairs[first][columns[:, :, None], columns[:, None, :]]
        total = total + raising + raising.mH
    return total


def coupled_states(torch: Any, manifolds: Any, couplings: Any) -> Any:
    """Mask of basis states in manifolds that any of the `(M, n, n)` couplings touches.

    Eigenvectors assigned to the other manifolds have exactly zero microwave
    coupling. They only acquire a phase and stay out of the per-point eigensolves.
    """
    support = (couplings != 0).any(dim=0)
    touched = support.any(dim=0) | support.any(dim=1)
    return (manifolds[:, None] == manifolds[touched][None, :]).any(dim=1)
