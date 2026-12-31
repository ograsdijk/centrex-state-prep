"""Batched frozen propagation with explicit same-manifold microwave beats."""
from __future__ import annotations

from operator import index
from typing import Any, Optional

from ._torch import torch as get_torch
from ._frame import basis_change, coupled_states, field_couplings, make_drives, manifold_labels
from ._reorder import reorder_evecs_batched
from .slow_hamiltonian import BatchedSlowHamiltonianTerms, slow_hamiltonian_batch
from .simulator import (BatchedSimulationOutput, _as_torch_complex, _normalize_dt,
                        _dt_for_step, _validate_store_every, _new_history, _store_history)


def _beat_moments(torch: Any, phase_per_step: Any) -> tuple[Any, Any, Any]:
    """Tensor version of `state_prep.simulator._beat_moments`."""
    x = 0.5*phase_per_step
    small = x.abs() < 1e-2
    y = torch.where(small, 1., x)
    mean = torch.where(small, 1-x**2/6+x**4/120, torch.sin(y)/y)
    first = torch.where(small, x/6-x**3/60+x**5/1680, (torch.sin(y)-y*torch.cos(y))/(2*y**2))
    small = x.abs() < 0.1
    y = torch.where(small, 1., x)
    second = torch.where(small, -x**2/15*(1-x**2/14+x**4/504),
                         ((1-3/y**2)*torch.sin(y)+3/y*torch.cos(y))/y)
    return mean, first, second


def simulate_batched_multitone_shared_slow(
    *, terms: BatchedSlowHamiltonianTerms, E_t: Any, B_t: Any,
    psi0: Any, dt: Any, H_mu_upper_fields: Any, amp_t: Any,
    coupling_scales: Any, D_mu_diag_batch: Any,
    beat_angular_frequencies: Any, sample_times: Any,
    manifolds: Optional[Any] = None,
    E0: Optional[Any] = None, B0: Optional[Any] = None,
    forward_velocities: Optional[Any] = None,
    reference_forward_velocity: Optional[float] = None,
    monitor_state_vectors: Optional[Any] = None,
    return_final_probabilities: bool = True,
    store_every: Optional[int] = None,
    slow_eigh_chunk_size: int = 128,
    rotating_eigh_chunk_size: int = 8,
    max_eigh_matrices: int = 256,
    profile_timings: Optional[dict[str, list[float]]] = None,
    profile_step_stride: int = 25,
    propagator: str = 'frozen',
) -> BatchedSimulationOutput:
    """Evolve multitone points sharing one spatial path, with dense eigensolves.

    E_t/B_t have shape (T,3), psi0 (B,S,n), H_mu_upper_fields (M,n,n),
    coupling_scales (B,M), D_mu_diag_batch (B,n), and amp_t (T-1,M) or
    (T-1,B,M). Only their coupling from the higher to the lower J is used, and its
    adjoint is added. Give the conjugate polarization in both triangles, as
    `microwave_upper_factors_np` does; with only the upper triangle, a correction
    of second order in the J mixing by the DC field is missing.
    Beat angular frequencies (B,M) are in rad/s relative to the selected
    rotating-frame carrier; zero marks a static field. sample_times are
    seconds, shape (T-1,) or (T-1,B), at the actual Hamiltonian samples.
    Their origin must match the beat phase convention (normally entrance t=0).
    The upper (raising, <lower J|H|higher J>) component carries
    exp(+i*beat*t) and the lower its conjugate, matching the CPU path.

    manifolds is the optional (n,) rotational J of each basis state. Couplings
    that the DC field creates outside a field's own pair of manifolds are dropped,
    because they rotate at the carrier. It is inferred from the frame shifts when
    omitted; pass zeros to keep every element.

    propagator='beat_averaged' integrates the beat phases over each step to
    fourth order instead of freezing them, with the same number of eigensolves,
    and propagator='beat_averaged_6' to sixth order;
    see `Simulator.run_microwave_scan`. It needs sample_times at step midpoints.

    Optional forward velocities scale reference dt and sample_times by
    reference_forward_velocity / speed, preserving the supplied spatial path.
    The caller supplies the correct frame shifts; the function adds no Doppler
    correction. Different velocities retain distinct full eigensolves.

    Slow eigensystems and full microwave eigensystems are built in bounded
    time tiles. Each solver call contains at most max_eigh_matrices matrices
    (scan tiles are used when needed), while state propagation and label
    tracking remain sequential. Only the current tiles are retained. No
    cross-call cache, block approximation, or Magnus approximation is used.
    The final E_t/B_t sample is not propagated; E0/B0 specify true initial fields.

    Profiling requires CUDA. Tile build/solve intervals are amortized over
    covered steps; tracking/update intervals use profile_step_stride.
    """
    torch = get_torch()
    if propagator not in ('frozen', 'beat_averaged', 'beat_averaged_6'):
        raise ValueError("propagator must be 'frozen', 'beat_averaged' or 'beat_averaged_6'")
    average_beats = propagator != 'frozen'
    from state_prep.simulator import _beat_averaged_hamiltonian, _warn_unresolved_beat
    device, dtype = terms.Hff.device, terms.Hff.dtype
    for name, value in (('slow_eigh_chunk_size', slow_eigh_chunk_size),
                        ('rotating_eigh_chunk_size', rotating_eigh_chunk_size),
                        ('max_eigh_matrices', max_eigh_matrices),
                        ('profile_step_stride', profile_step_stride)):
        try:
            valid = not isinstance(value, bool) and index(value) > 0
        except TypeError:
            valid = False
        if not valid:
            raise ValueError(f'{name} must be a positive integer')
    slow_eigh_chunk_size = min(index(slow_eigh_chunk_size), index(max_eigh_matrices))
    rotating_eigh_chunk_size = min(index(rotating_eigh_chunk_size), index(max_eigh_matrices))
    max_eigh_matrices = index(max_eigh_matrices)
    store_every = _validate_store_every(store_every)
    e, b = torch.as_tensor(E_t, device=device), torch.as_tensor(B_t, device=device)
    psi = _as_torch_complex(psi0, dtype=dtype, device=device)
    if e.ndim != 2 or e.shape[-1] != 3 or e.shape != b.shape or len(e) < 2:
        raise ValueError('E_t/B_t must have matching shape (T,3), T >= 2')
    if psi.ndim != 3 or psi.shape[-1] != terms.n or psi.shape[0] < 1:
        raise ValueError('psi0 must have nonempty shape (B,S,n)')
    T, batch, n = len(e), psi.shape[0], terms.n
    upper = _as_torch_complex(H_mu_upper_fields, dtype=dtype, device=device)
    if upper.ndim != 3 or upper.shape[1:] != (n,n) or len(upper) < 1:
        raise ValueError('H_mu_upper_fields must have shape (M,n,n), M >= 1')
    M = len(upper)
    amp = _as_torch_complex(amp_t, dtype=dtype, device=device)
    scales = torch.as_tensor(coupling_scales, dtype=torch.float64, device=device)
    shifts = _as_torch_complex(D_mu_diag_batch, dtype=dtype, device=device)
    frequencies = torch.as_tensor(beat_angular_frequencies, dtype=torch.float64, device=device)
    times = torch.as_tensor(sample_times, dtype=torch.float64, device=device)
    if amp.shape not in ((T-1,M), (T-1,batch,M)):
        raise ValueError('amp_t must have shape (T-1,M) or (T-1,B,M)')
    if scales.shape != (batch,M) or frequencies.shape != (batch,M) or shifts.shape != (batch,n):
        raise ValueError('coupling_scales/beat frequencies must be (B,M), shifts (B,n)')
    if times.shape not in ((T-1,), (T-1,batch)) or not bool(torch.isfinite(times).all()):
        raise ValueError('sample_times must be finite with shape (T-1,) or (T-1,B)')
    if not bool(torch.isfinite(frequencies).all()):
        raise ValueError('beat_angular_frequencies must be finite')
    if not bool((shifts.imag == 0).all()):
        raise ValueError('D_mu_diag_batch must be real for a Hermitian Hamiltonian')
    dt_arr = _normalize_dt(torch, dt, T, batch, device)
    if not bool((torch.isfinite(dt_arr) & (dt_arr > 0)).all()):
        raise ValueError('dt must be finite and positive')
    traversal = torch.ones(batch, dtype=torch.float64, device=device)
    if forward_velocities is not None:
        velocities = torch.as_tensor(forward_velocities, dtype=torch.float64, device=device)
        reference = torch.as_tensor(reference_forward_velocity if reference_forward_velocity is not None else float('nan'),
                                    dtype=torch.float64, device=device)
        if (velocities.ndim > 1 or velocities.numel() not in (1,batch)
                or not bool((torch.isfinite(velocities) & (velocities > 0)).all())):
            raise ValueError('forward_velocities must be finite positive scalar or (B,)')
        if reference.ndim != 0 or not bool(torch.isfinite(reference) & (reference > 0)):
            raise ValueError('reference_forward_velocity must be finite and positive')
        traversal = reference / velocities.reshape(-1).expand(batch)
        dt_arr = (dt_arr[:,None] if dt_arr.ndim == 1 else dt_arr) * traversal[None]
    elif reference_forward_velocity is not None:
        raise ValueError('reference_forward_velocity requires forward_velocities')
    if not average_beats:
        phase_per_step = (frequencies.abs() * (scales != 0)).amax(dim=1) * (
            dt_arr if dt_arr.ndim == 2 else dt_arr[:,None])
        _warn_unresolved_beat(float(phase_per_step.max()), T)
    manifolds = manifold_labels(torch, manifolds, shifts)
    initial_e = e[0] if E0 is None else torch.as_tensor(E0, device=device)
    initial_b = b[0] if B0 is None else torch.as_tensor(B0, device=device)
    if initial_e.shape != (3,) or initial_b.shape != (3,):
        raise ValueError('E0/B0 must have shape (3,)')
    _, reference_vectors = torch.linalg.eigh(slow_hamiltonian_batch(terms, initial_e, initial_b))
    monitor_indices = None
    if monitor_state_vectors is not None:
        monitors = _as_torch_complex(monitor_state_vectors, dtype=dtype, device=device)
        if monitors.ndim != 2 or monitors.shape[-1] != n:
            raise ValueError('monitor_state_vectors must have shape (K,n)')
        monitor_indices = torch.abs(reference_vectors.mH @ monitors.T).argmax(dim=0)
    if profile_timings is not None and device.type != 'cuda':
        raise ValueError('profile_timings requires CUDA tensors')
    events = []
    def begin():
        if profile_timings is None:
            return None
        event = torch.cuda.Event(enable_timing=True)
        event.record(torch.cuda.current_stream(device))
        return event
    def finish(name, start, width=1):
        if start is not None:
            end = torch.cuda.Event(enable_timing=True)
            end.record(torch.cuda.current_stream(device))
            events.append((name,start,end,width))
    history, history_indices, cursor = _new_history(torch, psi, T, store_every)
    # Eigenvectors that no field couples go last and stay out of the eigensolves.
    coupled = coupled_states(torch, manifolds, upper)
    k_n = int(coupled.sum())
    diagonal = torch.arange(k_n, device=device)
    drives, manifolds = make_drives(torch, manifolds, upper, diagonal=1.)
    psi_slow = psi @ reference_vectors.conj()
    old_vectors, old_labels = reference_vectors, manifolds
    for slow_start in range(0, T-1, slow_eigh_chunk_size):
        slow_end = min(slow_start+slow_eigh_chunk_size, T-1)
        stamp = begin()
        slow_values, slow_vectors = torch.linalg.eigh(
            slow_hamiltonian_batch(terms, e[slow_start:slow_end], b[slow_start:slow_end]))
        finish('slow_eigh', stamp, slow_end-slow_start)
        # Tracking does not depend on the states. It also assigns every slow
        # eigenvector to its manifold, which the rotated couplings need.
        tracked_energies = torch.empty_like(slow_values)
        for k in range(slow_end-slow_start):
            stamp = begin() if (slow_start+k) % profile_step_stride == 0 else None
            energies, tracked = reorder_evecs_batched(slow_vectors[k][None], slow_values[k][None],
                                                      reference_vectors[None])
            tracked_energies[k], reference_vectors = energies[0], tracked[0]
            finish('tracking', stamp)
        stamp = begin()
        order = torch.argsort(tracked_energies, dim=-1, stable=True)
        columns = torch.argsort((~coupled[order]).to(torch.int8), dim=-1, stable=True)
        gather = columns[:,None].expand(-1,n,-1)
        slow_vectors = torch.gather(slow_vectors, -1, gather)
        slow_values = torch.gather(slow_values, -1, columns)
        order = torch.gather(order, -1, columns)
        labels = manifolds[order]
        rotated_upper = field_couplings(torch, drives, slow_vectors[...,:k_n],
                                        (manifolds, labels[...,:k_n]))
        changes = basis_change(torch, slow_vectors, labels,
                               torch.cat((old_vectors[None], slow_vectors[:-1])),
                               torch.cat((old_labels[None], labels[:-1])))
        old_vectors, old_labels = slow_vectors[-1].clone(), labels[-1].clone()
        del gather, columns, labels
        finish('microwave_rotate', stamp, slow_end-slow_start)
        for tile_start in range(slow_start, slow_end, rotating_eigh_chunk_size):
            tile_end = min(tile_start+rotating_eigh_chunk_size, slow_end)
            width = tile_end-tile_start
            local = tile_start-slow_start
            stamp = begin()
            rot_values = torch.empty((width,batch,n), dtype=psi.real.dtype, device=device)
            rot_vectors = torch.empty((width,batch,k_n,k_n), dtype=dtype, device=device)
            # Cap workspace independently of total scan size; retain just the
            # eigensystems of this bounded time tile for sequential evolution.
            scan_width = max(1, max_eigh_matrices // width)
            for point_start in range(0, batch, scan_width):
                point_end = min(point_start+scan_width, batch)
                physical_times = times[tile_start:tile_end]
                physical_times = (physical_times[:,None] if times.ndim == 1
                                  else physical_times[:,point_start:point_end])
                phase = physical_times[:,:,None] * frequencies[None,point_start:point_end]
                phase = phase * traversal[None,point_start:point_end,None]
                envelope = amp[tile_start:tile_end]
                envelope = envelope[:,None] if amp.ndim == 2 else envelope[:,point_start:point_end]
                weights = scales[None,point_start:point_end] * envelope * torch.exp(1j*phase)
                if average_beats:
                    steps = dt_arr[tile_start:tile_end]
                    steps = steps[:,None] if steps.ndim == 1 else steps[:,point_start:point_end]
                    mean, first, second = _beat_moments(
                        torch, steps[:,:,None]*frequencies[None,point_start:point_end])
                    higher = [1j*first*weights, second*weights]
                    higher = [torch.einsum('tbm,tmij->tbij', x.to(dtype), rotated_upper[local:local+width])
                              for x in higher[:2 if propagator == 'beat_averaged_6' else 1]]
                    first, *second = [x + x.mH for x in higher]
                    weights = mean*weights
                matrix = torch.einsum('tbm,tmij->tbij', weights.to(dtype),
                                      rotated_upper[local:local+width])
                matrix = matrix + matrix.mH
                energies = (slow_values[local:local+width,None]
                            + shifts[point_start:point_end][:,order[local:local+width]].transpose(0,1))
                matrix[:,:,diagonal,diagonal] += energies[...,:k_n]
                if average_beats:
                    matrix = _beat_averaged_hamiltonian(matrix, first, steps[:,:,None,None], *second)
                    del higher, first, second
                values, vectors = torch.linalg.eigh(matrix.reshape(-1,k_n,k_n))
                rot_values[:,point_start:point_end,:k_n] = values.reshape(width,-1,k_n)
                rot_values[:,point_start:point_end,k_n:] = energies[...,k_n:].real
                rot_vectors[:,point_start:point_end] = vectors.reshape(width,-1,k_n,k_n)
                del matrix, energies, values, vectors, weights
            finish('microwave_build_and_eigh', stamp, width)
            for offset in range(width):
                step = tile_start+offset
                k = local+offset
                v = slow_vectors[k]
                stamp = begin() if step % profile_step_stride == 0 else None
                state = psi_slow @ changes[k].T
                state[...,:k_n] = state[...,:k_n] @ rot_vectors[offset].conj()
                phases = torch.exp(-1j*rot_values[offset]*_dt_for_step(dt_arr,step))
                state *= phases[:,None]
                state[...,:k_n] = state[...,:k_n] @ rot_vectors[offset].mT
                psi_slow = state
                if history is not None:
                    cursor = _store_history(history, history_indices, cursor, step+1, state @ v.T)
                finish('state_update', stamp)
            # Release previous-tile views before constructing the next tile.
            del rot_values, rot_vectors, phases, state, v
        del slow_values, slow_vectors, rotated_upper, changes
    psi = psi_slow @ old_vectors.T
    if profile_timings is not None:
        torch.cuda.synchronize(device)
        profile_timings.clear()
        for name,start,end,width in events:
            profile_timings.setdefault(name, []).extend([start.elapsed_time(end)/(1000*width)]*width)
    probabilities = monitors_final = None
    if return_final_probabilities or monitor_indices is not None:
        amplitudes = psi @ reference_vectors.conj()
        if return_final_probabilities:
            probabilities = amplitudes.abs()**2
        if monitor_indices is not None:
            monitors_final = amplitudes[:,:,monitor_indices].abs()**2
    return BatchedSimulationOutput(psi_final=psi, probabilities_final=probabilities,
        monitor_probabilities_final=monitors_final, last_evecs=reference_vectors,
        psi_history=history, history_indices=None if history_indices is None else
        torch.tensor(history_indices,dtype=torch.int64,device=device))
