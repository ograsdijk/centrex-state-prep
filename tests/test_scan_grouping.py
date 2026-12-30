"""Sharing work between scan points changes neither results nor their order."""
import numpy as np
import pytest

from state_prep.simulator import _split_for_workers
from test_gpu_slow_tiles import assert_outputs, options
from test_velocity_scan import velocity_simulator

VELOCITIES = np.array([150.0, 180.0, 210.0, 240.0, 170.0, 200.0])
EQUAL_GROUPS = np.array([0.0, 1e5, 2e5, 0.0, 1e5, 2e5])
RAGGED_GROUPS = np.array([0.0, 1e5, 0.0, 2e5, 1e5, 0.0])


@pytest.mark.parametrize("n_jobs", [1, 2, 3, 4])
@pytest.mark.parametrize("settings", [EQUAL_GROUPS, RAGGED_GROUPS])
def test_split_covers_every_point_and_keeps_groups_together(settings, n_jobs):
    chunks = _split_for_workers(6, n_jobs, settings[:, None])
    assert len(chunks) == n_jobs
    np.testing.assert_array_equal(np.sort(np.concatenate(chunks)), np.arange(6))
    if n_jobs <= 3:
        for value in np.unique(settings):
            assert sum(np.any(settings[chunk] == value) for chunk in chunks) == 1


def test_split_without_groups_is_contiguous():
    chunks = _split_for_workers(5, 2)
    np.testing.assert_array_equal(np.concatenate(chunks), np.arange(5))
    assert [len(chunk) for chunk in chunks] == [3, 2]


@pytest.mark.parametrize("settings", [EQUAL_GROUPS, RAGGED_GROUPS])
@pytest.mark.parametrize("extra", [
    dict(block_eigh=False, real_eigh=False), dict(block_eigh=False), {}, dict(coupling_tolerance=1e-8),
    dict(workers=2), dict(propagator="magnus"),
])
def test_velocity_groups_match_separate_points(spa2_setup, settings, extra):
    simulator = velocity_simulator(spa2_setup, 184.0)
    common = dict(N_steps=24, progress=False, monitor_states=spa2_setup["monitor_states"])
    detunings = np.repeat(settings[:, None], 2, axis=1)
    actual = simulator.run_microwave_scan(
        detunings_hz=detunings, intensity_prefactors=np.ones((6, 2)),
        forward_velocities=VELOCITIES, **common, **extra)
    extra = {key: value for key, value in extra.items() if key != "workers"}
    for b in range(6):
        reference = simulator.run_microwave_scan(
            detunings_hz=detunings[b:b + 1], intensity_prefactors=np.ones((1, 2)),
            forward_velocities=VELOCITIES[b:b + 1], **common, **extra)
        np.testing.assert_allclose(actual.psis_final[b], reference.psis_final[0], atol=1e-7)
        for name in ("probabilities_final", "monitor_probabilities_final", "times_per_point"):
            np.testing.assert_allclose(getattr(actual, name)[b], getattr(reference, name)[0], atol=1e-7)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("chunk", [None, 1, 5, 8, 200])
@pytest.mark.parametrize("groups", [None, [0, 1, 0, 1], [0, 1, 0, 0]])
@pytest.mark.parametrize("dtype,tolerance", [("complex128", 1e-10), ("complex64", 4e-5)])
def test_gpu_time_tiles_and_grouped_updates(device, chunk, groups, dtype, tolerance):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from state_prep_gpu.simulator import simulate_batched_scalar_microwaves_shared_slow as simulate

    opts = options(device, getattr(torch, dtype), dense=True)
    rows = [0, 1, 2, 0] if groups is None else groups
    for name in ("coupling_scales", "D_mu_diag_batch"):
        opts[name] = opts[name][rows]
    opts["amp_t"] = opts["amp_t"][:, [0, 0, 0, 0]]
    opts["psi0"] = opts["psi0"][[0, 1, 2, 0]]
    opts.update(block_eigh=False, dt=torch.linspace(0.001, 0.003, 136, device=device, dtype=torch.float64))
    speeds = torch.tensor([150.0, 180.0, 210.0, 240.0], dtype=torch.float64, device=device)
    # Per-point timesteps without velocities disable grouping.
    reference = simulate(**dict(opts, dt=opts["dt"][:, None] * (184.0 / speeds)),
                         rotating_eigh_chunk_size=1)
    actual = simulate(**opts, forward_velocities=speeds, reference_forward_velocity=184.0,
                      rotating_eigh_chunk_size=chunk)
    assert_outputs(actual, reference, tolerance)


@pytest.mark.parametrize("value", [0, True, 1.5])
def test_gpu_tile_size_is_validated(value):
    pytest.importorskip("torch")
    from state_prep_gpu.simulator import simulate_batched_scalar_microwaves_shared_slow as simulate

    with pytest.raises(ValueError, match="rotating_eigh_chunk_size"):
        simulate(**options("cpu"), rotating_eigh_chunk_size=value)
