"""J manifolds that no microwave field drives stay out of the per-point eigensolves."""
import numpy as np
import pytest

import state_prep.simulator as module
from profile_transverse_fields import field_variant
from test_velocity_scan import velocity_simulator

DETUNINGS = np.array([[-1e6, -1e6], [0.0, 0.0], [1e6, 1e6]])


@pytest.fixture(scope="module", params=["aligned", "transverse_b"])
def setup(request):
    return field_variant(request.param)


def _scan(setup, **options):
    return velocity_simulator(setup, 184.0).run_microwave_scan(
        detunings_hz=DETUNINGS, intensity_prefactors=np.ones_like(DETUNINGS),
        N_steps=120, progress=False, **options)


def _solved_sizes(monkeypatch, function):
    sizes = []
    original = np.linalg.eigh

    def record(matrix, *args, **kwargs):
        if np.ndim(matrix) == 4:  # stacks of per-point blocks
            sizes.append(matrix.shape[-1])
        return original(matrix, *args, **kwargs)

    monkeypatch.setattr(np.linalg, "eigh", record)
    result = function()
    return result, sizes


def test_cpu_solves_only_driven_manifolds(setup, monkeypatch):
    reference = _scan(setup, block_eigh=False, real_eigh=False)
    result, sizes = _solved_sizes(monkeypatch, lambda: _scan(setup))
    J = np.array([q.J for q in setup["hamiltonian"].QN])
    driven = int(np.isin(J, [1, 2]).sum())
    assert sizes and max(sizes) <= driven < len(J)
    np.testing.assert_allclose(np.abs(result.psis_final) ** 2, np.abs(reference.psis_final) ** 2, atol=1e-7)


@pytest.mark.parametrize("block_eigh", [False, True])
@pytest.mark.parametrize("chunk", [1, 8])
def test_gpu_solves_only_driven_manifolds(setup, block_eigh, chunk, monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from bench_gpu_spa2 import make_torch_runner

    run, _ = make_torch_runner(setup, n_steps=120, detunings=DETUNINGS,
                               intensity_prefactors=np.ones_like(DETUNINGS),
                               block_eigh=block_eigh, rotating_eigh_chunk_size=chunk)
    sizes = []
    original = torch.linalg.eigh

    def record(matrix, *args, **kwargs):
        sizes.append((matrix.shape[-1], int(np.prod(matrix.shape[:-2]))))
        return original(matrix, *args, **kwargs)

    monkeypatch.setattr(torch.linalg, "eigh", record)
    psi = run().psi_final.cpu().numpy()
    if not block_eigh:
        assert (32, 3 * chunk) in sizes and (64, 3 * chunk) not in sizes
    reference = _scan(setup, block_eigh=False, real_eigh=False).psis_final
    np.testing.assert_allclose(np.abs(psi) ** 2, np.abs(reference) ** 2, atol=1e-7)


def test_layouts_are_reused_only_for_the_same_pattern():
    coupling = np.zeros((4, 4))
    coupling[0, 1] = coupling[1, 0] = 1.0
    unused = np.zeros((4, 4))
    layouts = {}
    first = module._coupled_eigen_blocks(coupling, np.arange(4.0), unused, unused, 0.0, layouts)
    again = module._coupled_eigen_blocks(2 * coupling, np.ones(4), unused, unused, 0.0, layouts)
    assert again[0] is first[0] and again[1] is first[1]
    np.testing.assert_array_equal(first[0], [2, 3])
    np.testing.assert_array_equal(first[1], [[0, 1]])
    coupling[2, 3] = coupling[3, 2] = 1e-30
    isolated, blocks = module._coupled_eigen_blocks(coupling, np.ones(4), unused, unused, 0.0, layouts)
    assert isolated.size == 0 and len(blocks) == 2
