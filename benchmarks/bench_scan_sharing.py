"""Shared work between scan points: production versus the same solver without it.

Each baseline switches off one feature of the current code, so that both variants
contain the same physics:

  workers   identical microwave settings kept on one CPU worker / contiguous chunks
  grouped   states of a velocity group rotated together / one point at a time (CPU)
  gpu_time  eight timesteps of microwave eigensystems per GPU batch / one
  gpu_group states of a velocity group rotated together / one point at a time (GPU)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from bench_dense_investigation import patched
from bench_velocity_scan import make_simulator
from common import build_spa2_setup, make_payload, write_results
from paired import compare_paired, format_report
from velocity_prototypes import clone, replace


def ungrouped_cpu():
    import state_prep.simulator as module
    source = Path(module.__file__).read_text(encoding='utf-8')
    start = source.index('                # Points of one group differ only in timestep')
    end = source.index('            # Rotate back out', start)
    source = source[:start] + '''                for b in members:
                    tmp2 = psis_slow[b] @ V_rot.conj()
                    tmp2 *= np.exp(-1j * D_rot * (dt * velocity_scales[b]))[None, :]
                    psis_slow[b] = tmp2 @ V_rot.T

''' + source[end:]
    source = replace(source, '            if members_of is not None:\n', '            if False:\n')
    result = clone(module, 'ungrouped', source)
    result.MicrowaveScanResult = module.MicrowaveScanResult
    return result.Simulator


def ungrouped_gpu():
    import state_prep_gpu.simulator as module
    source = Path(module.__file__).read_text(encoding='utf-8')
    source = replace(source, 'if bool((counts == counts[0]).all()):', 'if False:')
    return clone(module, 'ungrouped', source).simulate_batched_scalar_microwaves_shared_slow


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--phases', nargs='+', default=['workers', 'grouped', 'gpu_time', 'gpu_group'])
    parser.add_argument('--shapes', nargs='+', default=['200:5:9'], help='steps:detunings:velocities')
    parser.add_argument('--workers', nargs='+', type=int, default=[4])
    parser.add_argument('--blocks', choices=['auto', 'off'], default='auto')
    parser.add_argument('--repeat', type=int, default=5)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('choose a fresh output file')

    import state_prep.simulator as cpu
    from state_prep import Simulator
    setup = build_spa2_setup()
    speed = float(setup['trajectory'].Vini[2])
    simulator = make_simulator(setup, speed)
    blocks = 'auto' if args.blocks == 'auto' else False
    slow = '_time_evolve_mu_batched_shared_slow'
    rows = []

    def record(phase, variants, sync=None, **context):
        def error(a, b):
            return float(abs(abs(a)**2 - abs(b)**2).max())
        pair = compare_paired(variants, warmup=1, repeat=args.repeat, sync=sync, check=error, tolerance=1e-7)
        print(phase, context, '\n' + format_report(pair), flush=True)
        if not all(comparison.agrees for comparison in pair.comparisons):
            raise RuntimeError('Populations changed')
        rows.extend(dict(row, phase=phase, **context) for row in pair.rows())
        write_results(make_payload(benchmark='scan_sharing', config=vars(args), results=rows),
                      output=str(args.output), csv_path=None)

    for shape in args.shapes:
        steps, points, n_velocities = map(int, shape.split(':'))
        # Velocities vary fastest within a detuning in the usual nested loops; here
        # detunings vary fastest, the order that contiguous chunks handle worst.
        detunings = np.tile(np.linspace(-2e6, 2e6, points), n_velocities)[:, None] * np.ones((1, 2))
        velocities = np.repeat(np.linspace(150., 230., n_velocities), points)
        power = np.ones_like(detunings)
        context = dict(steps=steps, points=points, velocities=n_velocities, blocks=args.blocks)

        def scan(**extra):
            return simulator.run_microwave_scan(
                detunings_hz=detunings, intensity_prefactors=power, forward_velocities=velocities,
                N_steps=steps, progress=False, block_eigh=blocks, **extra).psis_final

        if 'workers' in args.phases:
            split = cpu._split_for_workers
            for workers in args.workers:
                def contiguous():
                    with patched(cpu, '_split_for_workers', lambda n, jobs, parameters=None: split(n, jobs)):
                        return scan(workers=workers)
                record('workers', dict(contiguous=contiguous, together=lambda: scan(workers=workers)),
                       workers=workers, **context)
        if 'grouped' in args.phases:
            baseline = ungrouped_cpu()
            helper = baseline.__dict__[slow].__globals__['_propagate_in_blocks']
            def one_at_a_time():
                with patched(Simulator, slow, getattr(baseline, slow)), patched(cpu, '_propagate_in_blocks', helper):
                    return scan()
            record('grouped', dict(one_at_a_time=one_at_a_time, grouped=scan), **context)
        if any(phase.startswith('gpu') for phase in args.phases):
            import state_prep_gpu.simulator as gpu
            from bench_gpu_spa2 import make_torch_runner
            def runner(function=None, **extra):
                options = dict(n_steps=steps, detunings=detunings, intensity_prefactors=power,
                               forward_velocities=velocities, block_eigh=blocks, **extra)
                if function is None:
                    return make_torch_runner(setup, **options)
                with patched(gpu, 'simulate_batched_scalar_microwaves_shared_slow', function):
                    return make_torch_runner(setup, **options)
            current, sync = runner()
            if 'gpu_time' in args.phases:
                single, _ = runner(rotating_eigh_chunk_size=1)
                record('gpu_time', dict(one_step=lambda: single().psi_final, eight_steps=lambda: current().psi_final),
                       sync, **context)
            if 'gpu_group' in args.phases:
                separate, _ = runner(ungrouped_gpu())
                record('gpu_group', dict(one_at_a_time=lambda: separate().psi_final,
                                         grouped=lambda: current().psi_final), sync, **context)


if __name__ == '__main__':
    main()
