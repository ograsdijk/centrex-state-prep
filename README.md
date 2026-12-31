# centrex-state-prep

Simulates coherent molecular state preparation and time evolution for the
CeNTREX TlF experiment. Selected TlF quantum states are propagated along a
straight-line molecular-beam trajectory through electric, magnetic and
optionally microwave fields.

Two packages live here:

- `state_prep` — the CPU simulation engine. This is the reference implementation
  and what the example notebooks use.
- `state_prep_gpu` — an optional flat, array-based PyTorch path for large batched
  scans. See `src/state_prep_gpu/README.md`.

## Getting started

```bash
pip install centrex-state-prep
```

This needs Python 3.11 or newer and includes the Rust backend for fast scans.

To work on the code or run the examples, use a source checkout. The project uses
[uv](https://docs.astral.sh/uv/), and building it needs a [Rust compiler](https://rustup.rs):

```bash
git clone https://github.com/ograsdijk/centrex-state-prep.git
cd centrex-state-prep
uv sync --extra examples   # create .venv, build the package and install everything
```

That installs `centrex_tlf`, which supplies the TlF Hamiltonians and state
machinery, along with the rest of the dependencies.

To run the notebooks:

```bash
uv run --with jupyterlab jupyter lab
```

The examples under `examples/` are the best place to start. `examples/SPA`
covers state preparation by adiabatic passage, `examples/SPB` and
`examples/SPB_high_field` each hold one SPB example (low and high electric field), and
`examples/batched_mu_scan_cpu.py` is a short end-to-end script.
`examples/SPA/SPA1 and SPA2 with background fields and RC leakage.ipynb` shows how to
set up several background fields, including RC tones with their own carriers, how far
the J basis has to go, and how to plot the populations along the path.

## A minimal simulation

```python
import numpy as np
import state_prep as sp

trajectory = sp.Trajectory(
    Rini=np.array([0.0, 0.0, 0.0]),
    Vini=np.array([0.0, 0.0, 184.0]),
    zfin=0.3,
)
electric_field = sp.ElectricField(E_R=lambda R: np.array([0.0, 0.0, 1e4]))
magnetic_field = sp.MagneticField(B_R=lambda R: np.array([0.0, 0.0, 1e-4]))

hamiltonian = sp.SlowHamiltonian(
    Js=[0, 1, 2, 3],
    trajectory=trajectory,
    electric_field=electric_field,
    magnetic_field=magnetic_field,
)

simulator = sp.Simulator(
    trajectory, electric_field, magnetic_field,
    [sp.J1_triplet_0], hamiltonian, None,
)
result = simulator.run(N_steps=10_000)
```

## Parameter scans

Forward-velocity scans can share the same spatial samples and eigensolves:

```python
velocities = np.linspace(140.0, 240.0, 25)  # m/s
result = simulator.run_microwave_scan(
    detunings_hz=np.zeros((1, len(simulator.microwave_fields))),
    intensity_prefactors=np.ones((1, len(simulator.microwave_fields))),
    forward_velocities=velocities,
    N_steps=10000,
)
```

A single microwave parameter row broadcasts over the velocities. With multiple
rows, each velocity pairs with its corresponding detuning/power row; use
`np.repeat`/`np.tile` to form a Cartesian grid. Uniform sampling fixes spatial
step size, with each point's timestep scaled by reference forward speed divided
by its speed. The whole velocity vector scales to preserve the reference path's
transverse slope. This models speed variation along one path, not a change in
beam angle. `result.t_array` uses reference-trajectory time;
`result.times_per_point` has shape `(B, T)` and contains physical times.

Frozen microwave eigensolves are reused for identical detuning/power rows.
The CPU's optional multitone path still shares slow eigensolves, but evaluates
beat phases at each velocity's elapsed time and solves each point separately.
No speed-dependent detuning or Doppler correction is added automatically.
With `workers>1`, points with identical detuning/power rows are kept on one worker
so that they share eigensolves. Each worker still repeats the slow eigensolves.

The CPU/GPU launcher also accepts an optional `forward_velocities` array `(B,)`
in its `--parameters` NPZ file, alongside `(B,M)` detunings and intensity
prefactors. The merged output retains the speeds, `reference_forward_velocity`,
and `reference_t_array`; multiply that time array by reference speed / speed
to recover physical times. Checkpoints include the velocity array in their
fingerprint. Distinct carriers on the same manifold, including an RC J12
background, select the GPU multitone path automatically. It preserves beat
phases and per-velocity times, using bounded time/scan tiles and dense solves.
The setup must support fixed polarization matrices with scalar spatial envelopes;
the launcher validates this factorization before evolving the states.
For multitone GPU scans, `--gpu-time-chunk` (default 8) and
`--gpu-max-eigh-matrices` (default 256) control time batching and solver workspace.
Larger settings may improve speed at higher memory cost; they are included in
checkpoint fingerprints. Measurements are in [RC_PERFORMANCE.md](https://github.com/ograsdijk/centrex-state-prep/blob/main/RC_PERFORMANCE.md).

For CPU multitone scans using `propagator="magnus"`, oscillatory integrals are
reused across power points with identical detunings, velocities and beat
frequencies. This changes neither the integrator nor its timestep requirement.
The default `propagator="frozen"` remains unchanged. The GPU multitone path
uses frozen propagation at the supplied sample times unless `propagator` is
`"beat_averaged"` or `"beat_averaged_6"`; changing integrators or
step counts still requires an accuracy comparison for the intended scan.

For scans where the trajectory, fields and slow Hamiltonian are shared across
scan points and only the microwave parameters vary, use
`Simulator.run_microwave_scan` rather than looping over `run`. It reuses a
single slow-Hamiltonian diagonalisation across the whole batch and is
substantially faster.

```python
detunings, prefactors = sp.scan_grid(
    n_fields=2,
    detunings_hz=np.linspace(-2e6, 1e6, 25),
)
result = simulator.run_microwave_scan(
    detunings_hz=detunings,
    intensity_prefactors=prefactors,
    N_steps=10_000,
    monitor_states=[...],
)
```

`workers > 1` spreads the batch across processes and is worth using for
production-sized scans; see the `run_microwave_scan` docstring for when it helps
and when it does not.

### Rust backend

`backend="rust"` runs the same scan in compiled code on threads instead of processes:

```python
result = simulator.run_microwave_scan(..., backend="rust")
```

Milliseconds per timestep for the whole scan, on a Ryzen 7 9800X3D (8 cores), measured
with `benchmarks/bench_rust_backend.py` after a warmup:

| Scan | Points | 8 Python workers | 8 Rust threads | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Aligned fields | 100 | 1.487 ± 0.090 | 0.085 ± 0.006 | 17.5x |
| Aligned cascade | 100 | 1.886 ± 0.271 | 0.146 ± 0.023 | 12.9x |
| Transverse B | 100 | 2.414 ± 0.098 | 0.256 ± 0.016 | 9.4x |
| Aligned, 12 settings x 9 velocities | 108 | 1.440 ± 0.099 | 0.091 ± 0.008 | 15.9x |
| Cascade, 12 x 9 | 108 | 1.672 ± 0.190 | 0.167 ± 0.024 | 10.0x |
| Transverse B, 12 x 9 | 108 | 1.907 ± 0.200 | 0.258 ± 0.037 | 7.4x |
| RC leakage example | 132 | 14.116 ± 0.524 | 1.251 ± 0.054 | 11.3x |

It takes the same steps as Python, but applies each step's exponential to the states as a
series instead of solving an eigenproblem per point. The series is summed to rounding, so
final states agree with Python to about 1e-8. It needs more terms for longer steps: time per
step falls as `N_steps` grows. Python stays the default.

`pip install` and `uv sync` include it. After changing the code in `native/`, rebuild it with:

```bash
uv run python scripts/build_native.py
```

Magnus, `block_eigh=False`, `eig_backend="numpy"` and customized Hamiltonians run in Python
with a `RustBackendWarning`. Set the number of threads with `threads`, not `workers`.

`Simulator.run()` and `run_microwave_scan()` automatically detect exact
Hamiltonian blocks and diagonalize them independently when the detected split
is substantial. Scans solve equal-size blocks stacked across scan points and
skip blocks that hold no population. Detection includes the active field and microwave couplings
across the sampled trajectory, so transverse terms or differently oriented
microwaves can merge blocks. In scans, J manifolds that no microwave field drives
are also left out of the per-point solves, whatever the field directions. Use
`block_eigh=False` to force dense eigensolves.

Microwave couplings that the DC field creates outside a tone's own pair of J
manifolds rotate at the carrier and are dropped. Results from before 2026-12-30
include them; see `PERFORMANCE_BENCHMARK_RESULTS.md` for the size of the error.

Runs and scans with beating tones raise `UnresolvedBeatWarning` when `N_steps` is too small
for the frozen propagator to follow the beat.

For such scans, `run_microwave_scan(..., propagator="beat_averaged")` integrates the beat over
each step instead of freezing it at the midpoint. It needs fewer steps for the same accuracy, at
the same cost per step:

- It works with `backend="python"` and `"rust"`, and as `propagator="beat_averaged"` in
  `state_prep_gpu.simulate_batched_multitone_shared_slow`. `Simulator.run` does not have it.
- The default stays `"frozen"`. Without beating tones both give identical results.
- The saving depends on the setup: 2.4-6x in the RC cases tested. Start with about a third of the
  steps and check convergence; there is no warning for too few steps.
- `propagator="beat_averaged_6"` integrates the beat to sixth order. A step costs 10-20% more, and
  the AP2 scan of the SPA paper had about 20 times smaller errors at 30,431 steps.
- Steps still have to line up with polarization switches.
- It requires `time_sampling="mid"` (the default) if tones beat.

`run_microwave_scan(..., coupling_tolerance=1e-8)` is an opt-in approximation
that restricts each scan point's eigensolve to the slow eigenstates the
microwaves couple appreciably. The slow Hamiltonian is still solved in the full
basis, so it is not a basis truncation. Undriven J manifolds are already left out
by default, so it adds little on single-tone scans; it helps most with an RC tone
of mixed polarization on the multitone path.
Check a new setup against the default
(`None`) first; see the docstring and `PERFORMANCE_BENCHMARK_RESULTS.md`.

`real_eigh=True`, the default, solves real matrices with the faster real
eigensolver when the Hamiltonian is exactly real: all fields in the x-z plane, all
in the y-z plane, or circular light. Other setups, and scans with beating tones,
use the complex solver automatically. Use `real_eigh=False` to always do so.

If the x-y parts of all fields point along one other direction, for example a tilted
magnetic field with the other fields along z, scans rotate the axes about z for the solve
and rotate the results back.

For a cascade using distinct microwave carriers, list fields in low-to-high
rotational order (for example J = 0 -> 1, then J = 1 -> 2). The rotating-frame
shift for an upper rung includes the carrier and detuning of every rung below it.
Fields sharing a carrier define one rotating-frame rung. Distinct carriers on the
same J transition, such as an RC tone next to SPA2, beat with each other: pass
`allow_multitone_same_manifold=True` to `run` or `run_microwave_scan` to include them.
Carriers more than 1 mHz apart count as distinct.

## Microwave polarization

The polarization `p` is in the same axes as the DC fields, and the microwave field is
`Re(p E exp(-i omega t))`:

- `(1, i, 0)` raises mF by one when J goes up, `(1, -i, 0)` lowers it.
- A wave travelling along `k` has the phase `exp(+i k . R)`. Only a `p` that depends on
  position in this way is affected by the choice.
- `centrex_tlf` writes the field as `exp(+i omega t)`. Take the complex conjugate of a circular
  polarization when moving it between the packages. Linear polarizations are the same in both.

Up to version 0.3.0 the x component of the microwave field had the wrong sign relative to y, z
and the DC fields. Polarizations along x, y or z alone and circular light in the x-y plane were
not affected. Tilted linear polarizations acted as their mirror image: `(1, 1, 0)` as
`(-1, 1, 0)`. Results with tilted RC tones or backgrounds from before are therefore different.

## Field component along a microwave beam

A beam polarized along z gets weaker towards its edges, so it also has a field component
along its direction of travel. For the 1 inch SPA beams this is 8% (SPA2) and 17% (SPA1)
of the main field one sigma from the centre, and it drives mF changes of 1.
`BeamPolarization` includes it:

```python
polarization_spa1 = sp.BeamPolarization([0, 0, 1], k_vec=[1, 0, 0])  # horizontal horn
polarization_spa2 = sp.BeamPolarization([0, 0, 1], k_vec=[0, 1, 0])  # vertical horn
```

Give the intensity profile the same `k`. Both vectors are in lab axes; for setups in the
SPB axes pass `lab_to_solver=sp.SPB_AXES`. The older `Polarization` is unchanged. It assumes
the SPB axes, so for SPA setups in lab axes its component is zero on the beam axis.

It works in `run`, CPU scans and the GPU launcher. A small CPU scan took 2.3 times longer with
it, see [PERFORMANCE_BENCHMARK_RESULTS.md](https://github.com/ograsdijk/centrex-state-prep/blob/main/PERFORMANCE_BENCHMARK_RESULTS.md). The size assumes
an ideal Gaussian beam at its focus.

## Starting states

Each requested initial state is replaced by the eigenstate closest to it at the
start of the path. A transverse magnetic field mixes the J = 0 triplet, and then two
named states can pick the same eigenstate; this raises `RepeatedInitialStateWarning`.
To average over a set of levels, pass the eigenstates themselves:

```python
_, V = np.linalg.eigh(hamiltonian.H_R(trajectory.Rini))
initial_states = [sp.utils.vector_to_state(V[:, i], hamiltonian.QN) for i in range(4)]
```

## Benchmarks

`benchmarks/` holds parameterised benchmark scripts that emit JSON and CSV.
`benchmarks/paired.py` runs before/after comparisons interleaved with repeats
and reports whether a difference is statistically resolvable — use it rather
than single timing pairs, since the effects here are often the same size as
run-to-run noise.

## Further reading

- `AGENTS.md` — architecture, units and numerical conventions, and the
  self-check list before changing anything.
- `IMPROVEMENTS.md` — measured performance findings and the open backlog.
- `PERFORMANCE_BENCHMARK_RESULTS.md` — recorded benchmark numbers with the
  environment they were taken in.
- `PERFORMANCE_QUICKSTART.md` — local performance updates and resumable CPU/GPU
  concurrent scans, with parameter and setup-file instructions.

## Credits

Based on the original [centrex-state-prep](https://github.com/otimgren/centrex-state-prep) by Oskari Timgren.
