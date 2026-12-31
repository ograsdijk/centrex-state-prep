# AGENTS.md — centrex-state-prep

Guidance for AI coding agents working in this repository. Human-readable too.

## What this repo is

`centrex-state-prep` simulates coherent molecular **state preparation** and time
evolution for the CeNTREX TlF experiment. It propagates selected TlF quantum
states along a straight-line molecular-beam trajectory through electric,
magnetic, and (optionally) microwave fields.

Physics is done by repeated eigendecomposition: at each timestep build
`H(t)`, diagonalize, apply phases in the instantaneous eigenbasis, then
reorder eigenvectors by overlap so adiabatic state labels stay consistent.

Two packages, deliberately different in style:

| Package | Style | Purpose |
| --- | --- | --- |
| `src/state_prep` | OOP, nested objects, callables on instances | Original CPU engine. The reference implementation. |
| `src/state_prep_gpu` | Flat, functional, array-in/array-out | PyTorch batched path for large scans. Optional dependency. |

## Environment & commands

Python **3.11**, `uv`-managed, `src/` layout, venv at `.venv/`. Platform is
Windows; shell examples below are PowerShell.

```powershell
uv sync                                   # install everything and build native/, needs cargo
.\.venv\Scripts\python.exe scripts\build_native.py   # rebuild after changing native/
.\.venv\Scripts\python.exe <script.py>    # run anything in the venv
```

Releases: `.github/workflows/release.yml` builds and checks the packages with
`scripts/check_install.py`. Only a pushed tag `v<version>` publishes to PyPI. Add user-visible
changes to `CHANGELOG.md`.

GPU support is optional. Install a PyTorch build appropriate for the system's
CUDA setup (see `src/state_prep_gpu/README.md`).

**There is a test suite; there is still no linter/formatter config.** Do not
invent `ruff`/`black` invocations.

```bash
.\.venv\Scripts\python.exe -m pytest        # 821 tests with a CUDA GPU; run files in parallel
```

The suite covers scan agreement (shared-slow versus repeated `run()`), the
rotating-frame construction, and the public API. `tests/test_gpu.py` skips
without PyTorch. Tolerances live in `tests/conftest.py` and are named rather than
inlined, because they cannot be a single number — see the comment there.

Further verification, for anything the suite does not cover:

- running the example scripts (`examples/batched_mu_scan_cpu.py`,
  `src/state_prep_gpu/example_smoke.py`,
  `src/state_prep_gpu/example_compare_cpu.py`),
- running benchmarks in `benchmarks/`,
- comparing against the notebooks in `examples/`.

Note what the suite deliberately does *not* prove: it checks internal
consistency, so a change to the underlying `centrex_tlf` Hamiltonian would move
every result together and leave all tests passing. For dependency bumps, capture
reference outputs before and compare after.

### Benchmarks

Every benchmark is parameterised and writes JSON with `benchmark`,
`generated_at`, `environment`, `config`, `results`; `--csv` additionally writes
flattened rows.

```powershell
.\.venv\Scripts\python.exe benchmarks\bench_storage_modes.py --n-steps 500 --output results\storage.json --csv
.\.venv\Scripts\python.exe benchmarks\bench_microwave_scan.py --n-steps 500 --batch 5 --compare-naive --output results\microwave.json --csv
.\.venv\Scripts\python.exe benchmarks\bench_gpu_spa2.py --n-steps 1000 --batch-sweep 5 25 --cpu --gpu --output results\gpu_spa2.json --csv
.\.venv\Scripts\python.exe benchmarks\bench_gpu_kernels.py --batch 32 --n 32 --output results\gpu_kernels.json --csv
.\.venv\Scripts\python.exe benchmarks\bench_convergence.py --multitone --n-steps 10000 20000 40000
.\.venv\Scripts\python.exe benchmarks\bench_parallel_backends.py --n-steps 4000 --batch 25
.\.venv\Scripts\python.exe benchmarks\bench_serial_fraction.py --n-steps 1500 --batch 25
.\.venv\Scripts\python.exe benchmarks\bench_eig_backends.py
.\.venv\Scripts\python.exe benchmarks\paired.py --self-test
```

- `bench_convergence.py` — timestep convergence over a detuning × coupling grid,
  reporting the worst cell. Convergence varies non-monotonically in both axes,
  so a single parameter point certifies nothing.
- `bench_parallel_backends.py` — serial, loky and threaded variants end to end.
- `bench_serial_fraction.py` — separates shared per-timestep work from
  per-scan-point work and reports the Amdahl ceiling that implies.
- `bench_eig_backends.py` — eigensolver × BLAS threads × parallelism grid.
- `bench_trotter_conditioning.py` — exact versus split-step propagator.
- `bench_coupling_tolerance.py` — full per-point solves versus
  `coupling_tolerance`, on SPA2 and the cascade, aligned and non-collinear.
- `bench_scan_sharing.py` — grouping of identical microwave settings on CPU and GPU,
  and batched GPU timesteps, each against the same code without it.
- `paired.py` — the before/after runner. Use it rather than timing pairs.

Every benchmark writes JSON with `benchmark`, `generated_at`, `environment`,
`config`, `results`; `--csv` additionally writes flattened rows. Shared setup
(SPA2 fields, Hamiltonian, microwaves, monitor states) lives in
`benchmarks/common.py` — reuse it rather than rebuilding a setup.

## Module map (`src/state_prep`)

- `trajectory.py` — `Trajectory(Rini, Vini, zfin)` with `R_t(t)` and `get_T()`.
- `core.py` — `StaticField`: arithmetic, `plot()` and trajectory sampling shared by the
  field wrappers.
- `electric_fields.py` — `ElectricField` wrapping a callable `E_R(R)`; supports
  `+ - * neg`, `get_E_t_func(R_t)`, `plot()`. Also analytic fields
  (`linear_E_field`, `E_field_lens`, `E_field_ring`), CSV loaders
  (`Ez_from_csv`), and SPB pickle loaders (`E_SPB_from_pickle`).
- `magnetic_fields.py` — `MagneticField`, same shape as above with `B_R`.
- `hamiltonians.py` — `SlowHamiltonian(Js, trajectory, electric_field,
  magnetic_field)` builds the TlF hyperfine + Stark + Zeeman Hamiltonian via
  `centrex_tlf`; exposes `QN`, `H_R`, `get_H_t_func()`.
- `microwaves.py` — `Polarization`, `BeamPolarization` (includes the field component along
  the beam, in lab axes), `MicrowaveField(Jg, Je, intensity,
  polarization, muW_freq, QN, background_field=False)`; coupling-matrix
  generation (`H_list`, from the Stark matrices of `centrex_tlf`), rotating-frame shift matrix `D`, `calculate_rabi_rate`,
  `calculate_microwave_power`, and setters `set_frequency/set_position/set_power`.
- `intensity_profiles.py` — `GaussianBeam`, `BesselGaussianBeam`,
  `MeasuredBeam`, `BackgroundField`, all implementing `I_R(R)` / `E_R(R)`.
- `field_rotation.py` — rotates the axes about z when that makes the Hamiltonian real. Used by
  both scan backends, off with `real_eigh=False`.
- `rust_backend.py` — prepares the inputs of `backend="rust"` and calls the extension
  `state_prep._native`. `field_sampling.py` evaluates the built-in beams on arrays for it.
  The Rust sources are in `native/` (`rust/` holds old untracked spikes).
- `simulator.py` — the engine (~3.9k lines). `Simulator`, `SimulationResult`,
  `MicrowaveScanResult`, and `limit_blas_threads`. See below.
- `scans.py` — `scan_grid` builds the `(B, M)` detuning and prefactor arrays,
  including the case where a physically fixed source stays at zero detuning
  while the scanned fields move. `SCAN_STORAGE_DEFAULTS` carries the final-only
  storage settings for scans built on repeated `run()` calls.
- `__init__.py` — the public API. Import from `state_prep` directly
  (`import state_prep as sp`) rather than reaching into submodules.
- `utils.py` — `reorder_evecs`, `find_max_overlap_idx`, `vector_to_state`,
  `calculate_transition_frequency`. `matrix_to_states`, `eigenstate_quantum_numbers` and the
  matching inside `reorder_evecs` come from `centrex_tlf`.
- `plotters.py` — `CouplingPlotter` for microwave matrix elements between
  tracked state pairs.
- `approximate_states.py` — convenient approximate uncoupled TlF states for
  J = 0, 1, 2.
- `electric_fields/` — packaged CSV + pickle field profiles (package data).

### Typical flow

1. `Trajectory(Rini, Vini, zfin)`
2. `ElectricField(E_R=...)`, `MagneticField(B_R=...)`
3. `SlowHamiltonian(Js=[0,1,2,3], trajectory=..., electric_field=..., magnetic_field=...)`
4. optional `MicrowaveField(...)` list
5. `Simulator(trajectory, electric_field, magnetic_field, initial_states_approx, hamiltonian, microwave_fields)`
6. `sim.run(...)` → `SimulationResult`, or `sim.run_microwave_scan(...)` → `MicrowaveScanResult`

`examples/batched_mu_scan_cpu.py` is the shortest end-to-end example; the
notebooks under `examples/SPA`, `examples/SPB`, `examples/SPB_high_field` show
complete workflows.

### Several carriers on one J transition

`run`, `run_microwave_scan` and the GPU route all include the beat between carriers.
`run` and the scan need `allow_multitone_same_manifold=True`. Compare carriers with
`microwaves.same_carrier`, never `np.isclose`: its default tolerance is 267 kHz at
26.7 GHz. Compare populations in field-dressed levels; those of bare J states depend on
the rotating frame while a DC field is on (`tests/test_several_carriers.py`).

### Polarization axes

`Polarization` takes `p_R_main` in the SPB axes (z along lab X) when it calculates the
component along the beam, but `k_vec` and positions in lab axes. SPA setups give both in lab
axes and get zero on the beam axis. Do not change that default: SPB examples rely on it. Use
`BeamPolarization` for new work (`tests/test_beam_polarization.py`). In the experiment the
SPA1 horn is horizontal (k along x) and the SPA2 horn vertical (k along y).

### Starting states

`init_state_vecs` replaces each requested state with the closest eigenstate at the start,
independently for each state. In a transverse B field (Earth's field) two J = 0 triplet
states can pick the same one, which `RepeatedInitialStateWarning` reports. For averages over
a manifold pass its eigenstates (`utils.vector_to_state(V[:, i], QN)`).

### `Simulator.run(...)` storage flags

`N_steps`, `store_every`, `store_psis`, `store_energies`, `store_probabilities`,
`store_final_probabilities`, `monitor_states`, `store_monitor_probabilities`,
`store_final_monitor_probabilities`, `eig_backend` (`"zheevd"` default, or
`"numpy"`), `blas_threads` (default `1`).

`blas_threads` pins BLAS for the duration of the evolution loop. The
Hamiltonians are small enough that OpenBLAS's internal threading is overhead
rather than speedup, and the limit is scoped and restored on exit so it does not
affect the rest of a session. It does not change results at all. Pass `None` to
leave BLAS configuration alone.

Storage mode dominates memory and a large share of runtime. For scans, prefer
final-only or monitor-only storage; benchmark numbers are in
`PERFORMANCE_BENCHMARK_RESULTS.md`.

`monitor_states` are mapped to the nearest eigenstate at t=0 (max overlap with
`V_ini`) and then tracked adiabatically — they are *not* fixed basis states.

### Microwave polarization convention

The microwave field is `Re(p E exp(-i omega t))` in the axes of the DC fields. `H_list` holds
the x, y and z couplings of a true vector; the upper triangle (lower J on the left) gets
`conj(p)` and the lower triangle `p`. That is `get_H_t_func`, for bare J states. Between
states mixed by the DC field the solvers need the part that oscillates as `exp(+i omega t)`,
`get_resonant_t_func`, with `conj(p)` in both triangles; the GPU matrices hold that part.
The convention is written out in `MicrowaveField`,
`state_prep_gpu/microwave_factors.py`, `rust_backend.build_terms` and the plotter, so change them
together. `tests/test_microwave_vector.py` checks it against angular momentum operators, the
Stark Hamiltonian and Maxwell's equations. The dipole elements of `centrex_tlf` count y with
the opposite sign, see `MicrowaveField._matrix_element`.

### Rust backend

`run_microwave_scan(..., backend="rust")` runs the time loop in `native/src`:

- `lib.rs` checks the inputs and handles chunks of timesteps, `frame.rs` does the work shared
  by all points, `propagate.rs` the work per point, `eigen.rs` the eigensolvers of the slow
  Hamiltonian, `simd.rs` the vector types and `problem.rs` and `matrix.rs` the data.
- Per point there is no eigensolve: `Series` applies `exp(-i H dt)` to the states with a
  Chebyshev series, summed until terms are below 1e-13. `use_lanes` picks between vectors of
  eight points and of eight states. One generic function does both, on every instruction set;
  the extension's `lanes` and `cpu` arguments force a choice and are only for tests.
- Amplitudes are stored by tracked label, sorted by `J` (`Order`), so blocks stay in place
  when levels cross.
- A change to the physics of the Python loops must be made there too.
  `tests/test_rust_backend.py` compares the two and skips without the extension, so rebuild
  with `scripts/build_native.py` after editing `native/`, with no Python process using it.
- `build_terms` recognizes customized Hamiltonians by their functions (`standard_field_source`)
  and falls back to Python with a warning. Comparing values at a few times is only a safeguard:
  it misses changes that act in between.
- Results depend on the number of threads only by rounding (about 1e-11). Times of closest approach in `label_gaps`
  can differ from Python where a gap is flat to rounding.
- `zheevd` and `dsyevd` come from `scipy.linalg.cython_lapack`. AVX2 or AVX-512 is chosen at
  run time.

### `Simulator.run_microwave_scan(...)`

Keyword-only. Reuses one shared slow-Hamiltonian diagonalization across all scan
points, varying only microwave parameters. This is the fast path — use it
instead of looping `run()` whenever `H_slow(t)` is identical across points.

- `detunings_hz` and `intensity_prefactors` must have identical shapes:
  `(B, M)` for batch `B` and `M` microwave fields; 1D/scalar forms are broadcast.
- Couplings scale as `sqrt(intensity_prefactors)` — the prefactor is an
  *intensity/power* ratio, not an amplitude ratio.
- `workers > 1` (or `-1`) chunks the batch across loky processes; each chunk
  repeats the shared slow diagonalization, but concurrently, so that duplication
  costs CPU rather than wall time. This is a substantial win at production scan
  sizes and produces bitwise identical output. It loses badly on short scans,
  where process startup dominates, and there is no automatic size-based
  fallback, so keep `workers=1` there. `workers=1` never enters the loky path at
  all.
- Microwave couplings within one J manifold, or between manifolds a tone does not
  drive, are dropped (`_Drive.coupling`; `field_couplings` in `_frame.py` on the GPU;
  `frame.rs`). The DC field creates them, but they rotate at the carrier.
  `tests/test_same_manifold_couplings.py` guards this by describing one tone in two
  rotating frames. The elements that are kept use the complete eigenvectors.
- States stay in the slow eigenbasis between steps. The change of basis (`_basis_change`,
  `basis_change`, `within_manifolds`) keeps only elements within one J manifold: links to
  other J rotate at the carrier too, and applied once per step they would act as a false
  resonant drive wherever the DC field changes. Never go back to the bare basis within the
  loop, as `psi @ V.T` and then `@ V_next.conj()` puts them back.
  `tests/test_dressed_couplings.py` compares both points with exact results.
- `block_eigh=True` also keeps J manifolds without microwave coupling out of the
  per-point solves. That is exact and works for any DC field direction.
- Velocity scans keep points with identical microwave settings on one worker
  (`_split_for_workers`) and rotate their states together.
- `UnresolvedBeatWarning`: the beat between tones advances more than 2 rad per
  timestep, so the frozen propagator cannot follow it. Raise `N_steps`, or use
  `propagator="beat_averaged"`.
- `propagator="beat_averaged"` (opt-in; Python and Rust scans, GPU multitone path): fourth-order
  Magnus step in the beat phase, one exponential per step. `"beat_averaged_6"` is the
  sixth-order version. The same formulas are written more than once and have to stay equal:
  `_beat_moments` and `_beat_averaged_hamiltonian` (which the GPU path also calls) in
  `simulator.py`, `beat_moments` and `Average` in `native/src/propagate.rs`, and
  `_beat_moments` in `state_prep_gpu/multitone.py`. `tests/test_beat_averaged.py` compares them.
- `coupling_tolerance` (default `None`, off) restricts each per-point
  rotating-frame solve to the slow eigenstates the microwaves couple
  appreciably: a coupling is dropped when `|C_ij| <= tol * |d_i - d_j|` for
  every scan point, and states left uncoupled only acquire a phase. The slow
  solve stays full size, so this is not a basis truncation. It is approximate
  (unlike `block_eigh`), works with non-collinear fields, does not
  support `propagator="magnus"`, and also covers the multitone path, where it is the
  only way to split the solve once a mixed-polarization tone merges the exact
  blocks. With
  `workers > 1` results agree with serial to the tolerance, not bitwise.
  Measure with `benchmarks/bench_coupling_tolerance.py`.
- `real_eigh` (default `True`) uses real eigensolves when every term is exactly
  real, either as given or after a phase `i**mF` per basis state
  (`_find_real_phases`). The phase is carried by the slow eigenvectors, so states
  and results stay in the original basis. Each timestep is checked for exact
  zeros, with no tolerance. Single-tone frozen scans only. Compare solvers through
  states or populations in one shared `V_fin`, not labelled probabilities: pairs
  within about 0.1 Hz rotate freely.
- Multiple tones shifting the same excited-J manifold are rejected unless
  `allow_multitone_same_manifold=True`, which keeps the first field as the
  rotating-frame reference and applies a beat phase to the rest.

## Module map (`src/state_prep_gpu`)

Flat and array-based on purpose — it does *not* consume `state_prep` objects.

- `slow_hamiltonian.py` — `terms_from_centrex_tlf`, `BatchedSlowHamiltonianTerms`,
  `slow_hamiltonian_batch(terms, E, B)`.
- `simulator.py` — `simulate_batched(...)` plus dense-microwave,
  scalar-envelope, compact-microwave, and shared-slow scan variants.
- `multitone.py` — shared-slow scan with several carriers on one J manifold.
- `_frame.py` — J manifold assignment of slow eigenvectors, which states are driven, and the
  couplings and change of basis between dressed states. `simulate_batched` gets its fields
  already summed (`H_mu_t`) and so leaves out the coupling through J admixtures.
- `_blocks.py` — exact block detection and block eigensolves.
- `_reorder.py` — batched eigenvector reordering on GPU.
- `_torch.py` — lazy PyTorch import. PyTorch is never imported at package
  import time; simulation entry points raise an actionable error if it is
  missing.
- `example_smoke.py`, `example_compare_cpu.py`, `benchmark_compare.py`,
  `benchmark_spa2_real.py` — runnable checks.

Inputs you must precompute: slow-Hamiltonian terms (`Hff`, `HSx/y/z`,
`HZx/y/z`), field time series `E_t`, `B_t` with shape `(T, B, 3)`, and optionally
`H_mu_t` with shape `(T-1, B, n, n)` plus a `D_mu` shift.

Keep `state_prep_gpu` importable without PyTorch. Any change that imports
`torch` at module scope is a bug.

## Units & numerical conventions

These are domain-specific and easy to break. Follow them exactly.

- Time `t_array` in **seconds**; plots usually show µs (`t_array / 1e-6`).
- Positions in **meters**; plots sometimes show cm (`z_array / 1e-2`).
- `SimulationResult.energies` are **angular** frequencies — displayed as
  `energies / (2*np.pi)` in Hz.
- Detunings passed to scans are in **Hz** (converted internally).
- Fields expose both XYZ and an internal `r` basis via the conversion matrix
  `R_to_r`; keep the `get_*_R` / `get_*_r` distinction straight.
- Eigenvector ordering: after every diagonalization along a sweep, track labels
  with `utils.reorder_evecs`. Shapes and ordering must stay consistent.
- `SimulationResult.save_to_pickle` uses `dill` — keep it picklable (lambdas and
  closures are stored on these objects, which is why `dill` is required).

## Conventions to follow

- Small composable callables stored on instances (`E_R`, `B_R`, `H_R`, `*_t`).
- `dataclasses` for containers, with `__post_init__` for derived fields.
- NumPy vectorization; `np.einsum` is already used for overlaps.
- Type hints are present but not enforced; match surrounding style.
- Import order: stdlib, third-party, then local `from .module import ...`.
- New field → callable `*_R(R) -> np.ndarray` wrapped in
  `ElectricField`/`MagneticField`, plus `get_*_t_func(R_t)` if used along a
  trajectory.
- New Hamiltonian → provide `get_H_t_func() -> Callable[[float], np.ndarray]`
  and store `QN` on the object.
- New outputs → store arrays on `SimulationResult` / `MicrowaveScanResult` and
  add small helper methods; do not add side effects inside `Simulator`.

## Do not

- Don't "fix" physics, units, or constants unless explicitly asked. Many
  scalings are experiment-specific and look wrong out of context.
- Don't rename public attributes crossing module boundaries: `QN`, `H_list`,
  `D`, `t_array`, `psis`, `V_ini`, `V_fin`, `probabilities_final`.
- Don't add dependencies to the default install without a specific reason. The
  optional `gpu` extra contains PyTorch; the CPU stack remains `numpy`, `scipy`,
  `centrex_tlf`, `matplotlib`, `pandas`, `polars`, `joblib`, `dill`, `tqdm`,
  and `astropy`.
- Don't reformat whole files; keep diffs minimal.
- Don't edit files under `.venv/`, `build/`, or `src/*.egg-info/`.
- Don't rewrite notebooks wholesale — they carry executed outputs used for
  paper figures. Edit targeted cells.
- Don't commit generated CSVs into `results/` or the notebook `results/`
  directories unless asked.

## Self-check before proposing changes

- Touched diagonalization or time evolution? Verify eigenvector ordering and
  array shapes are preserved end to end.
- Touched coordinates? Confirm XYZ vs `r` basis (`R_to_r`) and units.
- Touched serialization? `dill` compatibility must hold.
- Touched a scan path? Confirm CPU and GPU results still agree
  (`src/state_prep_gpu/example_compare_cpu.py`).
- Claimed a speedup? Back it with a `benchmarks/` run, not reasoning — and run
  it **with repeats**. Baseline and candidate must be measured on the same
  machine in the same session, interleaved, with `--warmup 1 --repeat 5` or
  more. Report mean ± std, not a single number, and call the change unproven if
  the difference is within the combined spread. See the Benchmarking Protocol
  section of `IMPROVEMENTS.md`.

## Reference documents in-repo

- `README.md` — user-facing setup, minimal example, and scan usage.
- `REPO_SCAN.md` — full repository inventory and capability list.
- `PERFORMANCE_IMPROVEMENTS.md` — prioritized optimization backlog with findings.
- `PERFORMANCE_BENCHMARK_RESULTS.md` — measured numbers and environment.
- `src/state_prep_gpu/README.md` — GPU install and API notes.
- `copilot-instructions.md` — a pointer back to this file.
- `IMPROVEMENTS.md` — measured performance findings, what was rejected and why,
  and the remaining backlog.
