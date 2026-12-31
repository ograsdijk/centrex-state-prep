# Native Port Investigation

Generated: 2026-08-24

**2026-12-30: a spike of the whole time loop is 5-6x faster than eight workers with
aligned fields; see the update below. The August recommendation is about the inner
loop only.**

**Recommendation: do not port the inner loop to Rust.** Both independent
justifications for a port were measured and both fail. The serial ceiling is
`1.04x` to `1.11x`, and the threading gain a native port unlocks lands on top of
what the `loky` path in the repository already delivers, not above it.

A working Rust implementation of the batch loop was built and measured
(**Stage 1**, below). It is genuinely faster than Python at the loop body -
`1.79x` at `n=64`, `1.39x` at `n=100` - and it still does not move the
end-to-end number, because at that point the serial shared work dominates.

This is a decision document. No code under `src/` was changed and no packaging
was touched. The Rust spike lives in `rust/inner_loop_spike/`, untracked.

Relationship to the existing documents:

- `IMPROVEMENTS.md` holds the measured performance backlog and the benchmarking
  protocol every number here follows.
- `PERFORMANCE_BENCHMARK_RESULTS.md` records the earlier measured numbers this
  work re-tests rather than reuses.

Three benchmarks were added and one extended; they are listed under **Artifacts**
at the end.

## Update 2026-12-30: The Current Scan

The numbers below this section describe the August code, which solved a full
64-state complex matrix per point. The scan now solves stacked blocks, often
real, so the split was measured again at `0a300c8` (SPA2, 64 states, four
initial states, one BLAS thread).

| Per-timestep cost, 100 points | Aligned fields | Transverse B (0.3 G on x and y) |
| --- | ---: | ---: |
| Whole scan, one worker | 2.69 ms | 9.4 ms |
| Whole scan, eight warm workers | 1.36 ± 0.12 ms | 2.56 ± 0.03 ms |
| Per-point work only, Python, one thread | 1.97 ± 0.03 ms | 8.67 ± 0.35 ms |
| Per-point work only, Rust, one thread | 0.97 ± 0.05 ms | 8.65 ± 0.22 ms |
| Per-point work only, Rust, eight threads | 0.148 ± 0.005 ms | 1.66 ± 0.03 ms |
| Whole scan with one point (mostly shared work) | 0.73 ± 0.02 ms | 1.10 ± 0.03 ms |

- With aligned fields the blocks have 7 or 8 states and `eigh` is 33% of a
  100-point scan (13% at 12 points), not 90%. With transverse B the blocks have
  32 complex states and `eigh` is 70%.
- **Porting only the per-point work is still not worth it.** Adding the shared
  Python work back gives about 0.9 ms (aligned) and 2.7 ms (transverse) per step
  with eight threads: about 1.5x faster than eight workers, and a tie. These two
  sums are inferred, not measured end to end.
- **A port of the whole time loop does pay with aligned fields.** Built as a spike, see
  the next section.

The replay matches the Python final states to 9e-9 (aligned) and 1.8e-8 (transverse).
Python and Rust were timed in separate processes, five repeats after a warmup, not
interleaved. Code: `rust/block_replay_spike/` (untracked).

### The Whole Loop In Rust

A DLL called through `ctypes`: Python samples the fields, Rust does the rest. Slow
solves, overlaps and label assignment run in parallel over timesteps; the resulting
permutations are composed afterwards, so nothing expensive is sequential.

Milliseconds per timestep, end to end from Python, 64 states, four initial
states, five repeats after a warmup. The first two columns were interleaved; the
last is from a separate run.

| Scan, 100 points | Python, 8 workers | Rust loop, 8 threads | Rust loop, beams sampled as arrays |
| --- | ---: | ---: | ---: |
| SPA2, aligned fields | 1.335 ± 0.127 | 0.237 ± 0.014 | 0.168 ± 0.007 |
| SPA1+SPA2 cascade | 1.707 ± 0.134 | 0.357 ± 0.016 | 0.193 ± 0.010 |
| SPA2, transverse B | 2.648 ± 0.129 | 1.920 ± 0.021 | not measured |

- Against eight workers: 5.6x (aligned), 4.8x (cascade), 1.4x (transverse B, where
  LAPACK on 32-state complex blocks dominates). The estimates were 3x and 1.3x.
- Small aligned scans gain too: 12 points 1.05 to 0.15 ms and one point 0.85 to
  0.14 ms, against one worker. Transverse B with 12 points: 1.42 (eight workers) to
  0.51 ms.
- Agreement with the package on all three setups, 1,000-1,500 steps, 8 or 12 points,
  with and without `coupling_tolerance=1e-8`: infidelity at most 3e-13, populations in
  one fixed basis within 4e-9, same labels and same crossing counts.
- Built for this CPU only
  (`target-cpu=native`); it finds LAPACK in SciPy's Windows DLL.

### The Backend In The Package

The spike became an opt-in backend, `run_microwave_scan(..., backend="rust")`, with sources in
`native/`. Unlike the spike it is one build for any x86-64 CPU, takes `zheevd` from
`scipy.linalg.cython_lapack`, and returns errors to Python. Through the public function,
milliseconds per timestep, five repeats after a warmup:

| Scan | Points | 8 Python workers | 8 Rust threads | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Aligned fields | 100 | 1.473 ± 0.030 | 0.176 ± 0.005 | 8.4x |
| Aligned cascade | 100 | 1.663 ± 0.043 | 0.209 ± 0.006 | 8.0x |
| Transverse B | 100 | 2.583 ± 0.059 | 1.919 ± 0.038 | 1.3x |
| Aligned, 12 settings x 9 velocities | 108 | 1.356 ± 0.040 | 0.104 ± 0.005 | 13.1x |
| Cascade, 12 x 9 | 108 | 1.485 ± 0.095 | 0.112 ± 0.003 | 13.2x |
| Transverse B, 12 x 9 | 108 | 1.654 ± 0.044 | 0.615 ± 0.028 | 2.7x |
| RC leakage example | 132 | 15.827 ± 0.420 | 9.722 ± 0.057 | 1.6x |

- The portable build is 3-6% slower than the CPU-specific spike (0.170 against 0.162 aligned,
  10.0 against 9.4 for the RC example).
- Against Python: infidelity at most 3e-13 in these scans and the same crossings. At 16,000
  steps (aligned) and 8,000 steps (RC), 8 points: infidelity 2e-12 or less, populations
  within 4e-9.
- Results are bit-for-bit the same for 1 and 8 threads.
- Reported times of closest approach can differ from Python where the gap is flat to
  rounding. The gaps themselves agree within 0.0003 Hz in the three setups compared.
- The full test suite passes (705 tests, some skipped by design). Not tested: Linux and macOS.

### A Series Instead Of Eigensolves

Added on 2026-12-31. The table above is from before. The time steps are the same, but the Rust
loop no longer solves an eigenproblem per point:

- `exp(-i H dt)` is applied to the states with a Chebyshev series, to a tolerance of 1e-13.
- Eight points, or eight states of one point, share a vector. A simple cost estimate picks one.
  Portable, AVX2 and AVX-512 versions come from the same source.
- The slow Hamiltonian is solved as real where basis phases allow it, also if the microwaves
  are complex.
- The next steps are prepared while the current ones are propagated.

Milliseconds per step, 8 threads, best of three or four runs, against the committed version:

| Scan | Points | Steps | Before | After | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Aligned | 104 / 13 / 1 | 8,000 | 0.127 / 0.043 / 0.034 | 0.041 / 0.019 / 0.016 | 3.1 / 2.3 / 2.1 |
| Cascade | 104 | 8,000 | 0.150 | 0.055 | 2.7 |
| Transverse B | 104 / 13 / 1 | 3,000 | 0.791 / 0.245 / 0.161 | 0.118 / 0.071 / 0.060 | 6.7 / 3.5 / 2.7 |
| RC | 128 | 800 | 8.22 | 1.02 | 8.0 |
| RC | 13 / 1 | 1,500 | 1.58 / 0.97 | 0.268 / 0.131 | 5.9 / 7.4 |
| RC, `beat_averaged` | 128 | 600 | 8.61 | 2.35 | 3.7 |
| Aligned, 12 x 9 velocities | 108 | 4,000 | 0.065 | 0.055 | 1.2 |
| Cascade, 12 x 9 velocities | 108 | 4,000 | 0.070 | 0.083 | 0.85 |
| Transverse B, 12 x 9 velocities | 108 | 2,000 | 0.340 | 0.150 | 2.3 |
| RC, 5 x 9 velocities | 45 | 600 | 4.42 | 0.731 | 6.1 |

- Slower than before: cascade scans with velocities, and cascade scans with fewer than about
  1,000 steps. Long steps need many terms, and points that differ in velocity no longer share an
  eigensolve. An eigensolve as a fallback for these was not added.
- SPA paper, 16 threads, `beat_averaged`, 30,431 steps, 36 states, one run each, with other
  programs open: AP2 (13 points) 18.1 to 6.9 s, AP1 (99 points) 64 to 29 s.
- Populations agree with the committed version within 1.2e-8 in those two scans and in 26 smaller
  configurations. A four-tone scan differs from an integration without the rotating frame
  by 7e-6, as before.

### Sixth-Order Beat Steps

`propagator="beat_averaged_6"`, opt-in, in Python, Rust and the GPU multitone path. It adds the
second Legendre moment of the beat and two more commutators (Blanes, Casas, Oteo and Ros, Physics
Reports 470, 151). AP2 of the SPA paper, largest population error against `beat_averaged_6` with
97,377 steps:

| Step | Steps | Error | Time, 16 threads |
| --- | ---: | ---: | ---: |
| `frozen`, as many steps as the paper | 97,377 | 6.2e-3 | 16.4 s |
| `beat_averaged` | 30,431 | 6.2e-3 | 6.9 s |
| `beat_averaged_6` | 24,345 | 1.2e-3 | 6.5 s |
| `beat_averaged_6` | 30,431 | 3.4e-4 | 8.2 s |

- Closed form: error 1.2e-3 at 4,000 and 1.9e-5 at 8,000 steps, against 7.4e-2 and 5.0e-3 for
  fourth order.
- Errors of `beat_averaged` at 24,345 / 36,517 / 48,689 / 73,033 steps: 1.4e-2 / 3.1e-3 / 1.0e-3 /
  2.1e-4, fourth order. The 3.8e-3 quoted above for 30,435 steps used an earlier reference; frozen
  and `beat_averaged` have equal errors against either.
- AP1 has no beating tone, so it gains nothing: 29.6 s.
- On the GPU it costs about 5-10% more per step (RC example, 32 points).
- With steps far too long for the beat the correction itself becomes huge, and the Rust loop slow:
  at 150 steps of the RC example it needs about ten times as many terms.

### Rotating The Axes With A Transverse B Field

Implemented for both backends in `field_rotation.py`, off with `real_eigh=False`. The table is
from a test outside the package before that. With a transverse B field the Hamiltonian is
complex because B has both x and y components. Rotating all fields about z until B lies in
the x-z plane makes it real, which is exact. Final states are rotated back by a phase per mF.

SPA2 with B = (0.3, 0.3, 0.001) G, milliseconds per timestep, eight workers or threads, five
repeats after a warmup:

| Scan | Python | Python, rotated | Rust | Rust, rotated |
| --- | ---: | ---: | ---: | ---: |
| 100 points | 2.665 ± 0.047 | 2.301 ± 0.121 | 1.992 ± 0.090 | 1.225 ± 0.035 |
| 12 settings x 9 velocities | 1.653 ± 0.021 | 1.517 ± 0.053 | 0.610 ± 0.014 | 0.548 ± 0.012 |

- Same final states (infidelity 1e-12 or less, populations within 1.5e-8, same crossings) for
  this field and for B = (0.2, 0.45, 0.1) G; 4 points, 2,000 steps, both backends.
- On one Rust thread a point costs 64 instead of 112 us per step; the shared work is unchanged.
- It needs every transverse field, DC and microwave, along one common direction. The RC
  leakage example does not qualify, and beating tones always use the complex solver. Any
  background with a transverse polarization in another direction than B rules it out.
- In the package (`bench_rust_backend.py`): 100 points 2.583 to 2.047 (Python) and 1.919 to
  0.929 ms (Rust); velocity scan 1.654 to 1.438 and 0.615 to 0.379 ms.
- Microwaves tilted along the same line as B are rotated too, since the sign fix below.

### Sign Of The x Part Of The Microwave Couplings

Up to 0.3.0 the x part of the microwave couplings had the opposite sign to y, z and the static
electric field coupling. A linear polarization (1, 1, 0) acted like (-1, 1, 0) as seen by E and
B. The matrix element used the wrong index sign for the polarization component. Fixed on
2026-12-31 in the Python, Rust and GPU code.

- Convention now: the field is `Re(p E exp(-i omega t))`. This keeps circular light in the x-y
  plane as it was. The component along the beam in `Polarization` and `BeamPolarization` was
  derived for the other time sign and changed sign accordingly. A polarization with a phase that
  depends on position must now follow `exp(+i k . R)`.
- Checks: commutation relations with the angular momentum, comparison with the static coupling,
  zero divergence of the beam field (`tests/test_microwave_vector.py`; 8 of its 11 tests fail on
  the old code), and direct integration of x, y and z over the rotor wavefunctions.
- No effect on scans whose microwaves are all along x, y or z (benchmarks: 0).
- RC example (background and RC tones tilted, transverse B), 8 points, 20,000 steps, x sign
  reversed: J populations change by up to 0.12, averaged over the starting states by up to 0.077,
  single levels by up to 0.24.
- Not measured: the effect on `BeamPolarization` scans and on the SPB examples.

Final SPA paper fit (S20 best point, parameters not refitted, w fixed). The switched RC J12 tone
is the only tilted one; its sideways direction is 12 degrees from Earth's field and was treated
as 54 degrees away. The published chi-squared was rebuilt exactly from the saved samples, and
(fixed - old) from new runs was added.

| Chi-squared | Published | Fixed |
| --- | ---: | ---: |
| SPA1 side | 31.66 | 31.92 |
| SPA2 | 40.06 | 36.97 |
| Joint, reduced | 1.176 | 1.129 |

- Averaged curves change by at most 0.021 (RC dip), 0.027 (AP1 scan) and 0.010 (AP2).
- Joint value for each switching phase alone: 1.123 and 1.177. The improvement is about as
  large as this scatter. A single speed and phase changes by up to 0.53.
- New runs: 5 speeds, 2 phases, 3 of 5 RC offsets for SPA1 and 1 of 3 for SPA2, SPA1 references
  with 12,000 instead of 49,000 steps (at 184 m/s), centrex-tlf 0.4.3 instead of 0.2.7, Rust backend.

### Longer Steps For RC Tones

Prototype on 2026-12-31; added to the package later that day, see the end of this section.
For scans with beating (RC) tones the frozen step can be replaced by a fourth-order Magnus step
in the beat phase, still with one eigensolve:

- `A` is the Hamiltonian with each beat phase averaged exactly over the step, and
  `B = (1/dt^2) * integral of (t - t_mid) H(t) dt` over the beat phases. The step is
  `exp(-i dt (A + i dt [A, B]))`. Slow states and envelopes stay at the midpoint.
- Averaging alone (without the commutator) is not better than the frozen step for a slow beat.
- A two-solve commutator-free step is no better than about 2.5x in error, so not worth it.

RC example, full trajectory, one scan point, largest population error over the 16 starting
states in J = 0, 1, against a two-solve run with 30,000 steps:

| Steps | Frozen, 0.57 MHz beat | New | Frozen, 7.4 MHz beat | New |
| ---: | ---: | ---: | ---: | ---: |
| 18,000 | 3.5e-3 | 2.0e-5 | 3.4e-4 | 8.5e-5 |
| 10,000 | 1.1e-2 | 2.2e-4 | 4.0e-1 | 9.8e-4 |
| 6,000 | 3.0e-2 | 1.6e-3 | 4.1e-2 | 3.1e-3 |

- 0.57 MHz is the beat of the example itself; 7.4 MHz was set by hand to mimic the paper.
- Steps saved at equal accuracy (interpolated): about 3.5-5x for the slow beat. For the fast beat
  about 1.4x against the frozen run with 18,000 steps, which is already past the 2 rad per step
  where the package warns; about 3.5x if that limit (about 35,000 steps) is respected and an
  error of 1e-3 is enough. The new step does not blow up when the beat is unresolved.
- Extra cost: one matrix product, about 0.03 ms against 0.38 ms for a 64-level `zheevd`.
- No gain for scans without a beat. An envelope slope could be added to `B`; not tested.

Rust time per step with 8 threads, shared work and work per point: RC 0.71 ms + 0.067 ms per
point, transverse 0.14 + 0.009, aligned 0.04 + 0.001. Shared work dominates below about
11 points for RC, 16 for transverse and 40 for aligned scans.

More RC cases, same error measure, 300 us around the SPA2 beam (2026-12-31):

| Case | Beats (MHz) | Step (ns) | Frozen | New |
| --- | --- | ---: | ---: | ---: |
| RC example, SPA2 -2 MHz, weak tones | 2.57 | 50 / 83 / 149 | 6.1e-3 / 1.6e-2 / 4.8e-2 | 1.6e-4 / 1.9e-3 / 1.7e-2 |
| RC example, SPA2 +2 MHz, strong tones | -1.43 | 50 / 83 / 149 | 5.2e-3 / 1.4e-2 / 4.6e-2 | 4.3e-5 / 5.0e-4 / 5.3e-3 |
| RC example, two beating tones, 9x power | 7.4, -1.9 | 50 / 83 / 149 | 3.5e-4 / 1.1e-3 / 0.98 | 3.9e-6 / 1.1e-4 / 5.6e-4 |
| SPA paper, AP2, first row | -4.62 | 33 / 56 / 100 | 6.4e-3 / 2.1e-2 / 0.16 | 2.1e-5 / 7.4e-5 / 2.0e-3 |
| SPA paper, AP2, middle row | -6.42 | 33 / 56 / 100 | 5.2e-3 / 1.8e-2 / 0.15 | 1.6e-6 / 1.8e-5 / 2.3e-4 |

- SPA paper first row, full trajectory: 1.8e-2 / 5.8e-2 / 0.49 frozen, 1.8e-4 / 6.1e-4 / 5.9e-3 new.
- The paper used 15.6 ns steps (97,391). The frozen error there is about 4e-3 when scaled with
  the step squared; the new step reaches that at about 90 ns, so 5-6x fewer steps.
- Over all cases about 2.4-6x fewer steps at equal accuracy; never less accurate at equal step.
- Steps must still line up with the 0.5 us polarization switches: 100 ns gives 5 steps each.
- AP1 of the paper has no beating tone, so it gains nothing.
- The largest single error is shown; the effect on averaged curves of the paper was not computed.
- Convergence without the new step or the two-solve reference (paper first row, full trajectory):
  the frozen step alone, extrapolated from 33 and 11 ns, is the reference. Errors of the frozen
  step: 5.9e-2 / 1.8e-2 / 2.0e-3 at 56 / 33 / 11 ns, second order, so 4.0e-3 at 15.6 ns
  (interpolated). New step: 5.8e-3 / 6.1e-4 / 1.3e-4 at 100 / 56 / 33 ns. Both converge to the same
  populations within about 1e-4. This tests the time step, not the physics model.

Trial Rust build (separate copy, 2026-12-31). SPA paper AP2, 184 m/s, 13 scan points, 36 starting
states, full trajectory, 8 threads, one run each. Errors are against the new step with 45,652 steps:

| Step | Steps | Time | Largest population error | Largest error of detected signal |
| --- | ---: | ---: | ---: | ---: |
| Frozen, as in the paper | 97,391 | 127.7 s | 4.9e-3 | 6.1e-3 |
| New | 30,435 | 34.2 s | 3.0e-3 | 5.6e-3 |
| New | 27,391 | 30.7 s | 6.3e-3 | 9.1e-3 |
| New | 18,261 | 26.3 s | 2.2e-2 | 3.5e-2 |

- Correction (2026-12-31): the runs in this table end at slightly different times, which adds to
  their errors. With equal end times the frozen run and the new step (30,435 steps) are both
  wrong by 3.8e-3.
- 3.2x fewer steps with the same error as the paper's run, at the same cost per step.
  This replaces the 5-6x estimated above from one scan point and 16 starting states. The times in
  the table suggest 3.7x, but another program was using the computer: the same trial run took
  44.5 s later.
- Time per step is the same within 2% (1.38 and 1.40 ms).
- The frozen run used the package's unmodified code path, so this also checks the prototype.

The same correction for scans without a beat (prototype, 2026-12-31): the change of the beam
strength, and in a second version also of the levels and slow states, over a step. One scan point,
largest population error against the full version at 18,000 steps:

| Setup | Steps | Frozen | Corrected |
| --- | ---: | ---: | ---: |
| Aligned | 18,000 / 10,000 / 6,000 | 9.4e-4 / 2.3e-3 / 4.5e-3 | 1.0e-5 / 9.6e-4 / 2.2e-3 |
| Cascade | 18,000 / 10,000 / 6,000 | 3.5e-6 / 9.0e-5 / 6.7e-4 | 3.5e-6 / 9.0e-5 / 6.7e-4 |
| Transverse B | 18,000 / 10,000 / 6,000 | 7.8e-4 / 2.0e-3 / 3.7e-3 | 8.5e-6 / 7.9e-4 / 1.9e-3 |

- About 2x smaller errors at the usual 6,000-10,000 steps for two setups, none for the cascade.
  Not fourth order there; the remaining error was not traced. The reference is uncertain by
  about 3e-4 for aligned and transverse, from extrapolating the frozen step alone.
- The commutator is imaginary for a real Hamiltonian, so these scans would lose the faster real
  eigensolves. Not worth adding.

Added on 2026-12-31 as `propagator="beat_averaged"` to Python and Rust scans and the GPU multitone
path. The default stays `"frozen"` and gives the same bits as before (RC, cascade, transverse).

- Closed form (`analytic_models.rotating_coupling`): error 5.0e-3 at 8,000 and 3.1e-4 at 16,000
  steps, fourth order; frozen 0.14 at 16,000.
- SPA paper AP2 scan, 30,435 steps: GPU (RTX 5070 Ti) and Rust populations agree to 9e-8. Both
  take about 1.4-1.6 ms per step, with either propagator. Full scan 48 s on the GPU and 43-50 s in
  Rust with 8 threads, while another program was using the computer.
- SPA2 with an RC tone 7.4 MHz away: both propagators share errors of 1e-4 to 3e-4 that vary
  irregularly with the number of steps between 24,000 and 32,000. They do not come from the beat
  and were not traced. At 80,000 steps the two agree to 1e-5.
- Not added to `Simulator.run`, and not run on Improv.

### Velocity Scans And RC Tones

The spike now also covers velocity scans and several carriers on one manifold. Points
that differ only in velocity share their eigensolves, as in the package. Built-in beams
are sampled as arrays. Interleaved, five repeats after a warmup (four for RC),
milliseconds per timestep:

| Scan | Points | Python, 8 workers | Rust, 8 threads | Ratio |
| --- | ---: | ---: | ---: | ---: |
| SPA2 aligned, 12 settings x 9 velocities | 108 | 1.480 ± 0.063 | 0.100 ± 0.004 | 15x |
| Cascade, 12 settings x 9 velocities | 108 | 1.585 ± 0.087 | 0.110 ± 0.002 | 14x |
| SPA2 transverse B, 12 settings x 9 velocities | 108 | 1.680 ± 0.041 | 0.539 ± 0.026 | 3.1x |
| RC leakage example (100 states, six fields) | 132 | 15.96 ± 0.65 | 9.01 ± 0.10 | 1.8x |

- The RC scan took 9.33 ± 0.44 ms on the GPU (RTX 5070 Ti), with its input preparation
  not timed: no clear difference from the Rust loop. Rust and GPU states agree to 1e-13
  infidelity.
- In the RC example the transverse Earth's field and the RC polarization join J = 0-3 into
  one complex 64-state block, so LAPACK dominates. `coupling_tolerance=1e-8` does not help.
- RC example with 8 points at its full 16,000 steps: 17 s against 97 s with eight workers
  (one run each). Each worker repeats the shared solves, which costs most with few points.
- Agreement with the package: infidelity at most 3e-13 for velocity scans and for RC tones
  at 400-600 steps, also with both combined and with the tolerance; populations in one
  basis within 1.2e-8 and the same crossing counts. At 16,000 steps, where the beat is
  resolved, J populations agree to 2.5e-9.
- Still missing: Magnus, stored trajectories, monitor states, graded grids and a portable
  build.

### One Core, As On Improv

The S20 paper runs on Improv used 128 single-core Python processes per node, one unit
each (3 rows in the AP2 units looked at). There, one core against one core counts, not
eight threads against eight workers. RC leakage example on the desktop, one core, four
repeats after a warmup, versions timed one after another, milliseconds per timestep:

| Points per unit | `fc46f96` (S20 runs) | Current Python | Rust, one thread |
| ---: | ---: | ---: | ---: |
| 4 | 7.09 ± 0.12 | 5.23 ± 0.20 | 4.67 ± 0.03 |
| 15 | 16.67 ± 0.12 | 9.29 ± 0.18 | 8.52 ± 0.13 |
| 40 | 38.78 ± 0.28 | 19.88 ± 0.09 | 18.05 ± 0.98 |

- Rust saves only 8-11% per core here, because LAPACK dominates.
- The current package is 1.4-2.0x faster than the S20 version without Rust.
- Larger units help more: 40 points instead of 4 cost 0.50 instead of 1.31 ms per point,
  because the slow solves are shared. Only rows with the same trajectory, velocity and
  switching phase can be merged.
- With 36 starting states, as in S20, current Python takes 5.39 ± 0.20, 9.05 ± 0.07 and
  24.42 ± 0.42 ms for 3, 11 and 40 points: 2.9x less per point from 3 to 40, and 1.35x
  from 11 to 40. `fc46f96` takes 7.42, 15.26 and 44.22 ms; Rust 4.85, 9.27 and 22.62 ms.
- Nothing was run on Improv. The S20 model also switches the RC polarization, which this
  example does not. The spike loads LAPACK through a Windows call and does not run on Linux.

### Combined Basis Change, Without Rust

One product per step, `V_prev.T @ V.conj()`, instead of two basis changes, in a patched
copy of the scan loop. One worker, seven interleaved repeats; states change by at most
2e-14.

| Case | Points | Saved | Saved, populated states only |
| --- | ---: | ---: | ---: |
| SPA2, aligned | 100 | 11.4 ± 4.2% | 15.3 ± 1.6% |
| SPA2, aligned | 12 | -2.7 ± 7.3% | 0.2 ± 3.9% |
| Cascade | 100 | 8.2 ± 5.9% | 8.6 ± 7.3% |
| SPA2, transverse B | 100 | 2.2 ± 2.6% | 1.0 ± 1.8% |
| SPA2, transverse B | 12 | 2.2 ± 3.9% | 0.9 ± 5.3% |

Only the aligned 100-point gain is clear.

### Field Functions

Sampling the fields one position at a time costs about 0.1 ms per step (0.18 ms for
the cascade), 40% of the aligned Rust scan. About 69 us of it is one call,
`Polarization.p_R` with a `k_vec`: it evaluates the beam seven more times for a
numerical gradient. `BeamPolarization` costs about the same.

Evaluating the built-in beams on all positions at once in NumPy, and still looping over
user functions, brings sampling to about 16 us per step. The beam arithmetic itself is
then 0.3 us, so porting the beams to Rust would save almost nothing more. What remains
is the user's own functions (about 8 us for the DC fields); nearly all examples pass
those as Python lambdas, which Rust cannot run. Removing that part would need fields
described by data (constant, spline table, ring, Gaussian) and would save at most about
10% of the aligned Rust scan. Off the beam axis the array version matches the package
to 7e-14 in polarization.

Code: `rust/full_loop_spike/` (untracked): `check.py`, `check2.py`,
`check_long.py`, `bench.py`, `bench2.py`, `bench_core.py`, `bench_core36.py`,
`basis.py`,
`fields.py` and `bench_fields.py`. No package code was changed.

## Summary Of Findings

| Question | Measured answer | Consequence |
| --- | --- | --- |
| What is the non-LAPACK share of the inner loop? | `9.7%` at `n=64`, `4.1%` at `n=100` | A serial port is worth at most `1.11x` / `1.04x` |
| Can the per-point eigensolve be removed by a first-Magnus propagator? | No. Error floors at `1.574e-04`, needs `N_steps ~ 5e5` to reach `1e-6` | The eigensolve stays; `2.49x` is available only at unacceptable accuracy |
| Does a GIL-free batch loop beat the current best? | Rust: `1.79x` on the loop body, but `8.38 s` end to end against `loky8`'s measured `8.11-9.28 s` | A wash |
| Does free-threaded CPython help today? | No. `1.42x` *slower* in absolute terms than the standard build | Not a shortcut, and not a replacement for the port either |

## The Measurement That Decides It

`IMPROVEMENTS.md:34` records the eigensolve at `75.6%` of shared-slow scan
runtime, measured by profiling at a different shape. Re-measured directly on the
batch-loop body, with inputs captured from a real timestep of a real SPA2 scan,
it is substantially higher than that:

`benchmarks/bench_inner_loop_ceiling.py`, batch `25`, `zheevd`, BLAS pinned to
`1`, `repeat=5`, variants interleaved.

`n=64` (`Js=[0,1,2,3]`), `500` loop bodies per timed call:

| Variant | Mean | Std | us/body |
| --- | ---: | ---: | ---: |
| `full` | `0.1338 s` | `0.0006 s` | `267.5` |
| `eig_only` | `0.1208 s` | `0.0004 s` | `241.5` |
| `no_eig` | `0.0102 s` | `0.0001 s` | `20.5` |
| `assemble_only` | `0.0037 s` | `0.0000 s` | `7.4` |

`n=100` (`Js=[0,1,2,3,4]`), `250` loop bodies per timed call:

| Variant | Mean | Std | us/body |
| --- | ---: | ---: | ---: |
| `full` | `0.1798 s` | `0.0009 s` | `719.2` |
| `eig_only` | `0.1724 s` | `0.0005 s` | `689.6` |
| `no_eig` | `0.0094 s` | `0.0001 s` | `37.6` |
| `assemble_only` | `0.0031 s` | `0.0000 s` | `12.3` |

| | `n=64` | `n=100` |
| --- | ---: | ---: |
| LAPACK share (`eig_only/full`) | `90.3%` | `95.9%` |
| Python-side share (`1 - eig_only/full`) | `9.7%` | `4.1%` |
| Python-side share (`no_eig/full`, independent) | `7.7%` | `5.2%` |
| of which `H_rot` assembly | `2.8%` | `1.7%` |
| **Serial native-port ceiling** | **`1.108x`** | **`1.043x`** |

The two independent estimates of the Python-side share agree to within `2%`,
so the split is not an artifact of how it was measured.

**A Rust port calls the same LAPACK.** Whatever it does to the surrounding
arithmetic, `90-96%` of the loop body is untouched. If every non-LAPACK
operation in the batch-loop body became free, the loop would speed up by `1.11x`
at `n=64` and `1.04x` at `n=100` — and the share shrinks as `n` grows, so the
larger notebooks benefit least. This alone retires the serial case.

The entire remaining case for a port is therefore threading, and that is the
only thing the rest of this document tests.

## Removing The Eigensolve: The Magnus Propagator — REJECTED

If LAPACK is `90-96%` of the loop, the only large lever is not calling it.
`IMPROVEMENTS.md:598` identifies the candidate and explicitly leaves it
unimplemented pending an accuracy check. That check has now been run, twice, by
two different methods.

The propagator moves to the interaction picture with respect to the diagonal,
which is where the large `GHz` energies live, and keeps only the first Magnus
term:

```
delta_b = D + D_mu_diag_batch[b]
M_ij    = (exp(i*delta_i*dt) * conj(exp(i*delta_j*dt)) - 1) / (i*(delta_i - delta_j))
A       = H_mu_assembled . M                  (elementwise; A is Hermitian)
psi    <- (psi @ expm(-i*A)^T) * exp(-i*delta_b*dt)
```

Two properties make it cheap, and both hold as measured. `M` needs only `n`
complex exponentials rather than `n^2`, because `exp(i*(delta_i - delta_j)*dt)`
factorises into an outer product. And `expm(-i*A)` is never formed: measured
`||A||_2 = 4.3146e-02` rad at production `dt`, so an `8`-term Taylor series
applied directly to the `S=4` state vectors truncates near `1e-18` at `n^2*S`
cost instead of `n^3`.

The small-argument branch in `M` is load-bearing rather than defensive: `delta`
is nearly degenerate within a rotational manifold, so the quotient divides by
approximately zero there.

### Per-Step Error

`benchmarks/bench_trotter_conditioning.py`, extended with the Magnus variant
alongside the existing Strang and Lie ones so all three sit in one table. Real
rotating-frame Hamiltonian, `9` sample times along the trajectory, spectral norm
of `U_exact - U_approx`:

| `N_steps` | `dt` | Strang | Lie | **Magnus** |
| ---: | ---: | ---: | ---: | ---: |
| `10000` | `1.522e-07 s` | `1.392e-03` | `1.700e-02` | **`2.072e-04`** |
| `20000` | `7.609e-08 s` | `2.188e-04` | `4.332e-03` | **`2.679e-05`** |
| `40000` | `3.804e-08 s` | `1.032e-04` | `1.088e-03` | **`3.376e-06`** |

Magnus is `67x` better per step than Strang at production `N_steps`, and its
per-step error falls `7.74x` and `7.93x` as `dt` halves — third-order local
error, cleanly converging, where Strang stalls at `2.12x`. The diagnosis in
`IMPROVEMENTS.md` was right: handling the diagonal exactly instead of splitting
it is a genuinely better scheme.

It is still not good enough. Summed over all steps the error is `2.072` at
`N_steps=10000`, which exceeds the trivial bound of `2` for a difference of
unitaries and is therefore vacuous — the same signature that condemned Strang.

### End-To-End Error, Because The Bound Is Vacuous

Rejecting a propagator on a bound that returns a vacuous number would repeat
the reasoning failure this repository has documented twice. So the propagator
was implemented against the real simulator and the observable was compared
directly.

`benchmarks/bench_magnus_propagator.py`, SPA2 setup, batch `5`, `zheevd`,
`repeat=2`, variants interleaved, `max|probabilities_final - reference|` against
the shipped propagator at the *same* `N_steps` so propagator error is isolated
from discretisation error:

| `N_steps` | Exact | Magnus | Speedup | Max abs diff |
| ---: | ---: | ---: | ---: | ---: |
| `10000` | `19.782 s +/- 0.065` | `10.554 s +/- 0.002` | `1.87x` | `2.444e-03` |
| `20000` | `47.643 s +/- 2.023` | `22.121 s +/- 0.463` | `2.15x` | `6.260e-04` |
| `40000` | `79.519 s +/- 0.714` | `42.041 s +/- 0.008` | `1.89x` | `1.574e-04` |

And at production batch size, where the per-scan-point loop is `93%` of runtime:

| `N_steps` | Batch | Exact | Magnus | Speedup | Max abs diff |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `4000` | `25` | `29.925 s +/- 0.001` | `12.031 s +/- 0.032` | **`2.49x`** | `1.292e-02` |

The observable error falls `3.90x` then `3.98x` as `dt` halves: second order
globally, consistent with the third-order local error. Extrapolating from
`1.574e-04` at `N_steps=40000`, reaching the `1e-6` acceptance target needs a
`157x` error reduction, hence `sqrt(157) = 12.5x` more steps, i.e.
`N_steps ~ 5e5`. At the measured `42.04 s` per `40000` steps that is about
`525 s`, against `19.8 s` for the current propagator at production
`N_steps=10000` — roughly `26x` *slower* for matched accuracy.

**Verdict: rejected.** The speedup is real (`2.49x` at production batch size)
but it is not available at an acceptable tolerance, and it cannot be bought back
by refining `dt`. Adding the second Magnus term would restore the accuracy and
destroy the economics in the same stroke: the term is a commutator, which is
`n^3`, which is the cost the scheme exists to avoid.

This is the third propagator measured and rejected for this loop, after Strang
and Lie. The per-scan-point eigensolve is looking less like an implementation
choice and more like a requirement of resolving `GHz` splittings over `150 ns`
steps.

## Threading: What A Port Would Actually Buy

With the serial case dead and the algorithmic case dead, the port stands or
falls on threading the batch loop without a GIL.

That quantity can be measured without writing any Rust. A free-threaded CPython
build runs the *same* NumPy and LAPACK calls on the *same* machine with the GIL
out of the way, which is the closest available proxy for what a native threaded
loop would experience.

`benchmarks/bench_gil_thread_scaling.py` replays the captured batch-loop body
under `1`, `2`, `4` and `8` threads. It imports nothing from `state_prep` or
`centrex_tlf` — those ship compiled extensions for `cp311`/`cp313` only and
cannot be imported by a free-threaded interpreter — so it reads its inputs from
an `.npz` written by `bench_inner_loop_ceiling.py --dump-npz`.

`n=64`, batch `25`, BLAS pinned to `1` thread and confirmed via `threadpoolctl`,
`repeat=5`:

| Interpreter | numpy / scipy | Backend | `1` thread | `8` threads | Scaling |
| --- | --- | --- | ---: | ---: | ---: |
| `3.11.13` GIL (project venv) | `2.3.2` / `1.17.1` | `numpy` | `0.1352 s` | `0.0464 s` | `2.92x` |
| `3.11.13` GIL (project venv) | `2.3.2` / `1.17.1` | `zheevd` | `0.1338 s` | `0.1556 s` | `0.86x` |
| `3.13.9` GIL (matched) | `2.5.2` / `1.16.3` | `numpy` | `0.1400 s` | `0.0488 s` | `2.87x` |
| `3.13.9` GIL (matched) | `2.5.2` / `1.16.3` | `zheevd` | `0.1425 s` | `0.1601 s` | `0.89x` |
| `3.13.15t` free-threaded | `2.5.2` / `1.16.3` | `zheevd` | `0.3077 s` | **`0.0692 s`** | **`4.45x`** |
| `3.13.15t` free-threaded | `2.5.2` / `1.16.3` | `numpy` | `0.6221 s` | `0.4741 s` | `1.31x` |

The matched-version `3.13.9` row exists to separate free-threading from the
library bump, and it settles that question: at identical `numpy` and `scipy`
versions the standard build reproduces the project venv to within `5%`, so the
free-threaded interpreter's slower single-thread time is a property of
free-threading, not of the wheels.

Reading the table:

- **Free-threading does unlock `zheevd`.** It goes from `0.86x` (the documented
  GIL-holding f2py wrapper) to `4.45x` on `8` threads, `83%` efficient at `4`.
  That is the highest scaling measured anywhere in this repository for the batch
  loop.
- **And it loses anyway.** Single-threaded it costs `0.3077 s` against
  `0.1338 s`, a `2.16x` free-threading penalty, so the best absolute time it
  reaches is `0.0692 s` against the standard build's `0.0464 s`. Free-threaded
  CPython is `1.42x` slower here in the only terms that matter.
- The free-threaded `numpy` row is confounded and should not be read as a
  result: `threadpoolctl` detected no BLAS at all in that wheel, which is the
  likely explanation for the `4.6x` single-thread anomaly.
- **Threading is not GIL-bound as previously believed.** At `n=64` only `9.7%`
  of the loop body holds the GIL, which predicts a `4.7x` ceiling at `8`
  threads, yet the standard build reaches `2.92x` on the isolated loop body with
  efficiency collapsing from `88%` at `2` threads to `36%` at `8`. Even the
  GIL-free build tails off from `83%` to `56%`. Something shared — memory
  bandwidth, LAPACK workspace allocation, or clock throttling under load —
  binds before the GIL does, and a native port inherits that limit unchanged.

### Stage 1: The Rust Implementation, Measured

The projection above was replaced by a measurement. `rust/inner_loop_spike/` is
a standalone Rust binary - no PyO3, no build matrix, no change to the Python
package - that replays the same captured inputs, calls the same LAPACK `evd`
driver out of the same OpenBLAS DLL, and reports the same table.

It resolves `scipy_zheevd_` at runtime with `LoadLibraryW`/`GetProcAddress`,
following `../CeNTREX-TlF/rust/src/lindblad/blas.rs`, which does exactly this
for `zher2k` in `135` lines. Two properties are inherited from that DLL and were
confirmed rather than assumed: symbols are prefixed (`scipy_zheevd_`, not
`zheevd_`), and the build is ILP64, so every Fortran INTEGER is `i64`.

Threading is `rayon` work-stealing over individual scan points, with LAPACK
workspace allocated once per worker rather than per point.

`n=64`, batch `25`, BLAS pinned to `1`, `20` inner reps, `repeat=5`,
interleaved:

| Threads | Rust | Std | Speedup | Efficiency | Python best (`numpy`, threaded) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `1` | `0.1233 s` | `0.0008 s` | `1.00x` | `100%` | `0.1352 s` |
| `2` | `0.0690 s` | `0.0012 s` | `1.79x` | `89%` | `0.0766 s` |
| `4` | `0.0385 s` | `0.0007 s` | `3.20x` | `80%` | `0.0506 s` |
| `8` | **`0.0259 s`** | `0.0006 s` | **`4.76x`** | `60%` | **`0.0464 s`** |

`n=100`, `10` inner reps:

| Threads | Rust | Std | Speedup | Python best (`numpy`, threaded) |
| ---: | ---: | ---: | ---: | ---: |
| `1` | `0.1761 s` | `0.0009 s` | `1.00x` | `0.1757 s` |
| `8` | **`0.0332 s`** | `0.0011 s` | **`5.31x`** | **`0.0462 s`** |

Reading the result:

- **E0's prediction was accurate.** Rust's serial time is `0.1233 s` against
  Python's `0.1338 s` at the same backend: `1.09x`, against the `1.108x` ceiling
  E0 predicted from the LAPACK share. At `n=100` it is `0.1761 s` against
  `0.1757 s` — `1.00x`, against a predicted `1.043x`. Removing all Python
  dispatch buys what the split said it would buy, and no more.
- **Rust scales better than anything else measured**: `4.76x` at `n=64` and
  `5.31x` at `n=100`, beating free-threaded CPython's `4.45x` and Python
  threading's `2.92x`. `rayon` work-stealing is the best available answer to
  the batch loop.
- **On the loop body it wins clearly**: `1.79x` at `n=64` (`0.0259 s` against
  `0.0464 s`) and `1.39x` at `n=100`.
- **Efficiency still falls off at `8` threads** (`60%`, `66%`), reproducing the
  same tail-off seen in both Python builds. That confirms the non-GIL shared
  limit diagnosed earlier: it is not an interpreter artifact, and Rust does not
  escape it.

### Why A Clear Loop-Body Win Is Still A Wash

The end-to-end consequence, using the `10%` shared / `90%` per-point split
measured at this shape in `IMPROVEMENTS.md:818` and the `30.56 s` serial
baseline recorded there. The shared portion stays in Python and stays serial,
since `H_slow_t` is a Python callable into `centrex_tlf`:

```
3.06 s  shared, unchanged, serial
5.32 s  27.5 s * (0.0259 / 0.1338)
-----
8.38 s  end to end, batch 25, N_steps 4000
```

Against `loky8`, measured at `9.28 s` and `8.11 s` in two separate sessions.
`8.38 s` is **inside that spread**. Expressed against the serial baseline, Rust
gives `3.65x` where `loky8` gives `3.29-3.77x`.

A `1.79x` win on the loop body evaporates into a tie because Amdahl takes it:
once the per-point work is `5.32 s`, the untouched `3.06 s` of shared work is
`37%` of the total. The remaining headroom is in the part Rust did not touch,
and touching it means porting `H_slow_t` and the slow eigensolve too — i.e.
porting the simulator, not the loop.

And the reason `loky` matches this without any of it is the inversion recorded
at `IMPROVEMENTS.md:845`: `loky` parallelises the shared work as well, by
repeating it redundantly in each process. That converts the serial bottleneck
into parallel redundant work. A threaded port cannot, which is precisely the
`3.06 s` that costs Rust its lead.

## Recommendation

**Do not port.** Specifically:

1. **No Rust extension.** The serial case is worth `1.04-1.11x` (predicted, then
   confirmed at `1.09x` and `1.00x` by a working implementation), and the
   threading case measures as a wash against the `loky` path already shipped:
   `8.38 s` against `8.11-9.28 s`. The Rust loop body is genuinely `1.79x`
   faster and it does not matter, because the shared work it cannot reach then
   accounts for `37%` of the runtime.
2. **No free-threaded interpreter.** It is `1.42x` slower in absolute terms
   today. Worth re-testing when the free-threading single-thread penalty closes,
   since its `4.45x` scaling is the best measured — but that is a "watch", not a
   task.
3. **The Magnus propagator is closed**, alongside Strang and Lie. Reopen it only
   with a scheme that restores accuracy without an `n^3` term, which the second
   Magnus term is not.
4. **The actionable performance work remains what `IMPROVEMENTS.md` already
   says**, and it needs no new toolchain: route notebook scans through
   `run_microwave_scan` rather than looping `run()` (`2.38x`, and still used in
   one notebook against 36 uses of `.run(`), and use `workers=8` on
   production-sized scans (`3.29x`, bitwise identical).

The cross-platform distribution question (`faer` versus vendored LAPACK versus
`dlopen`) and the CI cost were scoped as experiment E3/E4 in the plan. They were
**not run**, because they only price a port that is not recommended. If the
recommendation is ever revisited, they are the next things to measure. Note for
that eventuality: `../CeNTREX-TlF` sidesteps the whole problem by committing
`centrex_tlf_rust.cp311-win_amd64.pyd` and loading BLAS from the installed
`scipy-openblas` at runtime via `LoadLibraryW` — a Windows-only route that the
cross-platform-wheels requirement rules out.

## What Is Measured Versus What Is Inferred

Stated plainly, because the recommendation now rests on one composed number
rather than a projected one:

**Measured**: every figure in the serial-ceiling table; the Magnus per-step and
end-to-end errors and speedups; the whole thread-scaling matrix; and the Rust
implementation's serial and threaded times at `n=64` and `n=100`, validated
against the NumPy reference to `3.7e-09` / `9.1e-09`.

**Inferred**: the `8.38 s` end-to-end figure. It composes a *measured* Rust loop
body with a *measured* `10%`/`90%` shared/per-point split at the same shape. It
is not an end-to-end run of a Rust-integrated simulator, because building that
means the PyO3 boundary, which Stage 1 deliberately skipped.

What would change the conclusion: only a large reduction in the shared `3.06 s`,
since that is `37%` of the projected total and Rust cannot reach it from inside
the batch loop. Nothing in the current design offers that. The residual
uncertainty in the PyO3 boundary itself runs the wrong way for the port — it can
only add overhead to the `8.38 s`, never subtract from it.

The one honest caveat in Rust's favour: the loop body's non-LAPACK arithmetic is
hand-written scalar Rust, not tuned BLAS. It could be somewhat faster still. But
E0 bounds that entire category at `9.7%` of the loop body, so the ceiling it
could add is already inside the `1.09x` serial figure.

## Benchmarking Protocol

Every timing here follows `IMPROVEMENTS.md:48`: variants interleaved round-robin
within a single session rather than blocked, `warmup >= 1`, `repeat >= 2` with
means and standard deviations reported together, BLAS pinned to one thread, and
two problem sizes wherever a conclusion could be shape-dependent. Numerical
agreement is reported beside every timing for anything that changes results.

`pytest` was run before and after: `23` passed, `1` skipped (GPU, no CuPy), no
change. (`CLAUDE.md` and `IMPROVEMENTS.md` both still say `20` tests; the suite
has grown since those were written.) Nothing under `src/` was modified, so this is a statement about the
benchmarks, not about the engine.

## Artifacts

Added:

- `benchmarks/bench_inner_loop_ceiling.py` — splits the batch-loop body into
  LAPACK and Python-side time on inputs captured from a real scan timestep. Also
  writes those inputs with `--dump-npz`.
- `benchmarks/bench_magnus_propagator.py` — the interaction-picture Magnus
  propagator run against the real simulator, for accuracy and speed.
- `benchmarks/bench_gil_thread_scaling.py` — thread scaling of the captured loop
  body, dependency-free enough to run on a free-threaded interpreter.

- `rust/inner_loop_spike/` — the Stage 1 Rust implementation: `lapack.rs` binds
  `scipy_zheevd_` at runtime, `main.rs` runs the batch loop under `rayon` and
  validates against the NumPy reference before timing. Untracked, via a `rust/`
  entry in `.gitignore`.

Extended:

- `benchmarks/bench_trotter_conditioning.py` — the Magnus propagator now sits
  beside the Strang and Lie variants in the same per-step error table.

Reproducing the four results, in order:

```powershell
.\.venv\Scripts\python.exe benchmarks\bench_inner_loop_ceiling.py --js 0,1,2,3 --batch 25
.\.venv\Scripts\python.exe benchmarks\bench_inner_loop_ceiling.py --js 0,1,2,3,4 --batch 25 --inner-reps 10
.\.venv\Scripts\python.exe benchmarks\bench_trotter_conditioning.py
.\.venv\Scripts\python.exe benchmarks\bench_magnus_propagator.py --batch 5 --n-steps 10000 20000 40000 --repeat 2
```

The thread-scaling matrix needs a free-threaded interpreter, which `uv` will
fetch:

```powershell
.\.venv\Scripts\python.exe benchmarks\bench_inner_loop_ceiling.py --batch 25 --dump-npz inner_loop_n64.npz
uv python install 3.13t
uv venv --python 3.13t ft
uv pip install --python ft\Scripts\python.exe numpy "scipy==1.16.*" threadpoolctl
$env:OPENBLAS_NUM_THREADS=1; $env:OMP_NUM_THREADS=1
.\.venv\Scripts\python.exe benchmarks\bench_gil_thread_scaling.py inner_loop_n64.npz --eig-backend zheevd
ft\Scripts\python.exe benchmarks\bench_gil_thread_scaling.py inner_loop_n64.npz --eig-backend zheevd
```

`scipy` is pinned below `1.17` because no free-threaded wheel is published for
`1.18` and it falls back to a source build that fails on Windows without MSVC.

The Rust spike, which needs the flat binary dump and the path to the OpenBLAS
DLL that SciPy ships:

```powershell
.\.venv\Scripts\python.exe benchmarks\bench_inner_loop_ceiling.py --batch 25 --dump-bin inner_loop_n64.bin
cargo build --release --manifest-path rust\inner_loop_spike\Cargo.toml
$dll = .\.venv\Scripts\python.exe -c "import glob,os,scipy;print(os.path.abspath(glob.glob(os.path.join(os.path.dirname(scipy.__file__),'..','scipy.libs','*openblas*.dll'))[0]))"
$env:OPENBLAS_NUM_THREADS=1
rust\inner_loop_spike\target\release\inner_loop_spike.exe inner_loop_n64.bin $dll
```
