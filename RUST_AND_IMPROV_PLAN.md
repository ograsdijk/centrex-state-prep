# Plan: faster microwave scans

Rewritten 2026-12-30: the desktop first, then a PyPI release with ready-built wheels.
**Steps 1-5 are done (2026-12-30). Step 6 is prepared (2026-12-31): packaging, release workflow
and release notes are in, nothing is published yet.** Results are in the README. Improv timing and larger RC units are under "Later". Measurements are in
`NATIVE_PORT_INVESTIGATION.md`; the spike is in `rust/full_loop_spike/` (untracked).

## Goal

`run_microwave_scan(..., backend="rust")`, working on this Windows desktop first, then
installable with `pip install centrex-state-prep`, without a Rust compiler. Python stays the
default and its results do not change.

Measured with the spike, 8 Rust threads against 8 warm Python workers:

| Scan | Speedup |
| --- | ---: |
| Aligned fields, no RC tones, 100 points | 5.6x, 7.9x with array beam sampling |
| Aligned cascade, 100 points | 4.8x, 8.8x with array beam sampling |
| Velocity scans, aligned, 12 x 9 points | 14-15x |
| Transverse B | 1.4x, 3.1x for the velocity scan |
| RC tones, 132 points | 1.8x |

## Step 1: array beam sampling (Python)

Without it, field sampling takes about 40% of an aligned Rust scan.

- `GaussianBeam`, `BackgroundField`, `Polarization` and `BeamPolarization` get a method for
  many positions at once. The existing `E_R` and `p_R` stay as they are.
- `BesselGaussianBeam`, `MeasuredBeam`, subclasses and user functions are still called one
  position at a time.
- Tests: arrays against single positions, on and off the beam axis, and at zero field.
- Used by the Rust backend only at first, so Python scans keep their exact results.

## Step 2: the Rust code

- Move the spike into a tracked folder, `native/`, because `rust/` is ignored by git. Split
  it into readable files: eigensolver, state labels, blocks, propagation.
- Build it as a Python extension, `state_prep._native`, with `maturin` and `pyo3`, as
  centrex-tlf does. Use Python's stable interface (`abi3`, 3.11 and later), so one wheel per
  system covers all Python versions.
- Get `zheevd` from `scipy.linalg.cython_lapack` instead of searching for SciPy's Windows
  DLL. This is needed for Linux and macOS. SciPy publishes it with 32-bit integers.
- Build for any x86-64 CPU and use AVX2 when the CPU has it. The spike was built for this
  CPU only.
- Return errors to Python. A failed eigensolve in the spike ends the whole Python process.
- Add what the spike lacks: the time of each label gap, and progress and Ctrl-C between
  chunks of 256 timesteps.

Check: the release build against the spike on this desktop. Report the difference; the
speedups above are for the CPU-specific build and may shrink.

## Step 3: connect it to `run_microwave_scan`

- New arguments: `backend="python"` (default) or `"rust"`, and `threads` (default: physical
  cores). `workers` keeps its meaning for Python; `workers` other than 1 with
  `backend="rust"` is an error.
- Input checks, the time grid, the rotating frame and the result object stay shared with
  the Python path.
- Supported: several carriers, velocity scans, `coupling_tolerance`, monitor states, graded
  grids, both `time_sampling` choices, and the warnings for repeated or mixed initial states.
- Not supported: `propagator="magnus"`, `block_eigh=False`, `real_eigh=False`,
  `eig_backend="numpy"`, and Hamiltonians other than `SlowHamiltonian` with the standard X
  terms. These run in Python with a warning that gives the reason.
- If the extension is missing, `backend="rust"` raises an error that says how to install it.
  It does not switch to Python silently.

## Step 4: tests

Rust against Python in the package's test suite, skipped when the extension is missing:

- aligned, cascade, transverse B, RC tones, velocity scans, and RC with velocities
- with and without `coupling_tolerance`; monitor states; graded grid; both samplings
- final states, populations, crossings, label gaps and gap times
- repeated initial states, and levels closer than 0.1 Hz, where labelled populations may
  differ but the final states may not
- 1 and 8 threads give identical results
- each unsupported option falls back with its warning; a missing extension raises the error

Limits: infidelity below 1e-10 and populations within 1e-7. The spike reached 3e-13 and
1.2e-8. Then the full existing suite, to show the Python path did not change.

## Step 5: timings and docs

- Repeat the table above through the public function, five repeats after a warmup.
- Update the README, `AGENTS.md`, the investigation document and the Work log.

## Step 6: PyPI release

- Switch the build from `setuptools` to `maturin`, keeping the electric-field data files
  (14 MB with the source) in the package.
- Release workflow modelled on centrex-tlf: wheels for Windows, Linux (`manylinux_2_28`) and
  macOS, plus a source archive. Three wheels instead of centrex-tlf's fifteen.
- Install each wheel on a clean machine for Python 3.11 to 3.14, then run a short scan with
  both backends and load one field file.
- Run the Rust tests on Linux and Windows in the normal test workflow.
- A manual run builds and checks everything without publishing. Only a version tag publishes.
- You set up the PyPI side: account access and trusted publishing or a token. I do not
  handle credentials. The first release also claims the name, which cannot be undone.

One effect on others: installing from git, as the SPA and SPB repositories do now, will need
a Rust compiler from this version on. Their current pinned versions are not affected. They
can switch to the PyPI package.

## When to stop

- After step 2, if the release build is not at least 3x faster than 8 Python workers on
  aligned scans.
- At any step, if a disagreement with Python cannot be explained.

## Choices already made, tell me if you disagree

1. One package: the Rust code ships inside `centrex-state-prep`. Python and Rust then always
   match, and users install one thing. A separate Rust package would keep git installs free
   of a compiler, but two versions would have to be kept in step. Putting it in centrex-tlf
   would tie scan changes to centrex-tlf releases.
2. Work happens on a branch. Nothing is committed, pushed or published until you ask.

## To settle before step 6

1. This repository is a fork of `otimgren/centrex-state-prep`. Agree with its owner that the
   PyPI package is published from here under this name.
2. Whether the name is free on PyPI. Not checked.

## Later

### Improv

Installing there becomes `pip install centrex-state-prep`, once step 6 is done. Then one timing
job on a whole node, submitted by you: 128 Python processes against Rust as 128 x 1, 16 x 8,
8 x 16 and 1 x 128 processes x threads.

Estimated gain on a full node: about 3x with aligned fields, about 1.3x with RC tones.

### Larger RC units (SPA-testing repository, no Rust)

Rows can share a unit when kind, velocity, switching phase, basis size and time grid are
the same. Powers, detunings and `rc_shift` may differ, because `rc_shift` is only a
detuning. The past rounds had plenty to merge:

| Round | Units | Rows per unit | Groups that can merge | Rows per group (min / median / max) |
| --- | ---: | --- | ---: | --- |
| 1 | 13,950 | 1, 2, 3, 11 | 30 | 540 / 819 / 8,910 |
| 2 | 700 | 1, 2, 3 | 20 | 20 / 156 / 156 |
| 3 | 1,460 | 1, 2, 3, 5, 11 | 30 | 10 / 192 / 795 |
| 4 | 710 | 1, 2, 3 | 20 | 10 / 192 / 192 |

1. Add a merge step for new rounds: up to 40 rows per unit, fewer when a group would leave
   cores idle or a unit would not fit the walltime. A 40-row AP2 unit (k = 32, about
   130,000 steps) takes about 53 minutes on one desktop core.
2. Keep one result file per original unit, so collecting and evaluating stay the same.
3. Check: merged and separate rows agree to rounding for one AP1, one AP2 and one
   reference unit.
4. Move new fits to the current package. This changes results, because the same-J fix
   moved single final-fit samples by up to 0.06. Published S20 results stay on `fc46f96`.

Done when: one merged round 4 group reproduces its separate units, and its time per row is
recorded.

One core, RC leakage example with 36 starting states as in S20, ms per timestep:

| Rows per unit | `fc46f96` | Current Python | Rust, one thread |
| ---: | ---: | ---: | ---: |
| 3 | 7.42 ± 0.33 | 5.39 ± 0.20 | 4.85 ± 0.10 |
| 11 | 15.26 ± 0.30 | 9.05 ± 0.07 | 9.27 ± 0.66 |
| 40 | 44.22 ± 0.90 | 24.42 ± 0.42 | 22.62 ± 0.60 |

### Combined basis change in the Python loop

Saves about 15% on aligned 100-point scans. Optional once the backend exists, which already
does this.

## Not planned

- Field functions in Rust: arrays in NumPy already bring the beams to 0.3 us per step.
- Only the per-point solves in Rust: no gain worth having.
- `Simulator.run` in Rust: single runs are short, and it stores full trajectories.
