# Changelog

Notes for earlier versions are on the
[releases page](https://github.com/ograsdijk/centrex-state-prep/releases).

## 0.4.0

First version on PyPI. Results can differ from 0.3.0: two errors in the microwave couplings are
fixed. Rerun simulations before comparing them with older output.

### Fixes that change results

- The x component of the microwave field had the wrong sign relative to y, z and the DC fields.
  Tilted linear polarizations acted as their mirror image: `(1, 1, 0)` as `(-1, 1, 0)`.
  Polarizations along x, y or z alone and circular light in the x-y plane are not affected. In the
  RC leakage example, J populations change by up to 0.12.
- Two small errors in the rotating frame are corrected: mixing of J manifolds by a changing
  electric field was applied without its rotation, and the microwave coupling was slightly too
  strong in an electric field. Populations in the examples change by at most 0.0014.
- `E_field_lens` returns the shape of the position it gets, `(3,)` instead of `(3, 1)`, so it can
  be added to other fields.

### Fixed

- The packaged SPB field files load with SciPy 1.18, which no longer reads the old format.

### New

- `run_microwave_scan(..., backend="rust")` runs scans in compiled code: 7 to 18 times faster than
  8 Python workers for about 100 scan points on 8 cores. Python stays the default.
- `propagator="beat_averaged"` and `"beat_averaged_6"` need fewer time steps for scans with
  beating tones, in Python, Rust and GPU scans.
- Scans rotate the axes about z when that makes the Hamiltonian real, for example with a tilted
  magnetic field. This is faster and does not change results.
- `MagneticField.plot` can plot against position and returns its data, as `ElectricField.plot`
  does.

### Removed

- `SlowHamiltonianOld`, `make_hamiltonian` and `make_QN`: use `SlowHamiltonian`.
- `make_H_mu` and `calculate_microwave_ME`: use `MicrowaveField.H_list`.

### Installation

- `pip install centrex-state-prep` includes the Rust backend. Installing from the source or from
  git now needs a [Rust compiler](https://rustup.rs). Version 1.101.0 crashes on Windows while
  compiling a dependency; 1.99.1 works.
- Requires `centrex-tlf` 0.4.5 or newer, which now supplies the microwave couplings and several
  helpers that were duplicated here.
- `ipykernel` is only installed with the `examples` extra, and `astropy` is no longer required.
