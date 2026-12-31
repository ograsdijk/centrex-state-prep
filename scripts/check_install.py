"""Check an installed centrex-state-prep: `python -I scripts/check_install.py VERSION`.

Run it in an environment that has only the package. `-I` keeps the source checkout out of
the import path.
"""

import importlib.metadata
import sys
from pathlib import Path

import numpy as np

import state_prep as sp
import state_prep_gpu  # noqa: F401  (imports without PyTorch)
from state_prep.electric_fields import E_SPB_from_pickle


def main() -> None:
    version = importlib.metadata.version("centrex-state-prep")
    assert version == sp.__version__ == sys.argv[1], (version, sp.__version__)
    assert Path(sp.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()), sp.__file__
    assert sp.rust_available(), "the Rust extension is missing"

    # The packaged field files load
    assert np.shape(E_SPB_from_pickle()(0.0)) == (3,)
    assert np.isfinite(sp.Ez_from_csv()(0.0))

    # The same short scan in Python and Rust
    trajectory = sp.Trajectory(np.array([0, 0, -0.02]), np.array([0, 0, 184.0]), 0.02)
    electric = sp.ElectricField(lambda R: np.array([0, 0, 100.0]), trajectory.R_t)
    magnetic = sp.MagneticField(lambda R: np.array([0.1, 0, 0.4]), trajectory.R_t)
    slow = sp.SlowHamiltonian([0, 1, 2], trajectory, electric, magnetic)
    frequency = sp.calculate_transition_frequency(
        sp.J0_singlet, sp.J1_singlet, slow.H_R(np.zeros(3)), slow.QN
    )
    k = np.array([1.0, 0, 0])
    beam = sp.GaussianBeam(5e-4, 0.006, np.zeros(3), k, frequency)
    field = sp.MicrowaveField(
        0, 1, beam, sp.Polarization(lambda R: np.array([0, 0, 1.0]), k), frequency, slow.QN
    )
    simulator = sp.Simulator(trajectory, electric, magnetic, [sp.J0_singlet], slow, [field])
    detunings = np.linspace(-2e5, 2e5, 9)[:, None]
    scans = [
        simulator.run_microwave_scan(
            detunings_hz=detunings,
            intensity_prefactors=np.ones_like(detunings),
            N_steps=1000,
            progress=False,
            backend=backend,
        ).probabilities_final
        for backend in ("python", "rust")
    ]
    driven = 1 - scans[0].max(axis=-1).min()
    difference = np.abs(scans[0] - scans[1]).max()
    assert driven > 0.05 and difference < 1e-6, (driven, difference)
    print(f"{version} on Python {sys.version.split()[0]}: passed, Rust - Python {difference:.0e}, driven {driven:.2f}")


if __name__ == "__main__":
    main()
