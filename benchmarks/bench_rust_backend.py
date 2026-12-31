"""Time `run_microwave_scan` with the Rust backend against Python workers.

    .venv/Scripts/python.exe benchmarks/bench_rust_backend.py aligned cascade
    .venv/Scripts/python.exe benchmarks/bench_rust_backend.py --list

Each case runs both backends in turn, after a warmup that also starts the Python workers.
Times are milliseconds per timestep for the whole scan, mean and standard deviation.
"""

import argparse
import statistics
import time
import warnings

import numpy as np
from common import build_spa2_setup, build_spa_cascade_setup

from state_prep import Simulator
from state_prep.electric_fields import ElectricField, Ez_from_csv
from state_prep.hamiltonians import SlowHamiltonian
from state_prep.magnetic_fields import MagneticField


def simulator_from(setup: dict) -> Simulator:
    return Simulator(
        setup["trajectory"],
        setup["electric_field"],
        setup["magnetic_field"],
        setup["initial_states"],
        setup["hamiltonian"],
        setup["microwave_fields"],
    )


def transverse_setup() -> dict:
    """SPA2 with a magnetic field perpendicular to E, so that mF is not conserved."""
    setup = build_spa2_setup()
    B = np.array([0.3, 0.3, 1e-3])
    trajectory = setup["trajectory"]
    setup["magnetic_field"] = MagneticField(lambda R: B, R_t=trajectory.R_t)
    setup["hamiltonian"] = SlowHamiltonian(
        [0, 1, 2, 3], trajectory, setup["electric_field"], setup["magnetic_field"]
    )
    return setup


def rc_setup() -> dict:
    """SPA1 and SPA2 with background fields and rotational-cooling leakage, J up to 4."""
    from centrex_tlf import states

    from state_prep.approximate_states import (
        J0_triplet_0,
        J1_singlet,
        J1_triplet_0,
        J2_singlet,
        J2_triplet_0,
    )
    from state_prep.intensity_profiles import BackgroundField, GaussianBeam
    from state_prep.microwaves import MicrowaveField, Polarization
    from state_prep.trajectory import Trajectory
    from state_prep.utils import calculate_transition_frequency, vector_to_state

    trajectory = Trajectory(np.array([0, 0, -75e-3]), np.array([0, 0, 184.0]), 200e-3)
    Ez = Ez_from_csv()
    B = np.array([0.2, 0.45, 0.1])
    electric = ElectricField(lambda R: np.array([0, 0, Ez(R[2])]), trajectory.R_t)
    magnetic = MagneticField(lambda R: B, R_t=trajectory.R_t)
    hamiltonian = SlowHamiltonian([0, 1, 2, 3, 4], trajectory, electric, magnetic)
    QN = hamiltonian.QN

    def J3(m):
        return 1 * states.UncoupledBasisState(
            J=3, mJ=0, I1=0.5, m1=m, I2=0.5, m2=-m, P=-1, Omega=0,
            electronic_state=states.ElectronicState.X,
        )

    def polarization(*vector):
        unit = np.array(vector) / np.linalg.norm(vector)
        return Polarization(lambda R: unit)

    def frequency(lower, upper, H):
        return calculate_transition_frequency(lower, upper, H, QN)

    centres = np.zeros(3), np.array([0, 0, 1.125 * 25.4e-3])
    low_field = hamiltonian.H_EB(np.zeros(3), np.array([0, 0, 1e-3]))
    f1 = frequency(J0_triplet_0, J1_triplet_0, hamiltonian.H_R(centres[0]))
    f2 = frequency(J1_triplet_0, J2_triplet_0, hamiltonian.H_R(centres[1]))
    f12 = frequency(J1_singlet, J2_singlet, low_field)
    f23 = frequency(J2_singlet, (J3(0.5) - J3(-0.5)) * (1 / np.sqrt(2)), low_field)
    sigma = 25.4e-3 / (2 * np.sqrt(2 * np.log(2)))
    beam1 = GaussianBeam(2e-4, sigma, centres[0], np.array([1.0, 0, 0]), f1)
    beam2 = GaussianBeam(2.8e-4, sigma, centres[1], np.array([0, 1.0, 0]), f2)

    def background(J, beam, centre, pol, f):
        box = BackgroundField([(-1, 1)] * 3, intensity=beam.I_R(centre))
        return MicrowaveField(J, J + 1, box, pol, f, QN=QN, background_field=True)

    fields = [
        MicrowaveField(0, 1, beam1, polarization(0, 0, 1), f1, QN=QN),
        background(0, beam1, centres[0], polarization(0, 0.4, 1), f1),
        MicrowaveField(1, 2, beam2, polarization(0, 0, 1), f2, QN=QN),
        background(1, beam2, centres[1], polarization(0, 0.4, 1), f2),
        background(1, beam2, centres[1], polarization(1, 1, 1), f12),
        background(2, beam2, centres[1], polarization(1, 1, 1), f23),
    ]
    V = np.linalg.eigh(hamiltonian.H_R(trajectory.Rini))[1]
    return dict(
        trajectory=trajectory,
        electric_field=electric,
        magnetic_field=magnetic,
        hamiltonian=hamiltonian,
        microwave_fields=fields,
        initial_states=[vector_to_state(V[:, i], QN) for i in range(4)],
    )


SETUPS = {
    "aligned": build_spa2_setup,
    "cascade": build_spa_cascade_setup,
    "transverse": transverse_setup,
    "rc": rc_setup,
}


def scan_points(setup: str, points: int) -> dict:
    """Detunings and powers that change the outcome from point to point."""
    if setup == "rc":  # SPA2 detuning, and the powers of the stray fields
        prefactors = np.tile([1, 0.01, 1, 0.01, 0.001, 0.001], (points, 1))
        prefactors[:, 3:] *= np.linspace(0.5, 2, points)[:, None]
        detunings = np.zeros((points, 6))
        detunings[:, [2, 3]] = np.linspace(-2e6, 2e6, points)[:, None]
    else:
        prefactors = np.repeat(np.linspace(0.5, 2, points)[:, None], 2, axis=1)
        detunings = np.repeat(np.linspace(-1e6, 1e6, points)[:, None], 2, axis=1)
        if setup == "cascade":
            detunings[:, 1] *= 0.3
    return dict(detunings_hz=detunings, intensity_prefactors=prefactors)


def with_velocities(scan: dict, velocities: np.ndarray) -> dict:
    """Every scan point at every velocity."""
    points = len(scan["detunings_hz"])
    repeated = {name: np.repeat(x, len(velocities), axis=0) for name, x in scan.items()}
    return repeated | {"forward_velocities": np.tile(velocities, points)}


# name: setup, points, velocities, timesteps
CASES = {
    "aligned": ("aligned", 100, 1, 2500),
    "cascade": ("cascade", 100, 1, 1500),
    "transverse": ("transverse", 100, 1, 600),
    "aligned-velocity": ("aligned", 12, 9, 2500),
    "cascade-velocity": ("cascade", 12, 9, 1500),
    "transverse-velocity": ("transverse", 12, 9, 1000),
    "rc": ("rc", 132, 1, 200),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cases", nargs="*", metavar="case", help="default: all; see --list")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--workers", type=int, default=8, help="Python workers and Rust threads")
    args = parser.parse_args()
    if args.list:
        print("\n".join(CASES))
        return
    warnings.simplefilter("ignore")
    print(f"{'case':20s}{'points':>7s}{'python':>16s}{'rust':>16s}{'speedup':>9s}   infidelity")
    for case in args.cases or CASES:
        setup, points, velocities, steps = CASES[case]
        simulator = simulator_from(SETUPS[setup]())
        scan = scan_points(setup, points)
        if velocities > 1:
            scan = with_velocities(scan, np.linspace(150, 220, velocities))
        common = scan | dict(progress=False, allow_multitone_same_manifold=True)
        options = {
            "python": dict(workers=args.workers),
            "rust": dict(backend="rust", threads=args.workers),
        }
        for _ in range(2):  # start the workers
            simulator.run_microwave_scan(N_steps=150, **common, **options["python"])
        times = {name: [] for name in options}
        states = {}
        for repeat in range(args.repeat + 1):
            for name, option in options.items():
                start = time.perf_counter()
                result = simulator.run_microwave_scan(N_steps=steps, **common, **option)
                if repeat:
                    times[name].append((time.perf_counter() - start) * 1e3 / steps)
                states[name] = result.psis_final
        overlap = np.abs((states["python"].conj() * states["rust"]).sum(-1)) ** 2
        cells = [f"{statistics.mean(t):.3f} ± {statistics.stdev(t):.3f}" for t in times.values()]
        speedup = statistics.mean(times["python"]) / statistics.mean(times["rust"])
        print(
            f"{case:20s}{len(overlap):7d}{cells[0]:>16s}{cells[1]:>16s}{speedup:8.1f}x"
            f"   {1 - overlap.min():.0e}",
            flush=True,
        )


if __name__ == "__main__":
    main()
