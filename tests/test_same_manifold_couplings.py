"""One microwave tone in a DC field, described in two rotating frames.

The DC field mixes J, so rotating a microwave coupling into the field-dressed basis
creates elements within one J manifold. They oscillate at the carrier in the lab, but
are static in the frame of their own tone. Frame A puts the frame on the tone; frame B
puts it on an unpowered tone 5 MHz away, against which the drive beats. Populations
must not depend on the frame. Keeping the same-J elements changes populations by 0.16 here, against 1e-4 without them.
"""
import numpy as np
import pytest

import state_prep.simulator as module
from state_prep import MicrowaveField, Polarization, Simulator, Trajectory
from state_prep import approximate_states as approx
from state_prep.electric_fields import ElectricField
from state_prep.hamiltonians import SlowHamiltonian
from state_prep.intensity_profiles import BackgroundField
from state_prep.magnetic_fields import MagneticField
from state_prep.utils import calculate_transition_frequency

FRAME_OFFSET = 5e6
DETUNING = 1e6  # Off resonance, where a level shift changes populations most.
N_STEPS = 3000


@pytest.fixture(scope="module")
def dc_setup():
    trajectory = Trajectory(np.zeros(3), np.array([0.0, 0.0, 200.0]), zfin=1e-3)  # 5 us
    electric = ElectricField(lambda R: np.array([0.0, 0.0, 250.0]), trajectory.R_t)
    magnetic = MagneticField(lambda R: np.array([0.0, 0.0, 1e-3]), trajectory.R_t)
    hamiltonian = SlowHamiltonian([0, 1, 2], trajectory, electric, magnetic)
    carrier = calculate_transition_frequency(
        approx.J0_triplet_0, approx.J1_triplet_0, hamiltonian.H_R(np.zeros(3)), hamiltonian.QN
    )

    def tone(frequency):
        return MicrowaveField(
            0, 1, BackgroundField([(-1.0, 1.0)] * 3, intensity=30.0),
            Polarization(lambda R: np.array([0.0, 0.0, 1.0])), frequency, hamiltonian.QN,
        )

    return dict(
        trajectory=trajectory, electric_field=electric, magnetic_field=magnetic,
        initial_states=[approx.J0_singlet, approx.J0_triplet_0], hamiltonian=hamiltonian,
        frame_a=[tone(carrier)], frame_b=[tone(carrier + FRAME_OFFSET), tone(carrier)],
    )


def _simulator(setup, fields):
    return Simulator(setup["trajectory"], setup["electric_field"], setup["magnetic_field"],
                     setup["initial_states"], setup["hamiltonian"], fields)


def _scan(setup, frame, N_steps=N_STEPS, **options):
    fields = setup[frame]
    power = np.ones((1, 1)) if frame == "frame_a" else np.array([[0.0, 1.0]])
    result = _simulator(setup, fields).run_microwave_scan(
        detunings_hz=np.full_like(power, DETUNING), intensity_prefactors=power, N_steps=N_steps,
        progress=False, allow_multitone_same_manifold=True, **options)
    return np.abs(result.psis_final[0]) ** 2


@pytest.mark.parametrize("options", [{}, {"coupling_tolerance": 1e-8}, {"propagator": "magnus"}])
def test_cpu_populations_do_not_depend_on_the_frame(dc_setup, options):
    a, b = _scan(dc_setup, "frame_a", **options), _scan(dc_setup, "frame_b", **options)
    assert a[:, 4:].sum(-1).max() > 0.1, "drive must move population"
    np.testing.assert_allclose(a, b, atol=1e-3)


def test_keeping_same_manifold_elements_fails_the_check(dc_setup, monkeypatch):
    monkeypatch.setattr(module, "_manifold_labels", lambda QN: None)
    a, b = _scan(dc_setup, "frame_a"), _scan(dc_setup, "frame_b")
    assert np.abs(a - b).max() > 0.1


def test_run_matches_the_scan(dc_setup):
    simulator = _simulator(dc_setup, dc_setup["frame_a"])
    result = simulator.run(N_steps=500, progress=False)
    scan = simulator.run_microwave_scan(detunings_hz=0.0, intensity_prefactors=1.0, N_steps=500, progress=False)
    np.testing.assert_allclose(result.psis[-1], scan.psis_final[0], atol=1e-6)


@pytest.mark.parametrize("explicit_labels", [True, False])
def test_gpu_populations_match_in_both_frames(dc_setup, explicit_labels):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from multitone_setup import prepare_multitone_inputs
    from state_prep_gpu import simulate_batched_multitone_shared_slow
    from state_prep_gpu.simulator import simulate_batched_scalar_microwaves_shared_slow

    powers = {"frame_a": np.ones((1, 1)), "frame_b": np.array([[0.0, 1.0]])}
    for frame, power in powers.items():
        inputs = prepare_multitone_inputs(dict(dc_setup, microwave_fields=dc_setup[frame]),
                                          np.full_like(power, DETUNING), power, steps=300)
        if not explicit_labels:
            del inputs["manifolds"]
        psi = simulate_batched_multitone_shared_slow(**inputs).psi_final[0]
        expected = _scan(dc_setup, frame, N_steps=300)
        np.testing.assert_allclose(psi.abs().square().cpu().numpy(), expected, atol=1e-5)
        if frame == "frame_a":
            upper = inputs.pop("H_mu_upper_fields")
            del inputs["sample_times"], inputs["beat_angular_frequencies"]
            psi = simulate_batched_scalar_microwaves_shared_slow(
                **inputs, H_mu_base_fields=upper + upper.mH).psi_final[0]
            np.testing.assert_allclose(psi.abs().square().cpu().numpy(), expected, atol=1e-5)


def test_frame_assignment_follows_levels_through_a_crossing():
    manifolds = np.array([0, 1, 1])
    V = np.array([[0.1, 1.0, 0.0], [1.0, -0.1, 0.0], [0.0, 0.0, 1.0]])
    # Starting level 0 now sits second in energy: columns belong to starting levels 1, 0, 2.
    basis, order = module._rotating_frame_basis(V, np.array([2.0, 1.0, 3.0]), manifolds)
    np.testing.assert_array_equal(order, [1, 0, 2])
    np.testing.assert_array_equal(basis, [[0, 1, 0], [1, 0, 0], [0, 0, 1]])
    basis, order = module._rotating_frame_basis(V[:, [1, 0, 2]], np.array([1.0, 2.0, 3.0]), manifolds)
    assert order is None
    np.testing.assert_array_equal(basis, np.eye(3))


def test_coarse_beat_warns_and_resolved_beat_does_not(dc_setup, recwarn):
    fields = dc_setup["frame_b"]
    options = dict(detunings_hz=np.zeros((1, 2)), progress=False, allow_multitone_same_manifold=True)
    sim = _simulator(dc_setup, fields)
    with pytest.warns(module.UnresolvedBeatWarning, match="N_steps=83 "):
        sim.run_microwave_scan(**options, intensity_prefactors=np.array([[0.0, 1.0]]), N_steps=20)
    recwarn.clear()
    sim.run_microwave_scan(**options, intensity_prefactors=np.array([[0.0, 1.0]]), N_steps=100)
    sim.run_microwave_scan(**options, intensity_prefactors=np.array([[1.0, 0.0]]), N_steps=20)
    assert not [w for w in recwarn if issubclass(w.category, module.UnresolvedBeatWarning)]
