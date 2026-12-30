"""Several carriers on one J transition: telling them apart, and beats in `Simulator.run`.

Populations are compared in the field-dressed levels. Those of bare J states contain an
interference term that depends on the rotating frame when a DC field is on.
"""
import numpy as np
import pytest

from state_prep import MicrowaveField, Polarization, Simulator, Trajectory, UnresolvedBeatWarning
from state_prep import approximate_states as approx
from state_prep.electric_fields import ElectricField
from state_prep.hamiltonians import SlowHamiltonian
from state_prep.intensity_profiles import BackgroundField
from state_prep.magnetic_fields import MagneticField
from state_prep.microwaves import manifolds_with_several_carriers, same_carrier
from state_prep.utils import calculate_transition_frequency

N_STEPS = 1000


@pytest.fixture(scope="module")
def setup():
    trajectory = Trajectory(np.zeros(3), np.array([0.0, 0.0, 200.0]), zfin=1e-3)  # 5 us
    electric = ElectricField(lambda R: np.array([0.0, 0.0, 250.0]), trajectory.R_t)
    magnetic = MagneticField(lambda R: np.array([0.0, 0.0, 1e-3]), trajectory.R_t)
    hamiltonian = SlowHamiltonian([0, 1, 2], trajectory, electric, magnetic)
    resonance = calculate_transition_frequency(
        approx.J0_triplet_0, approx.J1_triplet_0, hamiltonian.H_R(np.zeros(3)), hamiltonian.QN
    )

    def tone(offset, intensity=30.0, polarization=(0.0, 0.0, 1.0)):
        p = np.array(polarization) / np.linalg.norm(polarization)
        return MicrowaveField(0, 1, BackgroundField([(-1.0, 1.0)] * 3, intensity=intensity),
                              Polarization(lambda R: p), resonance + offset, hamiltonian.QN)

    def simulator(fields):
        return Simulator(trajectory, electric, magnetic, [approx.J0_singlet, approx.J0_triplet_0],
                         hamiltonian, fields)

    return dict(tone=tone, simulator=simulator, trajectory=trajectory, electric_field=electric,
                magnetic_field=magnetic, hamiltonian=hamiltonian,
                initial_states=[approx.J0_singlet, approx.J0_triplet_0])


def scan(simulator, **options):
    n = len(simulator.microwave_fields)
    return simulator.run_microwave_scan(
        detunings_hz=np.zeros((1, n)), intensity_prefactors=np.ones((1, n)), N_steps=N_STEPS,
        progress=False, allow_multitone_same_manifold=True, **options)


def run(simulator, N_steps=N_STEPS, **options):
    return simulator.run(N_steps=N_steps, progress=False, allow_multitone_same_manifold=True, **options)


def test_same_carrier_only_absorbs_rounding():
    f = 26.67e9
    assert same_carrier(f, f * (1 + 2e-16))
    assert not same_carrier(f, f + 1.0)
    assert not same_carrier(f, f + 100e3)


def test_manifolds_with_several_carriers(setup):
    tone = setup["tone"]
    assert manifolds_with_several_carriers([tone(0), tone(0, intensity=1.0)]) == []
    assert manifolds_with_several_carriers([tone(0), tone(0), tone(100e3)]) == [1]


@pytest.mark.parametrize("offset", [10e3, 100e3, 3e6])
@pytest.mark.parametrize("solve", [run, scan])
def test_populations_do_not_depend_on_the_frame(setup, solve, offset):
    drive = setup["tone"](1e6)
    unpowered = setup["tone"](1e6 + offset, intensity=0.0)
    alone = np.squeeze(solve(setup["simulator"]([drive])).probabilities_final)
    beating = np.squeeze(solve(setup["simulator"]([unpowered, drive])).probabilities_final)
    assert alone[:, 4:].sum(-1).max() > 0.1, "drive must move population"
    np.testing.assert_allclose(beating, alone, atol=1e-3)


@pytest.mark.parametrize("offset", [100e3, 3e6])
@pytest.mark.parametrize("block_eigh", [True, False])
def test_run_matches_scan_with_two_powered_tones(setup, offset, block_eigh):
    tone = setup["tone"]
    simulator = setup["simulator"]([tone(0), tone(0, 1.0, (0, 0.4, 1)), tone(offset, 10.0, (1, 1j, 1))])
    result = run(simulator, block_eigh=block_eigh)
    np.testing.assert_allclose(result.psis[-1], scan(simulator).psis_final[0], atol=1e-8)
    one_tone = run(setup["simulator"](simulator.microwave_fields[:2]))
    assert np.abs(result.probabilities_final - one_tone.probabilities_final).max() > 1e-2


def test_run_matches_scan_for_spa2_with_rc_tone(spa2_setup, multitone_fields):
    simulator = Simulator(
        spa2_setup["trajectory"], spa2_setup["electric_field"], spa2_setup["magnetic_field"],
        spa2_setup["initial_states"], spa2_setup["hamiltonian"], multitone_fields)
    assert manifolds_with_several_carriers(multitone_fields)
    with pytest.warns(UnresolvedBeatWarning):  # Few steps: this only compares the two routes.
        result = run(simulator, N_steps=200)
        n = len(multitone_fields)
        expected = simulator.run_microwave_scan(
            detunings_hz=np.zeros((1, n)), intensity_prefactors=np.ones((1, n)), N_steps=200,
            progress=False, allow_multitone_same_manifold=True)
    np.testing.assert_allclose(result.psis[-1], expected.psis_final[0], atol=1e-8)


def test_run_requires_the_option_and_warns_about_coarse_steps(setup):
    simulator = setup["simulator"]([setup["tone"](0), setup["tone"](100e3)])
    with pytest.raises(ValueError, match="allow_multitone_same_manifold"):
        simulator.run(N_steps=10, progress=False)
    fast = setup["simulator"]([setup["tone"](0), setup["tone"](5e6)])
    with pytest.warns(UnresolvedBeatWarning) as caught:
        run(fast, N_steps=20)
    assert caught[0].filename == __file__


def test_scan_rejects_slightly_different_detunings_on_one_carrier(setup):
    simulator = setup["simulator"]([setup["tone"](0), setup["tone"](0)])
    with pytest.raises(ValueError, match="detuning"):
        simulator.run_microwave_scan(detunings_hz=np.array([[1e6, 1e6 + 5]]),
                                     intensity_prefactors=np.ones((1, 2)), N_steps=10, progress=False)


def test_gpu_matches_run_for_close_carriers(setup):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from multitone_setup import prepare_multitone_inputs
    from state_prep_gpu import simulate_batched_multitone_shared_slow

    fields = [setup["tone"](0), setup["tone"](100e3, 10.0)]
    inputs = prepare_multitone_inputs(dict(setup, microwave_fields=fields), np.zeros((1, 2)),
                                      np.ones((1, 2)), steps=300)
    psi = simulate_batched_multitone_shared_slow(**inputs).psi_final[0].cpu().numpy()
    result = run(setup["simulator"](fields), N_steps=300)
    np.testing.assert_allclose(np.abs(psi) ** 2, np.abs(result.psis[-1]) ** 2, atol=1e-6)
