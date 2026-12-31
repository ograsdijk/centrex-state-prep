from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import centrex_tlf
import numpy as np
from centrex_tlf.constants import XConstants
from centrex_tlf.hamiltonian.matrix_elements_electric_dipole import (
    generate_ED_ME_mixed_state as calculate_ED_ME_mixed_state,
)
from centrex_tlf.hamiltonian.wigner import threej_f
from centrex_tlf.states import State
from scipy import constants
from scipy.differentiate import derivative

from .intensity_profiles import Intensity


@dataclass
class Polarization:
    """
    Class for representing polarization of microwave fields.

    By default the longitudinal component assumes that `p_R_main` is given in the xyz
    axes of the SPB setups (z along lab X, x along lab Z), while `k_vec` and positions
    are in lab axes. With `p_R_main` in lab axes, as in the SPA setups, it takes the
    field gradient along the wrong direction; on the beam axis the result is zero.
    `BeamPolarization` handles both cases.
    """

    p_R_main: Callable  # Main component of polarization
    k_vec: np.ndarray = None  # k-vector for field
    f_long: float = 1  # Factor that multiplies longitudinal component
    dir_long: np.ndarray = None
    basis_conversion: Tuple = (
        np.array([0, 0, 1]),
        -np.array([0, 1, 0]),
        np.array([1, 0, 0]),
    )

    def __post_init__(
        self,
    ):
        if self.k_vec is not None:
            # # Check that k-vector and polarization are orthogonal
            # err_msg = "k-vector and main polarization should be orthogonal: "
            # dot = np.abs(self.p_R_main(np.array((0, 0, 0))) @ self.k_vec)
            # assert dot < 1e-6, err_msg + str(dot)

            # Check that k-vector is normalized
            err_msg = "k-vector not normalized"
            assert np.isclose(np.sum(np.abs(self.k_vec) ** 2), 1.0, rtol=0, atol=1e-9), err_msg

    def get_long_pol(self, R: np.ndarray, ip: Intensity, freq: float) -> np.ndarray:
        """
        Returns the longitudinal polarization component.

        inputs:
        R = position where longitudinal polarization is to be calculated
        ip = intensity profile of microwaves
        freq = Frequency of microwaves
        dir = direction of longitudinal polarization if other than k-vector
              (useful if using multiple bases)
        """
        # Take div of E_R along main polarization
        div = 0
        p_main_ini = self.p_R_main(R)

        # Convert polarization vector to XYZ basis using the provided basis conversion
        # vector
        p_main = np.array(
            [
                np.dot(self.basis_conversion[0], p_main_ini),
                np.dot(self.basis_conversion[1], p_main_ini),
                np.dot(self.basis_conversion[2], p_main_ini),
            ]
        )
        # print(p_main)

        # Calculate each component of divergence
        E_center = ip.E_R(R=ip.R0)
        for i in range(3):
            unit_vec = np.zeros(R.shape)
            unit_vec[i] = 1
            # func = lambda x: (ip.E_R(R=(R + x * unit_vec)) / ip.E_R(R=ip.R0))

            dx = 1e-5
            deriv = (
                (ip.E_R(R=(R + dx / 2 * unit_vec)) - ip.E_R(R=(R - dx / 2 * unit_vec)))
                / E_center
                / dx
            )

            # print(deriv*p_main[i])

            div += deriv * p_main[i]

        # Calculate wavenumber for field
        k = 2 * np.pi * freq / constants.c

        # Scale polarization vector appropriately
        if k != 0:
            p_long = -div / (1j * k)

        else:
            p_long = 0

        # Define the direction of the longitudinal polarization component
        # in the xyz-coordinates
        direction = self.k_vec if self.dir_long is None else self.dir_long

        return self.f_long * p_long * direction

    def p_R(self, R: np.ndarray, ip: Intensity = None, freq: float = 0) -> np.ndarray:
        """
        Calculate polarization vector at given point and return it
        """
        # If no spatial electric field, specified, ignore any longitudinal component
        # from spatial variation
        if (not ip) or self.k_vec is None:
            return self.p_R_main(R)

        else:
            # Calculate main component of polarization
            p_main = self.p_R_main(R)

            # Calculate longitudinal component
            p_long = self.get_long_pol(R, ip, freq)

            # Normalize polarization vector
            p = p_main + p_long
            p = p / np.sqrt(np.sum(np.abs(p) ** 2))

            return p


#: `lab_to_solver` for setups whose fields and states use the SPB axes: z along the lab X
#: axis and x along the lab Z axis, the same as `ElectricField.R_to_r`.
SPB_AXES = np.array([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])


class BeamPolarization:
    """
    Polarization of a beam of finite width, with its field component along the beam.

    A beam that gets weaker along its polarization must have a component along k, because
    div E = 0. For the main field E and polarization p this is `i (p . grad E) / (k E)`
    relative to the local main field: 90 degrees out of phase, zero at the beam centre and
    opposite on its two sides. It is of first order in 1 / (k * beam width). For a Gaussian
    beam of 10.8 mm it is within 3% of the exact value at 26.7 GHz, and within 14% (too
    small) at 13.3 GHz, up to two sigma from the centre.

    `p_R_main` is not normalised here, so use a unit vector. The component along the beam is
    added to it, and the main field therefore stays that of the intensity profile.

    inputs:
    p_R_main      : main polarization, a vector or a function of position, in the axes used
                    for the DC fields and states
    k_vec         : direction of travel in lab axes, the same as `k` of the intensity profile
    f_long        : factor on the component along the beam; 0 leaves it out
    lab_to_solver : rotation from lab axes to the axes of `p_R_main`. The default is for
                    setups entirely in lab axes; use `SPB_AXES` for the SPB examples
    """

    def __init__(
        self,
        p_R_main,
        k_vec: np.ndarray,
        f_long: float = 1.0,
        lab_to_solver: Optional[np.ndarray] = None,
    ) -> None:
        if not callable(p_R_main):
            vector = np.array(p_R_main)
            p_R_main = lambda R: vector
        self.p_R_main = p_R_main
        self.k_vec = np.array(k_vec, dtype=float)
        self.f_long = f_long
        self.lab_to_solver = np.eye(3) if lab_to_solver is None else np.array(lab_to_solver)
        if not np.isclose(np.linalg.norm(self.k_vec), 1.0, rtol=0, atol=1e-9):
            raise ValueError("k_vec must be a unit vector")
        if not np.allclose(self.lab_to_solver @ self.lab_to_solver.T, np.eye(3)):
            raise ValueError("lab_to_solver must be a rotation matrix")

    def p_R(self, R: np.ndarray, ip: Intensity = None, freq: float = 0) -> np.ndarray:
        """
        Polarization at position R, relative to the local main field of `ip`.
        """
        p_main = np.asarray(self.p_R_main(R), dtype=complex)
        if ip is None or not freq or not self.f_long:
            return p_main

        p_lab = self.lab_to_solver.T @ p_main
        if abs(p_lab @ self.k_vec) > 1e-6 * np.linalg.norm(p_lab):
            raise ValueError(
                "The main polarization must be perpendicular to k_vec. Check that both use "
                "the same axes, or set lab_to_solver."
            )
        E = ip.E_R(R)
        if E == 0:
            return p_main

        # p . grad E, from central differences along each lab axis
        step = 1e-5
        gradient = np.array(
            [(ip.E_R(R + d) - ip.E_R(R - d)) / step for d in step / 2 * np.eye(3)]
        )
        k = 2 * np.pi * freq / constants.c
        p_long = self.f_long * -(p_lab @ gradient) / (1j * k * E)
        return p_main + p_long * (self.lab_to_solver @ self.k_vec)


def _field_sampler(E_t: Callable, p_t: Callable, cache: Optional[dict]) -> Callable:
    """Return `t -> (E, p)`, remembering each sampled time in `cache` if given."""
    if cache is None:
        return lambda t: (E_t(t), p_t(t))

    def sample(t: float) -> tuple:
        values = cache.get(t)
        if values is None:
            values = cache[t] = (E_t(t), p_t(t))
        return values

    return sample


class MicrowaveField:
    """
    Class to represent microwave fields.
    """

    def __init__(
        self,
        Jg: int,
        Je: int,
        intensity: Intensity,
        polarization: Polarization,
        muW_freq: float,
        QN: List[centrex_tlf.states.UncoupledBasisState],
        background_field: bool = False,
    ) -> None:
        self.Jg = Jg  # J for ground state
        self.Je = Je  # J for excited state
        self.intensity = intensity  # Spatial dependence of microwave intensity
        self.polarization = polarization  # Polarization of microwave field
        self.muW_freq = muW_freq  # Frequency of microwaves
        self.generate_coupling_matrices(QN)  # Couplings for x,y,z-polarized microwaves
        self.QN = QN
        self.generate_D(QN)  # Matrix for shifting energies in rotating frame
        self.background_field = (
            background_field  # Flag to show if field is a background field
        )

    def get_H_t_func(
        self,
        R_t: Callable,
        QN: List[centrex_tlf.states.UncoupledBasisState],
        cache: Optional[dict] = None,
        azimuth: float = 0.0,
    ) -> Callable:
        """
        Returns a function that gives Hamiltonian for the microwave field as a
        function of time.

        `cache` is an optional dict in which the field amplitude and polarization
        are kept per sampled time. Pass the same dict when the same times are
        evaluated again; use a new one if the field or trajectory changes.

        The field is `Re(p E exp(-i omega t))`, so the elements that raise J (lower
        triangle) contain `p` and those that lower it contain its complex conjugate.
        A travelling wave has the phase `exp(+i k . R)`, and (1, i, 0) raises mF by one
        when J goes up.

        `azimuth` gives the Hamiltonian in axes rotated about z by that angle.
        """
        # Find the electric field due to the microwaves as a function of time
        E_mu_t = lambda t: self.intensity.E_R(R_t(t))
        self.E_t = E_mu_t

        # Find polarization as a function of time:
        p_mu_t = lambda t: self.polarization.p_R(R_t(t), self.intensity, self.muW_freq)
        self.p_t = p_mu_t
        sample = _field_sampler(E_mu_t, p_mu_t, cache)
        if azimuth:
            from .field_rotation import rotate_about_z

        # Find upper and lower triangular parts of coupling matrices
        Hu_x, Hu_y, Hu_z = tuple([np.triu(H) for H in self.H_list])
        Hl_x, Hl_y, Hl_z = tuple([np.tril(H) for H in self.H_list])

        def H_t(t: float) -> np.ndarray:
            E, p = sample(t)
            if azimuth:
                p = rotate_about_z(p, azimuth)
            pd = p.conj()

            return (2 * np.pi * XConstants.D_TlF * E / 2) * (
                (pd[0] * Hu_x + pd[1] * Hu_y + pd[2] * Hu_z)
                + (p[0] * Hl_x + p[1] * Hl_y + p[2] * Hl_z)
            )

        return H_t

    def get_resonant_t_func(
        self,
        R_t: Callable,
        cache: Optional[dict] = None,
        azimuth: float = 0.0,
    ) -> Callable:
        """
        Returns the part of the field Hamiltonian that oscillates as exp(+i omega t).

        It has the conjugate polarization in both triangles, so it is not Hermitian for
        a complex polarization; its adjoint is the exp(-i omega t) part. Between bare
        states only the upper triangle is near resonance, as in `get_H_t_func`. States
        that the DC field mixes also need the lower triangle: a small admixture of the
        higher J in the lower state, and of the lower J in the higher state, is driven
        at the same frequency. `cache` and `azimuth` are as in `get_H_t_func`.
        """
        E_mu_t = lambda t: self.intensity.E_R(R_t(t))
        p_mu_t = lambda t: self.polarization.p_R(R_t(t), self.intensity, self.muW_freq)
        sample = _field_sampler(E_mu_t, p_mu_t, cache)
        H_x, H_y, H_z = self.H_list
        if azimuth:
            from .field_rotation import rotate_about_z

        def H_t(t: float) -> np.ndarray:
            E, p = sample(t)
            if azimuth:
                p = rotate_about_z(p, azimuth)
            pd = p.conj()
            return (2 * np.pi * XConstants.D_TlF * E / 2) * (
                pd[0] * H_x + pd[1] * H_y + pd[2] * H_z
            )

        return H_t

    def get_H_t_components_func(
        self,
        R_t: Callable,
        QN: List[centrex_tlf.states.UncoupledBasisState],
        cache: Optional[dict] = None,
    ) -> Callable:
        """
        Returns a function for the upper/lower rotating-wave coupling components.

        The sum of the returned components is identical to `get_H_t_func(t)`.
        Keeping them separate lets callers attach a relative beat phase for
        multi-tone fields on the same rotational manifold without rebuilding
        matrix elements element-by-element. `cache` is as in `get_H_t_func`.
        """
        E_mu_t = lambda t: self.intensity.E_R(R_t(t))
        self.E_t = E_mu_t

        p_mu_t = lambda t: self.polarization.p_R(R_t(t), self.intensity, self.muW_freq)
        self.p_t = p_mu_t
        sample = _field_sampler(E_mu_t, p_mu_t, cache)

        Hu_x, Hu_y, Hu_z = tuple([np.triu(H) for H in self.H_list])
        Hl_x, Hl_y, Hl_z = tuple([np.tril(H) for H in self.H_list])

        def H_components_t(t: float) -> tuple[np.ndarray, np.ndarray]:
            E, p = sample(t)
            pd = p.conj()
            prefactor = 2 * np.pi * XConstants.D_TlF * E / 2
            upper = prefactor * (pd[0] * Hu_x + pd[1] * Hu_y + pd[2] * Hu_z)
            lower = prefactor * (p[0] * Hl_x + p[1] * Hl_y + p[2] * Hl_z)
            return upper, lower

        return H_components_t

    def generate_coupling_matrices(
        self, QN: List[centrex_tlf.states.UncoupledBasisState]
    ) -> None:
        """
        Generates list of coupling Hamiltonians for x,y,z polarized microwaves
        coupling Jg to Je in basis defined by QN.
        """
        Jg = self.Jg
        Je = self.Je

        # Loop over possible polarizations and generate coupling matrices
        H_list = []
        for i in range(0, 3):
            # Generate polarization vector
            pol_vec = np.array([0, 0, 0])
            pol_vec[i] = 1

            # Generate coupling matrix
            H = make_H_mu(Je, Jg, QN, pol_vec=pol_vec)

            # Remove small components
            H[np.abs(H) < 1e-3 * np.max(np.abs(H))] = 0

            # Check that matrix is Hermitian
            is_hermitian = np.allclose(H, H.conj().T)
            if not is_hermitian:
                print(
                    "Warning: Microwave coupling matrix {} is not Hermitian!".format(i)
                )

            # Append to list of coupling matrices
            H_list.append(H)

        self.H_list = H_list

    def generate_D(
        self, QN: List[centrex_tlf.states.State], omega: float = None
    ) -> None:
        """
        Generates a diagonal matrix that is used to shift energies in the rotating frame
        """
        Je = self.Je
        if not omega:
            omega = 2 * np.pi * self.muW_freq

        # Generate the shift matrix
        D = np.zeros((len(QN), len(QN)))
        for i in range(len(QN)):
            if QN[i].J == Je:
                D[i, i] = -omega

        self.D = D

    @staticmethod
    def _matrix_element(state1: State, state2: State, pol_vec: np.ndarray) -> complex:
        """
        Angular matrix element between the two states, in either order.

        With circular polarization <1|d.p|2> and <2|d.p|1> differ. The Hamiltonian
        in `get_H_t_func` has conj(p) with the lower J on the left. centrex_tlf counts
        the y component with the opposite sign there.
        """
        lower, upper = sorted((state1, state2), key=lambda state: state.largest.J)
        pol_vec = np.conj(pol_vec) * np.array([1, -1, 1])
        return calculate_ED_ME_mixed_state(
            lower.transform_to_coupled(), upper.transform_to_coupled(), pol_vec=pol_vec
        )

    def calculate_microwave_power(
        self,
        state1: State,
        state2: State,
        Omega: float,
        R: np.ndarray,
    ) -> float:
        """
        Calculates the microwave power required to have Rabi rate Omega for the microwave
        transition between state1 and state2 at position R assuming polarization is
        fully along p_main.
        """

        # Calculate electric field magnitude at R for 1W of total power
        E = self.intensity.E_R(R, power=1.0)

        # Determine main polarization component of microwave field at given point
        pol_vec = self.polarization.p_R_main(R)

        # Calculate the angular part of the matrix element between the states
        ME = self._matrix_element(state1, state2, pol_vec)

        # Calculate the Rabi rate for P = 1W (in Hz)
        Omega1W = 2 * np.pi * np.abs(ME) * XConstants.D_TlF * E / 2

        # Determine what power is required (Omega \propto sqrt(Power))
        power_req = (Omega / Omega1W) ** 2

        self.intensity.power = power_req

    def calculate_rabi_rate(
        self,
        state1: State,
        state2: State,
        power: float,
        R: np.ndarray,
    ) -> float:
        """
        Calculates the Rabi rate for given power for the microwave
        transition between state1 and state2 at position R assuming polarization is
        fully along p_main.

        returns:
        Omega = Rabi rate for given power in 2pi*Hz
        """

        # Calculate electric field magnitude at R
        E = self.intensity.E_R(R, power=power)

        # Determine main polarization component of microwave field at given point
        pol_vec = self.polarization.p_R_main(R)

        # Calculate the angular part of the matrix element between the states
        ME = self._matrix_element(state1, state2, pol_vec)

        # Calculate the Rabi rate for P = 1W (in Hz)
        Omega = 2 * np.pi * np.abs(ME) * XConstants.D_TlF * E / 2

        return Omega

    def set_frequency(self, freq: float) -> None:
        """
        Sets the frequency for the microwave field.

        inputs:
        freq = microwave frequency in Hz
        """
        self.muW_freq = freq
        self.generate_D(self.QN)

    def set_position(self, R0: np.ndarray) -> None:
        """
        Sets the central position for the microwave intensity profile.
        """
        self.intensity.R0 = R0

    def set_power(self, power: float) -> None:
        """
        Sets the power for the microwaves.
        """
        self.intensity.power = power


def make_H_mu(J1, J2, QN, pol_vec=np.array((0, 0, 1))):
    """
    Function that generates Hamiltonian for microwave transitions between J1 and J2 (all hyperfine states) for given
    polarization of microwaves: <i|d.p|j> in units of the dipole moment, with d the same vector as in the Stark
    Hamiltonian (up to one overall sign)

    inputs:
    J1 = J of the lower rotational state being coupled
    J2 = J of upper rotational state being coupled
    QN = Quantum numbers of each index (defines basis fo matrices and vectors)
    pol_vec = vector describing polarization

    returns:
    H_mu = Hamiltonian describing coupling between

    """
    # Figure out how many states there are in the system
    N_states = len(QN)

    # Initialize a Hamiltonian
    H_mu = np.zeros((N_states, N_states), dtype=complex)

    # Start looping over states and calculate microwave matrix elements between them
    for i in range(0, N_states):
        state1 = QN[i]

        for j in range(i, N_states):
            state2 = QN[j]

            # Check that the states have the correct values of J
            if (state1.J == J1 and state2.J == J2) or (
                state1.J == J2 and state2.J == J1
            ):
                # Calculate matrix element between the two states
                H_mu[i, j] = calculate_microwave_ME(
                    state1, state2, reduced=False, pol_vec=pol_vec
                )

    # Make H_mu hermitian
    H_mu = (H_mu + np.conj(H_mu.T)) - np.diag(np.diag(H_mu))

    # return the coupling matrix
    return H_mu


def calculate_microwave_ME(state1, state2, reduced=False, pol_vec=np.array((0, 0, 1))):
    """
    Function that evaluates the microwave matrix element between two states, state1 and state2, for a given polarization
    of the microwaves

    inputs:
    state1 = an UncoupledBasisState object
    state2 = an UncoupledBasisState object
    reduced = boolean that determines if the function returns reduced or full matrix element
    pol_vec = np.array describing the orientation of the microwave polarization in cartesian coordinates

    returns:
    Microwave matrix element between state 1 and state2
    """

    # Find quantum numbers for ground state
    J = float(state1.J)
    mJ = float(state1.mJ)
    I1 = float(state1.I1)
    m1 = float(state1.m1)
    I2 = float(state1.I2)
    m2 = float(state1.m2)

    # Find quantum numbers of excited state
    Jprime = float(state2.J)
    mJprime = float(state2.mJ)
    I1prime = float(state2.I1)
    m1prime = float(state2.m1)
    I2prime = float(state2.I2)
    m2prime = float(state2.m2)

    # Calculate reduced matrix element
    M_r = (
        threej_f(J, 1, Jprime, 0, 0, 0)
        * np.sqrt((2 * J + 1) * (2 * Jprime + 1))
        * float(I1 == I1prime and m1 == m1prime and I2 == I2prime and m2 == m2prime)
    )

    # If desired, return just the reduced matrix element
    if reduced:
        return float(M_r)
    else:
        p_vec = {}
        p_vec[1] = -1 / np.sqrt(2) * (pol_vec[0] + 1j * pol_vec[1])
        p_vec[0] = pol_vec[2]
        p_vec[-1] = +1 / np.sqrt(2) * (pol_vec[0] - 1j * pol_vec[1])

        prefactor = 0
        for p in range(-1, 2):
            prefactor += (
                (-1) ** (p - mJ) * p_vec[p] * threej_f(J, 1, Jprime, -mJ, -p, mJprime)
            )

        return prefactor * M_r


#: Carriers closer than this (Hz) count as one. It only absorbs rounding: a beat this
#: slow does not advance during a trajectory.
CARRIER_TOLERANCE_HZ = 1e-3


def same_carrier(frequency_1: float, frequency_2: float) -> bool:
    """Whether two microwave frequencies in Hz are the same carrier.

    `np.isclose` is unsuitable here: its relative tolerance is 267 kHz at 26.7 GHz.
    """
    return abs(float(frequency_1) - float(frequency_2)) <= CARRIER_TOLERANCE_HZ


def manifolds_with_several_carriers(
    microwave_fields: List["MicrowaveField"],
) -> List[int]:
    """Excited J of every transition driven at more than one carrier."""
    reference: dict = {}
    several: List[int] = []
    for field in microwave_fields:
        first = reference.setdefault(field.Je, field.muW_freq)
        if not same_carrier(field.muW_freq, first) and field.Je not in several:
            several.append(field.Je)
    return several


def build_rotating_frame_shift(
    microwave_fields: List["MicrowaveField"],
    QN: List[centrex_tlf.states.UncoupledBasisState],
    detunings_hz: np.ndarray,
    *,
    skip_repeated_manifolds: bool = False,
) -> Tuple[np.ndarray, List[float], List[List[int]]]:
    """Build the batched rotating-frame diagonal shift for a set of microwave fields.

    The rotating frame removes each microwave carrier by shifting the energies of
    the states it addresses. Fields are deduplicated by *frequency*: several
    fields sharing a carrier (a drive and its background, say) define one frame
    and must therefore share a detuning, which is validated here.

    `MicrowaveField.generate_D` only ever writes to the diagonal, so the shift is
    returned as diagonals of shape `(B, n)` rather than dense `(B, n, n)`.

    Cascades
    --------
    Fields may form a ladder, as in SPA: J=0 -(w01)-> J=1 -(w12)-> J=2. A level is
    then shifted by the *sum* of every carrier below it, because it sits on top of
    all of them::

        J=0:  0
        J=1: -(w01 + d01)
        J=2: -(w01 + d01 + w12 + d12)

    Carriers accumulate through `omega=sum(unique_omegas)` below, and detunings
    accumulate through the cumulative masks further down; the two must agree, or
    the coupling between the upper rungs keeps a residual `exp(i*d*t)` phase in the
    rotating frame instead of being static.

    This requires the frame-defining fields to be ordered low rung first, with each
    field's ground manifold equal to the previous field's excited manifold. That is
    validated, since the alternative is a silently wrong frame. Fields that do not
    define a frame -- extra fields on a carrier already seen, or manifolds skipped
    under `skip_repeated_manifolds` -- are exempt.

    Parameters
    ----------
    microwave_fields:
        The fields, in the same order as the columns of `detunings_hz`.
    QN:
        Basis states, used to size the shift and to regenerate each field's `D`.
    detunings_hz:
        Per-field detunings shaped `(B, M)`, in Hz.
    skip_repeated_manifolds:
        Multi-tone mode. When two fields with different carriers address the same
        excited-J manifold, only the first defines the frame; later ones are
        handled by an explicit beat phase during evolution and must not shift the
        frame again.

    Returns
    -------
    (D_mu_diag_batch, unique_omegas, group_field_indices)
        The `(B, n)` diagonal shifts, the angular frequencies defining each
        frame, and the field indices belonging to each frequency group.

    Raises
    ------
    ValueError
        If fields sharing a carrier frequency are given differing detunings, in
        which case the rotating frame would be ambiguous, or if the frame-defining
        fields do not form a cascade in list order.
    """
    detunings_hz = np.asarray(detunings_hz, dtype=float)
    if detunings_hz.ndim != 2:
        raise ValueError("detunings_hz must have shape (B, M)")
    batch, n_fields = detunings_hz.shape
    if n_fields != len(microwave_fields):
        raise ValueError(
            f"detunings_hz has {n_fields} columns but there are "
            f"{len(microwave_fields)} microwave fields"
        )

    n = len(QN)
    D_mu_diag_base = np.zeros((n,), dtype=float)
    unique_omegas: List[float] = []
    group_diag_masks: List[np.ndarray] = []
    group_field_indices: List[List[int]] = []
    shifted_jes: set = set()
    prev_group_field: Optional["MicrowaveField"] = None
    prev_group_field_i: Optional[int] = None

    for field_i, mw in enumerate(microwave_fields):
        if skip_repeated_manifolds and mw.Je in shifted_jes:
            continue
        omega = 2 * np.pi * mw.muW_freq
        group = None
        for gi, om in enumerate(unique_omegas):
            if same_carrier(mw.muW_freq, om / (2 * np.pi)):
                group = gi
                break

        if group is None:
            # This field defines a new rung. `omega=sum(unique_omegas)` places it
            # on top of every rung below, which is only meaningful if it actually
            # sits on top of them.
            if prev_group_field is not None and mw.Jg != prev_group_field.Je:
                raise ValueError(
                    "Microwave fields defining the rotating frame must form a "
                    "cascade in list order, each field's Jg matching the previous "
                    f"field's Je. Field {field_i} has Jg={mw.Jg} but the previous "
                    f"frame-defining field (index {prev_group_field_i}) has "
                    f"Je={prev_group_field.Je}. Reorder the fields low rung first."
                )
            unique_omegas.append(omega)
            mw.generate_D(QN, omega=float(np.sum(unique_omegas)))
            D_mu_diag_base += np.diag(mw.D)
            group_diag_masks.append((np.abs(np.diag(mw.D)) > 0).astype(float))
            group_field_indices.append([field_i])
            prev_group_field = mw
            prev_group_field_i = field_i
        else:
            group_field_indices[group].append(field_i)
        shifted_jes.add(mw.Je)

    detuning_groups = np.zeros((batch, len(unique_omegas)), dtype=float)
    for gi, idxs in enumerate(group_field_indices):
        base = detunings_hz[:, idxs[0]]
        for j in idxs[1:]:
            if np.any(np.abs(detunings_hz[:, j] - base) > CARRIER_TOLERANCE_HZ):
                raise ValueError(
                    "Microwave fields with the same muW_freq must share the same "
                    "detuning in detunings_hz. Frequency group "
                    f"{gi} has indices {idxs} with differing detunings."
                )
        detuning_groups[:, gi] = base

    # Detunings accumulate up the cascade exactly as the carriers do above: group
    # `gi` shifts its own manifold and every manifold above it. Summing the masks
    # from the top down gives that, and cannot double count because the chain
    # validation guarantees one manifold per group.
    D_mu_diag_batch = np.repeat(D_mu_diag_base[None, :], batch, axis=0)
    cumulative_mask = np.zeros_like(D_mu_diag_base)
    for gi in range(len(group_diag_masks) - 1, -1, -1):
        cumulative_mask = cumulative_mask + group_diag_masks[gi]
        D_mu_diag_batch -= (
            (2 * np.pi) * detuning_groups[:, gi, None] * cumulative_mask[None, :]
        )

    return D_mu_diag_batch, unique_omegas, group_field_indices
