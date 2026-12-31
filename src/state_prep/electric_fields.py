import pickle
from pathlib import Path
from typing import Callable, Union

import numpy as np
import pandas as pd
import scipy
from scipy import constants
from scipy.interpolate import interp1d

from .core import StaticField

efield_dir = Path(__file__).parent / "electric_fields"


class ElectricField(StaticField):
    """
    Class for representing electric fields.
    """

    _symbol = "E"
    _name = "Electric field"
    _unit = "V/cm"

    def __init__(self, E_R: Callable = None, R_t: Callable = None):
        super().__init__(E_R, R_t)

    def get_E_R(self, R: np.ndarray) -> np.ndarray:
        """
        Returns the value of the electric field at position R in the XYZ coordinates.
        """
        return self.get_value(R)

    def get_E_r(self, R: np.ndarray) -> np.ndarray:
        """
        Returns the value of the electric field in the xyz basis at position R in XYZ
        coordinates.
        """
        return self.R_to_r @ self.get_value(R)

    def get_E_t_func(self, R_t: Callable) -> Callable:
        """
        Returns a function that gives the electric field experienced along
        a given trajectory over time.
        """
        return self._along(R_t)


def linear_E_field(x, z0=0, E0=200, k=100, n=np.array((0, 0, 1))):
    """
    Function that gives the electric due to an electric field that varies linearly along z.

    inputs:
    x = position where E-field is to be evaluated [m]
    z0 = position where value of E-field is E0 [m]
    E0 = magnitude of E-field at z = z0 [V/cm]
    k = gradient of electric field magnitude along z [V/cm/m]
    n = orientation of E-field in space

    returns
    E = Electric field vector
    """

    # Determine z-position
    z = x[2]

    # Calculate electric field
    E = n * (k * (z - z0) + E0)

    return E


def E_field_lens(x, z0=0, V=3e4, R=1.75 * 0.0254 / 2, L=0.60, l=20e-3):
    """
    A function that gives the electric field due to to the electrostatic lens
    E_vec = electric field vector in V/cm
    x = position (m)
    z0 = center of lens (m)
    V = voltage on electrodes (V)
    R = radius of lens (m)
    L = length of lens (m)
    l = decay length of lens field (m)
    """

    # Calculate electric field vector (assumed to be azimuthal and perpendicular to r_vec)
    # with the same shape as x
    E_vec = 2 * V / R**2 * np.array((-x[1], x[0], 0 * x[2]))

    # Scale the field by a tanh function so it falls off outside the lens
    E_vec = (
        E_vec
        * (np.tanh((x[2] - z0 + L / 2) / l) - np.tanh((x[2] - z0 - L / 2) / l))
        / 2
    )

    return E_vec / 100


# Define a function that gives the Ez component of the lens field as a function of position
def lens_Ez(x, lens_z0, lens_L):
    """
    Function that evaluates the z-component of the electric field produced by the lens based on position

    inputs:
    x = position (in meters) where Ex is evaluated (np.array)

    returns:
    E = np.array that only has z-component (in V/cm)
    """

    # Determine radial position
    r = np.sqrt(x[0] ** 2 + x[1] ** 2)

    # Calculate the value of the electric field
    # Calculate radial scaling
    c2 = 13673437.6
    c4 = 9.4893e09
    # (times sin(2 phi) = 2 x y / r^2; the r^2 is cancelled so the axis gives zero)
    transverse = (c2 + c4 * r**2) * 2 * x[0] * x[1]

    # In z the field varies as a Gaussian
    sigma = 12.811614314258744 / 1000
    z1 = lens_z0 - lens_L / 2
    z2 = lens_z0 + lens_L / 2
    z_function = np.exp(-((x[2] - z1) ** 2) / (2 * sigma**2)) - np.exp(
        -((x[2] - z2) ** 2) / (2 * sigma**2)
    )

    E_z = transverse * z_function

    return np.array((0, 0, E_z))


def E_field_ring(x, z0=0, V=2e4, R=2.25 * 0.0254):
    """
    A function that calculates the axial electric field due to a ring electrode
    E_vec = electric field vector in V/m
    x = position (m)
    V = voltage applied to ring (V)
    R = radius of ring (m)
    """
    # Determine z-position
    z = x[2]

    E = np.zeros(x.shape)

    # Calculate electric field
    # The electric field is scaled so that for R = 2.25*0.0254m, get a max field
    # of E = 100000 V/m for a voltage of 20 kV
    scaling_factor = (2.25 * 0.0254) ** 2 / 20e3 * (1e5) * 3 * np.sqrt(3) / 2
    mag_E = scaling_factor * (z - z0) / ((z - z0) ** 2 + R**2) ** (3 / 2) * V
    E[2] = mag_E

    # Return the electric field as an array which only has a z-component (approximation)
    return E / 100


def Ez_from_csv(
    path: Union[Path, str] = efield_dir
    / "Electric field components vs z-position_SPA_ExpeVer.csv",
) -> Callable:
    """
    Makes an interpolation function for Ez based on the csv data found in path.
    """
    df_E = pd.read_csv(path)
    Ez_interp = scipy.interpolate.interp1d(
        df_E["Distance-250mm [mm]"] / 1000,
        df_E["Ez []"] / 100,
        fill_value=0,
        kind="cubic",
    )

    return Ez_interp


def Ez_from_csv_offset(
    path: Union[Path, str] = efield_dir
    / "Electric field components vs z-position_SPA_ExpeVer_12_7mm_offset.csv",
) -> Callable:
    """
    Makes an interpolation function for Ez based on the csv data found in path.
    """
    df_E = pd.read_csv(path)
    Ez_interp = scipy.interpolate.interp1d(
        df_E["Distance-250mm [mm]"] / 1000,
        df_E["Ez []"] / 100,
        fill_value=0,
        kind="cubic",
    )

    return Ez_interp


class _Stored:
    """Stands in for a SciPy object in a field file and only keeps its data."""

    _call_spline = None


class _FieldUnpickler(pickle.Unpickler):
    """
    Reads the field files without SciPy's own classes. The files hold `interp1d` objects of an
    old SciPy, and SciPy 1.18 cannot load those.
    """

    def find_class(self, module, name):
        if module.partition(".")[0] == "scipy":
            return _Stored._call_spline if name.endswith("._call_spline") else _Stored
        return super().find_class(module, name)


def _load_interpolators(path: Union[Path, str]) -> list[interp1d]:
    """The interpolators in a field file, rebuilt from their tabulated points."""
    with open(path, "rb") as f:
        stored = _FieldUnpickler(f).load()
    return [
        interp1d(s.x, s.y, kind="cubic" if s._kind == "spline" else s._kind)
        for s in (stored if isinstance(stored, (list, tuple)) else [stored])
    ]


def E_SPB_from_pickle_old(
    path: Union[Path, str] = efield_dir
    / "SPB_Ex_interp_8_5_2021_V_r=500_V_off=110_V_ring=3700.pickle",
) -> Callable:
    """
    Fetches an interpolation function for based on finite element simulations for SPB
    """
    return _load_interpolators(path)[0]


def E_SPB_from_pickle(
    fname: str = "E along r = 0_rods_wider_apart_Vring_3700_Vrod_540_rod_offset_200.pickle",
) -> Callable:
    """
    Fetches an interpolation function for electric field based on finite element simulations for SPB
    """
    path = efield_dir / fname

    E_interps = _load_interpolators(path)

    E_func = lambda Z: np.array([E_interps[0](Z), E_interps[1](Z), E_interps[2](Z)])

    return E_func
