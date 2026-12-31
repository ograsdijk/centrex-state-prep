from typing import Callable

import numpy as np

from .core import StaticField


class MagneticField(StaticField):
    """
    Class for representing magnetic fields.
    """

    _symbol = "B"
    _name = "Magnetic field"
    _unit = "G"

    def __init__(self, B_R: Callable = None, R_t: Callable = None):
        super().__init__(B_R, R_t)

    def get_B_R(self, R: np.ndarray) -> np.ndarray:
        """
        Returns the value of the magnetic field at position R in the XYZ coordinates.
        """
        return self.get_value(R)

    def get_B_r(self, R: np.ndarray) -> np.ndarray:
        """
        Returns the value of the magnetic field in the xyz basis at position R in XYZ
        coordinates.
        """
        return self.R_to_r @ self.get_value(R)

    def get_B_t_func(self, R_t: Callable) -> Callable:
        """
        Returns a function that gives the magnetic field experienced along
        a given trajectory over time.
        """
        return self._along(R_t)
