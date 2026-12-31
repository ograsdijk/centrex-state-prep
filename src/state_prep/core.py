from typing import Callable

import matplotlib.pyplot as plt
import numpy as np

from .trajectory import Trajectory


class StaticField:
    """
    Parent class for static electromagnetic fields.

    A subclass sets `_symbol` ("E" or "B") and stores the field as a function of position
    under that name, e.g. `E_R`.
    """

    _symbol: str
    _name: str
    _unit: str

    def __init__(self, F_R: Callable = None, R_t: Callable = None):
        setattr(self, f"{self._symbol}_R", F_R)
        self.R_to_r = np.array([[0, 0, 1], [0, -1, 0], [1, 0, 0]])

        # If a trajectory is provided, also generate the field as a function of time
        F_t = self._along(R_t) if R_t is not None else None
        setattr(self, f"{self._symbol}_t", F_t)

    def get_value(self, R: np.ndarray) -> np.ndarray:
        """
        Returns the value of the field at position R, both in the XYZ coordinates.
        """
        return getattr(self, f"{self._symbol}_R")(R)

    def _along(self, R_t: Callable) -> Callable:
        """
        Returns a function that gives the field along a trajectory over time.
        """
        return lambda t: self.get_value(R_t(t))

    def __add__(self, other):
        if not isinstance(other, type(self)):
            return NotImplemented
        return type(self)(lambda R: self.get_value(R) + other.get_value(R))

    def __sub__(self, other):
        return self + (-1) * other

    def __mul__(self, a):
        return type(self)(lambda R: a * self.get_value(R))

    __rmul__ = __mul__

    def __neg__(self):
        return -1 * self

    def plot(self, trajectory: Trajectory, ax=None, position=False):
        """
        Plots the field along the given trajectory, against time or z-position.

        Returns the times or positions, the field values and the axes.
        """
        t_array = np.linspace(0, trajectory.get_T(), 1000)
        values = np.array([self.get_value(trajectory.R_t(t)) for t in t_array])

        if not ax:
            _, ax = plt.subplots()

        if position:
            x_array = np.array([trajectory.R_t(t)[2] for t in t_array])
            x_plot, x_label, over = x_array / 1e-2, r"Z-position / cm", "position"
        else:
            x_array = t_array
            x_plot, x_label, over = x_array / 1e-6, r"Time / $\mu$s", "time"

        for i, axis in enumerate("xyz"):
            ax.plot(x_plot, values[:, i], label=f"{self._symbol}$_{axis}$")
        ax.set_xlabel(x_label)
        ax.set_ylabel(f"{self._name} / {self._unit}")
        ax.set_title(f"{self._name} experienced by molecule over {over}")
        ax.legend()

        return x_array, values, ax
