from dataclasses import dataclass
from typing import Union

import numpy as np


@dataclass
class Trajectory:
    Rini: np.ndarray
    Vini: np.ndarray
    zfin: float

    def __post_init__(self):
        self.Rini = self.Rini  # .reshape(3, 1)
        self.Vini = self.Vini  # .reshape(3, 1)

    def R_t(self, t: Union[float, np.ndarray]) -> np.ndarray:
        """
        Returns position along trajectory in XYZ coordinates at given time
        """
        # An array of N times gives positions of shape (3, N)
        if np.ndim(t) > 0:
            t = np.ravel(t)
            return np.reshape(self.Rini, (3, 1)) + t * np.reshape(self.Vini, (3, 1))

        return self.Rini + t * self.Vini

    def get_T(self) -> float:
        """
        Return the total integration time required for molecule to get from
        zini (i.e. Rini[2]) to zfin
        """
        return (self.zfin - self.Rini[2]) / self.Vini[2]
