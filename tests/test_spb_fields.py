"""The SPB field files were pickled with an older scipy; they must still load."""

import pickle

import numpy as np
import pytest

from state_prep.electric_fields import (
    E_SPB_from_pickle,
    E_SPB_from_pickle_old,
    efield_dir,
)

FILES = sorted(
    p.name for p in efield_dir.glob("E*.pickle") if "along" in p.name
)


@pytest.mark.parametrize("name", FILES)
def test_spb_field_matches_its_tabulated_points(name):
    with open(efield_dir / name, "rb") as f:
        stored = pickle.load(f)
    if not isinstance(stored, (list, tuple)) or len(stored) != 3:
        pytest.skip("not a three-component file")
    field = E_SPB_from_pickle(name)
    z = stored[0].x[1:-1:50]
    expected = np.array([np.ravel(component.y)[1:-1:50] for component in stored])
    values = np.array([field(value) for value in z]).T
    np.testing.assert_allclose(values, expected, atol=1e-9 * np.abs(expected).max())


def test_old_spb_field_loads():
    assert np.all(np.isfinite(E_SPB_from_pickle_old()(0.0)))
