"""The tolerance: how far apart two points can be and still count as the same."""

import numpy as np
import pytest

from diff.tolerance import FLOAT32_FLOOR, tolerance_for
from diff.weld import weld
from diff_meshes import box

FAR = 1_000_000.0
FLOAT32_STEP_AT_FAR = 0.0625


def test_unit_cube_gets_a_hundred_thousandth_of_its_diagonal():
    cube = weld(box())

    tolerance = tolerance_for(cube, cube)

    assert tolerance == pytest.approx(1e-5 * np.sqrt(3.0))
    assert tolerance == pytest.approx(1.73e-5, rel=1e-2)


def test_model_a_million_units_out_gets_four_float32_steps():
    far_cube = weld(box() + FAR)
    assert FLOAT32_FLOOR == 4

    tolerance = tolerance_for(far_cube, far_cube)

    assert tolerance == FLOAT32_FLOOR * FLOAT32_STEP_AT_FAR == 0.25


@pytest.mark.parametrize("far_mesh", ["before", "after"])
def test_float32_floor_uses_the_larger_coordinate_of_the_two_meshes(far_mesh):
    near, far = weld(box()), weld(box() - FAR)

    tolerance = tolerance_for(far, near) if far_mesh == "before" else tolerance_for(near, far)

    assert tolerance == 0.25


def test_diagonal_is_taken_from_the_before_mesh():
    small, large = weld(box()), weld(box(hi=(100.0, 100.0, 100.0)))

    assert tolerance_for(small, large) == pytest.approx(3.05e-5, rel=1e-2)
    assert tolerance_for(large, small) == pytest.approx(1e-3 * np.sqrt(3.0))


def test_tolerance_is_a_plain_float():
    cube = weld(box())

    assert type(tolerance_for(cube, cube)) is float
