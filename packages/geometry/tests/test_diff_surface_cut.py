"""The polygon work under the surface check, on input that trips up exact geometry."""

import numpy as np
import pytest

from diff.proximity import points_near_triangles
from diff.surface_cut import Plane, cut
from diff_meshes import area

TAU = 2.4e-5
UP = np.array([0.0, 0.0, 1.0])


def _flat(corners) -> np.ndarray:
    corners = np.asarray(corners, dtype=np.float64)
    return np.concatenate([corners, np.zeros((*corners.shape[:-1], 1))], axis=-1)


def _cut_by_one_cover(triangles, covers):
    """Each triangle cut by the cover at the same index."""
    plane = Plane.of(triangles, np.tile(UP, (len(triangles), 1)))
    rows = np.arange(len(triangles))
    return cut(plane, triangles, rows, plane.project(covers, rows), TAU)


def _counter_clockwise(flat):
    a, b = flat[:, 1] - flat[:, 0], flat[:, 2] - flat[:, 0]
    clockwise = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0] < 0
    out = flat.copy()
    out[clockwise] = out[clockwise, ::-1]
    return out


def test_triangle_inside_its_cover_is_never_left_over():
    # Overlaying polygons without a fixed precision returns the whole triangle as left over
    # for about 1 in 800 of these, where corners differ by some 1e-21 after closing.
    rng = np.random.default_rng(0)
    covers = _counter_clockwise(rng.normal(size=(20_000, 3, 2)))
    inner = (covers * rng.dirichlet([2, 2, 2], size=len(covers))[:, :, None]).sum(axis=1)
    triangles = np.stack([covers[:, 0], covers[:, 1], inner], axis=1)

    covered, uncovered = _cut_by_one_cover(_flat(triangles), _flat(covers))

    assert len(uncovered.triangles) == 0
    assert np.array_equal(covered.triangles, _flat(triangles))


def test_partly_covered_triangles_split_into_pieces_that_add_up():
    rng = np.random.default_rng(1)
    triangles = _flat(_counter_clockwise(rng.normal(size=(5_000, 3, 2))))
    covers = _flat(_counter_clockwise(rng.normal(size=(5_000, 3, 2))))

    covered, uncovered = _cut_by_one_cover(triangles, covers)
    swapped, _ = _cut_by_one_cover(covers, triangles)

    assert area(covered.triangles) + area(uncovered.triangles) == pytest.approx(
        area(triangles), rel=1e-6
    )
    assert area(covered.triangles) == pytest.approx(area(swapped.triangles), rel=1e-4)


TRIANGLE = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])


@pytest.mark.parametrize(
    ("point", "is_near"),
    [
        ((0.2, 0.2, 0.09), True),
        ((0.2, 0.2, 0.11), False),
        ((0.5, -0.09, 0.0), True),
        ((0.5, -0.11, 0.0), False),
        ((-0.06, -0.06, 0.0), True),
        ((-0.08, -0.08, 0.0), False),
    ],
    ids=["over", "too-high", "by-edge", "too-far-from-edge", "by-corner", "too-far-from-corner"],
)
def test_point_is_near_a_triangle_up_to_the_distance(point, is_near):
    near, _ = points_near_triangles(np.array([point]), TRIANGLE, 0.1)

    assert len(near) == is_near


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize(
    "line", [[[0, 0, 0], [1, 1, 1], [2, 2, 2]], [[0, 0, 0], [0, 0, 0], [2, 2, 2]]]
)
def test_point_on_a_triangle_without_area_is_near_it(line):
    points = np.array([[1.5, 1.5, 1.5], [1.5, 1.5, 1.9]])

    near, _ = points_near_triangles(points, np.array([line], dtype=np.float64), 0.1)

    assert near.tolist() == [0]
