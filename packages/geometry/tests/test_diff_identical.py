"""Identical triangles: faces that are the same in both meshes, paired one-to-one."""

import numpy as np
import pytest

from diff.identical import identical_faces, vertex_pairs
from diff.weld import weld
from diff_meshes import box, grid_cube

TAU = 1.7e-5
TRIANGLE = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def _pairs(before, after, tau=TAU):
    return identical_faces(weld(np.asarray(before)), weld(np.asarray(after)), tau).tolist()


def test_same_cube_pairs_every_face_with_itself():
    assert _pairs(box(), box()) == [[i, i] for i in range(12)]


def test_shuffled_triangles_with_rotated_corners_still_pair():
    cube = box()
    order = np.random.default_rng(0).permutation(len(cube))
    shuffled = np.array([np.roll(cube[face], face % 3, axis=0) for face in order])

    pairs = _pairs(cube, shuffled)

    assert pairs == [[face, int(np.flatnonzero(order == face)[0])] for face in range(12)]


def test_reversed_winding_does_not_pair():
    assert _pairs(box(), box()[:, ::-1]) == []


def test_shift_under_the_tolerance_still_pairs():
    assert len(_pairs(box(), box() + np.array([1e-7, 0.0, 0.0]))) == 12


def test_one_corner_moved_past_the_tolerance_does_not_pair():
    moved = TRIANGLE + np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 2 * TAU, 0.0]])

    assert _pairs([TRIANGLE], [moved]) == []


def test_points_on_either_side_of_a_rounding_boundary_still_pair():
    # These round to different cells of a grid with spacing TAU.
    below = TRIANGLE + np.array([0.499 * TAU, 0.0, 0.0])
    above = TRIANGLE + np.array([0.501 * TAU, 0.0, 0.0])

    assert _pairs([below], [above]) == [[0, 0]]


def test_duplicate_triangles_pair_one_to_one_by_lowest_index():
    assert _pairs([TRIANGLE] * 3, [TRIANGLE] * 2) == [[0, 0], [1, 1]]


def test_pairs_never_give_a_vertex_two_partners():
    # The after faces sit within the tolerance of each other without sharing vertices, so
    # a before vertex shared by two faces could end up with two different partners.
    other = np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    before = weld(np.array([TRIANGLE, other]))
    after = weld(np.array([TRIANGLE, other + np.array([0.0, 0.0, 0.5 * TAU])]))

    pairs = identical_faces(before, after, TAU)

    assert pairs.tolist() == [[0, 0]]


def test_vertex_pairs_follow_the_rotation_that_lines_the_corners_up():
    before, after = weld(np.array([TRIANGLE])), weld(np.array([np.roll(TRIANGLE, 1, axis=0)]))

    before_ids, after_ids = vertex_pairs(before, after, np.array([[0, 0]]))

    assert before_ids.shape == after_ids.shape == (1, 3)
    assert np.array_equal(before.vertices[before_ids], after.vertices[after_ids])


def test_result_is_sorted_int64_even_when_empty():
    some = identical_faces(weld(grid_cube()), weld(grid_cube()[::-1]), TAU)
    none = identical_faces(weld(box()), weld(box() + 5.0), TAU)

    assert some.dtype == none.dtype == np.int64
    assert none.shape == (0, 2)
    assert np.all(np.diff(some[:, 0]) > 0)


@pytest.mark.parametrize("faces", [1, 2])
def test_meshes_with_very_few_faces_work(faces):
    assert len(_pairs(box()[:faces], box()[:faces])) == faces
