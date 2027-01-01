"""The matching: which vertex and face of one mesh became which in the other."""

import numpy as np
import pytest

from diff.identical import identical_faces
from diff.matching import match_meshes
from diff.tolerance import tolerance_for
from diff.types import FaceReason, WeldedMesh
from diff.weld import weld
from diff_meshes import (
    DiffPair,
    box,
    bump_after,
    bump_before,
    edited_pairs,
    grid_cube,
    moved_vertex_pair,
)
from matching_support import mesh_from

NO_PINS = np.zeros((0, 2), dtype=np.int64)
MATCHED, UNMATCHED, ADJACENCY = FaceReason.MATCHED, FaceReason.UNMATCHED, FaceReason.ADJACENCY


def _jittered(triangles, amount: float, seed: int = 0):
    corners, index = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    noise = np.random.default_rng(seed).normal(scale=amount, size=corners.shape)
    return (corners + noise)[index].reshape(-1, 3, 3)


def _match(before, after, pin=True):
    before_mesh, after_mesh = weld(before), weld(after)
    tau = tolerance_for(before_mesh, after_mesh)
    pins = identical_faces(before_mesh, after_mesh, tau) if pin else NO_PINS
    return before_mesh, after_mesh, pins, match_meshes(before_mesh, after_mesh, pins)


CASES = (
    *edited_pairs(),
    moved_vertex_pair(),
    DiffPair("everything moved", grid_cube(4), _jittered(grid_cube(4), 0.02), 0, 0),
    DiffPair("box split differently", box(), box(other_diagonal=True), 0, 0),
    DiffPair("unrelated sizes", grid_cube(3), grid_cube(4), 0, 0),
)
every_case = pytest.mark.parametrize("pair", CASES, ids=lambda pair: pair.name)
with_and_without_pins = pytest.mark.parametrize("pin", [True, False], ids=["pinned", "unpinned"])


@with_and_without_pins
def test_identical_meshes_match_completely(pin):
    before, _, _, matching = _match(grid_cube(3), grid_cube(3), pin)

    assert matching.vertex_to_after.tolist() == list(range(len(before.vertices)))
    assert matching.face_to_after.tolist() == list(range(len(before.faces)))
    assert np.all(matching.before_reason == MATCHED)
    assert np.all(matching.after_reason == MATCHED)


@with_and_without_pins
def test_moved_vertex_keeps_every_match(pin):
    pair = moved_vertex_pair()

    _, _, _, matching = _match(pair.before, pair.after, pin)

    assert matching.face_to_after.tolist() == list(range(432))
    assert np.all(matching.vertex_to_after >= 0)
    assert np.all(matching.before_reason == MATCHED)
    assert np.all(matching.after_reason == MATCHED)


def test_moving_every_vertex_a_little_keeps_every_match():
    before = grid_cube(4)

    _, _, _, matching = _match(before, _jittered(before, 0.02), pin=False)

    assert matching.face_to_after.tolist() == list(range(len(before)))
    assert np.all(matching.before_reason == MATCHED)


def test_deleted_face_is_unmatched_and_its_neighbours_differ():
    before = grid_cube(3)

    _, _, _, matching = _match(before, before[1:])

    assert matching.face_to_after.tolist() == [-1, *range(len(before) - 1)]
    assert matching.before_reason[0] == UNMATCHED
    assert np.sum(matching.before_reason == ADJACENCY) == 3
    assert np.sum(matching.after_reason == ADJACENCY) == 3
    assert not np.any(matching.after_reason == UNMATCHED)


def test_added_body_is_unmatched_and_the_rest_is_untouched():
    cube = grid_cube(3)
    both = np.concatenate([cube, grid_cube(3) + 5.0])

    _, _, _, matching = _match(cube, both)

    assert np.all(matching.face_to_after == np.arange(len(cube)))
    assert np.all(matching.vertex_to_after >= 0)
    assert np.all(matching.before_reason == MATCHED)
    assert np.all(matching.after_reason[: len(cube)] == MATCHED)
    assert np.all(matching.after_reason[len(cube) :] == UNMATCHED)


def test_bump_leaves_cap_and_pyramid_unmatched_and_marks_the_frame_around_them():
    _, _, _, matching = _match(bump_before(), bump_after())

    assert np.all(matching.before_reason[:10] == MATCHED)  # the cube's other five sides
    assert np.all(matching.before_reason[18:] == UNMATCHED)  # the cap
    assert np.sum(matching.before_reason[10:18] == ADJACENCY) == 4
    assert np.sum(matching.after_reason == UNMATCHED) == 4
    assert np.sum(matching.after_reason == ADJACENCY) == 4


def test_box_with_every_diagonal_flipped_matches_nothing():
    # Pins current behaviour. No face has the same three corners in both meshes, so the
    # ill-formed rules undo every match. The surface check is what shows this as unchanged.
    _, _, _, matching = _match(box(), box(other_diagonal=True))

    assert np.all(matching.face_to_after == -1)
    assert np.all(matching.vertex_to_after == -1)


def test_reversed_winding_never_matches_as_the_same_face():
    cube = grid_cube(2)

    before, after, _, matching = _match(cube, cube[:, ::-1])

    _assert_faces_follow_their_vertices(before, after, matching)


@every_case
@with_and_without_pins
def test_no_element_is_matched_twice(pair, pin):
    before, after, _, matching = _match(pair.before, pair.after, pin)

    for to_after, size in (
        (matching.vertex_to_after, len(after.vertices)),
        (matching.face_to_after, len(after.faces)),
    ):
        used = to_after[to_after >= 0]
        assert len(np.unique(used)) == len(used)
        assert used.size == 0 or used.max() < size
    assert matching.vertex_to_after.shape == (len(before.vertices),)
    assert matching.before_reason.shape == (len(before.faces),)
    assert matching.after_reason.shape == (len(after.faces),)


@every_case
@with_and_without_pins
def test_matched_faces_have_matched_corners_in_the_same_order(pair, pin):
    before, after, _, matching = _match(pair.before, pair.after, pin)

    _assert_faces_follow_their_vertices(before, after, matching)


def _assert_faces_follow_their_vertices(before: WeldedMesh, after: WeldedMesh, matching):
    for face in np.flatnonzero(matching.face_to_after >= 0):
        mapped = matching.vertex_to_after[before.faces[face]].tolist()
        partner = after.faces[matching.face_to_after[face]].tolist()
        assert mapped in [partner[turn:] + partner[:turn] for turn in range(3)]


@every_case
def test_reasons_agree_with_the_matching(pair):
    _, _, _, matching = _match(pair.before, pair.after)
    matched_after = np.isin(np.arange(len(matching.after_reason)), matching.face_to_after)

    assert np.array_equal(matching.before_reason == UNMATCHED, matching.face_to_after < 0)
    assert np.array_equal(matching.after_reason == UNMATCHED, ~matched_after)


@every_case
def test_pinned_faces_stay_matched(pair):
    _, _, pins, matching = _match(pair.before, pair.after)

    assert np.array_equal(matching.face_to_after[pins[:, 0]], pins[:, 1])


@every_case
@with_and_without_pins
def test_same_input_gives_identical_bytes(pair, pin):
    first, second = _match(pair.before, pair.after, pin)[3], _match(pair.before, pair.after, pin)[3]

    for name in ("vertex_to_after", "face_to_after", "before_reason", "after_reason"):
        assert getattr(first, name).tobytes() == getattr(second, name).tobytes()
        assert getattr(first, name).dtype == np.int64


@pytest.mark.parametrize(
    "pins", [[[0, 0], [0, 1]], [[0, 0], [1, 0]]], ids=["before-face-twice", "after-face-twice"]
)
def test_pins_that_reuse_a_face_are_refused(pins):
    cube = weld(box())

    with pytest.raises(ValueError, match="one-to-one"):
        match_meshes(cube, cube, np.array(pins))


def test_pins_that_give_a_vertex_two_partners_are_refused():
    joined = mesh_from([(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)], [(0, 1, 2), (1, 3, 2)])
    apart = mesh_from(
        [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [(0, 1, 2), (3, 4, 5)]
    )

    with pytest.raises(ValueError, match="one-to-one"):
        match_meshes(joined, apart, np.array([[0, 0], [1, 1]]))
