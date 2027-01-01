"""The diff fixtures themselves: closed meshes whose areas match the expected numbers."""

import numpy as np
import pytest

from diff_meshes import (
    MOVE,
    MOVED_VERTEX,
    area,
    as_mesh,
    edited_pairs,
    moved_vertex_pair,
    same_surface_pairs,
    stl_bytes,
    stored_triangles,
    touching,
)

AREA_TOLERANCE = 1e-3
ALL_PAIRS = (*same_surface_pairs(), *edited_pairs(), moved_vertex_pair())
FACE_COUNTS = {"bump": (20, 22), "corner cut": (18, 16), "drilled plate": (12, 272)}


def _name(pair) -> str:
    return pair.name


@pytest.mark.parametrize("pair", ALL_PAIRS, ids=_name)
def test_fixture_meshes_are_closed_and_face_outward(pair):
    for triangles in (pair.before, pair.after):
        mesh = as_mesh(triangles)

        assert mesh.is_watertight
        assert mesh.is_winding_consistent
        assert mesh.volume > 0


@pytest.mark.parametrize("pair", edited_pairs(), ids=_name)
def test_expected_areas_account_for_the_change_in_surface(pair):
    expected_after = area(pair.before) - pair.removed_area + pair.added_area

    assert area(pair.after) == pytest.approx(expected_after, rel=AREA_TOLERANCE)


@pytest.mark.parametrize("pair", edited_pairs(), ids=_name)
def test_fixture_face_counts(pair):
    if pair.name in FACE_COUNTS:
        assert (len(pair.before), len(pair.after)) == FACE_COUNTS[pair.name]


def test_split_box_has_the_same_corners_and_different_triangles():
    pair = same_surface_pairs()[2]
    corners_before = {tuple(p) for p in pair.before.reshape(-1, 3)}
    corners_after = {tuple(p) for p in pair.after.reshape(-1, 3)}

    assert corners_before == corners_after
    assert not np.array_equal(pair.before, pair.after)
    assert area(pair.before) == pytest.approx(area(pair.after))


def test_tiny_shift_survives_float32_and_stays_under_the_tolerance():
    pair = same_surface_pairs()[1]
    before, after = stl_bytes(pair.before), stl_bytes(pair.after)
    shift = np.linalg.norm(stored_triangles(after) - stored_triangles(before), axis=2)
    tolerance = 1e-5 * np.sqrt(3.0)

    assert before != after
    assert 0 < shift.max() < tolerance


def test_moved_vertex_touches_six_faces_and_moves_by_the_expected_distance():
    pair = moved_vertex_pair()
    lifted = np.add(MOVED_VERTEX, MOVE)

    assert len(pair.before) == len(pair.after) == 432
    assert len(touching(pair.before, MOVED_VERTEX)) == 6
    assert len(touching(pair.after, lifted)) == 6
    assert np.linalg.norm(MOVE) == pytest.approx(0.01 * np.sqrt(3.0))


def test_diff_endpoint_is_not_built_yet(client):
    res = client.post("/diff", params={"before_id": "a", "after_id": "b"})

    assert res.status_code == 501
