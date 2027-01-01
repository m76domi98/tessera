"""What the finished diff must report for known edits. Areas are compared, not face counts."""

import numpy as np
import pytest

from diff import diff_meshes
from diff_meshes import (
    MOVE,
    MOVED_VERTEX,
    area,
    edited_pairs,
    moved_vertex_pair,
    same_surface_pairs,
    stl_bytes,
    touching,
)

pytestmark = pytest.mark.xfail(
    strict=True, raises=NotImplementedError, reason="diff not implemented, #43"
)

AREA_TOLERANCE = 1e-3


def _name(pair) -> str:
    return pair.name


def _diff(pair):
    return diff_meshes(stl_bytes(pair.before), stl_bytes(pair.after))


def _diff_swapped(pair):
    return diff_meshes(stl_bytes(pair.after), stl_bytes(pair.before))


def _close(expected: float):
    return pytest.approx(expected, rel=AREA_TOLERANCE, abs=1e-9)


@pytest.mark.parametrize("pair", same_surface_pairs(), ids=_name)
def test_same_surface_shows_nothing_changed(pair):
    result = _diff(pair)

    assert len(result.added.triangles) == 0
    assert len(result.removed.triangles) == 0
    assert len(result.moved.pieces.triangles) == 0
    assert result.summary.unchanged_area == _close(area(pair.after))
    assert result.summary.regions == ()


@pytest.mark.parametrize("pair", edited_pairs(), ids=_name)
def test_edit_shows_only_the_surface_that_changed(pair):
    summary = _diff(pair).summary

    assert summary.removed_area == _close(pair.removed_area)
    assert summary.added_area == _close(pair.added_area)
    assert summary.moved_area_before == 0
    assert summary.moved_area_after == 0
    assert summary.unchanged_area == _close(area(pair.after) - pair.added_area)


@pytest.mark.parametrize("pair", (*edited_pairs(), moved_vertex_pair()), ids=_name)
def test_swapping_the_meshes_swaps_added_and_removed(pair):
    forward, backward = _diff(pair).summary, _diff_swapped(pair).summary

    assert backward.added_area == _close(forward.removed_area)
    assert backward.removed_area == _close(forward.added_area)
    assert backward.moved_area_before == _close(forward.moved_area_after)
    assert backward.moved_area_after == _close(forward.moved_area_before)


def test_bump_is_one_removed_region_and_one_added_region():
    regions = {region.label: region for region in _diff(edited_pairs()[0]).summary.regions}

    assert sorted(regions) == ["added", "removed"]
    assert regions["removed"].area == _close(0.25)
    assert regions["removed"].bounds == pytest.approx(np.array([[0.25, 0.25, 1], [0.75, 0.75, 1]]))
    assert regions["added"].area == _close(0.559017)
    assert regions["added"].bounds == pytest.approx(np.array([[0.25, 0.25, 1], [0.75, 0.75, 1.5]]))


def test_corner_cut_regions_sit_at_the_cut_corner():
    regions = {region.label: region for region in _diff(edited_pairs()[1]).summary.regions}
    corner = np.array([[0.75, 0.75, 0.75], [1, 1, 1]])

    assert sorted(regions) == ["added", "removed"]
    assert regions["removed"].bounds == pytest.approx(corner)
    assert regions["added"].bounds == pytest.approx(corner)


def test_moved_vertex_is_drawn_as_moved_with_its_distance():
    pair = moved_vertex_pair()
    lifted = np.add(MOVED_VERTEX, MOVE)
    result = _diff(pair)
    moved = result.moved

    assert len(result.added.triangles) == 0
    assert len(result.removed.triangles) == 0
    assert result.summary.moved_area_after == _close(area(touching(pair.after, lifted)))
    assert result.summary.moved_area_before == _close(area(touching(pair.before, MOVED_VERTEX)))
    assert len(touching(moved.pieces.triangles, lifted)) == len(moved.pieces.triangles)
    assert moved.distance.max() == pytest.approx(np.linalg.norm(MOVE), rel=1e-4)


def test_moved_vertex_in_the_swapped_diff_moves_the_same_distance():
    moved = _diff_swapped(moved_vertex_pair()).moved

    assert moved.distance.max() == pytest.approx(np.linalg.norm(MOVE), rel=1e-4)
