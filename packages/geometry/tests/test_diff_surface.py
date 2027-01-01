"""The surface check: which parts of two meshes are the same surface, whatever the triangles."""

import numpy as np
import pytest

from diff.identical import identical_faces
from diff.surface import split_surface
from diff.tolerance import tolerance_for
from diff.weld import load_and_weld
from diff_meshes import (
    area,
    box,
    edited_pairs,
    grid_cube,
    moved_vertex_pair,
    same_surface_pairs,
    stl_bytes,
    with_vertex_moved,
)

AREA_TOLERANCE = 1e-3
NO_PINS = np.zeros((0, 2), dtype=np.int64)
TAU = 1e-4


def _name(pair) -> str:
    return pair.name


def _split(before, after, tau=None, pin=True):
    before_mesh, after_mesh = load_and_weld(stl_bytes(before)), load_and_weld(stl_bytes(after))
    tau = tolerance_for(before_mesh, after_mesh) if tau is None else tau
    pinned = identical_faces(before_mesh, after_mesh, tau) if pin else NO_PINS
    return split_surface(before_mesh, after_mesh, pinned, tau)


def _changed_areas(split) -> tuple[float, float]:
    return area(split.changed_before.triangles), area(split.changed_after.triangles)


def _square(x0, x1, y0=0.0, y1=1.0, z=0.0):
    return box(
        lo=(x0, y0, z - 1.0), hi=(x1, y1, z), skip=("bottom", "front", "back", "left", "right")
    )


@pytest.mark.parametrize("pair", edited_pairs(), ids=_name)
def test_only_the_edited_surface_is_changed(pair):
    removed, added = _changed_areas(_split(pair.before, pair.after))

    assert removed == pytest.approx(pair.removed_area, rel=AREA_TOLERANCE)
    assert added == pytest.approx(pair.added_area, rel=AREA_TOLERANCE)


@pytest.mark.parametrize("pair", same_surface_pairs(), ids=_name)
def test_same_surface_has_no_changed_pieces(pair):
    split = _split(pair.before, pair.after)

    assert len(split.changed_before.triangles) == 0
    assert len(split.changed_after.triangles) == 0


def test_vertex_sliding_inside_a_flat_face_changes_nothing():
    before = grid_cube()
    after = with_vertex_moved(before, (0.5, 0.5, 1.0), (0.05, 0.03, 0.0))

    assert _changed_areas(_split(before, after)) == (0.0, 0.0)


@pytest.mark.parametrize("pair", (*edited_pairs(), moved_vertex_pair()), ids=_name)
def test_pieces_add_up_to_each_mesh(pair):
    split = _split(pair.before, pair.after)
    unchanged = area(split.unchanged.triangles)
    removed, added = _changed_areas(split)

    assert unchanged + added == pytest.approx(area(pair.after), rel=1e-4)
    assert unchanged + removed == pytest.approx(area(pair.before), rel=1e-4)


@pytest.mark.parametrize("pair", edited_pairs(), ids=_name)
def test_swapping_the_meshes_swaps_the_changed_areas(pair):
    forward = _changed_areas(_split(pair.before, pair.after))
    backward = _changed_areas(_split(pair.after, pair.before))

    assert backward == pytest.approx(forward[::-1], rel=AREA_TOLERANCE)


@pytest.mark.parametrize("pair", edited_pairs(), ids=_name)
def test_pieces_keep_the_winding_of_their_source_face(pair):
    before, after = (load_and_weld(stl_bytes(m)) for m in (pair.before, pair.after))
    tau = tolerance_for(before, after)
    split = split_surface(before, after, identical_faces(before, after, tau), tau)

    for mesh, pieces in (
        (after, split.unchanged),
        (before, split.changed_before),
        (after, split.changed_after),
    ):
        corners = pieces.triangles
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        assert np.all((normals * mesh.face_normals[pieces.source_face]).sum(axis=1) > 0)


def test_two_sides_of_a_thin_wall_do_not_cover_each_other():
    # The wall's top sits where the other mesh's bottom is, but they face opposite ways.
    up, down = _square(0, 1), _square(0, 1)[:, ::-1]

    assert _changed_areas(_split(up, down, TAU)) == pytest.approx((1.0, 1.0))


def test_parallel_surface_further_than_the_tolerance_does_not_count():
    assert _changed_areas(_split(_square(0, 1), _square(0, 1, z=3 * TAU), TAU)) == (
        pytest.approx((1.0, 1.0))
    )


def test_partly_covered_face_is_cut_where_the_cover_ends():
    split = _split(_square(0, 1), _square(0, 2), TAU)

    assert _changed_areas(split) == pytest.approx((0.0, 1.0), abs=1e-6)
    assert split.changed_after.triangles[:, :, 0].min() == pytest.approx(1.0)
    assert split.unchanged.triangles[:, :, 0].max() == pytest.approx(1.0)


def test_leftover_thinner_than_the_tolerance_is_dropped():
    narrow = _changed_areas(_split(_square(0, 1), _square(0, 1 + 0.5 * TAU), TAU, pin=False))
    wide = _changed_areas(_split(_square(0, 1), _square(0, 1 + 10 * TAU), TAU, pin=False))

    assert narrow == (0.0, 0.0)
    assert wide[1] == pytest.approx(10 * TAU, rel=1e-2)


def test_sliver_with_an_unreliable_normal_counts_as_covered():
    # A nearly collinear triangle whose tiny height tilts it out of the plane, as float32
    # rounding does to long thin triangles in real exports.
    square = _square(0, 1)
    sliver = np.array([[[0.0, 0.5, 0.0], [1.0, 0.5, 0.0], [0.5, 0.5, 0.2 * TAU]]])

    split = _split(square, np.concatenate([square[:, [1, 2, 0]], sliver]), TAU, pin=False)

    assert _changed_areas(split) == (0.0, 0.0)


def test_thin_triangle_away_from_the_other_surface_is_still_changed():
    square = _square(0, 1)
    sliver = np.array([[[0.0, 0.0, 5.0], [1.0, 0.0, 5.0], [0.5, 0.5 * TAU, 5.0]]])

    split = _split(square, np.concatenate([square, sliver]), TAU)

    assert len(split.changed_after.triangles) == 1


def test_second_copy_of_a_pinned_surface_shows_as_added():
    # Pinned faces don't cover anything else, so stacking a duplicate is a real change.
    square = _square(0, 1)

    split = _split(square, np.concatenate([square, square]), TAU)

    assert _changed_areas(split) == pytest.approx((0.0, 1.0))


def test_overlapping_copy_split_differently_is_hidden_by_the_surface_under_it():
    # Known limit: where nothing is pinned, one surface covers any number of copies.
    one = _square(0, 1)
    other = box(other_diagonal=True, skip=("bottom", "front", "back", "left", "right")) - [0, 0, 1]

    split = _split(one, np.concatenate([other, other]), TAU)

    assert _changed_areas(split) == (0.0, 0.0)


def test_mesh_with_nothing_in_common_is_all_changed():
    split = _split(box(), box() + 5.0)

    assert _changed_areas(split) == pytest.approx((6.0, 6.0))
    assert split.unchanged.triangles.shape == (0, 3, 3)


def test_same_input_gives_identical_bytes():
    pair = edited_pairs()[2]
    first, second = _split(pair.before, pair.after), _split(pair.before, pair.after)

    for name in ("unchanged", "changed_before", "changed_after"):
        a, b = getattr(first, name), getattr(second, name)
        assert a.triangles.tobytes() == b.triangles.tobytes()
        assert a.source_face.tobytes() == b.source_face.tobytes()
        assert a.source_face.dtype == np.int64
