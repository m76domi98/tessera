"""Welding: STL triangles become a mesh with shared vertices, and bad input is refused."""

import numpy as np
import pytest
import trimesh

from diff.types import InvalidMeshError
from diff.weld import load_and_weld, weld
from diff_meshes import box, stl_bytes, stored_triangles

HEADER_BYTES = 80

TRIANGLE = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
OTHER_TRIANGLE = [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]]
REPEATED_CORNER = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
COLLINEAR = [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0]]


def test_corners_shared_by_faces_become_one_vertex():
    cube = box()
    assert cube.reshape(-1, 3).shape == (36, 3)

    mesh = weld(cube)

    assert mesh.vertices.shape == (8, 3)
    assert mesh.faces.shape == (12, 3)


def test_faces_keep_their_order_and_winding():
    cube = box()

    mesh = weld(cube)

    assert np.array_equal(mesh.vertices[mesh.faces], cube)


def test_normals_are_unit_and_follow_the_winding():
    mesh = weld(np.array([TRIANGLE, TRIANGLE[::-1]]))

    assert mesh.face_normals == pytest.approx(np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]))


def test_degenerate_faces_are_dropped_and_the_rest_keep_their_order():
    triangles = np.array([TRIANGLE, REPEATED_CORNER, COLLINEAR, OTHER_TRIANGLE])

    mesh = weld(triangles)

    assert np.array_equal(mesh.vertices[mesh.faces], np.array([TRIANGLE, OTHER_TRIANGLE]))


def test_vertices_used_only_by_dropped_faces_are_dropped():
    mesh = weld(np.array([TRIANGLE, COLLINEAR]))

    assert len(mesh.vertices) == 3
    assert mesh.faces.max() == 2


def test_negative_zero_welds_with_zero():
    flipped_sign = np.array(OTHER_TRIANGLE) * np.array([-1.0, -1.0, 1.0])
    triangles = np.array([TRIANGLE, np.array(TRIANGLE) * -1.0, flipped_sign])
    assert np.signbit(triangles).any()

    mesh = weld(triangles)

    assert len(mesh.vertices) == 8
    assert not np.signbit(mesh.vertices[mesh.vertices == 0.0]).any()


def test_arrays_have_the_documented_types_and_are_read_only():
    mesh = weld(box().astype(np.float32))

    assert mesh.vertices.dtype == np.float64
    assert mesh.faces.dtype == np.int64
    assert mesh.face_normals.dtype == np.float64
    for array in (mesh.vertices, mesh.faces, mesh.face_normals):
        assert not array.flags.writeable
        with pytest.raises(ValueError, match="read-only"):
            array[0] = 0


def test_welding_does_not_change_the_triangles_passed_in():
    triangles = np.array([TRIANGLE, np.array(TRIANGLE) * -1.0])
    original = triangles.copy()

    weld(triangles)

    assert triangles.tobytes() == original.tobytes()
    assert triangles.flags.writeable


@pytest.mark.parametrize(
    "triangles",
    [
        np.zeros((0, 3, 3)),
        np.array([REPEATED_CORNER, COLLINEAR]),
        np.zeros((4, 3)),
        np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, np.nan, 0.0]]]),
        np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, np.inf, 0.0]]]),
    ],
    ids=["no-faces", "all-degenerate", "wrong-shape", "nan", "infinite"],
)
def test_unusable_triangles_are_refused(triangles):
    with pytest.raises(InvalidMeshError):
        weld(triangles)


def _with_face_count(stl: bytes, count: int) -> bytes:
    """The binary STL with the face count in its header replaced."""
    return stl[:HEADER_BYTES] + count.to_bytes(4, "little") + stl[HEADER_BYTES + 4 :]


def test_binary_stl_loads_as_a_welded_mesh_of_its_float32_values():
    cube = box(hi=(0.1, 0.2, 0.3))
    stl = stl_bytes(cube)

    mesh = load_and_weld(stl)

    assert mesh.vertices.shape == (8, 3)
    assert np.array_equal(mesh.vertices[mesh.faces], stored_triangles(stl))
    assert mesh.vertices[mesh.faces] == pytest.approx(cube, abs=1e-7)


def test_ascii_stl_loads_too():
    ascii_stl = trimesh.Trimesh(**trimesh.triangles.to_kwargs(box())).export(file_type="stl_ascii")

    mesh = load_and_weld(ascii_stl.encode())

    assert np.array_equal(mesh.vertices[mesh.faces], box())


def test_degenerate_faces_in_a_file_are_dropped():
    triangles = np.array([TRIANGLE, REPEATED_CORNER, OTHER_TRIANGLE])

    mesh = load_and_weld(stl_bytes(triangles))

    assert np.array_equal(mesh.vertices[mesh.faces], np.array([TRIANGLE, OTHER_TRIANGLE]))


CUBE_STL = stl_bytes(box())


@pytest.mark.parametrize(
    "stl",
    [
        b"",
        b"not an stl file" * 10,
        bytes(84),
        CUBE_STL[:-1],
        CUBE_STL[:300],
        CUBE_STL + b"\x00",
        stl_bytes(np.array([REPEATED_CORNER, COLLINEAR])),
        _with_face_count(CUBE_STL, 11),
        # trimesh 4.4.9 wraps this count to 12 in uint32 and then sizes an array from it
        _with_face_count(CUBE_STL, 12 + 2**31),
        b"solid\nfacet\nvertex 0 0 0\nvertex 1 0 0\nendfacet\nendsolid",
        b"solid\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 one 0\nendsolid",
        b"solid\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 nan 0\nendsolid",
    ],
    ids=[
        "empty",
        "random-bytes",
        "zero-faces",
        "one-byte-short",
        "truncated",
        "trailing-byte",
        "all-degenerate",
        "count-too-small",
        "count-wraps-uint32",
        "ascii-missing-corner",
        "ascii-not-a-number",
        "ascii-nan",
    ],
)
def test_unusable_stl_is_refused(stl):
    with pytest.raises(InvalidMeshError):
        load_and_weld(stl)
