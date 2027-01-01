"""The element graph: a mesh's vertices and faces as one list of nodes with their neighbours."""

import numpy as np
import pytest

from diff.element_graph import ElementGraph, build_graph, mean_edge_length
from diff.types import WeldedMesh
from diff.weld import weld
from diff_meshes import box
from matching_support import mesh_from
from support import cubes_sharing_an_edge

SHARED_EDGE = ((0.5, 0.5, -0.5), (0.5, 0.5, 0.5))


def _tetrahedron() -> WeldedMesh:
    vertices = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    return mesh_from(vertices, [(0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2)])


def _rows(graph: ElementGraph) -> list[list[int]]:
    starts = graph.neighbour_start
    return [graph.neighbours[starts[n] : starts[n + 1]].tolist() for n in range(len(starts) - 1)]


def _vertex_at(mesh: WeldedMesh, position) -> int:
    return int(np.flatnonzero((mesh.vertices == np.array(position)).all(axis=1))[0])


def test_tetrahedron_nodes_are_its_vertices_then_its_faces():
    graph = build_graph(_tetrahedron(), 1.0)

    assert graph.vertex_count == 4
    assert graph.face_count == 4
    assert graph.positions.shape == (8, 3)
    assert graph.normals.shape == (8, 3)
    assert graph.neighbour_start.shape == (9,)


def test_tetrahedron_neighbours_are_vertices_on_an_edge_corners_and_faces_on_an_edge():
    graph = build_graph(_tetrahedron(), 1.0)

    assert _rows(graph) == [
        [1, 2, 3, 4, 5, 7],  # vertex 0: the other vertices, then the faces it is a corner of
        [0, 2, 3, 4, 5, 6],
        [0, 1, 3, 4, 6, 7],
        [0, 1, 2, 5, 6, 7],
        [0, 1, 2, 5, 6, 7],  # face 0 (node 4): its corners, then the three other faces
        [0, 1, 3, 4, 6, 7],
        [1, 2, 3, 4, 5, 7],
        [0, 2, 3, 4, 5, 6],
    ]


def test_valence_is_the_number_of_neighbours():
    cube = build_graph(weld(box()), 1.0)

    assert build_graph(_tetrahedron(), 1.0).valence.tolist() == [6] * 8
    assert cube.valence.tolist() == np.diff(cube.neighbour_start).tolist()
    assert cube.valence[cube.vertex_count :].tolist() == [6] * 12  # 3 corners and 3 faces


def test_each_row_of_neighbours_is_ascending_without_repeats():
    graph = build_graph(weld(cubes_sharing_an_edge().triangles), 1.0)

    for row in _rows(graph):
        assert row == sorted(set(row))


def test_edge_with_four_faces_makes_each_of_them_a_neighbour_of_the_other_three():
    mesh = weld(cubes_sharing_an_edge().triangles)
    ends = [_vertex_at(mesh, end) for end in SHARED_EDGE]
    on_edge = np.flatnonzero(np.isin(mesh.faces, ends).sum(axis=1) == 2) + len(mesh.vertices)

    rows = _rows(build_graph(mesh, 1.0))

    assert len(on_edge) == 4
    for face in on_edge:
        assert set(on_edge) - {face} <= set(rows[face])


def test_positions_are_scaled_and_a_face_sits_at_the_mean_of_its_corners():
    mesh = _tetrahedron()

    graph = build_graph(mesh, 2.0)

    assert graph.positions[:4] == pytest.approx(mesh.vertices * 2.0)
    assert graph.positions[4] == pytest.approx([2 / 3, 2 / 3, 0.0])  # face (0, 2, 1)
    assert graph.positions[6] == pytest.approx([2 / 3, 2 / 3, 2 / 3])  # face (1, 2, 3)


def test_face_normals_are_kept_and_not_scaled():
    mesh = _tetrahedron()

    graph = build_graph(mesh, 2.0)

    assert graph.normals[4:] == pytest.approx(mesh.face_normals)


def test_cube_vertex_normal_is_the_normalised_mean_of_the_triangles_around_it():
    mesh = weld(box())

    normals = build_graph(mesh, 1.0).normals

    # Two triangles of each of three faces meet at the origin.
    assert normals[_vertex_at(mesh, (0, 0, 0))] == pytest.approx(np.full(3, -1 / 3**0.5))
    # One bottom, one front and two right triangles meet here, so the normal leans right.
    assert normals[_vertex_at(mesh, (1, 0, 0))] == pytest.approx(np.array([2, -1, -1]) / 6**0.5)


def test_graph_arrays_are_read_only():
    graph = build_graph(_tetrahedron(), 1.0)

    for name in ("positions", "normals", "neighbour_start", "neighbours", "valence"):
        assert not getattr(graph, name).flags.writeable


def test_mean_edge_length_counts_each_shared_edge_once_over_both_meshes():
    small, large = _tetrahedron(), mesh_from(_tetrahedron().vertices * 3.0, _tetrahedron().faces)

    # Three edges of length 1 and three of length sqrt(2), then the same three times as long.
    assert mean_edge_length(small) == pytest.approx((1 + 2**0.5) / 2)
    assert mean_edge_length(small, large) == pytest.approx(1 + 2**0.5)
