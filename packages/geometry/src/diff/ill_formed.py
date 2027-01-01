"""Undo matches that the greedy step makes but that can't describe an edit."""

import numpy as np
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components

from .assignment import Assignment
from .element_graph import ElementGraph
from .types import IntArray


def remove_ill_formed(
    assignment: Assignment, before_faces: IntArray, after_faces: IntArray
) -> None:
    """Four rules, in order. Pinned matches are never touched.

    1. A face whose corners match its partner's in reverse order: unmatch the corners.
    2. A face with a corner matched to a vertex its partner doesn't have: unmatch the face.
    3. A matched face with an unmatched corner, in either mesh: unmatch the face.
    4. A matched vertex with no matched face around it, in either mesh: unmatch the vertex.
    """
    first_face, other_first_face = (graph.vertex_count for graph in assignment.graphs)
    faces = _free_matched_faces(assignment)
    corners = before_faces[faces - first_face]
    partner_corners = after_faces[_partners(assignment, 0)[faces] - other_first_face]

    reversed_order = _is_rotation(_partners(assignment, 0)[corners], partner_corners[:, ::-1])
    for vertex in np.unique(corners[reversed_order]).tolist():
        assignment.unmatch(vertex)

    mapped = _partners(assignment, 0)[corners]
    misplaced = (mapped >= 0) & ~(mapped[:, :, None] == partner_corners[:, None, :]).any(axis=2)
    incomplete = (mapped < 0) | (_partners(assignment, 1)[partner_corners] < 0)
    for face in faces[(misplaced | incomplete).any(axis=1)].tolist():
        assignment.unmatch(face)
    _unmatch_lonely_vertices(assignment)


def backtrack(assignment: Assignment, small_region: float) -> None:
    """Unmatch connected regions of matched faces that are small for the body they are on.

    They are usually early guesses that closeness alone suggested.
    """
    for side, graph in enumerate(assignment.graphs):
        matched = _partners(assignment, side)[graph.vertex_count :] >= 0
        region, region_size = _connected_faces(graph, matched)
        body, body_size = _connected_faces(graph, np.ones(graph.face_count, dtype=bool))
        limit = (body_size[body] * small_region).astype(np.int64)
        small = np.flatnonzero(matched & (region_size[region] < limit)) + graph.vertex_count
        for node in small.tolist():
            assignment.unmatch(node if side == 0 else assignment.partner[1][node])
    _unmatch_lonely_vertices(assignment)


def _free_matched_faces(assignment: Assignment) -> IntArray:
    free = np.array(assignment.free[0], dtype=np.int64)
    faces = free[free >= assignment.graphs[0].vertex_count]
    return faces[_partners(assignment, 0)[faces] >= 0]


def _partners(assignment: Assignment, side: int) -> IntArray:
    return np.array(assignment.partner[side], dtype=np.int64)


def _is_rotation(a: IntArray, b: IntArray) -> np.ndarray:
    """Mask of rows where (M, 3) a equals b up to the starting corner."""
    return np.any([(a == np.roll(b, turn, axis=1)).all(axis=1) for turn in range(3)], axis=0)


def _unmatch_lonely_vertices(assignment: Assignment) -> None:
    beside_match = [
        _has_matched_face(graph, _partners(assignment, side))
        for side, graph in enumerate(assignment.graphs)
    ]
    to_after = _partners(assignment, 0)[: assignment.graphs[0].vertex_count]
    vertices = np.flatnonzero(to_after >= 0)
    lonely = ~(beside_match[0][vertices] | beside_match[1][to_after[vertices]])
    for vertex in vertices[lonely].tolist():
        assignment.unmatch(vertex)


def _has_matched_face(graph: ElementGraph, partner: IntArray) -> np.ndarray:
    """Mask of nodes with a neighbouring face that is matched."""
    row = np.repeat(np.arange(len(graph.valence)), graph.valence)
    matched_face = (graph.neighbours >= graph.vertex_count) & (partner[graph.neighbours] >= 0)
    return np.bincount(row[matched_face], minlength=len(graph.valence)) > 0


def _connected_faces(graph: ElementGraph, included: np.ndarray) -> tuple[IntArray, IntArray]:
    """Label of each face's region over shared edges between included faces, and region sizes."""
    face, neighbour = graph.face_links()
    joined = included[face] & included[neighbour]
    links = coo_array(
        (np.ones(int(joined.sum()), dtype=np.int8), (face[joined], neighbour[joined])),
        shape=(graph.face_count, graph.face_count),
    )
    _, label = connected_components(links, directed=False)
    return label, np.bincount(label)
