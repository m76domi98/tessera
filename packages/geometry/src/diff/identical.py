"""Find triangles that are the same in both meshes."""

import numpy as np
from scipy.spatial import cKDTree

from .types import FloatArray, IntArray, WeldedMesh

# Nearest faces to look at per face. More than this many faces within the tolerance of each
# other only happens with stacked duplicates; the surface check settles any left over.
NEAREST_FACES = 16


def identical_faces(before: WeldedMesh, after: WeldedMesh, tau: float) -> IntArray:
    """(P, 2) pairs of (before face, after face) with the same corners and winding.

    Each face appears in at most one pair, and so does each vertex the pairs imply.
    """
    candidates = _faces_with_close_centres(before, after, tau)
    _, distance = _best_rotation(before, after, candidates)
    pairs = _one_to_one(candidates[distance <= tau])
    before_ids, after_ids = vertex_pairs(before, after, pairs)
    return pairs[_keeps_vertices_one_to_one(before_ids, after_ids)]


def vertex_pairs(
    before: WeldedMesh, after: WeldedMesh, pairs: IntArray
) -> tuple[IntArray, IntArray]:
    """The (P, 3) before and after vertices that paired faces put on top of each other."""
    rotation, _ = _best_rotation(before, after, pairs)
    corner = (np.arange(3) + rotation[:, None]) % 3
    after_ids = np.take_along_axis(after.faces[pairs[:, 1]], corner, axis=1)
    return before.faces[pairs[:, 0]], after_ids


def _faces_with_close_centres(before: WeldedMesh, after: WeldedMesh, tau: float) -> IntArray:
    """Candidate pairs, sorted by before face, then after face.

    If every corner is within tau of its partner, the centres are too.
    """
    before_centres = before.vertices[before.faces].mean(axis=1)
    after_centres = after.vertices[after.faces].mean(axis=1)
    _, nearest = cKDTree(after_centres).query(
        before_centres, k=np.arange(1, NEAREST_FACES + 1), distance_upper_bound=tau * 1.001
    )
    before_face, column = np.nonzero(nearest < len(after_centres))  # misses get index F
    after_face = nearest[before_face, column]
    order = np.lexsort((after_face, before_face))
    return np.stack([before_face, after_face], axis=1)[order].astype(np.int64)


def _best_rotation(
    before: WeldedMesh, after: WeldedMesh, pairs: IntArray
) -> tuple[IntArray, FloatArray]:
    """Per pair, the corner rotation of the after face that fits best, and its worst corner."""
    before_corners = before.vertices[before.faces[pairs[:, 0]]]
    after_corners = after.vertices[after.faces[pairs[:, 1]]]
    worst_corner = np.stack(
        [
            np.linalg.norm(before_corners - np.roll(after_corners, -turn, axis=1), axis=2).max(1)
            for turn in range(3)
        ],
        axis=1,
    )
    rotation = worst_corner.argmin(axis=1)
    return rotation, worst_corner[np.arange(len(pairs)), rotation]


def _one_to_one(pairs: IntArray) -> IntArray:
    """Walk the pairs in order and skip any that reuses a face."""
    contested = _repeated(pairs[:, 0]) | _repeated(pairs[:, 1])
    keep = ~contested
    used_before: set[int] = set()
    used_after: set[int] = set()
    for row in np.flatnonzero(contested):
        before_face, after_face = pairs[row].tolist()
        if before_face not in used_before and after_face not in used_after:
            used_before.add(before_face)
            used_after.add(after_face)
            keep[row] = True
    return pairs[keep]


def _keeps_vertices_one_to_one(before_ids: IntArray, after_ids: IntArray) -> np.ndarray:
    """Mask of face pairs to keep, walking in order, so no vertex gets a second partner."""
    links = np.unique(np.stack([before_ids.ravel(), after_ids.ravel()], axis=1), axis=0)
    clashing_before = links[_repeated(links[:, 0]), 0]
    clashing_after = links[_repeated(links[:, 1]), 1]
    contested = np.isin(before_ids, clashing_before) | np.isin(after_ids, clashing_after)
    contested_rows = contested.any(axis=1)
    keep = ~contested_rows
    to_after: dict[int, int] = {}
    to_before: dict[int, int] = {}
    for row in np.flatnonzero(contested_rows):
        links_here = list(zip(before_ids[row].tolist(), after_ids[row].tolist(), strict=True))
        if all(to_after.get(b, a) == a and to_before.get(a, b) == b for b, a in links_here):
            to_after.update(links_here)
            to_before.update((a, b) for b, a in links_here)
            keep[row] = True
    return keep


def _repeated(values: IntArray) -> np.ndarray:
    """Mask of entries whose value occurs more than once."""
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return counts[inverse] > 1
