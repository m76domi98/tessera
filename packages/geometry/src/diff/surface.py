"""Decide which parts of the surface are the same in both meshes."""

import numpy as np
import trimesh
from rtree import index

from .surface_cut import Plane, cut, overlap_depth, width
from .types import FloatArray, IntArray, Pieces, SurfaceSplit, WeldedMesh

# Cosine of the largest angle between two faces that can still be the same surface.
SAME_FACING = 0.9
# Faces compared at a time. Keeps memory bounded when many long thin triangles overlap.
CHUNK = 512


def split_surface(
    before: WeldedMesh, after: WeldedMesh, pinned: IntArray, tau: float
) -> SurfaceSplit:
    """Cut both meshes into unchanged and changed pieces.

    `pinned` is the (P, 2) output of `identical_faces`: those faces are unchanged as they are.
    """
    free_before = np.setdiff1d(np.arange(len(before.faces)), pinned[:, 0])
    free_after = np.setdiff1d(np.arange(len(after.faces)), pinned[:, 1])
    _, changed_before = _split_one(before, free_before, after, free_after, tau)
    unchanged, changed_after = _split_one(after, free_after, before, free_before, tau)

    kept = np.sort(pinned[:, 1])
    unchanged = Pieces(
        np.concatenate([after.vertices[after.faces[kept]], unchanged.triangles]),
        np.concatenate([kept, unchanged.source_face]),
    )
    return SurfaceSplit(unchanged, changed_before, changed_after)


def _split_one(
    mesh: WeldedMesh, free: IntArray, other: WeldedMesh, other_free: IntArray, tau: float
) -> tuple[Pieces, Pieces]:
    """Unchanged and changed pieces of one mesh's free faces, cut by the other's free faces."""
    triangles = mesh.vertices[mesh.faces[free]]
    plane = Plane.of(triangles, mesh.face_normals[free])
    face, cover = _covering_pairs(mesh, free, plane, other, other_free, tau)
    covered, uncovered = cut(plane, triangles, face, cover, tau)

    # A triangle thinner than tau has a normal made of rounding noise, so it can fail the
    # plane test even though it lies on the surface. Judge those by distance instead.
    thin = np.flatnonzero(width(triangles) < tau)
    thin = thin[np.isin(thin, uncovered.source_face)]
    on_surface = thin[_lies_on(triangles[thin], other, tau)]
    moved_over = np.isin(uncovered.source_face, on_surface)
    covered = Pieces(
        np.concatenate([covered.triangles, uncovered.triangles[moved_over]]),
        np.concatenate([covered.source_face, uncovered.source_face[moved_over]]),
    )
    uncovered = Pieces(uncovered.triangles[~moved_over], uncovered.source_face[~moved_over])
    return _in_face_order(covered, free), _in_face_order(uncovered, free)


def _in_face_order(pieces: Pieces, free: IntArray) -> Pieces:
    """Pieces sorted by face, with positions in `free` turned back into face indices."""
    order = np.argsort(pieces.source_face, kind="stable")
    return Pieces(pieces.triangles[order], free[pieces.source_face[order]].astype(np.int64))


def _covering_pairs(
    mesh: WeldedMesh,
    free: IntArray,
    plane: Plane,
    other: WeldedMesh,
    other_free: IntArray,
    tau: float,
) -> tuple[IntArray, FloatArray]:
    """Pairs of (position in `free`, other triangle in that face's 2D plane).

    Only triangles on the same plane, facing the same way, that overlap the face.
    """
    if len(free) == 0 or len(other_free) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros((0, 3, 2))
    triangles = mesh.vertices[mesh.faces[free]]
    other_triangles = other.vertices[other.faces[other_free]]
    boxes = _box_index(other_triangles, tau)
    faces, covers = [], []
    for start in range(0, len(free), CHUNK):
        chunk = triangles[start : start + CHUNK]
        hits, counts = boxes.intersection_v(chunk.min(axis=1), chunk.max(axis=1))
        face = start + np.repeat(np.arange(len(chunk)), counts.astype(np.int64))
        hits = hits.astype(np.int64)
        same = _same_plane(
            triangles[face],
            mesh.face_normals[free[face]],
            other_triangles[hits],
            other.face_normals[other_free[hits]],
            tau,
        )
        face, hits = face[same], hits[same]
        cover = plane.project(other_triangles[hits], face)
        # Most box hits only share an edge with the face. Dropping them here is most of the
        # speed: they'd add nothing but work to the union.
        overlaps = overlap_depth(plane.project(triangles[face], face), cover) > tau / 2
        order = np.lexsort((hits[overlaps], face[overlaps]))
        faces.append(face[overlaps][order])
        covers.append(cover[overlaps][order])
    return np.concatenate(faces), np.concatenate(covers)


def _box_index(triangles: FloatArray, margin: float) -> index.Index:
    properties = index.Property(dimension=3)
    ids = np.arange(len(triangles), dtype=np.int64)
    low, high = triangles.min(axis=1) - margin, triangles.max(axis=1) + margin
    return index.Index((ids, low, high), properties=properties)


def _same_plane(
    a: FloatArray, a_normals: FloatArray, b: FloatArray, b_normals: FloatArray, tau: float
) -> np.ndarray:
    """Mask of triangle pairs that face the same way and lie in one plane.

    One triangle being near the other's plane is enough: a tiny triangle's own plane is noisy.
    """
    facing = (a_normals * b_normals).sum(axis=1) > SAME_FACING
    b_to_a = np.abs(((b - a[:, :1]) * a_normals[:, None]).sum(axis=2)).max(axis=1)
    a_to_b = np.abs(((a - b[:, :1]) * b_normals[:, None]).sum(axis=2)).max(axis=1)
    return facing & ((b_to_a <= tau) | (a_to_b <= tau))


def _lies_on(triangles: FloatArray, other: WeldedMesh, tau: float) -> np.ndarray:
    """Mask of triangles whose corners and centre are all within tau of the other surface."""
    if len(triangles) == 0:
        return np.zeros(0, dtype=bool)
    points = np.concatenate([triangles, triangles.mean(axis=1, keepdims=True)], axis=1)
    flat = points.reshape(-1, 3)
    other_triangles = other.vertices[other.faces]
    hits, counts = _box_index(other_triangles, tau).intersection_v(flat, flat)
    point = np.repeat(np.arange(len(flat)), counts.astype(np.int64))
    closest = trimesh.triangles.closest_point(other_triangles[hits.astype(np.int64)], flat[point])
    near = np.linalg.norm(closest - flat[point], axis=1) <= tau
    touched = np.zeros(len(flat), dtype=bool)
    touched[point[near]] = True
    return touched.reshape(-1, 4).all(axis=1)
