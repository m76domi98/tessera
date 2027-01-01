"""Find which triangles points are close to."""

import numpy as np
from rtree import index

from .types import FloatArray, IntArray


def box_index(triangles: FloatArray, margin: float) -> index.Index:
    """An index over the triangles' bounding boxes, each grown by `margin`."""
    properties = index.Property(dimension=3)
    ids = np.arange(len(triangles), dtype=np.int64)
    low, high = triangles.min(axis=1) - margin, triangles.max(axis=1) + margin
    return index.Index((ids, low, high), properties=properties)


def points_near_triangles(
    points: FloatArray, triangles: FloatArray, distance: float
) -> tuple[IntArray, IntArray]:
    """Every (point, triangle) pair no further apart than `distance`, as two index lists."""
    none = np.zeros(0, dtype=np.int64)
    if len(points) == 0 or len(triangles) == 0:
        return none, none
    hits, counts = box_index(triangles, distance).intersection_v(points, points)
    point = np.repeat(np.arange(len(points)), counts.astype(np.int64))
    triangle = hits.astype(np.int64)
    near = _distances(points[point], triangles[triangle]) <= distance
    return point[near], triangle[near]


def _distances(points: FloatArray, triangles: FloatArray) -> FloatArray:
    """Distance from each point to the triangle at the same index, which may have no area."""
    offset = points[:, None] - triangles
    edge = np.roll(triangles, -1, axis=1) - triangles
    length_squared = (edge**2).sum(axis=2)
    along = (offset * edge).sum(axis=2) / np.where(length_squared > 0, length_squared, 1.0)
    to_edge = offset - np.clip(along, 0.0, 1.0)[:, :, None] * edge
    distance = np.linalg.norm(to_edge, axis=2).min(axis=1)

    normal = np.cross(edge[:, 0], edge[:, 1])
    length = np.linalg.norm(normal, axis=1)
    over = ((np.cross(edge, offset) * normal[:, None]).sum(axis=2) > 0).all(axis=1)
    to_plane = np.abs((offset[:, 0] * normal).sum(axis=1)) / np.where(length > 0, length, 1.0)
    return np.where(over, to_plane, distance)
