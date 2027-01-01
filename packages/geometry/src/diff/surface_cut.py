"""2D polygon work for the surface check: cut triangles by the triangles that cover them."""

from dataclasses import dataclass

import numpy as np
import shapely

from .types import FloatArray, IntArray, Pieces

POLYGON = 3  # shapely's geometry type id
# Overlays snap to a grid of this fraction of the tolerance. Without one, GEOS can return the
# wrong polygon, with no error, when two corners differ only by rounding.
GRID_FRACTION = 1e-3


@dataclass(frozen=True)
class Plane:
    """One 2D coordinate system per triangle, with the triangle's first corner as origin."""

    origin: FloatArray  # (N, 3)
    u: FloatArray  # (N, 3) unit
    v: FloatArray  # (N, 3) unit; u x v is the triangle's normal

    @classmethod
    def of(cls, triangles: FloatArray, normals: FloatArray) -> "Plane":
        edges = np.roll(triangles, -1, axis=1) - triangles
        lengths = np.linalg.norm(edges, axis=2)
        rows, longest = np.arange(len(triangles)), lengths.argmax(axis=1)
        u = edges[rows, longest] / lengths[rows, longest, None]
        return cls(triangles[:, 0], u, np.cross(normals, u))

    def project(self, triangles: FloatArray, row: IntArray) -> FloatArray:
        """(M, 3, 2) coordinates of triangles in the planes given by `row`."""
        offset = triangles - self.origin[row, None]
        return np.stack(
            [(offset * self.u[row, None]).sum(axis=2), (offset * self.v[row, None]).sum(axis=2)],
            axis=2,
        )

    def lift(self, flat: FloatArray, row: IntArray) -> FloatArray:
        """The inverse of `project` for points in the plane."""
        return (
            self.origin[row, None]
            + flat[:, :, :1] * self.u[row, None]
            + flat[:, :, 1:] * self.v[row, None]
        )


def width(triangles: FloatArray) -> FloatArray:
    """Diameter of the largest circle that fits in each triangle."""
    edges = np.roll(triangles, -1, axis=1) - triangles
    double_area = np.linalg.norm(np.cross(edges[:, 0], edges[:, 1]), axis=1)
    return 2.0 * double_area / np.linalg.norm(edges, axis=2).sum(axis=1)


def overlap_depth(a: FloatArray, b: FloatArray) -> FloatArray:
    """How deep 2D triangles a and b (N, 3, 2) overlap; zero or less when they only touch.

    The smallest overlap over the directions perpendicular to their six edges.
    """
    depth = np.full(len(a), np.inf)
    for triangle in (a, b):
        for corner in range(3):
            edge = triangle[:, (corner + 1) % 3] - triangle[:, corner]
            length = np.linalg.norm(edge, axis=1)
            across = np.stack([-edge[:, 1], edge[:, 0]], axis=1)
            across /= np.where(length > 0, length, 1.0)[:, None]
            along_a = (a * across[:, None]).sum(axis=2)
            along_b = (b * across[:, None]).sum(axis=2)
            overlap = np.minimum(along_a.max(1), along_b.max(1)) - np.maximum(
                along_a.min(1), along_b.min(1)
            )
            depth = np.minimum(depth, np.where(length > 0, overlap, np.inf))
    return depth


def cut(
    plane: Plane, triangles: FloatArray, face: IntArray, cover: FloatArray, tau: float
) -> tuple[Pieces, Pieces]:
    """Split each triangle into its covered and uncovered pieces.

    `cover[i]` is a 2D triangle in the plane of triangle `face[i]`; `face` is ascending.
    Triangles that are wholly covered or uncovered come back untouched.
    """
    rows, grid = np.arange(len(triangles)), GRID_FRACTION * tau
    outline = shapely.polygons(plane.project(triangles, rows))
    has_cover, covered = _closed_unions(shapely.polygons(cover), face, tau)

    left, left_row = shapely.get_parts(
        shapely.difference(outline[has_cover], covered, grid_size=grid), return_index=True
    )
    wide = ~shapely.is_empty(shapely.buffer(left, -tau / 2))
    left, left_face = left[wide], has_cover[left_row[wide]]

    partly = np.unique(left_face)
    _, left_union = _unions(left, left_face, grid)
    rest, rest_row = shapely.get_parts(
        shapely.difference(outline[partly], left_union, grid_size=grid), return_index=True
    )
    bare = np.setdiff1d(rows, has_cover)
    whole = np.setdiff1d(has_cover, partly)
    return (
        _pieces(plane, triangles, whole, rest, partly[rest_row]),
        _pieces(plane, triangles, bare, left, left_face),
    )


def _pieces(
    plane: Plane, triangles: FloatArray, whole: IntArray, parts: np.ndarray, part_face: IntArray
) -> Pieces:
    """Whole triangles as they are, and polygons triangulated and put back in 3D."""
    flat, face = _triangulate(parts, part_face)
    return Pieces(
        np.concatenate([triangles[whole], plane.lift(flat, face)]),
        np.concatenate([whole, face]).astype(np.int64),
    )


def _triangulate(polygons: np.ndarray, face: IntArray) -> tuple[FloatArray, IntArray]:
    """Counter-clockwise triangles covering each polygon, without adding corners."""
    flat = shapely.get_type_id(polygons) == POLYGON
    polygons, face = polygons[flat], face[flat]
    parts, row = shapely.get_parts(
        shapely.constrained_delaunay_triangles(polygons), return_index=True
    )
    corners = shapely.get_coordinates(parts).reshape(-1, 4, 2)[:, :3].copy()
    a, b = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    double_area = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    clockwise = double_area < 0
    corners[clockwise] = corners[clockwise, ::-1]
    solid = double_area != 0
    return corners[solid], face[row][solid]


def _closed_unions(
    polygons: np.ndarray, group: IntArray, tau: float
) -> tuple[IntArray, np.ndarray]:
    """Union per group, with gaps narrower than 2 tau closed and the outer edge left in place."""
    groups, union = _unions(polygons, group, GRID_FRACTION * tau)
    grown = shapely.buffer(union, tau, join_style="mitre")
    return groups, shapely.buffer(grown, -tau, join_style="mitre")


def _unions(polygons: np.ndarray, group: IntArray, grid: float) -> tuple[IntArray, np.ndarray]:
    """The distinct groups, ascending, and the union of each one's polygons.

    `group` is ascending. Groups of similar size share one padded array, so shapely runs one
    call per size instead of one per group.
    """
    groups, start, count = np.unique(group, return_index=True, return_counts=True)
    union = np.empty(len(groups), dtype=object)
    size_class = np.ceil(np.log2(np.maximum(count, 1))).astype(np.int64)
    for size in np.unique(size_class):
        rows = np.flatnonzero(size_class == size)
        column = np.arange(2**size)
        inside = column < count[rows, None]
        padded = np.full(inside.shape, None, dtype=object)
        padded[inside] = polygons[(start[rows, None] + column)[inside]]
        union[rows] = shapely.union_all(padded, axis=1, grid_size=grid)
    return groups, union
