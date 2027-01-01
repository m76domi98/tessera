"""Mesh pairs for the diff tests, built in code.

Every builder returns (F, 3, 3) triangles wound so their normals point outward.
"""

from dataclasses import dataclass

import numpy as np
import trimesh

Triangles = np.ndarray

PLATE_SIZE = (10.0, 10.0, 2.0)
HOLE_RADIUS = 1.0
HOLE_SIDES = 64
BOSS_HEIGHT = 1.0
GRID_CELLS = 6
MOVED_VERTEX = (0.5, 0.5, 1.0)
MOVE = (0.0, 0.0, 0.01 * 3**0.5)  # 1% of the unit cube's diagonal


@dataclass(frozen=True)
class DiffPair:
    name: str
    before: Triangles
    after: Triangles
    removed_area: float
    added_area: float


def stl_bytes(triangles: Triangles) -> bytes:
    """The triangles as a binary STL file, which stores them as float32."""
    corners = np.asarray(triangles, dtype=np.float64).reshape(-1, 3)
    faces = np.arange(len(corners)).reshape(-1, 3)
    return bytes(trimesh.Trimesh(corners, faces, process=False).export(file_type="stl"))


def stored_triangles(stl: bytes) -> Triangles:
    """The triangles as an STL file holds them, after rounding to float32."""
    mesh = trimesh.load(trimesh.util.wrap_as_stream(stl), file_type="stl", process=False)
    return np.asarray(mesh.triangles, dtype=np.float64)


def as_mesh(triangles: Triangles) -> trimesh.Trimesh:
    """The triangles with shared vertices merged, for watertight and area checks."""
    corners = np.asarray(triangles, dtype=np.float64).reshape(-1, 3)
    mesh = trimesh.Trimesh(corners, np.arange(len(corners)).reshape(-1, 3), process=False)
    mesh.merge_vertices()
    return mesh


def _quad(a, b, c, d, other_diagonal: bool = False) -> list:
    if other_diagonal:
        return [[a, b, d], [b, c, d]]
    return [[a, b, c], [a, c, d]]


def box(lo=(0.0, 0.0, 0.0), hi=(1.0, 1.0, 1.0), other_diagonal=False, skip=()) -> Triangles:
    """An axis-aligned box, two triangles per face. `skip` leaves named faces out."""
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    quads = {
        "bottom": ((x0, y0, z0), (x0, y1, z0), (x1, y1, z0), (x1, y0, z0)),
        "top": ((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)),
        "front": ((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)),
        "back": ((x0, y1, z0), (x0, y1, z1), (x1, y1, z1), (x1, y1, z0)),
        "left": ((x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)),
        "right": ((x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)),
    }
    triangles = []
    for name, quad in quads.items():
        if name not in skip:
            triangles += _quad(*quad, other_diagonal=other_diagonal)
    return np.array(triangles, dtype=np.float64)


def grid_cube(cells: int = GRID_CELLS) -> Triangles:
    """A unit cube with each face cut into cells x cells squares, two triangles each."""
    steps = np.linspace(0.0, 1.0, cells + 1)
    triangles = []
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        for side in (0.0, 1.0):
            for i in range(cells):
                for j in range(cells):
                    quad = []
                    for du, dv in ((0, 0), (1, 0), (1, 1), (0, 1)):
                        point = [0.0, 0.0, 0.0]
                        point[axis], point[u], point[v] = side, steps[i + du], steps[j + dv]
                        quad.append(point)
                    triangles += _quad(*(quad if side else quad[::-1]))
    return np.array(triangles, dtype=np.float64)


def with_vertex_moved(triangles: Triangles, vertex, offset) -> Triangles:
    """A copy where every corner at `vertex` is shifted by `offset`."""
    moved = np.array(triangles, dtype=np.float64)
    at_vertex = np.linalg.norm(moved - np.asarray(vertex, dtype=np.float64), axis=2) < 1e-9
    moved[at_vertex] += np.asarray(offset, dtype=np.float64)
    return moved


def touching(triangles: Triangles, vertex) -> Triangles:
    """The triangles that have `vertex` as a corner."""
    at_vertex = np.linalg.norm(triangles - np.asarray(vertex, dtype=np.float64), axis=2) < 1e-9
    return triangles[at_vertex.any(axis=1)]


def area(triangles: Triangles) -> float:
    edges_a = triangles[:, 1] - triangles[:, 0]
    edges_b = triangles[:, 2] - triangles[:, 0]
    return float(np.linalg.norm(np.cross(edges_a, edges_b), axis=1).sum() / 2.0)
