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


def _frame(z: float = 1.0) -> tuple[Triangles, list]:
    """The unit square at height z with a hole over [0.25, 0.75]^2, and the hole's corners."""
    outer = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    inner = [(0.25, 0.25), (0.75, 0.25), (0.75, 0.75), (0.25, 0.75)]
    triangles = []
    for k in range(4):
        a, b, c, d = outer[k], outer[(k + 1) % 4], inner[(k + 1) % 4], inner[k]
        triangles += _quad((*a, z), (*b, z), (*c, z), (*d, z))
    return np.array(triangles), [(*corner, z) for corner in inner]


def bump_before() -> Triangles:
    """A unit cube whose top is an 8-triangle frame around a 2-triangle cap."""
    frame, hole = _frame()
    return np.concatenate([box(skip=("top",)), frame, np.array(_quad(*hole))])


def bump_after() -> Triangles:
    """The same cube with the cap replaced by a pyramid, apex at (0.5, 0.5, 1.5)."""
    frame, hole = _frame()
    apex = (0.5, 0.5, 1.5)
    pyramid = [[hole[k], hole[(k + 1) % 4], apex] for k in range(4)]
    return np.concatenate([box(skip=("top",)), frame, np.array(pyramid)])


def _corner_faces(cut: bool) -> list:
    """The three faces at (1, 1, 1), each a pentagon (3 triangles) plus a corner triangle.

    With `cut`, the corner triangles are left out.
    """
    triangles = []
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3

        def point(pu: float, pv: float, axis: int = axis, u: int = u, v: int = v) -> list:
            p = [0.0, 0.0, 0.0]
            p[axis], p[u], p[v] = 1.0, pu, pv
            return p

        a, b, c, d, e = point(0, 0), point(1, 0), point(1, 0.75), point(0.75, 1), point(0, 1)
        triangles += [[a, b, c], [a, c, d], [a, d, e]]
        if not cut:
            triangles.append([c, point(1, 1), d])
    return triangles


def corner_before() -> Triangles:
    far_faces = box(skip=("top", "back", "right"))
    return np.concatenate([far_faces, np.array(_corner_faces(cut=False))])


def corner_after() -> Triangles:
    """The cube with the corner at (1, 1, 1) sliced off through three points 0.25 from it."""
    far_faces = box(skip=("top", "back", "right"))
    slice_face = [[(0.75, 1.0, 1.0), (1.0, 0.75, 1.0), (1.0, 1.0, 0.75)]]
    return np.concatenate([far_faces, np.array(_corner_faces(cut=True)), np.array(slice_face)])


def _ring() -> np.ndarray:
    """Corners of the hole: a regular polygon in the middle of the plate, counter-clockwise."""
    angles = np.arange(HOLE_SIDES) * 2.0 * np.pi / HOLE_SIDES
    centre = (PLATE_SIZE[0] / 2.0, PLATE_SIZE[1] / 2.0)
    return np.stack(
        [centre[0] + HOLE_RADIUS * np.cos(angles), centre[1] + HOLE_RADIUS * np.sin(angles)],
        axis=1,
    )


def _facing(triangles: Triangles, up: bool) -> Triangles:
    """Flat triangles rewound so their normals point up (+z) or down."""
    edges_a = triangles[:, 1] - triangles[:, 0]
    edges_b = triangles[:, 2] - triangles[:, 0]
    wrong = (np.cross(edges_a, edges_b)[:, 2] > 0) != up
    out = triangles.copy()
    out[wrong] = out[wrong][:, ::-1]
    return out


def _holed_cap(z: float, up: bool) -> Triangles:
    """The plate's top or bottom with the hole cut out: each corner fans over a quarter ring."""
    ring = [(x, y, z) for x, y in _ring()]
    sx, sy, _ = PLATE_SIZE
    corners = [(sx, sy, z), (0.0, sy, z), (0.0, 0.0, z), (sx, 0.0, z)]
    quarter = HOLE_SIDES // 4
    triangles = []
    for k, corner in enumerate(corners):
        for i in range(k * quarter, (k + 1) * quarter):
            triangles.append([corner, ring[i], ring[(i + 1) % HOLE_SIDES]])
        triangles.append([corner, corners[(k + 1) % 4], ring[((k + 1) * quarter) % HOLE_SIDES]])
    return _facing(np.array(triangles), up)


def _disc(z: float) -> Triangles:
    ring = [(x, y, z) for x, y in _ring()]
    fan = [[ring[0], ring[i], ring[i + 1]] for i in range(1, HOLE_SIDES - 1)]
    return _facing(np.array(fan), True)


def _wall(z0: float, z1: float, outward: bool) -> Triangles:
    ring = _ring()
    triangles = []
    for i in range(HOLE_SIDES):
        a, b = ring[i], ring[(i + 1) % HOLE_SIDES]
        quad = ((*a, z0), (*b, z0), (*b, z1), (*a, z1))
        triangles += _quad(*(quad if outward else quad[::-1]))
    return np.array(triangles)


def plate() -> Triangles:
    return box(hi=PLATE_SIZE)


def drilled_plate() -> Triangles:
    """The plate with a hole through it. Its top and bottom are split into new triangles."""
    top = PLATE_SIZE[2]
    sides = box(hi=PLATE_SIZE, skip=("top", "bottom"))
    return np.concatenate(
        [sides, _holed_cap(top, up=True), _holed_cap(0.0, up=False), _wall(0.0, top, False)]
    )


def boss_plate() -> Triangles:
    """The plate with a round boss on top. Only the top is split into new triangles."""
    top = PLATE_SIZE[2]
    rest = box(hi=PLATE_SIZE, skip=("top",))
    boss = [_wall(top, top + BOSS_HEIGHT, True), _disc(top + BOSS_HEIGHT)]
    return np.concatenate([rest, _holed_cap(top, up=True), *boss])


def same_surface_pairs() -> tuple[DiffPair, ...]:
    """Pairs where nothing changed, so nothing may be drawn as added, removed or moved."""
    centred = box(lo=(-0.5, -0.5, -0.5), hi=(0.5, 0.5, 0.5))
    return (
        DiffPair("identical cube", box(), box(), 0.0, 0.0),
        DiffPair("cube shifted 1e-7", centred, centred + np.array([1e-7, 0.0, 0.0]), 0.0, 0.0),
        DiffPair("box split differently", box(), box(other_diagonal=True), 0.0, 0.0),
    )


def edited_pairs() -> tuple[DiffPair, ...]:
    """Pairs with a real edit, and the surface area that was removed and added."""
    return (
        DiffPair("bump", bump_before(), bump_after(), 0.25, 0.559017),
        DiffPair("corner cut", corner_before(), corner_after(), 0.09375, 0.0541266),
        DiffPair("drilled plate", plate(), drilled_plate(), 6.2731, 12.5613),
        DiffPair("boss on plate", plate(), boss_plate(), 3.1365, 9.4172),
    )


def moved_vertex_pair() -> DiffPair:
    """A gridded cube with the middle vertex of its top lifted by 1% of the diagonal."""
    before = grid_cube()
    return DiffPair("moved vertex", before, with_vertex_moved(before, MOVED_VERTEX, MOVE), 0.0, 0.0)
