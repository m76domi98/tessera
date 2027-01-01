"""Turn STL bytes into a mesh with shared vertices."""

import re

import numpy as np

from .types import FloatArray, InvalidMeshError, WeldedMesh

HEADER_BYTES = 80
COUNT_BYTES = 4
BINARY_FACE = np.dtype([("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("attribute", "<u2")])
ASCII_VERTEX = re.compile(rb"vertex[ \t]+(\S+)[ \t]+(\S+)[ \t]+(\S+)", re.IGNORECASE)
# STL stores float32, so a larger coordinate (or NaN) can't come from a sound file.
LARGEST_COORDINATE = float(np.finfo(np.float32).max)


def weld(triangles: FloatArray) -> WeldedMesh:
    """Merge identical vertices of (F, 3, 3) triangles and drop degenerate faces.

    Faces keep their order and winding. Raises InvalidMeshError if none are left.
    """
    corners = _checked(triangles)
    edges_a = corners[:, 1] - corners[:, 0]
    edges_b = corners[:, 2] - corners[:, 0]
    normals = np.cross(edges_a, edges_b)
    lengths = np.linalg.norm(normals, axis=1)
    # A repeated corner gives a zero cross product too, so one test covers both cases.
    has_area = lengths > 0
    if not has_area.any():
        raise InvalidMeshError("the mesh has no triangle with an area")

    kept = corners[has_area].reshape(-1, 3)
    vertices, corner_vertex = np.unique(kept, axis=0, return_inverse=True)
    return WeldedMesh(
        vertices=vertices,
        faces=corner_vertex.reshape(-1, 3).astype(np.int64),
        face_normals=normals[has_area] / lengths[has_area, None],
    )


def load_and_weld(stl: bytes) -> WeldedMesh:
    """Parse an STL file and weld it. Raises InvalidMeshError for empty or corrupt input."""
    face_count = _binary_face_count(stl)
    if face_count is None:
        return weld(_ascii_triangles(stl))
    faces = np.frombuffer(
        stl, dtype=BINARY_FACE, count=face_count, offset=HEADER_BYTES + COUNT_BYTES
    )
    return weld(faces["corners"])


def _binary_face_count(stl: bytes) -> int | None:
    """The face count in a binary STL's header, or None if the file's length doesn't fit it.

    The count is only trusted once the length agrees, so it can't size anything by itself.
    """
    data_start = HEADER_BYTES + COUNT_BYTES
    if len(stl) < data_start:
        return None
    face_count = int.from_bytes(stl[HEADER_BYTES:data_start], "little")
    if len(stl) != data_start + face_count * BINARY_FACE.itemsize:
        return None
    return face_count


def _ascii_triangles(stl: bytes) -> FloatArray:
    """The corners of an ASCII STL, three `vertex` lines per triangle. Normals are ignored."""
    corners = ASCII_VERTEX.findall(stl)
    if len(corners) == 0 or len(corners) % 3 != 0:
        raise InvalidMeshError("the file is not an STL with whole triangles")
    try:
        return np.array(corners, dtype=np.float64).reshape(-1, 3, 3)
    except ValueError:
        raise InvalidMeshError("the STL has a coordinate that is not a number") from None


def _checked(triangles: FloatArray) -> FloatArray:
    """A float64 copy of the triangles with -0.0 turned into 0.0, or InvalidMeshError."""
    try:
        corners = np.asarray(triangles, dtype=np.float64)
    except (TypeError, ValueError):
        raise InvalidMeshError("the triangles are not numbers") from None
    if corners.ndim != 3 or corners.shape[1:] != (3, 3):
        raise InvalidMeshError("triangles must have the shape (F, 3, 3)")
    if len(corners) == 0:
        raise InvalidMeshError("the mesh has no triangles")
    if not np.all(np.abs(corners) <= LARGEST_COORDINATE):
        raise InvalidMeshError("the mesh has a coordinate that is not a float32 number")
    return corners + 0.0
