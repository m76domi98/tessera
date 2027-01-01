"""Helpers for the matching tests."""

import numpy as np

from diff.types import WeldedMesh


def mesh_from(vertices, faces) -> WeldedMesh:
    """A mesh from its vertices and faces as given, with unit face normals."""
    vertices = np.array(vertices, dtype=np.float64)
    faces = np.array(faces, dtype=np.int64)
    a, b, c = (vertices[faces[:, corner]] for corner in range(3))
    normals = np.cross(b - a, c - a)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    return WeldedMesh(vertices, faces, normals)
