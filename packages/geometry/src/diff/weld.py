"""Turn STL bytes into a mesh with shared vertices."""

from .types import FloatArray, WeldedMesh


def weld(triangles: FloatArray) -> WeldedMesh:
    """Merge identical vertices of (F, 3, 3) triangles and drop degenerate faces.

    Faces keep their order and winding. Raises InvalidMeshError if none are left.
    """
    raise NotImplementedError


def load_and_weld(stl: bytes) -> WeldedMesh:
    """Parse an STL file and weld it. Raises InvalidMeshError for empty or corrupt input."""
    raise NotImplementedError
