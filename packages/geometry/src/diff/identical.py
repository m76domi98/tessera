"""Find triangles that are the same in both meshes."""

from .types import IntArray, WeldedMesh


def identical_faces(before: WeldedMesh, after: WeldedMesh, tau: float) -> IntArray:
    """(P, 2) pairs of (before face, after face) with the same corners and winding.

    Each face appears in at most one pair, and so does each vertex the pairs imply.
    """
    raise NotImplementedError
