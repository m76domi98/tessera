"""Decide which parts of the surface are the same in both meshes."""

from .types import IntArray, SurfaceSplit, WeldedMesh


def split_surface(
    before: WeldedMesh, after: WeldedMesh, pinned: IntArray, tau: float
) -> SurfaceSplit:
    """Cut both meshes into unchanged and changed pieces.

    `pinned` is the (P, 2) output of `identical_faces`: those faces are unchanged as they are.
    """
    raise NotImplementedError
