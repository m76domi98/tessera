"""MeshGit matching: which vertex and face of one mesh became which in the other."""

from .types import IntArray, Matching, WeldedMesh


def match_meshes(before: WeldedMesh, after: WeldedMesh, pinned: IntArray) -> Matching:
    """Match vertices and faces by greedily lowering the mesh edit distance.

    `pinned` is the (P, 2) output of `identical_faces`. Those faces and their vertices
    start matched and stay matched.
    """
    raise NotImplementedError
