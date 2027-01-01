"""Visual diff of two STL meshes: what was added, removed, moved and left unchanged."""

from .types import DiffResult, InvalidMeshError

__all__ = ["DiffResult", "InvalidMeshError", "diff_meshes"]


def diff_meshes(before: bytes, after: bytes) -> DiffResult:
    """Compare two STL files. Raises InvalidMeshError if either can't be used."""
    raise NotImplementedError
