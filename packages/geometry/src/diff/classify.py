"""Label each changed piece as added, removed or moved."""

from .types import Classified, Matching, SurfaceSplit, WeldedMesh


def classify(
    split: SurfaceSplit,
    matching: Matching,
    before: WeldedMesh,
    after: WeldedMesh,
    tau: float,
) -> Classified:
    """Use the matching to tell moved pieces from added and removed ones."""
    raise NotImplementedError
