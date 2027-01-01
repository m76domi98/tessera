"""Numbers that describe a diff: areas, volume change and changed regions."""

from .types import Classified, Summary, SurfaceSplit, WeldedMesh


def summarise(
    before: WeldedMesh,
    after: WeldedMesh,
    split: SurfaceSplit,
    classified: Classified,
    tau: float,
) -> Summary:
    raise NotImplementedError
