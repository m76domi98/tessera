"""How far apart two points can be and still count as the same point."""

from .types import WeldedMesh


def tolerance_for(before: WeldedMesh, after: WeldedMesh) -> float:
    """The distance below which a difference is treated as float32 noise, in file units."""
    raise NotImplementedError
