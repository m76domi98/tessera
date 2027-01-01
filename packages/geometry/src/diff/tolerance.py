"""How far apart two points can be and still count as the same point."""

import numpy as np

from .types import WeldedMesh

DIAGONAL_FRACTION = 1e-5
# In float32 steps at the largest coordinate. A corner that an exporter rounds differently
# moves by up to sqrt(3) steps; 4 also absorbs a second rounding.
FLOAT32_FLOOR = 4


def tolerance_for(before: WeldedMesh, after: WeldedMesh) -> float:
    """The distance below which a difference is treated as float32 noise, in file units."""
    diagonal = np.linalg.norm(before.vertices.max(axis=0) - before.vertices.min(axis=0))
    largest = max(np.abs(before.vertices).max(), np.abs(after.vertices).max())
    float32_step = np.spacing(np.float32(largest))
    return float(max(DIAGONAL_FRACTION * diagonal, FLOAT32_FLOOR * float32_step))
