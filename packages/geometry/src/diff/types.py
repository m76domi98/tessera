"""Data shapes for the mesh diff. No logic, apart from making arrays read-only."""

from dataclasses import dataclass, fields
from enum import IntEnum
from typing import Literal

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


class InvalidMeshError(ValueError):
    """The STL is empty, corrupt, or has no usable triangles."""


class ReadOnlyArrays:
    """Mixin for the frozen dataclasses below: their arrays can't be written to either."""

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, np.ndarray):
                value.flags.writeable = False


@dataclass(frozen=True)
class WeldedMesh(ReadOnlyArrays):
    vertices: FloatArray  # (V, 3) float64
    faces: IntArray  # (F, 3) int64, winding kept
    face_normals: FloatArray  # (F, 3) unit


@dataclass(frozen=True)
class Pieces(ReadOnlyArrays):
    """Triangles cut from faces. One face can give several pieces, or none."""

    triangles: FloatArray  # (N, 3, 3)
    source_face: IntArray  # (N,) index into the mesh's faces


@dataclass(frozen=True)
class SurfaceSplit:
    unchanged: Pieces  # from "after" only, so nothing is drawn twice
    changed_before: Pieces
    changed_after: Pieces


class FaceReason(IntEnum):
    MATCHED = 0  # matched, same neighbours
    UNMATCHED = 1
    ADJACENCY = 2  # matched, but neighbours differ


@dataclass(frozen=True)
class Matching(ReadOnlyArrays):
    vertex_to_after: IntArray  # (V_before,), -1 when unmatched
    face_to_after: IntArray  # (F_before,), -1 when unmatched
    before_reason: IntArray  # (F_before,) FaceReason
    after_reason: IntArray  # (F_after,) FaceReason


@dataclass(frozen=True)
class Moved(ReadOnlyArrays):
    pieces: Pieces  # at the new position
    distance: FloatArray  # (N, 3) per corner


@dataclass(frozen=True)
class Classified:
    """Changed pieces with their labels. `moved_before` is counted, never drawn."""

    added: Pieces
    removed: Pieces
    moved: Moved
    moved_before: Pieces


@dataclass(frozen=True)
class Region(ReadOnlyArrays):
    label: Literal["added", "removed", "moved"]
    area: float
    bounds: FloatArray  # (2, 3)


@dataclass(frozen=True)
class Summary(ReadOnlyArrays):
    tolerance: float
    area_before: float
    area_after: float
    unchanged_area: float
    added_area: float
    removed_area: float
    moved_area_before: float
    moved_area_after: float
    volume_change: float | None  # None unless both meshes are watertight
    bounds_before: FloatArray
    bounds_after: FloatArray
    regions: tuple[Region, ...]


@dataclass(frozen=True)
class DiffResult:
    unchanged: Pieces
    added: Pieces
    removed: Pieces
    moved: Moved
    matching: Matching
    summary: Summary
