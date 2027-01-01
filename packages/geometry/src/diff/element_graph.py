"""A mesh as one graph: vertices and faces are nodes, adjacencies are edges."""

from dataclasses import dataclass

from .types import FloatArray, IntArray, ReadOnlyArrays, WeldedMesh


@dataclass(frozen=True)
class ElementGraph(ReadOnlyArrays):
    """Node i is vertex i when i < vertex_count, else face i - vertex_count."""

    vertex_count: int
    face_count: int
    positions: FloatArray  # (N, 3) scaled; a face sits at the mean of its corners
    normals: FloatArray  # (N, 3) unit; a vertex takes the mean of its faces' normals
    neighbour_start: IntArray  # (N + 1,) row starts into `neighbours`
    neighbours: IntArray  # (E,) node ids, ascending within a row
    valence: IntArray  # (N,) number of neighbours


def build_graph(mesh: WeldedMesh, scale: float) -> ElementGraph:
    """Nodes and neighbours of a mesh, with positions multiplied by `scale`.

    Neighbours are vertex-vertex (share an edge), face-vertex (corner) and face-face
    (share an edge).
    """
    raise NotImplementedError
