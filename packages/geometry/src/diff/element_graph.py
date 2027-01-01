"""A mesh as one graph: vertices and faces are nodes, adjacencies are edges."""

from dataclasses import dataclass

import numpy as np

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

    def face_links(self) -> tuple[IntArray, IntArray]:
        """Each face and its neighbouring faces as two lists of face indices, both ways round."""
        row = np.repeat(np.arange(len(self.valence)), self.valence)
        both_faces = (row >= self.vertex_count) & (self.neighbours >= self.vertex_count)
        return (
            row[both_faces] - self.vertex_count,
            self.neighbours[both_faces] - self.vertex_count,
        )


def build_graph(mesh: WeldedMesh, scale: float) -> ElementGraph:
    """Nodes and neighbours of a mesh, with positions multiplied by `scale`.

    Neighbours are vertex-vertex (share an edge), face-vertex (corner) and face-face
    (share an edge).
    """
    vertex_count, face_count = len(mesh.vertices), len(mesh.faces)
    node_count = vertex_count + face_count
    face_node = np.arange(vertex_count, node_count)
    edges, edge_of_side = np.unique(_sides(mesh.faces), axis=0, return_inverse=True)
    links = np.concatenate(
        [
            edges,
            np.stack([np.repeat(face_node, 3), mesh.faces.reshape(-1)], axis=1),
            _faces_sharing_an_edge(edge_of_side.reshape(-1), face_count) + vertex_count,
        ]
    )
    links = np.unique(np.concatenate([links, links[:, ::-1]]), axis=0)
    valence = np.bincount(links[:, 0], minlength=node_count).astype(np.int64)
    return ElementGraph(
        vertex_count=vertex_count,
        face_count=face_count,
        positions=np.concatenate([mesh.vertices, mesh.vertices[mesh.faces].mean(axis=1)]) * scale,
        normals=np.concatenate([_vertex_normals(mesh), mesh.face_normals]),
        neighbour_start=np.concatenate([[0], np.cumsum(valence)]).astype(np.int64),
        neighbours=links[:, 1].astype(np.int64),
        valence=valence,
    )


def mean_edge_length(*meshes: WeldedMesh) -> float:
    """Average length over the distinct edges of all the meshes together."""
    lengths = []
    for mesh in meshes:
        ends = mesh.vertices[np.unique(_sides(mesh.faces), axis=0)]
        lengths.append(np.linalg.norm(ends[:, 0] - ends[:, 1], axis=1))
    return float(np.concatenate(lengths).mean())


def _sides(faces: IntArray) -> IntArray:
    """(3F, 2) the sides of each face in turn, lower vertex first."""
    return np.sort(np.stack([faces, np.roll(faces, -1, axis=1)], axis=2).reshape(-1, 2), axis=1)


def _faces_sharing_an_edge(edge_of_side: IntArray, face_count: int) -> IntArray:
    """(M, 2) pairs of faces on the same edge, including edges with more than two faces."""
    order = np.argsort(edge_of_side, kind="stable")
    face = np.repeat(np.arange(face_count), 3)[order]
    edge = edge_of_side[order]
    pairs = [np.zeros((0, 2), dtype=np.int64)]
    for gap in range(1, int(np.bincount(edge).max())):
        same_edge = edge[gap:] == edge[:-gap]
        pairs.append(np.stack([face[:-gap][same_edge], face[gap:][same_edge]], axis=1))
    return np.concatenate(pairs)


def _vertex_normals(mesh: WeldedMesh) -> FloatArray:
    """Normalised mean of the face normals around each vertex; zero if they cancel out."""
    total = np.zeros_like(mesh.vertices)
    np.add.at(total, mesh.faces.reshape(-1), np.repeat(mesh.face_normals, 3, axis=0))
    length = np.linalg.norm(total, axis=1, keepdims=True)
    return total / np.where(length > 0, length, 1.0)
