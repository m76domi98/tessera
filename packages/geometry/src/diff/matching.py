"""MeshGit matching: which vertex and face of one mesh became which in the other.

Follows Denning and Pellacini, "MeshGit: Diffing and Merging Meshes for Polygonal Modeling"
(SIGGRAPH 2013), section 4.1. Pinning identical faces is an addition.
"""

import heapq

import numpy as np

from .assignment import Assignment
from .candidates import Candidates, mutual_nearest
from .costs import LinkTable, geometric_cost, match_delta
from .element_graph import ElementGraph, build_graph, mean_edge_length
from .identical import vertex_pairs
from .ill_formed import backtrack, remove_ill_formed
from .types import FaceReason, IntArray, Matching, WeldedMesh

ROUNDS = 4
START_BELOW = 0.1  # geometric cost under which nearest nodes start out matched
GEOMETRIC_DECAY = 0.75  # each round trusts position less and adjacency more
SMALL_REGION = 0.08  # share of its component under which a matched region is undone
SMALL_REGION_DECAY = 0.5
NO_CHANGE = 1e-9  # a cost change this small is rounding, not an improvement


def match_meshes(before: WeldedMesh, after: WeldedMesh, pinned: IntArray) -> Matching:
    """Match vertices and faces by greedily lowering the mesh edit distance.

    `pinned` is the (P, 2) output of `identical_faces`. Those faces and their vertices
    start matched and stay matched.
    """
    scale = 1.0 / mean_edge_length(before, after)
    graphs = build_graph(before, scale), build_graph(after, scale)
    assignment = Assignment(graphs, _pinned_nodes(before, after, pinned))
    search = _GreedySearch(graphs, assignment)
    search.start_from_nearest()

    geometric_weight, small_region = 1.0, SMALL_REGION
    for _ in range(ROUNDS):
        search.improve(geometric_weight)
        remove_ill_formed(assignment, before.faces, after.faces)
        backtrack(assignment, small_region)
        geometric_weight *= GEOMETRIC_DECAY
        small_region *= SMALL_REGION_DECAY
    return _as_matching(graphs, assignment)


def _pinned_nodes(before: WeldedMesh, after: WeldedMesh, pinned: IntArray) -> IntArray:
    """(M, 2) node pairs for the pinned faces and the vertices they put on top of each other."""
    before_ids, after_ids = vertex_pairs(before, after, pinned)
    vertices = np.unique(np.stack([before_ids.ravel(), after_ids.ravel()], axis=1), axis=0)
    faces = pinned + np.array([len(before.vertices), len(after.vertices)])
    nodes = np.concatenate([vertices, faces]).astype(np.int64)
    if any(len(np.unique(side)) != len(side) for side in nodes.T):
        raise ValueError("pinned faces and their vertices must be one-to-one")
    return nodes


class _GreedySearch:
    """Applies the change that lowers the cost most, until none does.

    The heap holds only each node's best change. The rest can't be next, and keeping them
    would mean millions of entries that go stale before they are reached.
    """

    def __init__(self, graphs: tuple[ElementGraph, ElementGraph], assignment: Assignment) -> None:
        self._assignment = assignment
        self._graphs = graphs
        self._before, self._after = LinkTable(graphs[0]), LinkTable(graphs[1])
        self._candidates = Candidates(graphs, assignment)
        self._weight = 1.0
        # (cost change, before node, after node, side of the node it is the best change for,
        # before version, after version). A node's version moves on when its prices change.
        self._heap: list[tuple[float, int, int, int, int, int]] = []
        self._versions = [0] * len(graphs[0].positions), [0] * len(graphs[1].positions)

    def start_from_nearest(self) -> None:
        for before_node, after_node in mutual_nearest(self._graphs, self._assignment):
            cost = geometric_cost(self._before, self._after, before_node, after_node)
            if cost < START_BELOW:
                self._assignment.match(before_node, after_node)

    def improve(self, geometric_weight: float) -> None:
        """Greedy step: always the best change next, lowest indices first on a tie."""
        self._weight = geometric_weight
        for side in (0, 1):
            for node in self._assignment.free[side]:
                self._offer_best_change(side, node)
        while self._heap:
            _, *nodes, side, before_version, after_version = heapq.heappop(self._heap)
            fresh = (
                self._versions[0][nodes[0]] == before_version,
                self._versions[1][nodes[1]] == after_version,
            )
            if all(fresh):
                self._apply(*nodes)
            elif fresh[side]:  # only the other node changed, so this one needs a new best
                self._offer_best_change(side, nodes[side])

    def _apply(self, before_node: int, after_node: int) -> None:
        """Match or unmatch the pair, then re-price both nodes and their neighbours."""
        if self._assignment.partner[0][before_node] == after_node:
            self._assignment.unmatch(before_node)
        else:
            self._assignment.match(before_node, after_node)
        affected = (
            [before_node, *self._before.links(before_node)],
            [after_node, *self._after.links(after_node)],
        )
        for versions, nodes in zip(self._versions, affected, strict=True):
            for node in nodes:
                versions[node] += 1
        for side, nodes in enumerate(affected):
            for node in nodes:
                if not self._assignment.pinned[side][node]:
                    self._offer_best_change(side, node)

    def _offer_best_change(self, side: int, node: int) -> None:
        """Put the change to this node that lowers the cost most on the heap, if any does."""
        partner = self._assignment.partner[side][node]
        if partner >= 0:
            options, sign = [partner], -1.0
        else:
            taken = self._assignment.partner[1 - side]
            options = [other for other in self._candidates.of(side, node) if taken[other] < 0]
            sign = 1.0
        to_after = self._assignment.partner[0]
        best = (-NO_CHANGE, -1, -1)
        for other in options:
            pair = (node, other) if side == 0 else (other, node)
            change = sign * match_delta(self._before, self._after, to_after, *pair, self._weight)
            best = min(best, (change, *pair))
        if best[1] >= 0:
            versions = self._versions[0][best[1]], self._versions[1][best[2]]
            heapq.heappush(self._heap, (*best, side, *versions))


def _as_matching(graphs: tuple[ElementGraph, ElementGraph], assignment: Assignment) -> Matching:
    before, after = graphs
    to_after = np.array(assignment.partner[0], dtype=np.int64)
    to_before = np.array(assignment.partner[1], dtype=np.int64)
    face_to_after = _face_indices(to_after[before.vertex_count :], after.vertex_count)
    face_to_before = _face_indices(to_before[after.vertex_count :], before.vertex_count)
    return Matching(
        vertex_to_after=to_after[: before.vertex_count],
        face_to_after=face_to_after,
        before_reason=_reasons(before, after, face_to_after),
        after_reason=_reasons(after, before, face_to_before),
    )


def _face_indices(nodes: IntArray, vertex_count: int) -> IntArray:
    return np.where(nodes >= 0, nodes - vertex_count, -1)


def _reasons(graph: ElementGraph, other: ElementGraph, face_to_other: IntArray) -> IntArray:
    """Why each face counts as edited, if it does: see FaceReason."""
    face, neighbour = graph.face_links()
    other_face, other_neighbour = other.face_links()
    partner, neighbour_partner = face_to_other[face], face_to_other[neighbour]
    kept = np.isin(
        partner * other.face_count + neighbour_partner,
        other_face * other.face_count + other_neighbour,
    )
    kept &= (partner >= 0) & (neighbour_partner >= 0)
    differs = np.bincount(face[~kept], minlength=graph.face_count) > 0
    count = np.bincount(face, minlength=graph.face_count)
    other_count = np.bincount(other_face, minlength=other.face_count)
    differs |= count != other_count[face_to_other]
    reasons = np.where(differs, FaceReason.ADJACENCY, FaceReason.MATCHED)
    return np.where(face_to_other < 0, FaceReason.UNMATCHED, reasons).astype(np.int64)
