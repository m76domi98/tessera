"""Which nodes of the other mesh are worth considering as a node's match."""

from collections.abc import Iterator

import numpy as np
from scipy.spatial import cKDTree

from .assignment import Assignment
from .element_graph import ElementGraph
from .types import IntArray

NEAREST = 10

Graphs = tuple[ElementGraph, ElementGraph]


class Candidates:
    """A node's nearest nodes in the other mesh, and the surroundings of its neighbours' matches.

    The surroundings of a match are the nodes within two links of it and its nearest nodes.
    """

    def __init__(self, graphs: Graphs, assignment: Assignment) -> None:
        self._graphs = graphs
        self._assignment = assignment
        self._rows: tuple[dict[int, list[int]], dict[int, list[int]]] = ({}, {})
        self._around: tuple[dict[int, tuple], dict[int, tuple]] = ({}, {})
        self._across = tuple(
            _nearest(graphs[side], graphs[1 - side], assignment.free[side]) for side in (0, 1)
        )
        self._within = tuple(
            _nearest(graphs[side], graphs[side], self._reachable(side)) for side in (0, 1)
        )

    def of(self, side: int, node: int) -> set[int]:
        """Candidates of the same kind (vertex or face). May include nodes already matched."""
        is_face = node >= self._graphs[side].vertex_count
        found = set(self._across[side][node])
        partner = self._assignment.partner[side]
        for neighbour in self._links(side, node):
            match = partner[neighbour]
            if match >= 0:
                found.update(self._surroundings(1 - side, match)[is_face])
        return found

    def _surroundings(self, side: int, node: int) -> tuple[list[int], list[int]]:
        """Vertices and faces around a node, in its own mesh."""
        cached = self._around[side].get(node)
        if cached is None:
            nearby = {node, *self._links(side, node), *self._within[side][node]}
            for neighbour in self._links(side, node):
                nearby.update(self._links(side, neighbour))
            first_face = self._graphs[side].vertex_count
            vertices = [other for other in nearby if other < first_face]
            faces = [other for other in nearby if other >= first_face]
            cached = self._around[side][node] = (vertices, faces)
        return cached

    def _links(self, side: int, node: int) -> list[int]:
        row = self._rows[side].get(node)
        if row is None:
            graph = self._graphs[side]
            start, end = graph.neighbour_start[node : node + 2]
            row = self._rows[side][node] = graph.neighbours[start:end].tolist()
        return row

    def _reachable(self, side: int) -> IntArray:
        """Nodes that can turn up as a neighbour's match: free ones and pins next to free ones."""
        other = 1 - side
        graph, free = self._graphs[other], np.array(self._assignment.free[other], dtype=np.int64)
        is_free = np.zeros(len(graph.positions), dtype=bool)
        is_free[free] = True
        row = np.repeat(np.arange(len(graph.positions)), graph.valence)
        beside_free = np.unique(graph.neighbours[is_free[row]])
        matches = np.array(self._assignment.partner[other], dtype=np.int64)[beside_free]
        own_free = np.array(self._assignment.free[side], dtype=np.int64)
        return np.union1d(matches[matches >= 0], own_free)


def mutual_nearest(graphs: Graphs, assignment: Assignment) -> Iterator[tuple[int, int]]:
    """Free node pairs of the same kind that are each other's nearest free node."""
    before, after = graphs
    free = [np.array(nodes, dtype=np.int64) for nodes in assignment.free]
    for is_face in (False, True):
        first = free[0][(free[0] >= before.vertex_count) == is_face]
        second = free[1][(free[1] >= after.vertex_count) == is_face]
        if len(first) == 0 or len(second) == 0:
            continue
        to_second = cKDTree(after.positions[second]).query(before.positions[first])[1]
        to_first = cKDTree(before.positions[first]).query(after.positions[second])[1]
        mutual = to_first[to_second] == np.arange(len(first))
        yield from zip(first[mutual].tolist(), second[to_second[mutual]].tolist(), strict=True)


def _nearest(
    graph: ElementGraph, target: ElementGraph, nodes: list[int] | IntArray
) -> dict[int, list[int]]:
    """For each node, its nearest nodes of the same kind in the target mesh."""
    nodes = np.asarray(nodes, dtype=np.int64)
    found: dict[int, list[int]] = {}
    for is_face in (False, True):
        chosen = nodes[(nodes >= graph.vertex_count) == is_face]
        first = target.vertex_count if is_face else 0
        positions = target.positions[first : None if is_face else target.vertex_count]
        if len(chosen) == 0:
            continue
        nearest = np.arange(1, min(NEAREST, len(positions)) + 1)
        _, rows = cKDTree(positions).query(graph.positions[chosen], k=nearest)
        found.update(zip(chosen.tolist(), (rows + first).tolist(), strict=True))
    return found
