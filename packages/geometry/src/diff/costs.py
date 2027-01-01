"""The mesh edit distance: what a matching costs, and what one change to it costs.

A matching pays 1 for each unmatched node, a geometric cost for each matched pair, and an
adjacency cost for each pair of neighbours. Every neighbour pair counts once per mesh.
"""

from collections.abc import Sequence
from math import dist

import numpy as np

from .element_graph import ElementGraph
from .types import FloatArray, IntArray

UNMATCHED_NODE = 1.0


class LinkTable:
    """A graph as plain Python values, which a loop over single nodes reads much faster.

    `links(node)` maps each neighbour to (distance, share), where share is one over the sum
    of both valences. Rows are built on first use, so untouched parts of a mesh cost nothing.
    """

    def __init__(self, graph: ElementGraph) -> None:
        self._graph = graph
        self._rows: list[dict[int, tuple[float, float]] | None] = [None] * len(graph.positions)
        self.positions: list[list[float]] = graph.positions.tolist()
        self.normals: list[list[float]] = graph.normals.tolist()

    def links(self, node: int) -> dict[int, tuple[float, float]]:
        row = self._rows[node]
        if row is None:
            row = self._rows[node] = self._build(node)
        return row

    def _build(self, node: int) -> dict[int, tuple[float, float]]:
        graph = self._graph
        start, end = graph.neighbour_start[node : node + 2].tolist()
        here, own_valence = self.positions[node], end - start
        neighbours = graph.neighbours[start:end].tolist()
        valences = graph.valence[neighbours].tolist()
        return {
            neighbour: (dist(here, self.positions[neighbour]), 1.0 / (own_valence + valence))
            for neighbour, valence in zip(neighbours, valences, strict=True)
        }


def geometric_cost(before: LinkTable, after: LinkTable, before_node: int, after_node: int) -> float:
    """Distance, squeezed into 0 to 1, plus how far apart the normals point (0 to 2)."""
    distance = dist(before.positions[before_node], after.positions[after_node])
    ax, ay, az = before.normals[before_node]
    bx, by, bz = after.normals[after_node]
    return distance / (distance + 1.0) + 1.0 - (ax * bx + ay * by + az * bz)


def match_delta(
    before: LinkTable,
    after: LinkTable,
    node_to_after: Sequence[int],
    before_node: int,
    after_node: int,
    geometric_weight: float,
) -> float:
    """Change in total cost from matching two nodes. Removing the match is the negative.

    `node_to_after` maps every before node to an after node, or -1. Only the neighbours'
    entries are read, so the answer is the same whether or not the two are matched already.
    """
    delta = geometric_weight * geometric_cost(before, after, before_node, after_node)
    delta -= 2.0 * UNMATCHED_NODE
    after_links = after.links(after_node)
    for neighbour, (distance, share) in before.links(before_node).items():
        partner = after_links.get(node_to_after[neighbour])
        if partner is not None:  # the neighbours' matches are neighbours too
            other_distance, other_share = partner
            total = distance + other_distance
            stretch = abs(distance - other_distance) / total if total > 0 else 0.0
            delta += (stretch - 1.0) * (share + other_share)
    return delta


def total_cost(
    before: ElementGraph,
    after: ElementGraph,
    node_to_after: IntArray,
    geometric_weight: float,
) -> float:
    """Unmatched, geometric and adjacency costs of a whole matching. Used by tests only."""
    node_to_after = np.asarray(node_to_after)
    matched = np.flatnonzero(node_to_after >= 0)
    partner = node_to_after[matched]
    node_to_before = np.full(len(after.positions), -1)
    node_to_before[partner] = matched
    unmatched = np.sum(node_to_after < 0) + np.sum(node_to_before < 0)

    distance = np.linalg.norm(before.positions[matched] - after.positions[partner], axis=1)
    facing = (before.normals[matched] * after.normals[partner]).sum(axis=1)
    geometric = (distance / (distance + 1.0) + 1.0 - facing).sum()

    adjacency = _adjacency_cost(before, after, node_to_after)
    adjacency += _adjacency_cost(after, before, node_to_before)
    return float(UNMATCHED_NODE * unmatched + geometric_weight * geometric + adjacency)


def _adjacency_cost(graph: ElementGraph, other: ElementGraph, to_other: IntArray) -> float:
    """Cost of one mesh's neighbour pairs: in full when mismatched, by stretch when matched."""
    row, neighbour, distance = _pairs(graph)
    other_row, other_neighbour, other_distance = _pairs(other)
    distance_of = dict(
        zip(
            zip(other_row.tolist(), other_neighbour.tolist(), strict=True),
            other_distance,
            strict=True,
        )
    )
    cost = 0.0
    for a, b, length in zip(row.tolist(), neighbour.tolist(), distance, strict=True):
        matches = sorted((int(to_other[a]), int(to_other[b])))
        other_length = distance_of.get(tuple(matches))
        stretch = 1.0
        if other_length is not None:
            total = length + other_length
            stretch = abs(length - other_length) / total if total > 0 else 0.0
        cost += stretch / (graph.valence[a] + graph.valence[b])
    return cost


def _pairs(graph: ElementGraph) -> tuple[IntArray, IntArray, FloatArray]:
    """Each neighbour pair once, lower node first, with its distance."""
    row = np.repeat(np.arange(len(graph.valence)), graph.valence)
    once = row < graph.neighbours
    row, neighbour = row[once], graph.neighbours[once]
    distance = np.linalg.norm(graph.positions[row] - graph.positions[neighbour], axis=1)
    return row, neighbour, distance
