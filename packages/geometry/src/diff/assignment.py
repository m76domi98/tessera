"""The matching while it is being worked on: who is paired with whom, and who may change."""

import numpy as np

from .element_graph import ElementGraph
from .types import IntArray


class Assignment:
    """One-to-one pairs of before and after nodes. Index 0 is "before", index 1 is "after".

    Mutable on purpose: the search makes tens of thousands of single changes to it.
    """

    def __init__(self, graphs: tuple[ElementGraph, ElementGraph], pinned: IntArray) -> None:
        sizes = [len(graph.positions) for graph in graphs]
        self.graphs = graphs
        self.partner: tuple[list[int], list[int]] = ([-1] * sizes[0], [-1] * sizes[1])
        self.pinned: tuple[list[bool], list[bool]] = ([False] * sizes[0], [False] * sizes[1])
        for before_node, after_node in pinned.tolist():
            self.match(before_node, after_node)
            self.pinned[0][before_node] = self.pinned[1][after_node] = True
        self.free: tuple[list[int], list[int]] = tuple(
            np.setdiff1d(np.arange(size), pinned[:, side]).tolist()
            for side, size in enumerate(sizes)
        )

    def match(self, before_node: int, after_node: int) -> None:
        self.partner[0][before_node] = after_node
        self.partner[1][after_node] = before_node

    def unmatch(self, before_node: int) -> None:
        """Undo a match. Does nothing if the node is unmatched or pinned."""
        after_node = self.partner[0][before_node]
        if after_node >= 0 and not self.pinned[0][before_node]:
            self.partner[0][before_node] = -1
            self.partner[1][after_node] = -1
