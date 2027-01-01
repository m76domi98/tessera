"""The mesh edit distance: what a matching costs, and what one change to it costs."""

from .element_graph import ElementGraph
from .types import IntArray


def match_delta(
    before: ElementGraph,
    after: ElementGraph,
    node_to_after: IntArray,
    before_node: int,
    after_node: int,
    geometric_weight: float,
) -> float:
    """Change in total cost from matching two unmatched nodes. Removing a match is the negative.

    `node_to_after` maps every before node to an after node, or -1.
    """
    raise NotImplementedError


def total_cost(
    before: ElementGraph,
    after: ElementGraph,
    node_to_after: IntArray,
    geometric_weight: float,
) -> float:
    """Unmatched, geometric and adjacency costs of a whole matching. Used by tests only."""
    raise NotImplementedError
