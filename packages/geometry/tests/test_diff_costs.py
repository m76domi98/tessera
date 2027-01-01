"""The mesh edit distance, and the shortcut for what one change to a matching costs."""

import numpy as np
import pytest

from diff.costs import LinkTable, match_delta, total_cost
from diff.element_graph import build_graph
from diff.weld import weld
from diff_meshes import box, bump_after, bump_before, corner_after, corner_before, grid_cube

CHANGES_PER_CASE = 60
WEIGHTS = (1.0, 0.75, 0.421875)
MESHES = {
    "bump": (bump_before, bump_after),
    "corner": (corner_before, corner_after),
    "grid": (lambda: grid_cube(2), lambda: grid_cube(2)),
}


def _jittered(triangles, rng):
    corners, index = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    corners = corners + rng.normal(scale=0.05, size=corners.shape)
    return corners[index].reshape(-1, 3, 3)


def _same_kind_partner(before, after, node, rng) -> int:
    if node < before.vertex_count:
        return int(rng.integers(after.vertex_count))
    return int(after.vertex_count + rng.integers(after.face_count))


def _random_matching(before, after, rng) -> np.ndarray:
    """Half of the nodes matched, mostly to the same index so neighbours often line up."""
    to_after = np.full(len(before.positions), -1, dtype=np.int64)
    for node in rng.permutation(len(to_after))[: len(to_after) // 2]:
        partner = _same_kind_partner(before, after, node, rng)
        if rng.random() < 0.7 and node < len(after.positions):
            is_vertex = node < before.vertex_count
            partner = int(node) if is_vertex == (node < after.vertex_count) else partner
        if partner not in to_after:
            to_after[node] = partner
    return to_after


@pytest.mark.parametrize("weight", WEIGHTS)
@pytest.mark.parametrize("name", MESHES)
def test_delta_equals_the_change_in_total_cost(name, weight):
    rng = np.random.default_rng(int(weight * 1000) + len(name))
    build_before, build_after = MESHES[name]
    before = build_graph(weld(_jittered(build_before(), rng)), 2.0)
    after = build_graph(weld(_jittered(build_after(), rng)), 2.0)
    to_after = _random_matching(before, after, rng)
    links = LinkTable(before), LinkTable(after)

    added = removed = 0
    while min(added, removed) < CHANGES_PER_CASE // 2:
        node = int(rng.integers(len(to_after)))
        old_cost = total_cost(before, after, to_after, weight)
        if to_after[node] >= 0:
            partner = int(to_after[node])
            expected = -match_delta(*links, to_after.tolist(), node, partner, weight)
            to_after[node] = -1
            removed += 1
        else:
            partner = _same_kind_partner(before, after, node, rng)
            if partner in to_after:
                continue
            expected = match_delta(*links, to_after.tolist(), node, partner, weight)
            to_after[node] = partner
            added += 1

        new_cost = total_cost(before, after, to_after, weight)
        assert new_cost - old_cost == pytest.approx(expected, abs=1e-9)


def test_empty_matching_costs_every_node_and_every_adjacency():
    graph = build_graph(weld(box()), 1.0)
    nothing = np.full(len(graph.positions), -1)
    row = np.repeat(np.arange(len(graph.positions)), graph.valence)
    shares = 1 / (graph.valence[row] + graph.valence[graph.neighbours])

    # `shares` lists each adjacency from both ends; the cost counts it once in each mesh.
    assert total_cost(graph, graph, nothing, 1.0) == pytest.approx(2 * 20 + shares.sum())


def test_mesh_matched_to_itself_costs_nothing():
    graph = build_graph(weld(box()), 1.0)

    assert total_cost(graph, graph, np.arange(20), 1.0) == pytest.approx(0.0, abs=1e-12)


def test_moved_and_turned_pair_costs_distance_and_angle_scaled_by_the_weight():
    before = build_graph(weld(box()[:1]), 1.0)
    # One triangle moved 3 along its own plane's normal: same facing, same neighbours.
    after = build_graph(weld(box()[:1] + np.array([0.0, 0.0, 3.0])), 1.0)

    cost = total_cost(before, after, np.arange(4), 0.5)

    assert cost == pytest.approx(4 * 0.5 * 3 / (3 + 1))
