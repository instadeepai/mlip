# Copyright 2025 InstaDeep Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for the Coulomb electrostatic energy head.

The general `standard_energy_computation_head` and the `get_energy_head`
mode-dispatch tests live in `tests/models/predictors/test_energy_heads.py`; this
file holds the Coulomb head test, which relies on the electrostatics fixtures
from this folder's `conftest.py`.
"""

from unittest.mock import MagicMock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from mlip.graph import GraphEdges
from mlip.graph.batching_helpers import batch_graphs, pad_with_graphs
from mlip.models.predictors.energy_heads import coulomb_energy_computation_head


def test_coulomb_energy_computation_head_runs_on_graph(setup_system):
    _, graph = setup_system
    rng = jax.random.PRNGKey(0)
    # add random partial charges to the graph, add random long range senders and
    # receivers
    graph = graph.update_node_features(
        partial_charges=jax.random.randint(rng, (graph.n_node[0],), -3, 3)
    )
    graph = graph.replace(
        senders_long_range=jax.random.randint(
            rng, (graph.n_edge[0],), 0, graph.n_node[0]
        ),
        receivers_long_range=jax.random.randint(
            rng, (graph.n_edge[0],), 0, graph.n_node[0]
        ),
        n_edge_long_range=jnp.array([graph.n_edge[0]]),
        edges_long_range=GraphEdges(
            shifts=jnp.zeros((int(graph.n_edge[0]), 3)),
            displ_fun=None,
        ),
    )
    graph = graph.update_node_features(energy=graph.globals.energy)

    result = coulomb_energy_computation_head(graph)
    assert result.shape == (1,)


@pytest.mark.parametrize(
    "node_energies,partial_charges,distance,edge_scale,expected",
    [
        ([0.0, 0.0], [1.0, -1.0], 4.0, None, -3.5936859),
        ([-1.0, -2.0], [1.0, -1.0], 4.0, None, -6.5936859),
        ([0.0, 0.0], [1.0, -1.0], 6.0, None, -2.399941),
        ([0.0, 0.0], [2.0, -1.0], 4.0, None, -7.1873717),
        # `edge_scale` scales the Coulomb pairs only, not the per-node energies.
        ([0.0, 0.0], [1.0, -1.0], 4.0, 0.5, -1.79684295),
        ([-1.0, -2.0], [1.0, -1.0], 4.0, 0.5, -4.79684295),
    ],
)
def test_coulomb_energy_computation_head(
    node_energies, partial_charges, distance, edge_scale, expected
):
    """Two point charges, each pair edge listed both ways (hence the 0.5 factor)."""
    graph = MagicMock()
    graph.nodes.features = {
        "energy": jnp.array(node_energies),
        "partial_charges": jnp.array(partial_charges),
    }
    graph.globals.features = {}
    graph.n_node = jnp.array([2])
    graph.senders_long_range = jnp.array([0, 1])
    graph.receivers_long_range = jnp.array([1, 0])
    graph.n_edge_long_range = jnp.array([2])
    graph.edges_long_range.features = (
        {} if edge_scale is None else {"edge_scale": jnp.full(2, edge_scale)}
    )
    graph.long_range_edge_vectors.return_value = jnp.array([
        [distance, 0.0, 0.0],
        [-distance, 0.0, 0.0],
    ])

    result = coulomb_energy_computation_head(graph)
    assert result.shape == (1,)
    assert jnp.allclose(result, jnp.array([expected]), atol=1e-6)


def _coulomb_batch(two_atom_lr_graph):
    """Three padded H2 graphs with long-range edges, partial charges and energies."""
    graphs = [two_atom_lr_graph(separation=s) for s in (2.0, 2.6, 3.4)]
    batched = batch_graphs(graphs)
    padded = pad_with_graphs(
        batched,
        n_node=int(sum(batched.n_node)) + 2,
        n_edge=int(sum(batched.n_edge)) + 2,
        n_graph=4,
        n_edge_long_range=int(sum(batched.n_edge_long_range)) + 5,
    )
    n_node = padded.nodes.positions.shape[0]
    rng = np.random.default_rng(5)
    return padded.update_node_features(
        partial_charges=jnp.asarray(rng.standard_normal(n_node), jnp.float32),
        energy=jnp.asarray(rng.standard_normal(n_node), jnp.float32),
    )


def test_coulomb_head_does_not_scatter_edges_into_graphs(two_atom_lr_graph):
    # Scattering every long-range edge straight into its graph's total puts all
    # O(N^2) updates of a graph on one address, which serialises on GPU. Edges
    # must go through their receiver nodes first.
    graph = _coulomb_batch(two_atom_lr_graph)
    n_edge_lr = graph.senders_long_range.shape[0]
    n_graph = graph.n_node.shape[0]
    assert len({n_edge_lr, graph.nodes.positions.shape[0], n_graph}) == 3

    jaxpr = jax.make_jaxpr(coulomb_energy_computation_head)(graph)
    edge_to_graph_scatters = [
        eqn
        for eqn in jaxpr.jaxpr.eqns
        if eqn.primitive.name == "scatter-add"
        and eqn.outvars[0].aval.shape[0] == n_graph
        and eqn.invars[2].aval.shape[0] == n_edge_lr
    ]
    assert not edge_to_graph_scatters


def test_coulomb_head_padded_matches_unpadded_and_deterministic(two_atom_lr_graph):
    graph = _coulomb_batch(two_atom_lr_graph)
    result = np.asarray(coulomb_energy_computation_head(graph))

    # Each real graph matches the head evaluated on that graph alone; padded long-
    # range edges stay in the padding graph.
    offsets = np.concatenate([[0], np.cumsum(np.asarray(graph.n_node))])
    for i in range(3):
        single = two_atom_lr_graph(separation=(2.0, 2.6, 3.4)[i])
        nodes = slice(offsets[i], offsets[i + 1])
        single = single.update_node_features(
            partial_charges=graph.nodes.features["partial_charges"][nodes],
            energy=graph.nodes.features["energy"][nodes],
        )
        assert_allclose(
            result[i], np.asarray(coulomb_energy_computation_head(single))[0], rtol=1e-5
        )

    # The deterministic path reduces edges to graphs directly (no atomics) and
    # must give the same energies on the real graphs.
    deterministic = np.asarray(
        coulomb_energy_computation_head(graph, deterministic=True)
    )
    assert_allclose(deterministic[:3], result[:3], rtol=1e-5, atol=1e-5)
