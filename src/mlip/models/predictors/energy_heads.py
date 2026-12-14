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

import jax
from jax import Array

from mlip.graph import Graph
from mlip.models.electrostatics.electrostatic_utils import (
    compute_coulomb_long_range_interactions,
)
from mlip.utils.jax_utils import scatter_sum


def standard_energy_computation_head(
    graph: Graph, deterministic: bool = False
) -> Array:
    """Sums per-node 'energy' features in the graph and returns the total energy.

    Any per-graph electrostatic energy that a sub-network has deposited in the
    `"electrostatic_energy"` graph global (e.g. the polar Hartree term written
    by :class:`~mlip.models.electrostatics.polar.Polar`) is added
    on top of the summed per-node energies. Absent that global, this is a plain
    per-graph node-energy sum.

    Args:
        graph: The graph output by the MLIP network, containing node 'energy' features.
        deterministic: Whether to use a deterministic implementation of segment_sum.
            If True, ensures deterministic energy outputs at the cost of speed.

    Returns:
        Array of total energies, one for each graph in the batch.
    """
    graph_energies = scatter_sum(
        graph.nodes.features["energy"],
        num_elements_per_segment=graph.n_node,
        deterministic=deterministic,
    )
    return graph_energies + graph.globals.features.get("electrostatic_energy", 0.0)


def coulomb_energy_computation_head(graph: Graph, deterministic: bool = False) -> Array:
    """Sums per-node 'energy' features and adds a long-range Coulomb term.

    Args:
        graph: The graph output by the MLIP network, containing node 'energy' features.
        deterministic: Whether to use a deterministic implementation of segment_sum.
            If True, ensures deterministic energy outputs at the cost of speed.

    Returns:
        Array of total energies, one for each graph in the batch.
    """
    standard_energies = standard_energy_computation_head(graph, deterministic)
    long_range_interactions = compute_coulomb_long_range_interactions(graph)

    edge_scale = graph.edges_long_range.features.get("edge_scale")
    if edge_scale is not None:
        long_range_interactions = long_range_interactions * edge_scale

    # Sum the edges into their receivers before summing nodes into graphs: a direct
    # edge-to-graph scatter puts all O(N^2) updates of a graph on one address,
    # which serialises on GPU. The deterministic one-hot path has no atomics, and
    # its `[n_graph, n_edge]` one-hot is far smaller than a `[n_node, n_edge]` one.
    if deterministic:
        long_range_energies = scatter_sum(
            long_range_interactions,
            num_elements_per_segment=graph.n_edge_long_range,
            deterministic=True,
        )
    else:
        node_long_range_energies = jax.ops.segment_sum(
            long_range_interactions,
            graph.receivers_long_range,
            num_segments=graph.nodes.features["partial_charges"].shape[0],
        )
        long_range_energies = scatter_sum(
            node_long_range_energies, num_elements_per_segment=graph.n_node
        )
    # Edges are double-counted ((i,j) and (j,i)) so take 0.5 * sum
    return standard_energies + 0.5 * long_range_energies
