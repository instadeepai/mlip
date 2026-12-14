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

from types import ModuleType
from typing import TypeAlias

import jax.numpy as jnp
import numpy as np
from e3j.utils import options

# Ordering of graph edges: SENDER | RECEIVER | NONE
EdgeOrdering: TypeAlias = options.GraphOrdering

# Default = SENDER required for e3j fused CUDA / Mosaic TPU convolution kernels.
# Note: SENDER makes symmetry assumptions on the graph (edge ij = ji) and edge features
# (ylm[ij] = (-1)**l ylm[ji] and s[ij] = s[ji] for scalars) that RECEIVER does not.
# Note: other backends (e.g. OpenEquivariance) may be faster end-to-end with RECEIVER.
DEFAULT_EDGE_ORDERING = EdgeOrdering.SENDER


def interleaved_edge_permutation(
    senders: np.ndarray | jnp.ndarray,
    receivers: np.ndarray | jnp.ndarray,
    n_node: np.ndarray | jnp.ndarray,
    n_edge: np.ndarray | jnp.ndarray,
    xp: ModuleType = np,
) -> np.ndarray | jnp.ndarray:
    """Permutation putting each graph's edges in interleaved ("diagonal") order.

    Used for long-range edges, which are only gathered and scattered, never fed to
    the e3j kernels that need :data:`DEFAULT_EDGE_ORDERING`. Within a graph of `n`
    nodes, edges are grouped by offset `(receiver - sender) mod n`, then by sender.
    In an all-pairs graph, offset group `k` lists senders `0..n-1` and receivers
    `k..n-1, 0..k-1`, so neighbouring edges never share a sender or a receiver.
    Sorted senders or receivers would instead make the GPU thread groups that
    process neighbouring edges add their gradients into the same node row at once,
    which serialises the scatters of the force computation (backward pass).

    For example, the all-pairs edges of a 4-node graph, ordered by sender::

        sender:    0 0 0 1 1 1 2 2 2 3 3 3
        receiver:  1 2 3 0 2 3 0 1 3 0 1 2

    become, in interleaved order::

        offset:    1 1 1 1 2 2 2 2 3 3 3 3
        sender:    0 1 2 3 0 1 2 3 0 1 2 3
        receiver:  1 2 3 0 2 3 0 1 3 0 1 2

    Edges stay grouped by graph (positionally, following `n_edge`), and edges with
    an out-of-range index (JAX-MD's neighbour list padding) go last in their graph.

    Args:
        senders: Sender indices, shape `[num_edges]`, offset per graph as in a
            batched graph.
        receivers: Receiver indices, shape `[num_edges]`.
        n_node: Number of nodes per graph, shape `[num_graphs]`.
        n_edge: Number of edges per graph, shape `[num_graphs]`, summing to
            `num_edges`.
        xp: Array module, `numpy` (graph construction) or `jax.numpy` (on device,
            jittable).

    Returns:
        Integer permutation of shape `[num_edges]` to index every edge array with.
    """
    num_edges = senders.shape[0]
    graph_index = xp.arange(n_node.shape[0])
    if xp is np:
        graph_ids = np.repeat(graph_index, n_edge)
    else:
        graph_ids = jnp.repeat(graph_index, n_edge, total_repeat_length=num_edges)
    node_offsets = (xp.cumsum(n_node) - n_node)[graph_ids]
    graph_sizes = n_node[graph_ids]
    local_senders = senders - node_offsets
    local_receivers = receivers - node_offsets
    out_of_range = (local_senders >= graph_sizes) | (local_receivers >= graph_sizes)
    offset_group = (local_receivers - local_senders) % xp.maximum(graph_sizes, 1)
    # Edges are grouped by graph, then real edges before the padded ones, then by
    # offset group, then by sender.
    return xp.lexsort((local_senders, offset_group, out_of_range, graph_ids))
