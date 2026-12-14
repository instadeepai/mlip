# Copyright 2020 DeepMind Technologies Limited.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

# https://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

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
"""Implementations in this file adapted from `jraph.utils`."""

import dataclasses
import logging
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

from mlip.graph.edge_ordering import EdgeOrdering
from mlip.graph.graph import Graph, GraphEdges

logger = logging.getLogger("mlip")


def batch_graphs(graphs: list[Graph], jittable: bool = False) -> Graph:
    """Returns batched graph given a list of graphs.

    Adapted from `jraph.utils.batch_np`.

    Args:
        graphs: The list of graphs to batch.

    Returns:
        The batched graph.
    """
    np_ = jnp if jittable else np

    offsets = np_.cumsum(np_.array([0] + [np_.sum(g.n_node) for g in graphs[:-1]]))

    def _map_concat(nests):
        def _concat(*args):
            return np_.concatenate(args)

        return jax.tree.map(_concat, *nests)

    def _has_long_range_interactions(graphs: list[Graph]) -> bool:
        """Check if all graphs have long range interactions or none of them do."""

        def graph_has_long_range(g: Graph) -> bool:
            return (
                g.n_edge_long_range is not None
                and g.senders_long_range is not None
                and g.receivers_long_range is not None
                and g.edges_long_range is not None
            )

        if all(graph_has_long_range(g) for g in graphs):
            return True
        if all(not graph_has_long_range(g) for g in graphs):
            return False
        raise ValueError("All or none of the graphs must have long range interactions.")

    if _has_long_range_interactions(graphs):
        concat_n_edge_long_range = np_.concatenate([
            g.n_edge_long_range for g in graphs
        ])
        concat_senders_long_range = np_.concatenate([
            g.senders_long_range + o for g, o in zip(graphs, offsets)
        ])
        concat_receivers_long_range = np_.concatenate([
            g.receivers_long_range + o for g, o in zip(graphs, offsets)
        ])
        concat_edges_long_range = _map_concat([g.edges_long_range for g in graphs])
    else:
        concat_n_edge_long_range = None
        concat_senders_long_range = None
        concat_receivers_long_range = None
        concat_edges_long_range = None

    # Assign joint graph ordering flag.
    if all(g.ordering == EdgeOrdering.SENDER for g in graphs):
        ordering = EdgeOrdering.SENDER
    elif all(g.ordering == EdgeOrdering.RECEIVER for g in graphs):
        ordering = EdgeOrdering.RECEIVER
    else:
        ordering = EdgeOrdering.NONE

    return graphs[0].replace(
        n_node=np_.concatenate([g.n_node for g in graphs]),
        n_edge=np_.concatenate([g.n_edge for g in graphs]),
        nodes=_map_concat([g.nodes for g in graphs]),
        edges=_map_concat([g.edges for g in graphs]),
        globals=_map_concat([g.globals for g in graphs]),
        senders=np_.concatenate([g.senders + o for g, o in zip(graphs, offsets)]),
        receivers=np_.concatenate([g.receivers + o for g, o in zip(graphs, offsets)]),
        senders_long_range=concat_senders_long_range,
        receivers_long_range=concat_receivers_long_range,
        n_edge_long_range=concat_n_edge_long_range,
        edges_long_range=concat_edges_long_range,
        ordering=ordering,
    )


def pad_with_graphs(
    graph: Graph,
    n_node: int,
    n_edge: int,
    n_graph: int,
    n_edge_long_range: int | None = None,
) -> Graph:
    """Pads a graph to size by adding computation preserving graphs.

    Adapted from `jraph.utils.pad_with_graphs`.

    The graph is padded by first adding a padding graph which contains the
    padding nodes and edges, and then empty graphs without nodes or edges.

    The empty graphs and the padding graph do not interfere with the MLIP
    calculations on the original graph, and so are computation preserving.

    The padding graph requires at least one node and one graph.

    This function does not support `jax.jit`, because the shape of the output
    is data-dependent.

    Args:
      graph: `Graph` object to be padded with padding graph and empty graphs.
      n_node: The number of nodes in the padded graph.
      n_edge: The number of edges in the padded graph.
      n_graph: The number of graphs in the padded graph. Two is the lowest possible
               value, because we always have at least one graph in the original
               graph, and we need one padding graph for the padding.
      n_edge_long_range: The number of long range edges in the padded graph.
                If None, long range interactions are not padded.
    Raises:
      ValueError: If the passed `n_graph` is smaller than 2.
      RuntimeError: If the given graph is too large for the given padding.

    Returns:
      The padded graph.
    """
    if n_graph < 2:
        raise ValueError(
            f"n_graph is {n_graph}, which is smaller than minimum value of 2."
        )

    graph = jax.device_get(graph)

    pad_n_node = int(n_node - np.sum(graph.n_node))
    pad_n_edge = int(n_edge - np.sum(graph.n_edge))
    pad_n_graph = int(n_graph - graph.num_graphs)
    if pad_n_node <= 0 or pad_n_edge < 0 or pad_n_graph <= 0:
        raise RuntimeError(
            "Given graph is too large for the given padding. Difference: "
            f"n_node {pad_n_node}, n_edge {pad_n_edge}, n_graph {pad_n_graph}."
        )
    if n_edge_long_range is not None:
        pad_n_edge_long_range = int(n_edge_long_range - np.sum(graph.n_edge_long_range))

        if pad_n_edge_long_range < 0:
            raise RuntimeError(
                "Given graph is too large for the given padding. Difference: "
                f"n_edge_long_range {pad_n_edge_long_range}."
            )

    pad_n_empty_graph = pad_n_graph - 1

    def tree_nodes_pad(leaf):
        return np.zeros((pad_n_node,) + leaf.shape[1:], dtype=leaf.dtype)

    def tree_edges_pad(leaf):
        return np.zeros((pad_n_edge,) + leaf.shape[1:], dtype=leaf.dtype)

    def tree_globs_pad(leaf):
        return np.zeros((pad_n_graph,) + leaf.shape[1:], dtype=leaf.dtype)

    if n_edge_long_range is not None:
        n_edge_long_range_padded = np.concatenate([
            np.array([pad_n_edge_long_range], dtype=np.int32),
            np.zeros(pad_n_empty_graph, dtype=np.int32),
        ])
        senders_long_range_padded = np.zeros(pad_n_edge_long_range, dtype=np.int32)
        receivers_long_range_padded = np.zeros(pad_n_edge_long_range, dtype=np.int32)

        def tree_long_range_edges_pad(leaf):
            return np.zeros((pad_n_edge_long_range,) + leaf.shape[1:], dtype=leaf.dtype)

        edges_long_range_padded = jax.tree.map(
            tree_long_range_edges_pad, graph.edges_long_range
        )
    else:
        n_edge_long_range_padded = None
        senders_long_range_padded = None
        receivers_long_range_padded = None
        edges_long_range_padded = None

    padding_graph = Graph(
        n_node=np.concatenate([
            np.array([pad_n_node], dtype=np.int32),
            np.zeros(pad_n_empty_graph, dtype=np.int32),
        ]),
        n_edge=np.concatenate([
            np.array([pad_n_edge], dtype=np.int32),
            np.zeros(pad_n_empty_graph, dtype=np.int32),
        ]),
        nodes=jax.tree.map(tree_nodes_pad, graph.nodes),
        edges=jax.tree.map(tree_edges_pad, graph.edges),
        globals=jax.tree.map(tree_globs_pad, graph.globals),
        senders=np.zeros(pad_n_edge, dtype=np.int32),
        receivers=np.zeros(pad_n_edge, dtype=np.int32),
        n_edge_long_range=n_edge_long_range_padded,
        senders_long_range=senders_long_range_padded,
        receivers_long_range=receivers_long_range_padded,
        edges_long_range=edges_long_range_padded,
        ordering=graph.ordering,
    )
    return batch_graphs([graph, padding_graph])


def count_graphs_with_external_charge_forces(graphs: list[Graph]) -> int:
    """Return how many of `graphs` carry `external_charge_forces`."""
    # `getattr`: graphs with non-`GraphGlobals` globals carry no external charges.
    return sum(
        getattr(g.globals, "external_charge_forces", None) is not None for g in graphs
    )


def warn_about_missing_external_charge_forces(
    num_with_forces: int, num_graphs: int
) -> None:
    """Warn how many graphs carry no `external_charge_forces` when some do, since
    padding gives those NaN forces."""
    if 0 < num_with_forces < num_graphs:
        logger.warning(
            "%d of %d graphs carry no external_charge_forces; their external "
            "charges get NaN forces.",
            num_graphs - num_with_forces,
            num_graphs,
        )


def pad_external_charges(
    graphs: list[Graph],
    num_charges: int | None = None,
    has_forces: bool | None = None,
) -> list[Graph]:
    """Pad the external point charges of every graph to a common count.

    External charges live in the per-graph globals `external_charges` `[1, M]`
    and `external_charge_positions` `[1, M, 3]`, and batching concatenates
    globals, so every graph of a dataset must share `M`. Shorter or missing sets
    are filled with zero charges at the origin, which contribute nothing to the
    applied potential. The optional `external_charge_forces` `[1, M, 3]` are
    zero-padded alongside; when any graph carries them, graphs lacking them get
    NaN forces on their charges, the sentinel loss functions mask, and a warning
    says how many.

    Args:
        graphs: Unbatched graphs, some of which may carry external charges.
        num_charges: The count to pad to. If `None` (default), pad to the largest
            count among `graphs`. If given, every graph is padded to it, including
            graphs without external charges, so a caller can keep shapes fixed
            across calls (e.g. a capacity in a simulation).
        has_forces: Whether the graphs get `external_charge_forces` (and
            `num_charges`). If `None` (default), they do when any graph of `graphs`
            carries forces, and a warning counts those that do not. A caller that
            pads a dataset a few graphs at a time decides it across the dataset and
            passes it, so every graph gets the same fields; no warning is then
            given, the caller having given its own.

    Returns:
        The graphs with a common external-charge count, or the input list
        unchanged when no graph carries external charges and `num_charges` is
        `None`.

    Raises:
        ValueError: If a graph carries more than `num_charges` external charges.
    """
    # `getattr`: graphs with non-`GraphGlobals` globals carry no external charges.
    counts = [
        charges.shape[-1]
        for g in graphs
        if (charges := getattr(g.globals, "external_charges", None)) is not None
    ]
    if num_charges is None:
        if not counts:
            return graphs
        num_charges = max(counts)
    elif counts and max(counts) > num_charges:
        raise ValueError(
            f"A graph carries {max(counts)} external charges, more than "
            f"num_charges={num_charges}."
        )

    if has_forces is None:
        num_with_forces = count_graphs_with_external_charge_forces(graphs)
        warn_about_missing_external_charge_forces(num_with_forces, len(graphs))
        has_forces = num_with_forces > 0

    def _pad(graph: Graph) -> Graph:
        charges = graph.globals.external_charges
        positions = graph.globals.external_charge_positions
        forces = graph.globals.external_charge_forces
        if charges is None:
            charges = np.zeros((1, 0))
            positions = np.zeros((1, 0, 3))
        if forces is None and has_forces:
            forces = np.full(positions.shape, np.nan)
        pad = num_charges - charges.shape[-1]
        pad_vectors = ((0, 0), (0, pad), (0, 0))

        if has_forces and "num_charges" not in graph.globals.features:
            # num_charges used to mask out padding positions
            # in case of computing an external forces loss. Padded graphs (e.g.
            # merged datasets) keep theirs: their charges include padding.
            graph = graph.update_global_features(
                num_charges=np.asarray([charges.shape[-1]])
            )

        return graph.replace_globals(
            external_charges=np.pad(charges, ((0, 0), (0, pad))),
            external_charge_positions=np.pad(positions, pad_vectors),
            external_charge_forces=None
            if not has_forces
            else np.pad(forces, pad_vectors),
        )

    return [_pad(g) for g in graphs]


# Fill factories for optional Graph fields that need a uniform pytree structure
# across mixed datasets. NaN is used as a sentinel for missing values.
_GLOBAL_PAD_FACTORIES: dict[str, Callable[[Graph], np.ndarray]] = {
    "energy": lambda g: np.full_like(g.globals.weight, np.nan),
    "stress": lambda g: np.full((*g.globals.weight.shape, 3, 3), np.nan),
    "pressure": lambda g: np.full_like(g.globals.weight, np.nan),
    "charge": lambda g: np.full_like(g.globals.weight, np.nan),
    "dipole_moment": lambda g: np.full((*g.globals.weight.shape, 3), np.nan),
    "spin_multiplicity": lambda g: np.full_like(g.globals.weight, np.nan),
}

_NODE_PAD_FACTORIES: dict[str, Callable[[Graph], np.ndarray]] = {
    "forces": lambda g: np.full_like(g.nodes.positions, np.nan),
    "partial_charges": lambda g: np.full(g.nodes.positions.shape[:1], np.nan),
}

_EDGE_PAD_FACTORIES: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "shifts": lambda senders: np.zeros((senders.shape[0], 3)),
}


def homogenize_graph_fields(graphs: list[Graph]) -> list[Graph]:
    """Fill supported missing fields so graphs from heterogeneous datasets
    share the same pytree structure.

    NaN is used as a sentinel for graph/node features so loss functions can detect and
    mask samples whose dataset did not provide the field. Edge shifts are zero-filled
    for both short-range and long-range edges.

    Args:
        graphs: List of graphs that may have heterogeneous optional fields.

    Returns:
        A new list of graphs with uniform pytree structure.
    """
    if not graphs:
        return graphs

    present_globals: set[str] = set()
    present_nodes: set[str] = set()
    present_edges: set[str] = set()
    present_edges_long_range: set[str] = set()
    for g in graphs:
        for f in _GLOBAL_PAD_FACTORIES:
            if getattr(g.globals, f) is not None:
                present_globals.add(f)
        for f in _NODE_PAD_FACTORIES:
            if getattr(g.nodes, f) is not None:
                present_nodes.add(f)
        for f in _EDGE_PAD_FACTORIES:
            if getattr(g.edges, f) is not None:
                present_edges.add(f)
            if g.edges_long_range is not None and (
                getattr(g.edges_long_range, f) is not None
            ):
                present_edges_long_range.add(f)

    def _edge_updates(
        edges: GraphEdges, senders: np.ndarray, present: set[str]
    ) -> dict[str, np.ndarray]:
        return {
            f: _EDGE_PAD_FACTORIES[f](senders)
            for f in present
            if getattr(edges, f) is None
        }

    def _fill(graph: Graph) -> Graph:
        global_updates = {
            f: _GLOBAL_PAD_FACTORIES[f](graph)
            for f in present_globals
            if getattr(graph.globals, f) is None
        }
        node_updates = {
            f: _NODE_PAD_FACTORIES[f](graph)
            for f in present_nodes
            if getattr(graph.nodes, f) is None
        }
        edge_updates = _edge_updates(graph.edges, graph.senders, present_edges)
        if global_updates:
            graph = graph.replace_globals(**global_updates)
        if node_updates:
            graph = graph.replace_nodes(**node_updates)
        if edge_updates:
            graph = graph.replace_edges(**edge_updates)
        if graph.edges_long_range is not None:
            long_range_updates = _edge_updates(
                graph.edges_long_range,
                graph.senders_long_range,
                present_edges_long_range,
            )
            if long_range_updates:
                graph = graph.replace(
                    edges_long_range=graph.edges_long_range.replace(
                        **long_range_updates
                    )
                )
        return graph

    return [_fill(g) for g in graphs]


def _field_signature(graph: Graph) -> frozenset[str]:
    """Per-graph signature of non-None optional fields across graph components.

    Includes `features.*` dict keys so e.g. two graphs with
    `nodes.features={"x": ...}` vs `nodes.features={}` are flagged as
    incompatible. `edges_long_range` is covered too, and is skipped when absent
    so graphs built without a long-range cutoff keep their previous signature.
    """
    present: set[str] = set()
    for comp_name in ("nodes", "edges", "globals", "edges_long_range"):
        comp = getattr(graph, comp_name)
        if comp is None:
            continue
        for f in dataclasses.fields(comp):
            val = getattr(comp, f.name)
            if f.name == "features":
                present.update(f"{comp_name}.features.{k}" for k in (val or {}))
            elif val is not None:
                present.add(f"{comp_name}.{f.name}")
    return frozenset(present)


def validate_batch_compatible(graphs: list[Graph], homogenize: bool = False) -> None:
    """Raise if graphs have heterogeneous optional-field presence.

    This is the condition that `homogenize_graph_fields` should fix. Surfacing
    it here with a clear message avoids the cryptic `jax.tree.map` structure
    mismatch that `batch_graphs()` would otherwise produce later.

    Args:
        graphs: Prepared list of graphs pre-batching.
        homogenize: Whether `homogenize_graph_fields` has been run. If True,
            a failure suggests an edge case not currently caught there.
    """
    if len(graphs) < 2:
        return

    if not homogenize:
        message = (
            "Pass `homogenize=True` to GraphDataset so missing fields are "
            "NaN-padded before batching, or fix the upstream data pipeline "
            "so all graphs share the same optional fields."
        )
    else:
        message = (
            "As `homogenize=True`, this suggests that there is an edge case not "
            "currently caught by `homogenize_graph_fields` which requires fixing."
        )

    ref = _field_signature(graphs[0])
    for g in graphs[1:]:
        this = _field_signature(g)
        if this != ref:
            diff = sorted(ref.symmetric_difference(this))
            raise ValueError(
                "Cannot batch graphs with heterogeneous optional fields: "
                f"{diff} are present on some graphs but not others. {message}"
            )
