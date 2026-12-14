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

import dataclasses
from typing import Iterator

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from ase import Atoms

from mlip.data.chemical_system import ChemicalSystem
from mlip.graph import Graph, GraphEdges, GraphGlobals, GraphNodes
from mlip.graph.batching_helpers import batch_graphs, pad_with_graphs
from mlip.graph.edge_ordering import EdgeOrdering, interleaved_edge_permutation
from mlip.models.electrostatics.electrostatic_utils import (
    compute_coulomb_long_range_interactions,
)

WITH_SHIFTS_DISTANCE_CUTOFF = 0.11
WITH_SHIFTS_ALLOWED_ATOMIC_NUMBERS = [1]
WITH_SHIFTS_WEIGHT = 1.0
WITH_SHIFTS_LONG_RANGE_CUTOFF = 5.5


def _sort_edges_in_graph(graph: Graph) -> Graph:
    sorted_indices = jnp.lexsort(graph.edges.shifts.T)
    graph = graph.replace_edges(shifts=graph.edges.shifts[sorted_indices])
    # Re-sorting by shift breaks any sender/receiver ordering label.
    return graph.replace(
        senders=graph.senders[sorted_indices],
        receivers=graph.receivers[sorted_indices],
        ordering=None,
    )


def _batch_graphs_with_padding(graphs: Iterator[Graph]) -> Graph:
    batched_graph = batch_graphs(graphs)
    padded_batched_graph = pad_with_graphs(
        batched_graph,
        n_node=jnp.sum(batched_graph.n_node) + 1,
        n_edge=jnp.sum(batched_graph.n_edge) + 1,
        n_graph=batched_graph.num_graphs + 1,
    )
    return padded_batched_graph


@pytest.fixture
def atoms_with_shifts():
    z = 0.1
    atoms = Atoms(
        "H3",
        positions=[[0.05, 0.05, z], [4.95, 0.05, z], [0.05, 4.95, z]],
        pbc=True,
        cell=[5, 5, 5],
    )
    return atoms


@pytest.fixture
def graph_with_shifts(atoms_with_shifts):
    """Create a graph within a PBC box, with edges crossing boundaries.

        ----------
        | 2      |
        |        |
        | 0    1 |
        ----------

    Expected edges should be of length 0.1 when subtracting the lattice
    shift vectors.
    """
    positions = jnp.array(atoms_with_shifts.positions)
    cell = jnp.array(atoms_with_shifts.cell.array)[None, :]
    numbers = jnp.array(atoms_with_shifts.numbers)

    # Directed edges: 0->1, 1->0, 0->2, 2->0
    senders = jnp.array([0, 1, 0, 2])
    receivers = jnp.array([1, 0, 2, 0])
    shifts = jnp.array([[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0]])

    graph = Graph(
        nodes=GraphNodes(
            positions=positions,
            atomic_numbers=numbers,
        ),
        edges=GraphEdges(
            shifts=shifts,
            displ_fun=None,
        ),
        globals=GraphGlobals(
            cell=cell,
            weight=np.array([WITH_SHIFTS_WEIGHT]),
            energy=np.array([0.0]),
        ),
        receivers=receivers,
        senders=senders,
        n_edge=jnp.array([4]),
        n_node=jnp.array([3]),
    )
    return _sort_edges_in_graph(graph)


@pytest.fixture
def graph_with_displ_fun(graph_with_shifts):
    shifts = graph_with_shifts.edges.shifts

    def displ_fun(vectors_senders, vectors_receivers, cell):
        edge_vectors = vectors_receivers - vectors_senders + shifts @ cell
        return edge_vectors

    return graph_with_shifts.replace_edges(shifts=None, displ_fun=displ_fun)


@pytest.fixture
def padded_graph_with_shifts(graph_with_shifts):
    # Pad the graph_with_shifts to 3 graphs, 10 nodes, 10 edges
    padded_graph = pad_with_graphs(graph_with_shifts, n_node=10, n_edge=10, n_graph=3)
    return padded_graph


@pytest.fixture
def chemical_system_with_shifts(atoms_with_shifts):
    return ChemicalSystem(
        positions=atoms_with_shifts.positions,
        atomic_numbers=atoms_with_shifts.numbers,
        cell=np.array(atoms_with_shifts.cell),
        pbc=atoms_with_shifts.pbc,
        weight=WITH_SHIFTS_WEIGHT,
    )


def test_graph_init_from_chemical_system(
    chemical_system_with_shifts, graph_with_shifts
):
    graph_from_chemical_system = Graph.from_chemical_system(
        chemical_system_with_shifts,
        graph_cutoff_angstrom=WITH_SHIFTS_DISTANCE_CUTOFF,
    )
    graph_from_chemical_system = _sort_edges_in_graph(graph_from_chemical_system)
    # Assert both graphs have the same field values
    jax.tree.map(
        np.testing.assert_allclose, graph_from_chemical_system, graph_with_shifts
    )


def test_node_mask(graph_with_shifts, padded_graph_with_shifts):
    # Test usage on non-padded graph
    mask = graph_with_shifts.node_mask()
    assert mask.shape[0] == np.sum(graph_with_shifts.n_node)
    assert np.all(mask)

    # Test usage on padded graph
    mask = padded_graph_with_shifts.node_mask()
    assert mask.shape[0] == np.sum(padded_graph_with_shifts.n_node)
    # Assert that non-padding nodes are True, and padding nodes are False
    assert np.all(mask[: np.sum(graph_with_shifts.n_node)])
    assert not np.any(mask[np.sum(graph_with_shifts.n_node) :])

    # Test usage on padded batched graphs
    batched_graph = _batch_graphs_with_padding([graph_with_shifts, graph_with_shifts])
    mask = batched_graph.node_mask()
    assert mask.shape[0] == np.sum(batched_graph.n_node)
    assert np.all(mask[: np.sum(graph_with_shifts.n_node) * 2])
    assert not np.any(mask[np.sum(graph_with_shifts.n_node) * 2 :])


def test_padded_graph_mask(graph_with_shifts, padded_graph_with_shifts):
    # Test usage on non-padded graph
    mask = graph_with_shifts.graph_mask()
    assert mask.shape[0] == graph_with_shifts.num_graphs
    assert np.all(mask)

    # Test usage on padded graph
    mask = padded_graph_with_shifts.graph_mask()
    # Assert that non-padding graphs are True, and padding graphs are False
    assert np.all(mask[: graph_with_shifts.num_graphs])
    assert not np.any(mask[graph_with_shifts.num_graphs :])

    # Test usage on padded batched graphs
    batched_graph = _batch_graphs_with_padding([graph_with_shifts, graph_with_shifts])
    mask = batched_graph.graph_mask()
    assert mask.shape[0] == batched_graph.num_graphs
    assert np.all(mask[: graph_with_shifts.num_graphs * 2])
    assert not np.any(mask[graph_with_shifts.num_graphs * 2 :])


def test_graph_edge_vectors(
    graph_with_shifts: Graph,
    graph_with_displ_fun: Graph,
):
    expect = jnp.array([
        [0.0, -0.1, 0.0],
        [-0.1, 0.0, 0.0],
        [0.1, 0.0, 0.0],
        [0.0, 0.1, 0.0],
    ])
    result = graph_with_shifts.edge_vectors()
    assert jnp.allclose(expect, result)

    result = graph_with_displ_fun.edge_vectors()
    assert jnp.allclose(expect, result)


@pytest.fixture
def non_periodic_graph(setup_system) -> Graph:
    """A real molecule (no PBCs), built through the production pipeline."""
    _, graph = setup_system
    return graph


@pytest.mark.parametrize("use_np", [False, True])
def test_edge_vectors_identical_with_and_without_zero_shifts(
    non_periodic_graph: Graph, use_np: bool
):
    """Dropping the all-zero shifts array must be a numerical no-op.

    Bit-for-bit rather than `allclose`: the skipped arithmetic is a subtraction
    of exact zero, so any difference would be a dtype or sign-convention bug.
    """
    num_edges = non_periodic_graph.senders.shape[0]
    graph_with_zeros = non_periodic_graph.replace_edges(shifts=np.zeros((num_edges, 3)))

    without = np.asarray(non_periodic_graph.edge_vectors(use_np=use_np))
    with_zeros = np.asarray(graph_with_zeros.edge_vectors(use_np=use_np))

    assert without.dtype == with_zeros.dtype
    np.testing.assert_array_equal(without, with_zeros)


def test_batch_and_pad_non_periodic_graphs_without_shifts(non_periodic_graph: Graph):
    """`batch_graphs` / `pad_with_graphs` tolerate a fully absent shifts leaf."""
    assert non_periodic_graph.edges.shifts is None

    graphs = [non_periodic_graph, non_periodic_graph]
    num_edges = non_periodic_graph.senders.shape[0]
    num_nodes = non_periodic_graph.nodes.positions.shape[0]

    batched = batch_graphs(graphs)
    assert batched.edges.shifts is None
    assert list(batched.n_edge) == [num_edges, num_edges]

    padded = pad_with_graphs(
        batched,
        n_node=2 * num_nodes + 5,
        n_edge=2 * num_edges + 7,
        n_graph=4,
    )
    assert padded.edges.shifts is None
    assert padded.senders.shape[0] == 2 * num_edges + 7
    # Padding edges only touch the padding node, so the real prefix is untouched.
    np.testing.assert_array_equal(
        np.asarray(padded.edge_vectors())[: 2 * num_edges],
        np.asarray(batched.edge_vectors()),
    )


def test_replace_methods(graph_with_shifts: Graph):
    new_nodes = GraphNodes(
        positions=jnp.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]]),
        forces=np.array([[0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.1]]),
    )
    new_edges = GraphEdges(
        shifts=jnp.array([[0.1, 0.0], [0.0, 0.1]]),
    )
    new_globals = GraphGlobals(
        cell=jnp.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        energy=jnp.array([0.2]),
        stress=jnp.array([[0.2, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 0.2]]),
        weight=jnp.array([1.0]),
    )
    new_graph = graph_with_shifts.replace_nodes(**dataclasses.asdict(new_nodes))
    new_graph = new_graph.replace_edges(**dataclasses.asdict(new_edges))
    new_graph = new_graph.replace_globals(**dataclasses.asdict(new_globals))
    jax.tree.map(np.testing.assert_allclose, new_graph.nodes, new_nodes)
    jax.tree.map(np.testing.assert_allclose, new_graph.edges, new_edges)
    jax.tree.map(np.testing.assert_allclose, new_graph.globals, new_globals)


def test_update_feature_methods(graph_with_shifts: Graph):
    feature_init_test = {"feat_1": 7, "feat_2": 11}
    feature_update = {"feat_2": 9, "feat_3": 13}
    feature_final = {"feat_1": 7, "feat_2": 9, "feat_3": 13}
    # manually add the features to the graph:
    graph_with_shifts = graph_with_shifts.replace_nodes(features=feature_init_test)
    graph_with_shifts = graph_with_shifts.replace_edges(features=feature_init_test)
    graph_with_shifts = graph_with_shifts.replace_globals(features=feature_init_test)

    new_graph = graph_with_shifts.update_node_features(**feature_update)
    new_graph = new_graph.update_edge_features(**feature_update)
    new_graph = new_graph.update_global_features(**feature_update)

    assert new_graph.nodes.features == feature_final
    assert new_graph.edges.features == feature_final
    assert new_graph.globals.features == feature_final


def test_graph_to_prediction(graph_with_shifts: Graph):
    dummy_energy = jnp.array([0.0])
    dummy_stress = jnp.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    dummy_pressure = jnp.array([0.0])
    dummy_forces = jnp.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    graph_with_shifts = graph_with_shifts.replace_globals(
        energy=dummy_energy, stress=dummy_stress, pressure=dummy_pressure
    )
    graph_with_shifts = graph_with_shifts.replace_nodes(forces=dummy_forces)
    prediction = graph_with_shifts.to_prediction()
    assert np.allclose(prediction.energy, dummy_energy)
    assert np.allclose(prediction.forces, dummy_forces)
    assert np.allclose(prediction.stress, dummy_stress)
    assert np.allclose(prediction.pressure, dummy_pressure)


def test_graph_edges_long_range_default():
    """An unspecified edges_long_range defaults to None."""
    graph = Graph(
        nodes=GraphNodes(
            positions=jnp.zeros((1, 3)),
            atomic_numbers=jnp.array([1]),
        ),
        edges=GraphEdges(shifts=jnp.zeros((0, 3)), displ_fun=None),
        globals=GraphGlobals(
            cell=jnp.zeros((1, 3, 3)),
            weight=jnp.array([1.0]),
            energy=jnp.array([0.0]),
        ),
        senders=jnp.zeros(0, dtype=jnp.int32),
        receivers=jnp.zeros(0, dtype=jnp.int32),
        n_edge=jnp.array([0]),
        n_node=jnp.array([1]),
    )

    assert graph.edges_long_range is None


@pytest.fixture
def graph_with_long_range_shifts(graph_with_shifts: Graph) -> Graph:
    """Reuse `graph_with_shifts` and attach long-range neighbours with PBC shifts.

    Long-range neighbours mirror the short-range ones for simplicity:
    same senders, receivers, and shift vectors as the short-range edges.
    The shifts are taken directly from the already-sorted edges so that
    senders[i] / receivers[i] / shifts[i] remain consistently aligned.
    """
    return graph_with_shifts.replace(
        senders_long_range=graph_with_shifts.senders,
        receivers_long_range=graph_with_shifts.receivers,
        n_edge_long_range=graph_with_shifts.n_edge,
        edges_long_range=GraphEdges(
            shifts=graph_with_shifts.edges.shifts, displ_fun=None
        ),
    )


def test_graph_long_range_edge_vectors(graph_with_long_range_shifts: Graph):
    """long_range_edge_vectors mirrors edge_vectors using edges_long_range.shifts."""
    # Same expected vectors as test_graph_edge_vectors — the long-range
    # neighbours are identical to the short-range ones in this fixture.
    expect = jnp.array([
        [0.0, -0.1, 0.0],
        [-0.1, 0.0, 0.0],
        [0.1, 0.0, 0.0],
        [0.0, 0.1, 0.0],
    ])
    result = graph_with_long_range_shifts.long_range_edge_vectors()
    # Vectors come back ordered by senders_long_range/receivers_long_range, same
    # ordering as the short-range edges since we mirrored them.
    assert jnp.allclose(jnp.sort(result, axis=0), jnp.sort(expect, axis=0))


def test_graph_init_from_chemical_system_with_long_range_pbc(
    chemical_system_with_shifts,
):
    """from_chemical_system passes PBC and cell to the long-range neighborhood
    builder, populating edges_long_range.shifts with non-zero entries when the
    long-range cutoff exceeds the cell extent."""
    graph = Graph.from_chemical_system(
        chemical_system_with_shifts,
        graph_cutoff_angstrom=WITH_SHIFTS_DISTANCE_CUTOFF,
        long_range_cutoff_angstrom=WITH_SHIFTS_LONG_RANGE_CUTOFF,
    )

    assert graph.n_edge_long_range is not None
    assert graph.edges_long_range.shifts is not None
    assert graph.edges_long_range.shifts.shape == (
        int(graph.n_edge_long_range[0]),
        3,
    )
    # With a 5x5x5 cell and a 5.5 Å cutoff, at least one image edge crosses a
    # boundary, so at least one shift must be non-zero.
    assert np.any(np.asarray(graph.edges_long_range.shifts) != 0)

    # long_range_edge_vectors must agree with raw position deltas + the shift term.
    cell = np.asarray(graph.globals.cell[0])
    shifts_e = np.asarray(graph.edges_long_range.shifts)
    s = np.asarray(graph.senders_long_range)
    r = np.asarray(graph.receivers_long_range)
    pos = np.asarray(graph.nodes.positions)
    expected = pos[r] - (pos[s] - shifts_e @ cell)
    assert np.allclose(np.asarray(graph.long_range_edge_vectors()), expected)


def test_graph_init_from_chemical_system_long_range_off(
    chemical_system_with_shifts,
):
    """When long_range_cutoff_angstrom is None, edges_long_range and the
    long-range triple are all None."""
    graph = Graph.from_chemical_system(
        chemical_system_with_shifts,
        graph_cutoff_angstrom=WITH_SHIFTS_DISTANCE_CUTOFF,
    )

    assert graph.n_edge_long_range is None
    assert graph.senders_long_range is None
    assert graph.receivers_long_range is None
    assert graph.edges_long_range is None


def test_batch_graphs_concatenates_edges_long_range(
    graph_with_long_range_shifts: Graph,
):
    """batch_graphs concatenates edges_long_range.shifts across graphs."""
    g = graph_with_long_range_shifts
    batched = batch_graphs([g, g])

    assert batched.edges_long_range.shifts is not None
    assert batched.edges_long_range.shifts.shape == (
        2 * g.edges_long_range.shifts.shape[0],
        3,
    )
    # Concatenation order: g's shifts followed by g's shifts again.
    np.testing.assert_allclose(
        np.asarray(
            batched.edges_long_range.shifts[: g.edges_long_range.shifts.shape[0]]
        ),
        np.asarray(g.edges_long_range.shifts),
    )
    np.testing.assert_allclose(
        np.asarray(
            batched.edges_long_range.shifts[g.edges_long_range.shifts.shape[0] :]
        ),
        np.asarray(g.edges_long_range.shifts),
    )


def test_batch_graphs_no_long_range_keeps_none(
    graph_with_shifts: Graph,
):
    """batch_graphs on graphs without long-range interactions leaves
    edges_long_range as None."""
    batched = batch_graphs([graph_with_shifts, graph_with_shifts])

    assert batched.edges_long_range is None


def test_pad_with_graphs_extends_edges_long_range(
    graph_with_long_range_shifts: Graph,
):
    """pad_with_graphs zero-pads edges_long_range.shifts and the first
    n_edge_long_range entries of the padded interactions match the unpadded
    ones element-wise."""
    g = graph_with_long_range_shifts
    g = g.update_node_features(partial_charges=jnp.array([0.5, -0.5, 1.0]))

    n_real_long_range = int(g.n_edge_long_range[0])
    pad_n_edge_long_range = n_real_long_range + 3
    padded = pad_with_graphs(
        g,
        n_node=int(np.sum(g.n_node)) + 2,
        n_edge=int(np.sum(g.n_edge)) + 2,
        n_graph=g.num_graphs + 1,
        n_edge_long_range=pad_n_edge_long_range,
    )

    # edges_long_range.shifts has been padded to the requested size.
    assert padded.edges_long_range.shifts.shape == (pad_n_edge_long_range, 3)
    # Padding shifts are zero.
    np.testing.assert_allclose(
        np.asarray(padded.edges_long_range.shifts[n_real_long_range:]),
        np.zeros((3, 3)),
    )

    # The Coulomb interactions for the real long-range edges match exactly,
    # element-by-element. (Padded entries with sender=receiver=0 and zero
    # shifts have distance 0 and are non-zero in the envelope, so we do NOT
    # compare totals — only the real prefix.)
    interactions_padded = compute_coulomb_long_range_interactions(padded)
    interactions_unpadded = compute_coulomb_long_range_interactions(g)
    assert jnp.allclose(
        interactions_padded[:n_real_long_range],
        interactions_unpadded,
        atol=1e-6,
    )


def test_pad_with_graphs_no_long_range_keeps_none(
    graph_with_shifts: Graph,
):
    """pad_with_graphs on a graph without long-range interactions leaves
    edges_long_range as None."""
    padded = pad_with_graphs(
        graph_with_shifts,
        n_node=int(np.sum(graph_with_shifts.n_node)) + 2,
        n_edge=int(np.sum(graph_with_shifts.n_edge)) + 2,
        n_graph=graph_with_shifts.num_graphs + 1,
    )
    assert padded.edges_long_range is None


@pytest.fixture
def unsorted_graph() -> Graph:
    """A small graph whose edges are deliberately not in sender order.

    An extra edge feature ``tag`` is attached so tests can verify that edge
    features are permuted together with senders/receivers/shifts.
    """
    senders = jnp.array([2, 0, 1, 0])
    receivers = jnp.array([0, 2, 0, 1])
    shifts = jnp.array(
        [[0, 1, 0], [0, -1, 0], [1, 0, 0], [-1, 0, 0]], dtype=jnp.float32
    )
    tag = jnp.array([10.0, 20.0, 30.0, 40.0])
    return Graph(
        nodes=GraphNodes(
            positions=jnp.zeros((3, 3)), atomic_numbers=jnp.array([1, 1, 1])
        ),
        edges=GraphEdges(shifts=shifts, features={"tag": tag}),
        globals=GraphGlobals(
            cell=jnp.zeros((1, 3, 3)),
            weight=jnp.array([1.0]),
            energy=jnp.array([0.0]),
        ),
        senders=senders,
        receivers=receivers,
        n_edge=jnp.array([4]),
        n_node=jnp.array([3]),
    )


def _edge_tuples(graph: Graph) -> set:
    """Set of (sender, receiver, shift, tag) tuples, one per edge.

    Sorting only permutes edges, so this set is invariant under `sort_edges`
    while row order is not — comparing sets checks that senders, receivers,
    shifts and edge features stay mutually aligned after the permutation.
    """
    return {
        (int(s), int(r), tuple(np.asarray(shift).tolist()), float(t))
        for s, r, shift, t in zip(
            graph.senders,
            graph.receivers,
            graph.edges.shifts,
            graph.edges.features["tag"],
        )
    }


def _long_range_edge_tuples(graph: Graph) -> set:
    """Like `_edge_tuples`, but for the long-range edge set (no `tag` feature)."""
    return {
        (int(s), int(r), tuple(np.asarray(shift).tolist()))
        for s, r, shift in zip(
            graph.senders_long_range,
            graph.receivers_long_range,
            graph.edges_long_range.shifts,
        )
    }


@pytest.mark.parametrize(
    "ordering, sorted_field",
    [
        (EdgeOrdering.SENDER, "senders"),
        (EdgeOrdering.RECEIVER, "receivers"),
        ("SENDER", "senders"),  # ordering argument is parsed from strings
    ],
)
def test_sort_edges(unsorted_graph: Graph, ordering, sorted_field: str):
    sorted_graph = unsorted_graph.sort_edges(ordering)

    # The requested field ends up non-decreasing.
    field = np.asarray(getattr(sorted_graph, sorted_field))
    assert np.all(np.diff(field) >= 0)
    # The ordering label is updated to match.
    assert sorted_graph.ordering == EdgeOrdering.parse(ordering)
    # No edge is lost, duplicated, or misaligned — only reordered.
    assert _edge_tuples(sorted_graph) == _edge_tuples(unsorted_graph)


@pytest.fixture
def shuffled_all_pairs_graph(unsorted_graph: Graph) -> Graph:
    """A 4-node graph whose all-pairs long-range edges are shuffled."""
    num_nodes = 4
    pairs = [(i, j) for i in range(num_nodes) for j in range(num_nodes) if i != j]
    order = np.random.default_rng(0).permutation(len(pairs))
    senders = jnp.array([pairs[e][0] for e in order])
    receivers = jnp.array([pairs[e][1] for e in order])
    # Tag each edge's shift with its pair, to check shifts move with the indices.
    shifts = jnp.stack([senders, receivers, jnp.zeros_like(senders)], -1)
    return unsorted_graph.replace(
        nodes=GraphNodes(
            positions=jnp.zeros((num_nodes, 3)),
            atomic_numbers=jnp.ones(num_nodes, dtype=int),
        ),
        n_node=jnp.array([num_nodes]),
        senders_long_range=senders,
        receivers_long_range=receivers,
        n_edge_long_range=jnp.array([len(pairs)]),
        edges_long_range=GraphEdges(shifts=shifts.astype(jnp.float32)),
    )


@pytest.mark.parametrize("ordering", [EdgeOrdering.SENDER, EdgeOrdering.RECEIVER])
def test_sort_edges_interleaves_long_range_edges(
    shuffled_all_pairs_graph: Graph, ordering, assert_diagonal_order
):
    # Long-range edges are only gathered and scattered, so they take the interleaved
    # order whatever `ordering` asks of the short-range edges: sorted senders or
    # receivers would serialise the scatters of the backward pass on GPU.
    sorted_graph = shuffled_all_pairs_graph.sort_edges(ordering)

    assert_diagonal_order(
        sorted_graph.senders_long_range, sorted_graph.receivers_long_range, 4
    )
    # No long-range edge is lost, duplicated, or misaligned — only reordered.
    assert _long_range_edge_tuples(sorted_graph) == _long_range_edge_tuples(
        shuffled_all_pairs_graph
    )
    # Short-range edges are still sorted as requested.
    short_range_field = "senders" if ordering == EdgeOrdering.SENDER else "receivers"
    assert np.all(np.diff(np.asarray(getattr(sorted_graph, short_range_field))) >= 0)


def test_from_chemical_system_long_range_edges_are_diagonal(assert_diagonal_order):
    num_atoms = 6
    system = ChemicalSystem(
        atomic_numbers=np.ones(num_atoms, dtype=int),
        positions=np.array([[1.5 * i, 0.0, 0.0] for i in range(num_atoms)]),
    )
    graph = Graph.from_chemical_system(
        system, graph_cutoff_angstrom=2.0, long_range_cutoff_angstrom=100.0
    )

    assert_diagonal_order(
        graph.senders_long_range, graph.receivers_long_range, num_atoms
    )
    # Short-range edges keep the default sender ordering for e3j.
    assert graph.ordering == EdgeOrdering.SENDER
    assert np.all(np.diff(np.asarray(graph.senders)) >= 0)


def test_sort_edges_interleaves_long_range_edges_per_graph(
    shuffled_all_pairs_graph: Graph, assert_diagonal_order
):
    batched = batch_graphs([shuffled_all_pairs_graph] * 3)
    padded = pad_with_graphs(
        batched,
        n_node=int(sum(batched.n_node)) + 2,
        n_edge=int(sum(batched.n_edge)) + 2,
        n_graph=5,
        n_edge_long_range=int(sum(batched.n_edge_long_range)) + 4,
    )
    sorted_graph = padded.sort_edges(EdgeOrdering.SENDER)

    # Each real graph's edges stay in its own slots, in interleaved order;
    # the padding edges stay last.
    senders = np.asarray(sorted_graph.senders_long_range)
    receivers = np.asarray(sorted_graph.receivers_long_range)
    for g in range(3):
        edges = slice(12 * g, 12 * (g + 1))
        assert_diagonal_order(senders[edges] - 4 * g, receivers[edges] - 4 * g, 4)
    np.testing.assert_array_equal(senders[36:], 12)
    np.testing.assert_array_equal(receivers[36:], 12)
    assert _long_range_edge_tuples(sorted_graph) == _long_range_edge_tuples(padded)


def test_interleaved_edge_permutation_puts_out_of_range_edges_last():
    # JAX-MD pads its neighbour list with index `n_node`; those entries go last.
    senders = jnp.array([3, 0, 1, 3, 2, 0])
    receivers = jnp.array([3, 1, 0, 3, 0, 2])
    sigma = interleaved_edge_permutation(
        senders, receivers, jnp.array([3]), jnp.array([6]), xp=jnp
    )
    np.testing.assert_array_equal(senders[sigma][-2:], [3, 3])
    np.testing.assert_array_equal(receivers[sigma][-2:], [3, 3])
    # The numpy path gives the same permutation.
    np.testing.assert_array_equal(
        sigma,
        interleaved_edge_permutation(
            np.asarray(senders), np.asarray(receivers), np.array([3]), np.array([6])
        ),
    )


def test_sort_edges_default_is_sender(unsorted_graph: Graph):
    """The default ordering argument is SENDER."""
    default_sorted = unsorted_graph.sort_edges()
    explicit_sorted = unsorted_graph.sort_edges(EdgeOrdering.SENDER)
    assert default_sorted.ordering == EdgeOrdering.SENDER
    jax.tree.map(np.testing.assert_array_equal, default_sorted, explicit_sorted)


def test_sort_edges_none_does_not_reorder(unsorted_graph: Graph):
    """NONE never reorders edges, even if the graph is already tagged NONE."""
    already_tagged = unsorted_graph.replace(ordering=None)
    result = already_tagged.sort_edges(EdgeOrdering.NONE)
    assert result.ordering == EdgeOrdering.NONE
    np.testing.assert_array_equal(result.senders, already_tagged.senders)
    np.testing.assert_array_equal(result.receivers, already_tagged.receivers)


def test_graph_from_chemical_system_carries_external_charges():
    system = ChemicalSystem(
        atomic_numbers=np.array([8, 1, 1]),
        positions=np.array([[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]], dtype=float),
        external_charges=np.array([1.0, -1.0]),
        external_charge_positions=np.array([[0.0, 0.0, 5.0], [0.0, 0.0, -5.0]]),
    )
    graph = Graph.from_chemical_system(system, graph_cutoff_angstrom=3.0)
    assert graph.globals.external_charges.shape == (1, 2)
    assert graph.globals.external_charge_positions.shape == (1, 2, 3)


def test_graph_from_chemical_system_without_external_charges():
    system = ChemicalSystem(
        atomic_numbers=np.array([1, 1]),
        positions=np.array([[0, 0, 0], [0.74, 0, 0]], dtype=float),
    )
    graph = Graph.from_chemical_system(system, graph_cutoff_angstrom=3.0)
    assert graph.globals.external_charges is None
    assert graph.globals.external_charge_positions is None


@pytest.fixture
def charged_dmso(setup_system) -> tuple[Atoms, Graph]:
    """Dimethyl sulfoxide carrying random partial charges summing to +1."""
    atoms, graph = setup_system
    charges = np.random.default_rng(0).standard_normal(len(atoms))
    charges = charges - charges.mean() + 1.0 / len(atoms)
    return atoms, graph.replace_nodes(partial_charges=charges)


def _reference_dipole(atoms: Atoms, charges, origin: str) -> np.ndarray:
    positions = atoms.get_positions()
    reference_point = (
        atoms.get_center_of_mass() if origin == "center_of_mass" else positions.mean(0)
    )
    return np.einsum("i,ij->j", charges, positions - reference_point)


@pytest.mark.parametrize("origin", ["barycenter", "center_of_mass"])
def test_compute_dipole_moment_matches_reference(charged_dmso, origin):
    atoms, graph = charged_dmso
    dipole = graph.compute_dipole_moment(origin=origin)
    np.testing.assert_allclose(
        dipole[0],
        _reference_dipole(atoms, graph.nodes.partial_charges, origin),
        rtol=1e-5,
        atol=1e-5,
    )


def test_compute_dipole_moment_origin_shift(charged_dmso):
    """Moving the origin by `d` changes the dipole by `-Q d`, and by nothing when
    the structure is neutral."""
    atoms, graph = charged_dmso
    shift = atoms.get_center_of_mass() - atoms.get_positions().mean(0)
    assert np.linalg.norm(shift) > 1e-2

    barycenter = graph.compute_dipole_moment(origin="barycenter")
    center_of_mass = graph.compute_dipole_moment(origin="center_of_mass")
    np.testing.assert_allclose(center_of_mass - barycenter, -shift[None], atol=1e-5)

    neutral = graph.replace_nodes(
        partial_charges=graph.nodes.partial_charges - 1.0 / len(atoms)
    )
    np.testing.assert_allclose(
        neutral.compute_dipole_moment(origin="center_of_mass"),
        neutral.compute_dipole_moment(origin="barycenter"),
        atol=1e-5,
    )


@pytest.mark.parametrize("origin", ["barycenter", "center_of_mass"])
def test_compute_dipole_moment_adds_atomic_dipoles(charged_dmso, origin):
    _, graph = charged_dmso
    atomic_dipoles = np.random.default_rng(1).standard_normal((
        graph.nodes.positions.shape[0],
        3,
    ))
    with_dipoles = graph.compute_dipole_moment(
        origin=origin, atomic_dipoles=atomic_dipoles
    )
    np.testing.assert_allclose(
        with_dipoles - graph.compute_dipole_moment(origin=origin),
        atomic_dipoles.sum(0)[None],
        atol=1e-5,
    )


@pytest.mark.parametrize("origin", ["barycenter", "center_of_mass"])
def test_compute_dipole_moment_batched_and_padded(charged_dmso, origin):
    """Each graph of a padded batch gets its own origin, and padding stays finite."""
    atoms, graph = charged_dmso
    translated = graph.replace_nodes(
        positions=graph.nodes.positions + np.array([3.0, -2.0, 7.0]),
        partial_charges=graph.nodes.partial_charges - 2.0 / len(atoms),
    )
    batched = _batch_graphs_with_padding([graph, translated])
    dipoles = batched.compute_dipole_moment(origin=origin)

    np.testing.assert_allclose(
        dipoles[:2],
        jnp.concatenate([
            graph.compute_dipole_moment(origin=origin),
            translated.compute_dipole_moment(origin=origin),
        ]),
        atol=1e-4,
    )
    assert jnp.all(jnp.isfinite(dipoles))


def test_compute_dipole_moment_about_barycenter_needs_no_atomic_numbers(
    charged_dmso,
):
    atoms, graph = charged_dmso
    without_numbers = graph.replace_nodes(atomic_numbers=None)
    np.testing.assert_allclose(
        without_numbers.compute_dipole_moment()[0],
        _reference_dipole(atoms, graph.nodes.partial_charges, "barycenter"),
        rtol=1e-5,
        atol=1e-5,
    )
    with pytest.raises(ValueError, match="needs the graph's atomic numbers"):
        without_numbers.compute_dipole_moment(origin="center_of_mass")


def test_compute_dipole_moment_unknown_origin_raises(charged_dmso):
    _, graph = charged_dmso
    with pytest.raises(ValueError, match="Unknown multipole origin"):
        graph.compute_dipole_moment(origin="nucleus")


@pytest.mark.parametrize("origin", ["barycenter", "center_of_mass"])
def test_from_chemical_system_derives_dipole_about_origin(charged_dmso, origin):
    """A system with partial charges but no dipole gets one about `multipole_origin`."""
    atoms, graph = charged_dmso
    system = ChemicalSystem.from_ase_atoms(atoms)
    system = system.model_copy(
        update={"partial_charges": np.asarray(graph.nodes.partial_charges)}
    )
    derived = Graph.from_chemical_system(
        system, WITH_SHIFTS_DISTANCE_CUTOFF, multipole_origin=origin
    )
    np.testing.assert_allclose(
        derived.globals.dipole_moment[0],
        _reference_dipole(atoms, graph.nodes.partial_charges, origin),
        atol=1e-6,
    )


def test_from_chemical_system_derives_dipole_of_massless_system(charged_dmso):
    """Atoms of atomic number 0 carry no mass, so a system made only of them has
    no center of mass; its dipole is taken about zero, as on the JAX path."""
    atoms, graph = charged_dmso
    system = ChemicalSystem.from_ase_atoms(atoms)
    system = system.model_copy(
        update={
            "atomic_numbers": np.zeros(len(atoms), dtype=int),
            "partial_charges": np.asarray(graph.nodes.partial_charges),
        }
    )
    derived = Graph.from_chemical_system(
        system, WITH_SHIFTS_DISTANCE_CUTOFF, multipole_origin="center_of_mass"
    )
    np.testing.assert_allclose(
        derived.globals.dipole_moment[0],
        np.einsum("i,ij->j", graph.nodes.partial_charges, atoms.get_positions()),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        derived.globals.dipole_moment,
        derived.compute_dipole_moment(origin="center_of_mass"),
        atol=1e-5,
    )
