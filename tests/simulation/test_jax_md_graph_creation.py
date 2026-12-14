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

import jax.numpy as jnp
import jax_md
import numpy as np
from ase import Atoms

from mlip.simulation.jax_md.graph_creation import create_graph_from_atoms_and_edges
from mlip.simulation.jax_md.helpers import (
    get_neighbor_list_receivers,
    get_neighbor_list_senders,
    init_neighbor_lists,
    interleave_long_range_neighbor_indices,
    update_graph_in_simulation_step,
)
from mlip.simulation.jax_md.states import SystemState


def _water(info: dict | None = None) -> Atoms:
    atoms = Atoms("OH2", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])
    if info:
        atoms.info.update(info)
    return atoms


def _make_graph(atoms: Atoms):
    """Build a graph the way the JAX-MD engine does, with stub geometry functions.

    The displacement function is only stored on the graph (as a `Partial`), never
    called here, so trivial stubs are enough to exercise the globals.
    """
    return create_graph_from_atoms_and_edges(
        atoms,
        senders=np.array([0, 1]),
        receivers=np.array([1, 0]),
        displacement_fun=lambda receivers, senders, box: receivers - senders,
        cell_to_box_fun=lambda cell: cell,
    )


def test_graph_carries_spin_multiplicity_from_atoms_info():
    """A spin-resolved model reads `globals.spin_multiplicity`, so the JAX-MD
    graph builder has to populate it -- otherwise no amount of resolution
    upstream can reach the model."""
    graph = _make_graph(_water({"charge": 0, "spin_multiplicity": 3}))

    assert graph.globals.spin_multiplicity is not None
    assert int(np.asarray(graph.globals.spin_multiplicity).ravel()[0]) == 3


def test_graph_spin_multiplicity_is_none_when_absent():
    """Left unset when the structure carries none, matching `charge`, so models
    that do not need it are unaffected."""
    graph = _make_graph(_water())

    assert graph.globals.spin_multiplicity is None


def test_graph_still_carries_charge():
    """The charge global is populated alongside the spin multiplicity."""
    graph = _make_graph(_water({"charge": -1}))

    assert graph.globals.charge is not None
    assert int(np.asarray(graph.globals.charge).ravel()[0]) == -1


def test_globals_are_batched_to_one_graph():
    """Globals carry a leading per-graph axis; the new field must match."""
    graph = _make_graph(_water({"charge": 0, "spin_multiplicity": 1}))

    assert np.asarray(graph.globals.charge).shape == (1,)
    assert np.asarray(graph.globals.spin_multiplicity).shape == (1,)


def test_simulation_step_update_pads_spin_multiplicity_for_dummy_graph():
    """The per-step update appends a dummy graph, so every per-graph global must
    gain an entry for it, with the spin multiplicity staying aligned with the charge.
    """
    atoms = _water({"charge": -1, "spin_multiplicity": 3})
    positions = jnp.asarray(atoms.get_positions())
    displacement_fun, _ = jax_md.space.free()
    neighbors, _ = init_neighbor_lists(
        displacement_fun, positions, 2.0, edge_capacity_multiplier=1.25, box=None
    )
    graph = _make_graph(atoms)

    updated = update_graph_in_simulation_step(
        SystemState(neighbors=neighbors), positions, graph, is_batched=False, box=None
    )

    assert np.asarray(updated.globals.charge).tolist() == [-1, 0]
    assert np.asarray(updated.globals.spin_multiplicity).tolist() == [3, 1]


def test_graph_creation_carries_external_charges():
    graph = _make_graph(
        _water({
            "external_charges": np.array([1.0]),
            "external_charge_positions": np.array([[0.0, 0.0, 5.0]]),
        })
    )
    np.testing.assert_allclose(graph.globals.external_charges, [[1.0]])
    np.testing.assert_allclose(
        graph.globals.external_charge_positions, [[[0.0, 0.0, 5.0]]]
    )


def test_graph_creation_without_external_charges():
    graph = _make_graph(_water())
    assert graph.globals.external_charges is None


def test_simulation_step_update_pads_external_charges_for_dummy_graph():
    """The dummy graph appended at each step needs its own row of external
    charges, zero so that it contributes nothing."""
    atoms = _water({
        "external_charges": np.array([1.0, -0.5]),
        "external_charge_positions": np.array([[0.0, 0.0, 5.0], [5.0, 0.0, 0.0]]),
    })
    positions = jnp.asarray(atoms.get_positions())
    displacement_fun, _ = jax_md.space.free()
    neighbors, _ = init_neighbor_lists(
        displacement_fun, positions, 2.0, edge_capacity_multiplier=1.25, box=None
    )
    graph = _make_graph(atoms)

    updated = update_graph_in_simulation_step(
        SystemState(neighbors=neighbors), positions, graph, is_batched=False, box=None
    )

    np.testing.assert_allclose(
        updated.globals.external_charges, [[1.0, -0.5], [0.0, 0.0]]
    )
    assert np.asarray(updated.globals.external_charge_positions).shape == (2, 2, 3)


def _chain(num_atoms: int) -> Atoms:
    return Atoms(
        "H" * num_atoms, positions=[[1.5 * i, 0.0, 0.0] for i in range(num_atoms)]
    )


def test_simulation_step_update_interleaves_long_range_edges(assert_diagonal_order):
    """JAX-MD's long-range neighbour list comes out sorted; the per-step update puts
    it in interleaved order, like `Graph.from_chemical_system`, with the dummy
    edge last."""
    num_atoms = 5
    atoms = _chain(num_atoms)
    positions = jnp.asarray(atoms.get_positions())
    displacement_fun, _ = jax_md.space.free()
    neighbors, _ = init_neighbor_lists(
        displacement_fun, positions, 2.0, edge_capacity_multiplier=1.25, box=None
    )
    long_range_neighbors, _ = init_neighbor_lists(
        displacement_fun, positions, 100.0, edge_capacity_multiplier=1.25, box=None
    )
    graph = create_graph_from_atoms_and_edges(
        atoms,
        senders=get_neighbor_list_senders(neighbors),
        receivers=get_neighbor_list_receivers(neighbors),
        displacement_fun=displacement_fun,
        cell_to_box_fun=lambda cell: None,
        senders_long_range=get_neighbor_list_senders(long_range_neighbors),
        receivers_long_range=get_neighbor_list_receivers(long_range_neighbors),
    )

    updated = update_graph_in_simulation_step(
        SystemState(neighbors=neighbors, long_range_neighbors=long_range_neighbors),
        positions,
        graph,
        is_batched=False,
        box=None,
    )

    num_pairs = num_atoms * (num_atoms - 1)
    senders = np.asarray(updated.senders_long_range)
    receivers = np.asarray(updated.receivers_long_range)
    # Any JAX-MD padding (index `num_atoms`) and the dummy edge come after.
    assert_diagonal_order(senders[:num_pairs], receivers[:num_pairs], num_atoms)
    np.testing.assert_array_equal(senders[num_pairs:], num_atoms)
    np.testing.assert_array_equal(receivers[num_pairs:], num_atoms)
    # Short-range edges keep JAX-MD's sender ordering for e3j.
    assert np.all(np.diff(np.asarray(updated.senders)[: int(graph.n_edge[0])]) >= 0)


def test_interleave_long_range_neighbor_indices_per_system(assert_diagonal_order):
    """Batched simulations reorder each system's edges before the batching offsets."""
    displacement_fun, _ = jax_md.space.free()
    sizes = [4, 3]
    positions = [jnp.asarray(_chain(n).get_positions()) for n in sizes]
    long_range_neighbors, _ = init_neighbor_lists(
        displacement_fun, positions, 100.0, edge_capacity_multiplier=1.25, box=None
    )
    senders = [get_neighbor_list_senders(nl) for nl in long_range_neighbors]
    receivers = [get_neighbor_list_receivers(nl) for nl in long_range_neighbors]

    new_senders, new_receivers = interleave_long_range_neighbor_indices(
        senders, receivers, positions
    )

    for n, s, r in zip(sizes, new_senders, new_receivers):
        num_pairs = n * (n - 1)
        assert_diagonal_order(s[:num_pairs], r[:num_pairs], n)
        np.testing.assert_array_equal(s[num_pairs:], n)
        np.testing.assert_array_equal(r[num_pairs:], n)
