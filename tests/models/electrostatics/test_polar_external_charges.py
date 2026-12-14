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
import jax.numpy as jnp
import numpy as np
import pytest

from mlip.data.chemical_system import ChemicalSystem
from mlip.graph import Graph
from mlip.graph.batching_helpers import (
    batch_graphs,
    pad_external_charges,
    pad_with_graphs,
)
from mlip.models.electrostatics.electrostatic_blocks import ExternalPotentialGTOBlock
from mlip.models.electrostatics.electrostatic_utils import (
    compute_external_charge_energy,
)
from mlip.models.mace.network import Mace
from mlip.typing.properties import Properties


def _graph(atoms, dataset_info, external=None, shift=(0.0, 0.0, 0.0)):
    """Long-range graph of `atoms`, optionally with external (charges, positions),
    everything translated by `shift`."""
    shift = np.asarray(shift)
    atoms = atoms.copy()
    atoms.positions = atoms.positions + shift
    if external is not None:
        charges, positions = external
        atoms.info["external_charges"] = np.asarray(charges, dtype=float)
        atoms.info["external_charge_positions"] = (
            np.asarray(positions, dtype=float) + shift
        )
    cs = ChemicalSystem.from_ase_atoms(atoms)
    graph = Graph.from_chemical_system(
        cs, dataset_info.graph_cutoff_angstrom, long_range_cutoff_angstrom=5.0
    )
    return graph.replace_globals(
        charge=jnp.array([0.0]), spin_multiplicity=jnp.array([1])
    )


def _padded(graphs):
    graphs = pad_external_charges(graphs)
    batched = batch_graphs(graphs)
    return pad_with_graphs(
        batched,
        n_node=int(batched.n_node.sum()) + 1,
        n_edge=int(batched.n_edge.sum()),
        n_graph=len(graphs) + 1,
        n_edge_long_range=int(batched.n_edge_long_range.sum()),
    )


@pytest.fixture(scope="module")
def external(setup_system):
    atoms, _ = setup_system
    centre = atoms.positions.mean(axis=0)
    return [1.0, -0.5], [centre + [0.0, 0.0, 6.0], centre + [5.0, 0.0, 0.0]]


def test_zero_external_charges_match_no_external(
    polar_force_field, dataset_info, setup_system
):
    atoms, _ = setup_system
    plain = polar_force_field(_graph(atoms, dataset_info))
    zero = polar_force_field(
        _graph(atoms, dataset_info, external=([0.0], [[0.0, 0.0, 4.0]]))
    )
    np.testing.assert_allclose(zero.energy, plain.energy, atol=1e-5)
    np.testing.assert_allclose(zero.forces, plain.forces, atol=1e-5)


def test_external_charges_change_energy_and_forces(
    polar_force_field, dataset_info, setup_system, external
):
    atoms, _ = setup_system
    plain = polar_force_field(_graph(atoms, dataset_info))
    applied = polar_force_field(_graph(atoms, dataset_info, external=external))
    assert jnp.all(jnp.isfinite(applied.energy))
    assert jnp.all(jnp.isfinite(applied.forces))
    assert not np.allclose(applied.energy, plain.energy, atol=1e-6)
    assert not np.allclose(applied.forces, plain.forces, atol=1e-6)


def test_external_energy_global(
    build_polar_model, mace_config, dataset_info, setup_system, external
):
    atoms, _ = setup_system
    graph = _graph(atoms, dataset_info, external=external)
    # Same small chain as the `polar_force_field` fixture.
    lr_dataset_info = dataset_info.model_copy(
        update={"long_range_cutoff_angstrom": 5.0}
    )
    backbone_config = mace_config.model_copy(update={"num_layers": 1})
    model = build_polar_model(Mace, backbone_config, lr_dataset_info, num_layers=1)
    params = model.init(jax.random.PRNGKey(0), graph)
    out = model.apply(params, graph)
    external_energy = out.globals.features["external_energy"]
    assert jnp.all(jnp.isfinite(external_energy))
    assert jnp.all(external_energy != 0.0)


def test_external_charge_terms_translation_invariant(
    two_atom_lr_graph, add_electrostatic_source, receiver_gto
):
    """Moving atoms and external charges together leaves both external terms
    unchanged, for fixed sources."""
    shift = jnp.array([3.0, -2.0, 1.5])
    graph = two_atom_lr_graph(separation=2.0)
    up = jnp.array([[0.3, 0.1, -0.05, 0.2], [-0.1, 0.0, 0.15, 0.05]])
    graph = add_electrostatic_source(graph, up, up)
    graph = graph.replace_globals(
        external_charges=jnp.array([[1.0, -0.5]]),
        external_charge_positions=jnp.array([[[0.0, 0.0, 4.0], [3.0, 1.0, 0.0]]]),
    )
    moved = graph.replace_nodes(positions=graph.nodes.positions + shift)
    moved = moved.replace_globals(
        external_charge_positions=graph.globals.external_charge_positions + shift
    )
    block = ExternalPotentialGTOBlock(target_basis=receiver_gto((1.5, 3.0)))

    np.testing.assert_allclose(
        block.apply({}, moved).array, block.apply({}, graph).array, atol=1e-6
    )
    np.testing.assert_allclose(
        compute_external_charge_energy(
            moved, moved.nodes.features["electrostatic_source"], 1.5, 0.0, 0.02
        ),
        compute_external_charge_energy(
            graph, graph.nodes.features["electrostatic_source"], 1.5, 0.0, 0.02
        ),
        rtol=1e-5,
    )


def test_external_charges_translation_invariant(
    polar_force_field, dataset_info, setup_system, external
):
    """Translating atoms and external charges together adds no drift of its own.

    The chained model already drifts slightly under translation in float32
    (~3e-4 eV, ~1e-2 eV/A on this system), with or without external charges, so
    the drift with external charges is bounded by the drift without them.
    """
    atoms, _ = setup_system
    shift = (3.0, -2.0, 1.5)

    def drift(external_charges):
        reference = polar_force_field(
            _graph(atoms, dataset_info, external=external_charges)
        )
        shifted = polar_force_field(
            _graph(atoms, dataset_info, external=external_charges, shift=shift)
        )
        return (
            float(jnp.abs(shifted.energy - reference.energy).max()),
            float(jnp.abs(shifted.forces - reference.forces).max()),
        )

    energy_drift, force_drift = drift(external)
    baseline_energy_drift, baseline_force_drift = drift(None)
    assert energy_drift <= 3 * baseline_energy_drift + 1e-4
    assert force_drift <= 3 * baseline_force_drift + 1e-3


def test_mixed_batch_matches_individual_graphs(
    polar_force_field, dataset_info, setup_system, external
):
    atoms, _ = setup_system
    with_external = _graph(atoms, dataset_info, external=external)
    single_charge = _graph(atoms, dataset_info, external=([0.7], [[0.0, 6.0, 0.0]]))
    without = _graph(atoms, dataset_info)
    force_field = jax.jit(polar_force_field)

    batch = force_field(_padded([with_external, single_charge, without]))
    alone = [
        force_field(_padded([g])).energy[0]
        for g in (with_external, single_charge, without)
    ]

    # Batching changes the float32 summation order (a batch of graphs without
    # external charges differs as much), by up to ~5e-6 relative on some hardware;
    # leaked external charges would shift an energy by ~0.1 eV.
    np.testing.assert_allclose(batch.energy[:3], alone, rtol=1e-5)


def test_non_polar_model_rejects_external_charges(
    mace_force_field, dataset_info, setup_system, external
):
    atoms, _ = setup_system
    graph = _graph(atoms, dataset_info, external=external)
    with pytest.raises(ValueError, match="external charges"):
        mace_force_field.check_graph_compatible(graph)


def test_polar_model_accepts_external_charges(
    polar_force_field, dataset_info, setup_system, external
):
    atoms, _ = setup_system
    polar_force_field.check_graph_compatible(
        _graph(atoms, dataset_info, external=external)
    )


def test_stress_with_external_charges_is_refused(
    polar_force_field, dataset_info, setup_system, external
):
    atoms, _ = setup_system
    graph = _graph(atoms, dataset_info, external=external)
    stress_force_field = polar_force_field.replace_required_properties(
        Properties(energy=True, forces=True, stress=True)
    )
    with pytest.raises(ValueError, match="Stress and pressure are not defined"):
        stress_force_field.check_graph_compatible(graph)
    # All-zero (padding) external charges carry no field, so stress stays allowed.
    stress_force_field.check_graph_compatible(
        _graph(atoms, dataset_info, external=([0.0], [[0.0, 0.0, 4.0]]))
    )


def test_non_polar_model_accepts_all_zero_external_charges(
    mace_force_field, dataset_info, setup_system
):
    """Zero-padded external charges (e.g. from mixed datasets) are harmless."""
    atoms, _ = setup_system
    graph = _graph(atoms, dataset_info, external=([0.0], [[0.0, 0.0, 4.0]]))
    mace_force_field.check_graph_compatible(graph)


def test_external_charge_chunking_leaves_predictions_unchanged(
    polar_force_field, dataset_info, setup_system, external
):
    """`external_charge_chunk_size` reaches both external terms of the polar tail
    without changing the energy or forces."""
    atoms, _ = setup_system
    graph = _graph(atoms, dataset_info, external=external)
    chunked_force_field = polar_force_field.replace_config(external_charge_chunk_size=1)

    reference = jax.jit(polar_force_field)(graph)
    chunked = jax.jit(chunked_force_field)(graph)

    # The chained model amplifies the float32 rounding of the reordered sum (see
    # `test_external_charges_translation_invariant`); tight with float64.
    np.testing.assert_allclose(chunked.energy, reference.energy, rtol=1e-4)
    np.testing.assert_allclose(chunked.forces, reference.forces, rtol=1e-3, atol=5e-2)
