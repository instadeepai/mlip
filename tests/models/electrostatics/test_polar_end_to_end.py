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
from ase import Atoms

from mlip.data.chemical_system import ChemicalSystem
from mlip.graph import Graph
from mlip.graph.batching_helpers import batch_graphs, pad_with_graphs
from mlip.models import ForceField
from mlip.models.mace.network import Mace
from mlip.typing.properties import Properties


def _lr_graph(atoms, dataset_info):
    cs = ChemicalSystem.from_ase_atoms(atoms)
    graph = Graph.from_chemical_system(
        cs, dataset_info.graph_cutoff_angstrom, long_range_cutoff_angstrom=5.0
    )
    return graph.replace_globals(
        charge=jnp.array([0.0]), spin_multiplicity=jnp.array([1])
    )


def test_polar_force_field_energy_forces(polar_force_field, dataset_info, setup_system):
    """End-to-end smoke test: a ForceField on a `SequentialMLIPNetwork`
    (Mace -> Polar) produces finite energy and forces. The Polar
    owns the Hartree energy (deposited in the `electrostatic_energy` global), which
    the standard energy head folds into the total."""
    atoms, _ = setup_system
    graph = _lr_graph(atoms, dataset_info)
    pred = polar_force_field(graph)
    assert jnp.all(jnp.isfinite(pred.energy))
    assert jnp.all(jnp.isfinite(pred.forces))


@pytest.mark.parametrize("fukui_weight_mode", ["signed", "softmax"])
@pytest.mark.parametrize("resolve_spin", [False, True])
def test_polar_monopoles_sum_to_total_charge(
    build_polar_model,
    mace_config,
    dataset_info,
    setup_system,
    fukui_weight_mode,
    resolve_spin,
):
    """The equilibrated monopoles of a `[Mace, Polar]` model sum to each graph's Q.

    Spin-resolved, the up and down channels sum to `(Q + S) / 2` and `(Q - S) / 2`
    with `S = multiplicity - 1`. Run on a padded batch of two graphs with different
    globals, so a deficit leaking across graphs or into padding would show.
    """
    atoms, _ = setup_system
    lr_dataset_info = dataset_info.model_copy(
        update={"long_range_cutoff_angstrom": 5.0}
    )
    charges, multiplicities = [1.0, 0.0], [2, 3]
    single = _lr_graph(atoms, lr_dataset_info)
    batched = batch_graphs([
        single.replace_globals(
            charge=jnp.array([charge]), spin_multiplicity=jnp.array([multiplicity])
        )
        for charge, multiplicity in zip(charges, multiplicities)
    ])
    graph = pad_with_graphs(
        batched,
        n_node=int(sum(batched.n_node)) + 3,
        n_edge=int(sum(batched.n_edge)) + 5,
        n_graph=3,
        n_edge_long_range=int(sum(batched.n_edge_long_range)) + 4,
    )

    model = build_polar_model(
        Mace,
        mace_config.model_copy(update={"num_layers": 1}),
        lr_dataset_info,
        num_layers=1,
        resolve_spin=resolve_spin,
        fukui_weight_mode=fukui_weight_mode,
    )
    params = model.init(jax.random.PRNGKey(0), graph)
    source = model.apply(params, graph).nodes.features["electrostatic_source"]
    per_graph = np.asarray(graph.aggregate_per_graph(source.filter("0e").array))

    charge, spin = np.array(charges), np.array(multiplicities) - 1
    if resolve_spin:
        expected = np.stack([(charge + spin) / 2, (charge - spin) / 2], axis=-1)
    else:
        expected = charge[:, None]
    np.testing.assert_allclose(per_graph[:2], expected, atol=1e-4)


def test_polar_forces_stay_bounded_as_an_atom_leaves_the_backbone_cutoff(
    polar_force_field, dataset_info
):
    """As an atom's last short-range edge fades out, the Polar MLP inputs become
    nearly constant across features, and a LayerNorm with a tiny epsilon turns
    float32 noise into force spikes of ~1e3 eV/A (seen with these parameters)."""
    # Every distance gives the same graph shapes, so this compiles once.
    force_field = jax.jit(polar_force_field)
    cutoff = dataset_info.graph_cutoff_angstrom
    forces = []
    for distance in cutoff - np.array([2e-2, 1e-2, 5e-3, 2e-3, 1e-3, 1e-4, 1e-5]):
        atoms = Atoms("CHO", positions=[[0, 0, 0], [0, 1.1, 0], [distance, 0, 0]])
        forces.append(force_field(_lr_graph(atoms, dataset_info)).forces[2])

    # The backbone envelope takes the O atom's last edge smoothly to zero, so its
    # force barely moves over these 0.02 A (it jumped by ~64 eV/A before).
    assert np.all(np.isfinite(forces))
    assert np.ptp(np.asarray(forces), axis=0).max() < 0.1


@pytest.mark.parametrize("resolve_spin", [False, True])
def test_polar_exposes_spin_summed_charges_and_dipoles(
    polar_tail_graph_and_network, resolve_spin
):
    """`partial_charges` and `atomic_dipoles` are the source's 0e and 1o blocks
    summed over spin channels."""
    graph, polar = polar_tail_graph_and_network(resolve_spin=resolve_spin)
    params = polar.init(jax.random.PRNGKey(0), graph)
    features = polar.apply(params, graph).nodes.features
    source = features["electrostatic_source"]
    num_spin_channels = 2 if resolve_spin else 1

    np.testing.assert_allclose(
        features["partial_charges"], source.filter("0e").array.sum(-1), atol=1e-6
    )
    dipoles = source.filter("1o").array.reshape(-1, num_spin_channels, 3).sum(1)
    np.testing.assert_allclose(features["atomic_dipoles"], dipoles, atol=1e-6)


def test_polar_force_field_dipole_moment(
    build_polar_model, mace_config, dataset_info, setup_system
):
    """A `[Mace, Polar]` force field asked for partial charges reports the dipole
    of its monopoles about the dataset's origin plus its atomic dipoles."""
    atoms, _ = setup_system
    lr_dataset_info = dataset_info.model_copy(
        update={"long_range_cutoff_angstrom": 5.0, "multipole_origin": "center_of_mass"}
    )
    force_field = ForceField.from_mlip_network(
        build_polar_model(
            Mace,
            mace_config.model_copy(update={"num_layers": 1}),
            lr_dataset_info,
            num_layers=1,
        ),
        Properties(energy=True, forces=True, partial_charges=True),
        seed=0,
    )
    graph = _lr_graph(atoms, lr_dataset_info).replace_globals(charge=jnp.array([1.0]))
    result = force_field.calculate(graph)

    charges = np.asarray(result.nodes.partial_charges)
    np.testing.assert_allclose(charges.sum(), 1.0, atol=1e-4)
    atomic_dipoles = np.asarray(result.nodes.features["atomic_dipoles"])
    assert np.abs(atomic_dipoles).max() > 0
    expected = np.einsum(
        "i,ij->j", charges, atoms.get_positions() - atoms.get_center_of_mass()
    ) + atomic_dipoles.sum(0)
    np.testing.assert_allclose(result.globals.dipole_moment[0], expected, atol=1e-4)
    assert result.globals.non_corrected_charge is None
