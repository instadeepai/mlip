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
import numpy as np
import pytest

from mlip.data import GraphDatasetBuilderConfig
from mlip.data.chemical_systems_readers.hdf5_reader import Hdf5Reader
from mlip.data.single_graph_dataset_builder import SingleGraphDatasetBuilder
from mlip.inference import run_batched_inference
from mlip.simulation.ase.mlip_ase_calculator import MLIPForceFieldASECalculator

# External charges reach a model through three separate routes: a training
# dataset read from HDF5 through a reader key mapping, batched inference over
# `atoms.info`, and the ASE calculator over `atoms.info`. Each pads and batches
# them on its own, so this test feeds the same structures through all three.

MM_CHARGES = [[0.4, -0.8, 0.4], [1.0], [-0.5, 0.5]]


def _training_energies(filepath, mapping, force_field):
    reader = Hdf5Reader(filepaths=filepath, property_name_mapping=mapping)
    builder_config = GraphDatasetBuilderConfig(
        graph_cutoff_angstrom=force_field.cutoff_distance,
        long_range_cutoff_angstrom=force_field.long_range_cutoff_distance,
        batch_size=len(MM_CHARGES),
    )
    dataset = SingleGraphDatasetBuilder(
        reader, builder_config, dataset_info=force_field.dataset_info
    ).get_dataset(prefetch=False)
    # Jitted, as in training and in the other two paths: in float32, eager and
    # jitted evaluations of a polar model differ by up to ~1e-4 relative.
    jitted_force_field = jax.jit(force_field)
    # The builder may split the structures over several batches; keep the real
    # graphs of each, in order (the dataset is not shuffled).
    energies = [
        np.asarray(jitted_force_field(batch).energy)[np.asarray(batch.graph_mask())]
        for batch in dataset
    ]
    return np.concatenate(energies)


def _atoms_with_info(systems, atoms):
    atoms_list = []
    for system in systems:
        with_info = atoms.copy()
        with_info.info["charge"] = 0
        with_info.info["spin_multiplicity"] = 1
        with_info.info["external_charges"] = system.external_charges
        with_info.info["external_charge_positions"] = system.external_charge_positions
        atoms_list.append(with_info)
    return atoms_list


def test_external_charges_give_the_same_energy_on_every_path(
    tmp_path, polar_force_field, setup_system, write_mm_layout_hdf5, mm_layout_mapping
):
    filepath = write_mm_layout_hdf5(tmp_path / "mm.hdf5", MM_CHARGES)
    systems = Hdf5Reader(
        filepaths=filepath, property_name_mapping=mm_layout_mapping
    ).load()
    atoms_list = _atoms_with_info(systems, setup_system[0])

    training = _training_energies(filepath, mm_layout_mapping, polar_force_field)

    # batch_size=2 splits the structures across batches with different counts.
    inference = [
        prediction.energy
        for prediction in run_batched_inference(
            atoms_list, polar_force_field, batch_size=2
        )
    ]

    calculator = MLIPForceFieldASECalculator(atoms_list[0], 1.5, polar_force_field)
    ase = []
    for atoms in atoms_list:
        calculator.calculate(atoms, ["energy"])
        ase.append(calculator.results["energy"])

    np.testing.assert_allclose(inference, training, rtol=1e-5)
    np.testing.assert_allclose(ase, training, rtol=1e-5)

    # Guard against a vacuous pass: without its charges, the molecule's energy
    # differs from every structure's. The ASE calculator takes a structure
    # without external charges after seeing some (padded with zero charges).
    bare_atoms = setup_system[0].copy()
    bare_atoms.info["charge"] = 0
    bare_atoms.info["spin_multiplicity"] = 1
    calculator.calculate(bare_atoms, ["energy"])
    assert not np.any(np.isclose(training, calculator.results["energy"], rtol=1e-6))


def test_batched_inference_with_external_charge_forces(
    tmp_path, polar_force_field, setup_system, write_mm_layout_hdf5, mm_layout_mapping
):
    """Forces on the external charges of some structures only are filled for the
    others, and do not change the predictions; forces sized for another set of
    charges are refused, naming the structure."""
    filepath = write_mm_layout_hdf5(tmp_path / "mm.hdf5", MM_CHARGES)
    systems = Hdf5Reader(
        filepaths=filepath, property_name_mapping=mm_layout_mapping
    ).load()
    atoms_list = _atoms_with_info(systems, setup_system[0])

    def _energies():
        return [
            prediction.energy
            for prediction in run_batched_inference(
                atoms_list, polar_force_field, batch_size=len(atoms_list)
            )
        ]

    expected = _energies()
    atoms_list[0].info["external_charge_forces"] = np.zeros((len(MM_CHARGES[0]), 3))
    np.testing.assert_allclose(_energies(), expected)

    atoms_list[1].info["external_charge_forces"] = np.zeros((len(MM_CHARGES[1]) + 1, 3))
    match = "(?s)index 1: .*External charge forces must have shape"
    with pytest.raises(ValueError, match=match):
        run_batched_inference(atoms_list, polar_force_field, batch_size=2)
