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

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from pydantic import ValidationError

from mlip.data.chemical_system import ChemicalSystem


class TestChemicalSystemValidation:
    def test_valid_full_construction(self):
        system = ChemicalSystem(
            atomic_numbers=np.array([1, 8]),
            positions=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
            energy=-1.0,
            forces=np.array([[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]]),
            stress=np.eye(3) * 0.01,
            cell=np.eye(3) * 10.0,
            pbc=(True, True, True),
        )
        assert len(system.atomic_numbers) == 2
        assert system.energy == -1.0

    def test_valid_minimal_construction(self):
        system = ChemicalSystem(
            atomic_numbers=np.array([1, 6]),
            positions=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        )
        assert system.energy is None
        assert system.forces is None
        assert system.stress is None
        assert system.cell is None

    def test_mismatched_positions_shape(self):
        with pytest.raises(ValidationError, match="Positions have incompatible shape"):
            ChemicalSystem(
                atomic_numbers=np.array([1, 8]),
                positions=np.array([[0.0, 0.0, 0.0]]),  # 1 row, need 2
            )

    def test_mismatched_forces_shape(self):
        with pytest.raises(ValidationError, match="Forces have incompatible shape"):
            ChemicalSystem(
                atomic_numbers=np.array([1, 8]),
                positions=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
                forces=np.array([[0.1, 0.0, 0.0]]),  # 1 row, need 2
            )

    def test_wrong_cell_shape(self):
        with pytest.raises(ValidationError, match="Cell must be of shape 3x3"):
            ChemicalSystem(
                atomic_numbers=np.array([1]),
                positions=np.array([[0.0, 0.0, 0.0]]),
                cell=np.eye(4),
            )

    def test_wrong_stress_shape(self):
        with pytest.raises(ValidationError, match="Stress must be of shape 3x3"):
            ChemicalSystem(
                atomic_numbers=np.array([1]),
                positions=np.array([[0.0, 0.0, 0.0]]),
                stress=np.zeros((6,)),
            )

    def test_mismatched_partial_charges_shape(self):
        with pytest.raises(
            ValidationError, match="Partial charges have incompatible shape"
        ):
            ChemicalSystem(
                atomic_numbers=np.array([1, 8, 6]),
                positions=np.zeros((3, 3)),
                partial_charges=np.array([0.1]),  # 1 value, need 3
            )

    def test_mismatched_dipole_moment_shape(self):
        with pytest.raises(
            ValidationError, match="Dipole moment has incompatible shape"
        ):
            ChemicalSystem(
                atomic_numbers=np.array([1, 8]),
                positions=np.zeros((2, 3)),
                dipole_moment=np.array([0.1, 0.2]),  # 2 values, need 3
            )

    def test_mismatched_hessian_shape(self):
        with pytest.raises(ValidationError, match="Hessian has incompatible shape"):
            ChemicalSystem(
                atomic_numbers=np.array([1, 8]),
                positions=np.zeros((2, 3)),
                hessian=np.zeros((2, 3, 2, 3, 1)),
            )

    def test_extra_kwargs_silently_ignored(self):
        system = ChemicalSystem(
            atomic_numbers=np.array([1]),
            positions=np.array([[0.0, 0.0, 0.0]]),
            atomic_species=np.array([0]),  # no longer a field, should be ignored
        )
        assert not hasattr(system, "atomic_species")


class TestFromAseAtoms:
    def test_without_calculator(self):
        atoms = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
        system = ChemicalSystem.from_ase_atoms(atoms)
        np.testing.assert_array_equal(system.atomic_numbers, [1, 1])
        assert system.energy == 0.0  # default when no calculator
        assert system.forces is None
        assert system.stress is None

    def test_with_single_point_calculator(self):
        atoms = Atoms("NaCl", positions=[[0, 0, 0], [2.0, 0, 0]])
        energy = -5.0
        forces = np.array([[0.1, 0.2, 0.3], [-0.1, -0.2, -0.3]])
        stress = np.eye(3) * 0.01
        calc = SinglePointCalculator(atoms, energy=energy, forces=forces, stress=stress)
        atoms.calc = calc
        system = ChemicalSystem.from_ase_atoms(atoms)
        assert system.energy == energy
        np.testing.assert_array_almost_equal(system.forces, forces)
        np.testing.assert_array_equal(system.atomic_numbers, [11, 17])

    def test_cell_and_pbc_extracted(self):
        atoms = Atoms("H", positions=[[0, 0, 0]], cell=[5, 5, 5], pbc=True)
        system = ChemicalSystem.from_ase_atoms(atoms)
        assert system.cell is not None
        assert system.cell.shape == (3, 3)


def _water_atoms() -> Atoms:
    return Atoms("OH2", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])


def test_chemical_system_accepts_external_charges():
    atoms = _water_atoms()
    atoms.info["external_charges"] = np.array([1.0, -0.5])
    # extxyz flattens info arrays, so a flat positions array must be accepted.
    atoms.info["external_charge_positions"] = np.array([0.0, 0.0, 5.0, 3.0, 0.0, 0.0])
    system = ChemicalSystem.from_ase_atoms(atoms)
    np.testing.assert_allclose(system.external_charges, [1.0, -0.5])
    assert system.external_charge_positions.shape == (2, 3)
    np.testing.assert_allclose(system.external_charge_positions[1], [3.0, 0.0, 0.0])


@pytest.mark.parametrize(
    "info_key", ["external_charge_positions", "external_charge_forces"]
)
def test_flat_external_charge_array_not_divisible_by_three(info_key):
    atoms = _water_atoms()
    atoms.info["external_charges"] = np.array([1.0])
    atoms.info["external_charge_positions"] = np.array([0.0, 0.0, 5.0])
    atoms.info[info_key] = np.array([0.0, 0.0, 5.0, 1.0])
    with pytest.raises(ValueError, match=f"{info_key} must hold 3 values"):
        ChemicalSystem.from_ase_atoms(atoms)


def test_chemical_system_reads_flat_external_charge_forces():
    atoms = _water_atoms()
    atoms.info["external_charges"] = np.array([1.0, -0.5])
    atoms.info["external_charge_positions"] = np.array([0.0, 0.0, 5.0, 3.0, 0.0, 0.0])
    # extxyz flattens info arrays, so a flat forces array must be accepted.
    atoms.info["external_charge_forces"] = np.array([0.1, 0.0, 0.0, 0.0, 0.2, 0.0])
    system = ChemicalSystem.from_ase_atoms(atoms)
    assert system.external_charge_forces.shape == (2, 3)
    np.testing.assert_allclose(system.external_charge_forces[1], [0.0, 0.2, 0.0])


def test_external_charge_forces_are_a_property_field():
    """At inference the forces in `atoms.info` can be stale, sized for an earlier
    set of charges, so they are read only with the other labels."""
    atoms = _water_atoms()
    atoms.info["external_charges"] = np.array([1.0])
    atoms.info["external_charge_positions"] = np.array([[0.0, 0.0, 5.0]])
    atoms.info["external_charge_forces"] = np.zeros((2, 3))

    system = ChemicalSystem.from_ase_atoms(atoms, get_property_fields=False)
    assert system.external_charge_forces is None

    with pytest.raises(ValidationError, match="External charge forces must have shape"):
        ChemicalSystem.from_ase_atoms(atoms)


def test_chemical_system_external_charges_require_positions():
    atoms = _water_atoms()
    with pytest.raises(ValueError, match="together"):
        ChemicalSystem(
            atomic_numbers=atoms.numbers,
            positions=atoms.positions,
            external_charges=np.array([1.0]),
        )


def test_chemical_system_external_charge_forces_require_charges():
    atoms = _water_atoms()
    with pytest.raises(ValueError, match="external_charge_forces requires"):
        ChemicalSystem(
            atomic_numbers=atoms.numbers,
            positions=atoms.positions,
            external_charge_forces=np.zeros((1, 3)),
        )


def test_chemical_system_external_charge_forces_shape_mismatch():
    atoms = _water_atoms()
    with pytest.raises(ValueError, match="External charge forces"):
        ChemicalSystem(
            atomic_numbers=atoms.numbers,
            positions=atoms.positions,
            external_charges=np.array([1.0, 2.0]),
            external_charge_positions=np.zeros((2, 3)),
            external_charge_forces=np.zeros((3, 3)),
        )


def test_chemical_system_external_charges_shape_mismatch():
    atoms = _water_atoms()
    with pytest.raises(ValueError, match="incompatible shapes"):
        ChemicalSystem(
            atomic_numbers=atoms.numbers,
            positions=atoms.positions,
            external_charges=np.array([1.0, 2.0]),
            external_charge_positions=np.zeros((3, 3)),
        )


@pytest.mark.parametrize("charge", [1.0, 0.0])
def test_chemical_system_external_charges_reject_pbc(charge):
    """A periodic structure refuses the field even when all zero, the exception to
    all-zero external charges meaning no field; the message says so."""
    atoms = _water_atoms()
    with pytest.raises(ValueError, match="(?s)non-periodic.*even all-zero.*Remove"):
        ChemicalSystem(
            atomic_numbers=atoms.numbers,
            positions=atoms.positions,
            cell=np.eye(3) * 10.0,
            pbc=(True, True, True),
            external_charges=np.array([charge]),
            external_charge_positions=np.zeros((1, 3)),
        )
