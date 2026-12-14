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


from typing import Any, TypeAlias

import ase
import numpy as np
import pydantic
from ase.calculators.calculator import PropertyNotImplementedError
from ase.data import atomic_numbers as ase_atomic_numbers_map
from typing_extensions import Self

from mlip.data.chemical_systems_readers.defaults import DEFAULT_PROPERTY_KEY_MAPPING

Positions: TypeAlias = np.ndarray  # [num_nodes, 3]
Forces: TypeAlias = np.ndarray  # [num_nodes, 3]
AtomicNumbers: TypeAlias = np.ndarray  # [num_nodes]
Cell: TypeAlias = np.ndarray  # [3, 3]
Stress: TypeAlias = np.ndarray  # [3, 3]
Hessian: TypeAlias = np.ndarray  # [num_nodes, 3, num_nodes, 3]
PartialCharges: TypeAlias = np.ndarray  # [num_nodes]
Charge: TypeAlias = int
SpinMultiplicity: TypeAlias = int
DipoleMoment: TypeAlias = np.ndarray  # [3]
ExternalCharges: TypeAlias = np.ndarray  # [num_external]
ExternalChargePositions: TypeAlias = np.ndarray  # [num_external, 3]
ExternalChargeForces: TypeAlias = np.ndarray  # [num_external, 3]

REMAP_STRESS = None
STRESS_PREFACTOR = 1.0


def _as_float_array(
    value: Any | None, name: str, row_size: int | None = None
) -> np.ndarray | None:
    """Converts an `atoms.info` entry to a float array, unflattening its rows.

    extxyz stores info arrays flattened, so a `(M, row_size)` array may come back
    with shape `(M * row_size,)`. With `row_size=None` the result is flattened.
    """
    if value is None:
        return None
    array = np.asarray(value, dtype=float)
    if row_size is None:
        return array.reshape(-1)
    if array.size % row_size != 0:
        raise ValueError(
            f"{name} must hold {row_size} values per entry, got {array.size} "
            f"values with shape {array.shape}."
        )
    return array.reshape(-1, row_size)


class ChemicalSystem(pydantic.BaseModel):
    """A single atomic configuration with optional reference properties.

    Represents one snapshot of an atomistic system as produced by dataset readers
    (e.g. ExtXYZ, HDF5). Downstream, each `ChemicalSystem` is converted into a
    graph representation for model training or inference via
    `Graph.from_chemical_system`.

    Validates on construction that positions, forces, cell, and stress arrays
    have mutually consistent shapes.

    Attributes:
        atomic_numbers: Atomic numbers (Z) for every atom, shape `(N,)`.
        positions: Cartesian coordinates in Angstrom, shape `(N, 3)`.
        energy: Reference total energy in eV.
        forces: Reference per-atom forces in eV/Angstrom, shape `(N, 3)`.
        stress: Reference stress tensor in eV/Angstrom^3, shape `(3, 3)`.
        hessian: Reference energy Hessian matrix in eV/Angstrom^2, shape `(N, 3, N, 3)`
        cell: Unit-cell lattice vectors, shape `(3, 3)`.
        pbc: Per-axis periodic boundary conditions.
        weight: Relative weight of this configuration in the training loss
            (default 1.0).
        partial_charges: Atomic partial charges, shape `(N,)`.
        charge: Integer total system charge.
        spin_multiplicity: Integer total system spin multiplicity.
        dipole_moment: Dipole moment, shape `(3,)`.
        external_charges: Charges (e) of external point monopoles generating an
            applied potential, shape `(M,)`. Non-periodic systems only.
        external_charge_positions: Positions (Angstrom) of the external point
            monopoles, in the same frame as `positions`, shape `(M, 3)`.
        external_charge_forces: Reference forces (eV/Angstrom) acting on the
            external point monopoles, shape `(M, 3)`. Requires `external_charges`.
        extras: Arbitrary metadata that can be consumed by custom preprocessing
            steps.
    """

    model_config = pydantic.ConfigDict(arbitrary_types_allowed=True)

    atomic_numbers: AtomicNumbers
    positions: Positions  # Angstrom
    energy: float | None = None  # eV
    forces: Forces | None = None  # eV/Angstrom
    stress: Stress | None = None  # eV/Angstrom^3
    hessian: Hessian | None = None  # eV/Angstrom^2
    cell: Cell | None = None
    pbc: tuple[bool, bool, bool] | None = None
    weight: float = 1.0  # weight of config in loss
    partial_charges: PartialCharges | None = None
    charge: Charge | None = None
    spin_multiplicity: SpinMultiplicity | None = None
    dipole_moment: DipoleMoment | None = None
    external_charges: ExternalCharges | None = None  # e
    external_charge_positions: ExternalChargePositions | None = None  # Angstrom
    external_charge_forces: ExternalChargeForces | None = None  # eV/Angstrom
    extras: dict[str, Any] | None = None

    @pydantic.model_validator(mode="after")
    def validate_variable_shapes(self) -> Self:
        """Validates that positions and forces have the correct shape."""
        num_nodes = self.atomic_numbers.shape[0]

        if self.positions.shape != (num_nodes, 3):
            raise ValueError("Positions have incompatible shape.")

        if self.forces is not None and self.forces.shape != (num_nodes, 3):
            raise ValueError("Forces have incompatible shape.")

        if self.partial_charges is not None and self.partial_charges.shape != (
            num_nodes,
        ):
            raise ValueError("Partial charges have incompatible shape.")

        if self.dipole_moment is not None and self.dipole_moment.shape != (3,):
            raise ValueError("Dipole moment has incompatible shape.")

        expected_hessian_shape = (num_nodes, 3, num_nodes, 3)
        if self.hessian is not None and self.hessian.shape != expected_hessian_shape:
            raise ValueError("Hessian has incompatible shape.")

        return self

    @pydantic.model_validator(mode="after")
    def validate_external_charges(self) -> Self:
        """Validates the external point charges and their positions."""
        charges = self.external_charges
        positions = self.external_charge_positions
        if (charges is None) != (positions is None):
            raise ValueError(
                "external_charges and external_charge_positions must be given together."
            )
        if charges is None:
            if self.external_charge_forces is not None:
                raise ValueError(
                    "external_charge_forces requires external_charges and "
                    "external_charge_positions."
                )
            return self
        if charges.ndim != 1 or positions.shape != (charges.shape[0], 3):
            raise ValueError(
                "External charges have incompatible shapes: expected (M,) and "
                f"(M, 3), got {charges.shape} and {positions.shape}."
            )
        forces = self.external_charge_forces
        if forces is not None and forces.shape != positions.shape:
            raise ValueError(
                f"External charge forces must have shape {positions.shape} to match "
                f"the external charges, got {forces.shape}."
            )
        # Checks the field's presence, not its values: the one place where
        # all-zero external charges do not mean "no field".
        if self.pbc is not None and any(self.pbc):
            raise ValueError(
                "External charges are only supported for non-periodic systems, so "
                "a periodic structure refuses them, even all-zero ones. Remove "
                "`external_charges` and `external_charge_positions` from it."
            )
        return self

    @pydantic.field_validator("cell")
    @classmethod
    def validate_cell_shape(cls, value: Cell | None) -> Cell | None:
        """Validates that the cell has the correct shape."""
        if value is not None and value.shape != (3, 3):
            raise ValueError("Cell must be of shape 3x3.")
        return value

    @pydantic.field_validator("stress")
    @classmethod
    def validate_stress_shape(cls, value: Stress | None) -> Stress | None:
        """Validates that the stress has the correct shape."""
        if value is not None and value.shape != (3, 3):
            raise ValueError("Stress must be of shape 3x3.")
        return value

    @classmethod
    def from_ase_atoms(
        cls,
        atoms: ase.Atoms,
        get_property_fields: bool = True,
        property_name_mapping: dict[str, str] | None = None,
    ) -> Self:
        """Create a :class:`ChemicalSystem` from an :class:`ase.Atoms` object.

        Extracts atomic numbers, positions, cell, and periodic boundary
        conditions directly. Energy, forces, and stress are read from the
        attached calculator if available; otherwise they default to `None`. For the
        energy, forces, stress, and external charge forces, this can be disabled by
        setting `get_property_fields=False` in the keyword arguments.

        Args:
            atoms: An ASE `Atoms` object, optionally with a calculator
                   providing energy, forces, and/or stress.
            get_property_fields: Whether to also try fetching property fields like
                                 energy, forces, stress, and external charge forces
                                 from the atoms object.
                                 By default, this is set to `True`.
            property_name_mapping: Dictionary mapping from canonical property names used
                                   to access the targetted properties required by the
                                   chemical system. By default, field names are used as
                                   is. Currently, only "partial_charges", "charge",
                                   "spin_multiplicity", "dipole_moment",
                                   "external_charges",
                                   "external_charge_positions" and
                                   "external_charge_forces" are extracted through
                                   this mapping from ase.Atoms.

        Returns:
            A new `ChemicalSystem` instance.
        """
        if property_name_mapping is None:
            property_name_mapping = DEFAULT_PROPERTY_KEY_MAPPING

        def _safe_get(getter, **kwargs):
            """Try reading an ase.Atoms property and return None otherwise."""
            try:
                return getter(**kwargs)
            except (PropertyNotImplementedError, RuntimeError):
                # During inference, no calculator and no energy label
                # assigned raises RuntimeError
                return None

        atomic_numbers = np.array([
            ase_atomic_numbers_map[symbol] for symbol in atoms.symbols
        ])

        energy = forces = stress = None
        if get_property_fields:
            energy = _safe_get(atoms.get_potential_energy)
            forces = _safe_get(atoms.get_forces)
            stress = _safe_get(atoms.get_stress, voigt=False)

        cell = np.array(atoms.get_cell())
        pbc = atoms.get_pbc()

        partial_charges = atoms.info.get(property_name_mapping["partial_charges"], None)
        charge = atoms.info.get(property_name_mapping["charge"], None)
        spin_multiplicity = atoms.info.get(
            property_name_mapping["spin_multiplicity"], None
        )
        dipole_moment = atoms.info.get(property_name_mapping["dipole_moment"], None)
        external_charges = atoms.info.get(
            property_name_mapping["external_charges"], None
        )
        external_charge_positions = atoms.info.get(
            property_name_mapping["external_charge_positions"], None
        )
        # A label like `forces`: at inference it can be stale or sized for another
        # set of charges, so it is read only with the other property fields.
        external_charge_forces = None
        if get_property_fields:
            external_charge_forces = atoms.info.get(
                property_name_mapping["external_charge_forces"], None
            )
        external_charges = _as_float_array(external_charges, "external_charges")
        external_charge_positions = _as_float_array(
            external_charge_positions, "external_charge_positions", row_size=3
        )
        external_charge_forces = _as_float_array(
            external_charge_forces, "external_charge_forces", row_size=3
        )

        if energy is None:
            energy = 0.0

        if stress is not None:
            stress = STRESS_PREFACTOR * stress

            if REMAP_STRESS is not None:
                remap_stress = np.asarray(REMAP_STRESS)
                assert remap_stress.shape == (3, 3)
                assert remap_stress.dtype.kind == "i"
                stress = stress.flatten()[remap_stress]

            assert stress.shape == (3, 3)

        assert np.linalg.det(cell) >= 0.0

        return cls(
            atomic_numbers=atomic_numbers,
            positions=atoms.get_positions(),
            energy=energy,
            forces=forces,
            stress=stress,
            cell=cell,
            pbc=pbc,
            partial_charges=partial_charges,
            charge=charge,
            spin_multiplicity=spin_multiplicity,
            dipole_moment=dipole_moment,
            external_charges=external_charges,
            external_charge_positions=external_charge_positions,
            external_charge_forces=external_charge_forces,
        )
