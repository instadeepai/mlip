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

import logging
import warnings

import ase
import jax
import jax.numpy as jnp
import jax_md
import numpy as np
from jax import Array

from mlip.data.chemical_systems_readers.defaults import DEFAULT_PROPERTY_KEY_MAPPING
from mlip.data.helpers.filtering_utils import warn_defaulted_global
from mlip.models import ForceField

EXPLODED_TEMPERATURE_THRESHOLD = 1e6
logger = logging.getLogger("mlip")

# The `atoms.info` keys `ChemicalSystem.from_ase_atoms` reads these globals from,
# so the values resolved here are the ones the graph is built with.
_CHARGE_KEY = DEFAULT_PROPERTY_KEY_MAPPING["charge"]
_SPIN_MULTIPLICITY_KEY = DEFAULT_PROPERTY_KEY_MAPPING["spin_multiplicity"]
_PARTIAL_CHARGES_KEY = DEFAULT_PROPERTY_KEY_MAPPING["partial_charges"]


def has_simulation_exploded(temperatures: np.ndarray | float) -> bool:
    """Whether a simulation has exploded based on its temperature."""
    if isinstance(temperatures, float):
        temperatures = np.array([temperatures])

    if jnp.isnan(temperatures).any() or jnp.any(
        jnp.abs(temperatures) > EXPLODED_TEMPERATURE_THRESHOLD
    ):
        return True
    return False


def resolve_atoms_cell(atoms: ase.Atoms, box: float | list[float] | None) -> ase.Atoms:
    """Set the cell/PBCs on an `ase.Atoms` object from a config `box` value.

    If `atoms` already has a cell/PBC configured, this is left untouched.

    Args:
        atoms: The atomic structure to update, mutated in place.
        box: Specifies the PBCs to use if not already configured for `atoms`. A float
            (cubic box side-length), list of floats (lattice vector lengths), or `None`.

    Returns:
        The same atoms object, with `atoms.cell`/`atoms.pbc` resolved.
    """
    if np.any(atoms.cell) or np.any(atoms.pbc):
        logger.warning(
            "Ignoring `box` parameter as `atoms` already has PBC configured."
        )
        return atoms

    if isinstance(box, float):
        atoms.cell = np.eye(3) * box
        atoms.pbc = True
    elif isinstance(box, list):
        atoms.cell = np.diag(np.array(box))
        atoms.pbc = True
    else:
        atoms.cell = None
        atoms.pbc = False

    return atoms


def warn_unused_external_charge_forces(atoms: ase.Atoms | list[ase.Atoms]) -> None:
    """Warn that a simulation leaves `atoms.info["external_charge_forces"]` aside.

    The forces on the external charges are a reference label: a simulation neither
    uses nor updates them, so they go stale as soon as the external charges change.

    Args:
        atoms: The structure(s) a simulation starts from.
    """
    atoms_list = atoms if isinstance(atoms, list) else [atoms]
    if any("external_charge_forces" in a.info for a in atoms_list):
        warnings.warn(
            '`atoms.info["external_charge_forces"]` is a reference label: the '
            "simulation neither uses nor updates it, so it goes stale when the "
            "external charges change.",
            stacklevel=3,
        )


def resolve_charge_and_spin_multiplicity(
    atoms: ase.Atoms | list[ase.Atoms],
    force_field: ForceField,
    set_none_charge_to_zero: bool,
    set_none_spin_multiplicity_to_one: bool,
) -> ase.Atoms | list[ase.Atoms]:
    """Resolve the per-graph globals onto one or more `ase.Atoms`.

    Both globals are resolved whatever the model consumes: a structure keeps any
    value it specifies, and a missing one defaults to charge 0 / multiplicity 1
    with a warning. With a defaulting flag off, a missing value is left unset
    instead, and a model that consumes it raises when it is evaluated. The given
    `Atoms` are modified in place: resolved values are written into their
    `atoms.info`.

    Args:
        atoms: The atomic structure(s) whose globals are resolved.
        force_field: The force field used in the simulation.
        set_none_charge_to_zero: Whether to treat a missing total charge as 0.
        set_none_spin_multiplicity_to_one: Whether to treat a missing spin
            multiplicity as 1.

    Returns:
        The atoms object(s), with the resolved `atoms.info` entries populated.
    """
    # An attached `InferenceContext` tags these globals onto every graph itself
    # (see `apply_inference_context_to_graph`), so the structures need not carry
    # one it supplies. Its field names match the global names.
    inference_context = getattr(force_field, "inference_context", None)
    resolve_charge = inference_context is None or inference_context.charge is None
    resolve_spin = (
        inference_context is None or inference_context.spin_multiplicity is None
    )

    if not resolve_charge and not resolve_spin:
        return atoms

    structures = atoms if isinstance(atoms, list) else [atoms]
    if resolve_charge and set_none_charge_to_zero:
        # A structure carrying partial charges has its total derived from them
        # rather than defaulted, so it is not what this warns about.
        defaulted = sum(
            structure.info.get(_CHARGE_KEY) is None
            and structure.info.get(_PARTIAL_CHARGES_KEY) is None
            for structure in structures
        )
        if defaulted:
            warn_defaulted_global(
                defaulted,
                "Input system has no total charge assigned, and "
                "`set_none_charge_to_zero=True`, so it was set to 0",
            )
    if resolve_spin and set_none_spin_multiplicity_to_one:
        defaulted = sum(
            structure.info.get(_SPIN_MULTIPLICITY_KEY) is None
            for structure in structures
        )
        if defaulted:
            warn_defaulted_global(
                defaulted,
                "Input system has no spin multiplicity assigned, and "
                "`set_none_spin_multiplicity_to_one=True`, so it was set to 1 "
                "(a closed-shell singlet)",
            )

    if isinstance(atoms, list):
        return [
            _resolve_charge_and_spin_multiplicity(
                a,
                resolve_charge,
                resolve_spin,
                set_none_charge_to_zero,
                set_none_spin_multiplicity_to_one,
            )
            for a in atoms
        ]
    return _resolve_charge_and_spin_multiplicity(
        atoms,
        resolve_charge,
        resolve_spin,
        set_none_charge_to_zero,
        set_none_spin_multiplicity_to_one,
    )


def _resolve_charge_and_spin_multiplicity(
    atoms: ase.Atoms,
    resolve_charge: bool,
    resolve_spin: bool,
    set_none_charge_to_zero: bool,
    set_none_spin_multiplicity_to_one: bool,
) -> ase.Atoms:
    if resolve_charge and atoms.info.get(_CHARGE_KEY) is None:
        charge = _resolve_charge(atoms, set_none_charge_to_zero)
        if charge is not None:
            atoms.info[_CHARGE_KEY] = charge

    if (
        resolve_spin
        and set_none_spin_multiplicity_to_one
        and atoms.info.get(_SPIN_MULTIPLICITY_KEY) is None
    ):
        atoms.info[_SPIN_MULTIPLICITY_KEY] = 1

    return atoms


def _resolve_charge(atoms: ase.Atoms, set_none_charge_to_zero: bool) -> int | None:
    """The total charge for a structure that does not specify one, if any.

    Per-node partial charges, where present, sum to the total charge, so they are
    preferred over the default.
    """
    partial_charges = atoms.info.get(_PARTIAL_CHARGES_KEY)
    if partial_charges is not None:
        return int(np.round(np.sum(partial_charges)))

    return 0 if set_none_charge_to_zero else None


def _apply_box_transform(box: Array, R: Array) -> Array:
    """High-precision replacement for `jax_md.space.raw_transform`.

    Used to prevent compounding errors when using `raw_transform` with lower precision.
    """
    with jax.default_matmul_precision("highest"):
        return jax_md.space.raw_transform(box, R)


def fractional_to_positions(
    positions: np.ndarray | list[np.ndarray],
    box: np.ndarray | list[np.ndarray],
) -> np.ndarray | list[np.ndarray]:
    """Convert fractional coordinates to real-space positions.

    Args:
        positions: Fractional positions. Either a single array or a list.
        box: Box-representation of the system cell. Either a single array or a list.

    Returns:
        Real-space positions with the same structure as the input.
    """

    def _to_real(pos: np.ndarray, b: np.ndarray) -> np.ndarray:
        return _apply_box_transform(b, pos).astype(pos.dtype)

    return jax.tree.map(_to_real, positions, box)


def positions_to_fractional(
    positions: np.ndarray | list[np.ndarray],
    box: np.ndarray | list[np.ndarray],
) -> np.ndarray | list[np.ndarray]:
    """Convert real-space positions to fractional coordinates.

    Args:
        positions: Real-space positions. Either a single array or a list.
        box: Box-representation of the system cell. Either a single array or a list.

    Returns:
        Fractional positions with the same structure as the input.
    """

    def _to_frac(pos: np.ndarray, b: np.ndarray) -> np.ndarray:
        return _apply_box_transform(jax_md.space.inverse(b), pos).astype(pos.dtype)

    return jax.tree.map(_to_frac, positions, box)
