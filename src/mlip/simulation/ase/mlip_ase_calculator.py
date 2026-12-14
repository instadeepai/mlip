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
from math import ceil

import jax
import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from mlip.data.chemical_system import ChemicalSystem
from mlip.data.chemical_systems_readers.defaults import DEFAULT_PROPERTY_KEY_MAPPING
from mlip.data.helpers.dynamically_batch import dynamically_batch
from mlip.graph import Graph
from mlip.graph.batching_helpers import pad_external_charges
from mlip.graph.edge_ordering import DEFAULT_EDGE_ORDERING
from mlip.models import ForceField
from mlip.simulation.utils import warn_unused_external_charge_forces

logger = logging.getLogger("mlip")

# The `atoms.info` keys `ChemicalSystem.from_ase_atoms` reads the external charges
# from, so that `check_state` watches the keys the graph is built from.
_EXTERNAL_CHARGE_KEYS = tuple(
    DEFAULT_PROPERTY_KEY_MAPPING[name]
    for name in ("external_charges", "external_charge_positions")
)


def _external_charges_differ(atoms_a: Atoms, atoms_b: Atoms) -> bool:
    """Whether two structures carry different external charges in `atoms.info`."""
    for key in _EXTERNAL_CHARGE_KEYS:
        value_a, value_b = atoms_a.info.get(key), atoms_b.info.get(key)
        if (value_a is None) != (value_b is None):
            return True
        if value_a is not None and not np.array_equal(
            np.asarray(value_a), np.asarray(value_b)
        ):
            return True
    return False


class MLIPForceFieldASECalculator(Calculator):
    """Atomic Simulation Environment (ASE) Calculator for JAX models.

    Implemented properties are energy, forces, and partial charges (if the underlying
    force field predicts it).
    """

    implemented_properties = [
        "energy",
        "forces",
        "charges",
    ]

    def __init__(
        self,
        atoms: Atoms,
        edge_capacity_multiplier: float,
        force_field: ForceField,
        allow_nodes_to_change: bool = False,
        node_capacity_multiplier: float = 1.0,
    ) -> None:
        """Constructor.

        Args:
            atoms: Initial atomic structure.
            edge_capacity_multiplier: Factor to multiply the number of edges by to
                                      obtain the edge capacity including padding.
            force_field: Force field model used to compute the predictions.
            allow_nodes_to_change: Whether the number or types of atoms/nodes may
                                   change for the same instance of this class. Defaults
                                   to `False`. If this is set to false, the node
                                   capacity multiplier will not be updated correctly,
                                   and an error will be raised if the number of nodes
                                   does change between calls to the calculate function.
            node_capacity_multiplier: Factor to multiply the number of nodes by to
                                      obtain the node capacity including padding.
                                      Defaults to 1.0.
        """
        self.atoms = atoms
        self.num_atoms = len(self.atoms)
        self.model_apply_fun = jax.jit(force_field.calculate)
        self.model_params = force_field.params
        self.graph_cutoff_angstrom = force_field.cutoff_distance
        self.long_range_cutoff_angstrom = force_field.long_range_cutoff_distance
        self.allowed_atomic_numbers = force_field.allowed_atomic_numbers
        self.edge_capacity_multiplier = edge_capacity_multiplier
        self.allow_nodes_to_change = allow_nodes_to_change
        self.node_capacity_multiplier = node_capacity_multiplier
        self.force_field = force_field

        warn_unused_external_charge_forces(self.atoms)
        chem_system = ChemicalSystem.from_ase_atoms(self.atoms)
        self.base_graph = Graph.from_chemical_system(
            chem_system,
            self.graph_cutoff_angstrom,
            long_range_cutoff_angstrom=self.long_range_cutoff_angstrom,
            ordering=DEFAULT_EDGE_ORDERING,
        )
        # The calculator does not implement stress (see `implemented_properties`).
        force_field.check_graph_compatible(self.base_graph, stress_is_returned=False)
        # Whether the force field takes an external field depends only on the force
        # field, so once one structure carrying it has passed, later ones need no
        # check (see `_prepare_graph`).
        self._external_charges_checked = self.base_graph.has_nonzero_external_charges()

        num_edges = len(self.base_graph.senders)
        self.current_edge_capacity = ceil(self.edge_capacity_multiplier * num_edges)
        self.current_node_capacity = ceil(
            self.node_capacity_multiplier * len(self.atoms)
        )
        if self.long_range_cutoff_angstrom is not None:
            num_long_range_edges = len(self.base_graph.senders_long_range)
            self.current_long_range_edge_capacity = ceil(
                self.edge_capacity_multiplier * num_long_range_edges
            )
        else:
            self.current_long_range_edge_capacity = None
        # Sized from the initial structure like the edges, or from the first
        # structure carrying external charges (see `_pad_external_charges`).
        self.current_external_charge_capacity: int | None = None
        external_charges = self.base_graph.globals.external_charges
        if external_charges is not None:
            self.current_external_charge_capacity = ceil(
                self.edge_capacity_multiplier * external_charges.shape[-1]
            )
        Calculator.__init__(self)

    def _prepare_graph(self, atoms: Atoms) -> Graph:
        """Prepare a batched Graph object for the given atoms.

        Args:
            atoms: The atoms object.
        Returns:
            The prepared graph, batched with a dummy graph for prediction.
        """
        chem_system = ChemicalSystem.from_ase_atoms(atoms, get_property_fields=False)

        graph = Graph.from_chemical_system(
            chem_system,
            self.graph_cutoff_angstrom,
            long_range_cutoff_angstrom=self.long_range_cutoff_angstrom,
            ordering=DEFAULT_EDGE_ORDERING,
        )
        if self.allow_nodes_to_change:
            self.force_field.check_graph_compatible(graph, stress_is_returned=False)
        else:
            # With fixed nodes, the constructor already checked the atoms. Of what
            # it checked, only the total charge can change on a later structure,
            # and a check of it is a set lookup, so it runs at every step.
            self.force_field.check_total_charge_compatible(graph)
            if (
                not self._external_charges_checked
                and graph.has_nonzero_external_charges()
            ):
                # An external field can also appear on a later structure, but
                # whether the force field takes one depends only on the force
                # field, so it is checked once.
                self.force_field.check_external_charges_compatible(
                    stress_is_returned=False
                )
                self._external_charges_checked = True

        if not self.allow_nodes_to_change:
            if len(atoms) != len(self.atoms):
                raise RuntimeError(
                    "The number of nodes changed in between two 'calculate' calls, but "
                    "'allow_nodes_to_change=False' was set."
                )

        # See if padding still enough
        num_edges = len(graph.senders)
        if self.current_edge_capacity < num_edges:
            self.current_edge_capacity = ceil(self.edge_capacity_multiplier * num_edges)
            logger.debug(
                "The edge capacity has been reset to %s.", self.current_edge_capacity
            )
        if self.allow_nodes_to_change and self.current_node_capacity < len(atoms):
            self.current_node_capacity = ceil(
                self.node_capacity_multiplier * len(atoms)
            )
            logger.debug(
                "The node capacity has been reset to %s.", self.current_node_capacity
            )
        n_edge_long_range = None
        if self.long_range_cutoff_angstrom is not None:
            num_long_range_edges = len(graph.senders_long_range)
            if self.current_long_range_edge_capacity < num_long_range_edges:
                self.current_long_range_edge_capacity = ceil(
                    self.edge_capacity_multiplier * num_long_range_edges
                )
                logger.debug(
                    "The long-range edge capacity has been reset to %s.",
                    self.current_long_range_edge_capacity,
                )
            n_edge_long_range = self.current_long_range_edge_capacity + 1

        graph = self._pad_external_charges(graph)

        # Batch with dummy to ensure fixed size nodes and edges between calls
        batched_graph = next(
            dynamically_batch(
                [graph],
                n_node=self.current_node_capacity + 1,
                n_edge=self.current_edge_capacity + 1,
                n_graph=2,
                n_edge_long_range=n_edge_long_range,
            )
        )

        return batched_graph

    def _pad_external_charges(self, graph: Graph) -> Graph:
        """Pad the graph's external charges to the current capacity.

        The number of external charges may change between calls (e.g. an MM
        environment re-cut around a moving region). Padding to a capacity that
        only grows when exceeded keeps the input shapes, and so the compiled
        model, fixed. The capacity is sized from the initial structure, or from the
        first structure carrying external charges if the initial one has none. Once
        it is set, structures without external charges are padded with zero charges
        too.
        """
        external_charges = graph.globals.external_charges
        if external_charges is None and self.current_external_charge_capacity is None:
            return graph
        num_charges = 0 if external_charges is None else external_charges.shape[-1]
        capacity = self.current_external_charge_capacity
        if capacity is None or capacity < num_charges:
            self.current_external_charge_capacity = ceil(
                self.edge_capacity_multiplier * num_charges
            )
            logger.debug(
                "The external charge capacity has been reset to %s.",
                self.current_external_charge_capacity,
            )
        return pad_external_charges(
            [graph], num_charges=self.current_external_charge_capacity
        )[0]

    def check_state(self, atoms: Atoms, tol: float = 1e-15) -> list[str]:
        """List what changed since the last calculation.

        Extends ASE's check, which ignores `atoms.info`, with the external charges
        stored there, so new charges on unmoved atoms are not served stale results.
        """
        system_changes = super().check_state(atoms, tol=tol)
        if self.atoms is not None and _external_charges_differ(self.atoms, atoms):
            system_changes.append("external_charges")
        return system_changes

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: list[str] | None = None,
        system_changes: list[str] = all_changes,
    ) -> None:
        """Compute properties and save them in results dictionary for ASE simulation.

        Args:
            atoms: Atomic structure. Defaults to `None`.
            properties: List of what needs to be calculated.
                        Can be any combination of `"energy"`, `"forces"`.
                        Defaults to `None`.
            system_changes: List of what has changed since last calculation.
                            Can be any combination of these six: `"positions"`,
                            `"numbers"`, `"cell"`, `"pbc"`, `"initial_charges"`
                            and `"initial_magmoms"`.
                            Defaults to `ase.calculators.calculator.all_changes`.
        """
        if atoms is None:
            raise ValueError("Variable atoms should not be None.")
        if properties is None:
            properties = ["energy", "forces"]
        Calculator.calculate(self, atoms, properties, system_changes)
        # `Atoms.copy` shares the `info` arrays, so `check_state` would compare
        # charges edited in place against themselves.
        for key in _EXTERNAL_CHARGE_KEYS:
            if self.atoms.info.get(key) is not None:
                self.atoms.info[key] = np.array(self.atoms.info[key])

        batched_graph = self._prepare_graph(atoms)

        # Run predictions
        predictions = self.model_apply_fun(batched_graph).to_prediction()

        energy = (
            predictions.energy[0] if predictions.energy.shape else predictions.energy
        )
        self.results["energy"] = np.array(energy)

        if predictions.forces is not None:
            self.results["forces"] = np.array(predictions.forces)[: len(atoms), :]

        if predictions.partial_charges is not None:
            self.results["charges"] = np.array(predictions.partial_charges)[
                : len(atoms)
            ]
