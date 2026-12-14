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

import e3nn_jax as e3nn
import flax.linen as nn
import jax.numpy as jnp
import numpy as np

from mlip.data import DatasetInfo
from mlip.graph import Graph
from mlip.models.electrostatics.charge_equilibration import FukuiEquilibrationBlock
from mlip.models.electrostatics.configs import PolarConfig
from mlip.models.electrostatics.electrostatic_blocks import (
    ElectrostaticPotentialGTOBlock,
    ExternalPotentialGTOBlock,
    LinearElectrostaticSourceBlock,
    NonLocalEnergyBlock,
    PolarMultipoleUpdateBlock,
)
from mlip.models.electrostatics.electrostatic_utils import (
    compute_external_charge_energy,
    compute_hartree_energy,
    total_source,
)
from mlip.models.electrostatics.gaussian_type_orbitals import GaussianTypeOrbitals
from mlip.models.mlip_network import MLIPNetwork
from mlip.typing.properties import Properties


class Polar(MLIPNetwork):
    """Backbone-agnostic polar long-range electrostatics network.

    Predicts per-node monopole and dipole moments (`electrostatic_source`) by
    equilibrating them against the electrostatic field they generate, and adds their
    Hartree energy to the `electrostatic_energy` graph global. Its only input is the
    backbone's `latent` feature, so every backbone drives it the same way.
    When the graph carries `globals.external_charges`, their applied potential is
    added to every potential feature and their interaction energy with the
    equilibrated sources to `electrostatic_energy`.

    Its spin-summed monopoles and dipoles are also written as the `partial_charges`
    and `atomic_dipoles` node features, so requiring `partial_charges` from a model
    with a polar tail outputs them and the dipole moment they imply. The tail is then
    the chain's only charge source: the backbone must not predict partial charges
    or use a Coulomb term.

    Attributes:
        config: Polar tail hyperparameters. `config.num_channels` is the
            multiplicity of the `latent` irreps (uniform across the 0e and 1o
            blocks); the species count comes from `dataset_info`.
        dataset_info: Dataset metadata (provides the allowed atomic numbers).
    """

    config: PolarConfig
    dataset_info: DatasetInfo

    Config = PolarConfig

    @property
    def available_properties(self) -> Properties:
        return Properties(stress=True, hessian=True, partial_charges=True)

    def setup(self) -> None:
        mp = self.config
        source_basis = GaussianTypeOrbitals(
            sigmas=mp.source_gto_widths, max_l=1, normalization_scheme="multipoles"
        )
        # Density-basis parameters for the Hartree energy.
        self.hartree_source_gto_width = mp.source_gto_widths[0]
        self.external_charge_gto_width = (
            self.hartree_source_gto_width
            if mp.external_charge_gto_width is None
            else mp.external_charge_gto_width
        )
        self.hartree_self_constants = (
            source_basis.self_energy_constants()[0]
            if mp.include_self_interaction
            else None
        )
        target_basis = GaussianTypeOrbitals(
            sigmas=mp.field_gto_widths,
            max_l=1,
            normalization_scheme="receiver",
        )
        num_spin_channels = 2 if mp.resolve_spin else 1
        num_radial = target_basis.num_radial
        hidden_irreps = f"{mp.num_channels}x0e + {mp.num_channels}x1o"
        potential_irreps = (
            f"{num_spin_channels * num_radial}x0e + {num_spin_channels * num_radial}x1o"
        )

        # Initial source readout from the backbone's `latent`, which its
        # `latent_projection` has canonicalized to `{C}x0e + {C}x1o`.
        self.source_block = LinearElectrostaticSourceBlock(
            latent_irreps=hidden_irreps,
            resolve_spin=mp.resolve_spin,
        )

        self.initial_fukui = FukuiEquilibrationBlock(
            weight_input_dim=mp.num_channels,
            mlp_hidden_dims=(),
            activation=nn.silu,
            apply_input_activation=True,
            kernel_init=nn.initializers.lecun_normal(),
            weight_mode=mp.fukui_weight_mode,
            resolve_spin=mp.resolve_spin,
        )
        self.long_range_blocks = [
            ElectrostaticPotentialGTOBlock(
                source_basis=source_basis,
                target_basis=target_basis,
                resolve_spin=mp.resolve_spin,
                dipole_epsilon=mp.source_dipole_epsilon,
                deterministic=mp.deterministic_scatter_ops,
            )
            for _ in range(mp.num_layers)
        ]
        # Applied potential of external point charges (MACE-POLAR eq. 16),
        # projected like the internal potential so the two can be summed.
        self.external_potential_block = ExternalPotentialGTOBlock(
            target_basis=target_basis,
            external_gto_width=self.external_charge_gto_width,
            resolve_spin=mp.resolve_spin,
            dipole_epsilon=mp.source_dipole_epsilon,
            external_chunk_size=mp.external_charge_chunk_size,
        )
        self.update_blocks = [
            PolarMultipoleUpdateBlock(
                hidden_irreps=hidden_irreps,
                potential_irreps=potential_irreps,
                num_species=len(self.dataset_info.allowed_atomic_numbers),
                readout_hidden_irreps=mp.readout_hidden_irreps,
                mlp_hidden_dims=mp.mlp_hidden_dims,
                resolve_spin=mp.resolve_spin,
                fukui_weight_mode=mp.fukui_weight_mode,
            )
            for _ in range(mp.num_layers)
        ]

        # Fixed per-(l, width) divisor applied to the potential features after each
        # convolution. It must match the e3nn flattening of the potential irreps:
        # the num_spin_channels * num_radial monopole (0e) scalars first, then the
        # dipole (1o) components, 3 per channel, mul-major.
        raw = mp.field_feature_norms
        if raw is None:
            norms0 = np.ones(num_radial)
            norms1 = np.ones(num_radial)
        else:
            norms0 = np.asarray(raw[:num_radial], dtype=float)  # l=0, per width
            norms1 = np.asarray(
                raw[num_radial : 2 * num_radial], dtype=float
            )  # l=1, per width
        if mp.resolve_spin:
            # tile the per-width norms across the two spin channels
            norms0 = np.tile(norms0, 2)
            norms1 = np.tile(norms1, 2)
        divisor = np.concatenate([norms0, np.repeat(norms1, 3)])
        self.field_feature_divisor = jnp.asarray(divisor)

        if mp.add_non_local_energy:
            self.non_local_energy_block = NonLocalEnergyBlock(
                hidden_irreps=hidden_irreps,
                potential_irreps=potential_irreps,
                mlp_hidden_dims=mp.non_local_energy_mlp_hidden_dims,
                resolve_spin=mp.resolve_spin,
                deterministic=mp.deterministic_scatter_ops,
            )

    def __call__(self, graph: Graph) -> Graph:
        """Create the source, then run the initial Fukui + field-update recursion.

        The source is read out from the `latent`, equilibrated by an initial Fukui
        step, then refined by `num_layers` iterations of (potential convolution ->
        multipole update + Fukui). Its Hartree energy, plus the self-interaction and
        `non_local_energy` terms, goes into the `electrostatic_energy` graph global
        that the energy head adds to the per-node energy sum.

        Args:
            graph: an input graph which should have the following features
                assigned:

                * `nodes.features['latent']` (the equivariant node latent)
                * `nodes.features['species']`
                * `globals.external_charges` / `globals.external_charge_positions`
                  (optional)

        Returns:
            a graph with the following features updated:
                * `nodes.features['electrostatic_source']` (equilibrated)
                * `nodes.features['fukui_coefficients']`
                * `globals.features['non_local_energy']` (if
                  `add_non_local_energy` is set)
                * `globals.features['external_energy']` (if external charges
                  are present)
                * `globals.features['electrostatic_energy']` (the per-graph
                  Hartree energy contribution)
                * `nodes.features['partial_charges']` and
                  `nodes.features['atomic_dipoles']` (the source monopoles and
                  Cartesian dipoles, summed over spin channels)
        """
        graph = self.source_block(graph)
        latent = graph.nodes.features["latent"]
        scalars = latent.filter(keep="0e").array
        graph = self.initial_fukui(graph, scalars)

        # External charges are fixed, so their potential is the same at every
        # update iteration and is computed once.
        has_external_charges = graph.globals.external_charges is not None
        if has_external_charges:
            external_potential = self.external_potential_block(graph).array

        for u in range(self.config.num_layers):
            graph = self.long_range_blocks[u](graph)

            # Add the applied potential, then normalise the potential features.
            pot = graph.nodes.features["electrostatic_potential"]
            pot_array = pot.array
            if has_external_charges:
                pot_array = pot_array + external_potential
            pot = e3nn.IrrepsArray(pot.irreps, pot_array / self.field_feature_divisor)
            graph = graph.update_node_features(electrostatic_potential=pot)

            graph = self.update_blocks[u](graph)

        if self.config.add_non_local_energy:
            graph = self.non_local_energy_block(graph)

        # Hartree energy (long-range + self-interaction) plus the non-local correction,
        # stored as a graph global that the standard energy head adds.
        hartree_energy = compute_hartree_energy(
            graph,
            graph.nodes.features["electrostatic_source"],
            self.hartree_source_gto_width,
            self.config.field_dipole_epsilon,
            self_constants=self.hartree_self_constants,
            resolve_spin=self.config.resolve_spin,
            deterministic=self.config.deterministic_scatter_ops,
            edge_chunk_size=self.config.long_range_edge_chunk_size,
        )
        non_local_energy = graph.globals.features.get("non_local_energy", 0.0)
        electrostatic_energy = hartree_energy + non_local_energy

        if has_external_charges:
            # Energy of the equilibrated sources in the applied potential
            # (MACE-POLAR eqs. 38-39).
            external_energy = compute_external_charge_energy(
                graph,
                graph.nodes.features["electrostatic_source"],
                self.hartree_source_gto_width,
                self.external_charge_gto_width,
                self.config.field_dipole_epsilon,
                resolve_spin=self.config.resolve_spin,
                deterministic=self.config.deterministic_scatter_ops,
                external_chunk_size=self.config.external_charge_chunk_size,
            )
            graph = graph.update_global_features(external_energy=external_energy)
            electrostatic_energy = electrostatic_energy + external_energy

        graph = graph.update_global_features(electrostatic_energy=electrostatic_energy)

        # The total charge density is the sum over spin channels, so its monopoles
        # and dipoles are too; they give the predictor's partial charges and dipole.
        source = total_source(
            graph.nodes.features["electrostatic_source"], self.config.resolve_spin
        )
        graph = graph.update_node_features(
            partial_charges=source[:, 0], atomic_dipoles=source[:, 1:]
        )
        # The monopoles are equilibrated at every field-update cycle, so there is
        # no single uncorrected total; leaving it unset disables the charge loss.
        return graph.update_global_features(non_corrected_charge=None)
