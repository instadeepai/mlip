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

from typing import Callable

import e3j
import e3nn_jax as e3nn
import flax.linen as nn
import jax
import jax.numpy as jnp
from jax import Array

from mlip.graph import Graph
from mlip.models.blocks import MLP
from mlip.models.electrostatics.charge_equilibration import FukuiEquilibrationBlock
from mlip.models.electrostatics.electrostatic_utils import (
    copy_pair_distances,
    erf_coulomb_kernel,
    expand_dipole_source_charges,
    external_charge_distances,
    long_range_edge_mask,
    merge_spin_potentials,
    project_copy_potential,
    projection_factors,
    sum_over_external_charge_chunks,
)
from mlip.models.electrostatics.gaussian_type_orbitals import GaussianTypeOrbitals
from mlip.utils.jax_utils import scatter_sum, segment_sum

ELECTROSTATIC_L_MAX = 1
# LayerNorm epsilon of the Polar MLPs (PyTorch's default, as in MACE-POLAR). When
# an atom loses its last short-range edge its MLP inputs become nearly constant
# across features, and a much smaller epsilon amplifies float32 noise into
# force spikes.
POLAR_LAYER_NORM_EPSILON = 1e-5


def _to_trailing_channels(x: e3nn.IrrepsArray) -> Array:
    """Convert an `IrrepsArray` to an array with `TRAILING_CHANNELS` layout."""
    return jnp.swapaxes(x.mul_to_axis().array, -1, -2)


class LinearElectrostaticSourceBlock(nn.Module):
    """Project node latent features onto l<=1 multipole sources.

    The backbone-agnostic source-feature step of the polar electrostatics
    block; the l<=1 truncation is fixed (see `ELECTROSTATIC_L_MAX`).

    Attributes:
        latent_irreps: Irreps of the input latent feature. Declared here (rather
            than inferred from the graph) so the equivariant linear can be built
            in `setup`. `__call__` checks the graph latent matches.
        latent_feature_name: Node-feature key holding the input `IrrepsArray`.
        resolve_spin: Whether to emit spin-resolved sources (`2x0e + 2x1o`,
            spin-outer) or a single spin-unresolved channel (`1x0e + 1x1o`).
            True by default.
    """

    latent_irreps: e3nn.Irreps | str
    latent_feature_name: str = "latent"
    resolve_spin: bool = True

    def setup(self) -> None:
        latent_irreps = e3nn.Irreps(self.latent_irreps)
        if latent_irreps.filter("0e").num_irreps == 0:
            raise ValueError(
                "LinearElectrostaticSourceBlock requires at least one 0e irrep in the "
                f"latent features, got: {latent_irreps}"
            )
        num_spin_channels = 2 if self.resolve_spin else 1
        source_irreps = e3nn.Irreps(f"{num_spin_channels}x0e + {num_spin_channels}x1o")
        self.source_linear = e3j.linen.Linear(
            source_irreps=str(latent_irreps),
            target_irreps=str(source_irreps),
            layout="E3NN",
            kernel_init="FAN_IN",
            rescale_gradients=True,
        )

    def _input_shape_assertions(self, graph: Graph) -> None:
        node_feats_irreps = e3nn.Irreps(
            graph.nodes.features[self.latent_feature_name].irreps
        )
        if node_feats_irreps != e3nn.Irreps(self.latent_irreps):
            raise ValueError(
                "LinearElectrostaticSourceBlock: latent feature irreps "
                f"{node_feats_irreps} do not match declared latent_irreps "
                f"{e3nn.Irreps(self.latent_irreps)}."
            )

    def __call__(self, graph: Graph) -> Graph:
        """Apply the equivariant linear source projection to a featured graph.

        With `resolve_spin=True` (default) the source is `2x0e + 2x1o`, whose two
        multiplicities are the spin channels (index 0 = up, 1 = down, for both the
        `0e` and `1o` blocks); with `resolve_spin=False` it is a single
        spin-unresolved `1x0e + 1x1o`. Padded nodes are zeroed.

        Args:
            graph: an input graph which should have the following features assigned:
                * `nodes.features[latent_feature_name]` (the equivariant node latent)

        Returns:
            a graph with the following features updated:
                * `nodes.features['electrostatic_source']`
        """
        self._input_shape_assertions(graph)

        node_feats = graph.nodes.features[self.latent_feature_name]
        electrostatic_source = self.source_linear(node_feats.array)

        mask = graph.node_mask()[:, None]
        source_irreps = e3nn.Irreps(self.source_linear.target_irreps)
        electrostatic_source = e3nn.IrrepsArray(
            source_irreps, jnp.where(mask, electrostatic_source, 0.0)
        )

        return graph.update_node_features(electrostatic_source=electrostatic_source)


class PolarMultipoleUpdateBlock(nn.Module):
    """MACE-POLAR-1 local multipole update (Batatia et al., 2026, Eqs. 18-25).

    One iteration of the polarisable field-update cycle: it refines the current
    source conditioned on the local field it sits in, then predicts field-aware
    Fukui weights and equilibrates the updated source with them -- so the block
    outputs an already-equilibrated source for the next iteration (or for the
    downstream energy heads).

    Attributes:
        hidden_irreps: Irreps of `latent`; must contain `0e` and `1o` and
            have uniform multiplicity (num_channels) across all irreps.
        potential_irreps: Irreps of `electrostatic_potential`
            (`{num_spin_channels * num_radial}x0e +
            {num_spin_channels * num_radial}x1o`, spin-outer).
        num_species: Number of species indices for the `e(z_i)` embedding.
        readout_hidden_irreps: Hidden irreps of the gated readout (paper default
            `64x0e + 32x1o`).
        mlp_hidden_dims: Hidden widths of the Eq. 21 MLP (paper default
            `(64, 64, 64)`).
        activation: Scalar nonlinearity (paper default SiLU).
        resolve_spin: Whether the source and Fukui outputs are spin-resolved.
            With `True` (default) the `electrostatic_source` is `2x0e +
            2x1o` and `fukui_coefficients` has shape `[num_nodes, 2]`
            (spin-up, spin-down); with `False` they are the single-channel
            `1x0e + 1x1o` and `[num_nodes, 1]`. `potential_irreps` must be
            set consistently by the caller.
        fukui_weight_mode: Weight normalisation passed to the internal
            `FukuiEquilibrationBlock` (`"softmax"` (default) or `"signed"`, as
            used by the MACE-POLAR implementation); the field-update cycle
            overrides this via `PolarConfig.fukui_weight_mode`.
    """

    hidden_irreps: e3nn.Irreps | str
    potential_irreps: e3nn.Irreps | str
    num_species: int
    readout_hidden_irreps: e3nn.Irreps | str = "64x0e + 32x1o"
    mlp_hidden_dims: tuple[int, ...] = (64, 64, 64)
    activation: Callable = nn.silu
    resolve_spin: bool = True
    fukui_weight_mode: str = "softmax"
    latent_feature_name: str = "latent"

    @staticmethod
    def _make_linear(
        source: e3nn.Irreps | str, target: e3nn.Irreps | str
    ) -> e3j.linen.Linear:
        """Build an equivariant linear map between two irreps."""
        return e3j.linen.Linear(
            source_irreps=str(e3nn.Irreps(source)),
            target_irreps=str(e3nn.Irreps(target)),
            layout="E3NN",
            kernel_init="FAN_IN",
            rescale_gradients=True,
        )

    @staticmethod
    def _apply_linear(linear: e3j.linen.Linear, array: Array) -> e3nn.IrrepsArray:
        """Apply a linear built by :meth:`_make_linear`, wrapping the raw output
        back into an `IrrepsArray` with the linear's target irreps."""
        return e3nn.IrrepsArray(e3nn.Irreps(linear.target_irreps), linear(array))

    def setup(self) -> None:
        """Initializes modules used by the multipole update block."""
        hidden = e3nn.Irreps(self.hidden_irreps)
        if hidden.filter("0e").num_irreps == 0 or hidden.filter("1o").num_irreps == 0:
            raise ValueError(
                "PolarMultipoleUpdateBlock: hidden_irreps must contain both "
                f"0e and 1o, got {hidden}."
            )

        if len({mul for mul, _ in hidden}) != 1:
            raise ValueError(
                "PolarMultipoleUpdateBlock: hidden_irreps must have uniform "
                f"multiplicity across all irreps, got {hidden}."
            )

        self.hidden = hidden
        self.num_channels = hidden.count(e3nn.Irrep("0e"))
        self.num_spin_channels = 2 if self.resolve_spin else 1
        self.source_irreps = e3nn.Irreps(
            f"{self.num_spin_channels}x0e + {self.num_spin_channels}x1o"
        )
        self.expected_potential_irreps = e3nn.Irreps(self.potential_irreps)

        readout_irreps = e3nn.Irreps(self.readout_hidden_irreps)
        # Irreps left after the gated nonlinearity consumes its gate scalars;
        # derived once from the (static) readout irreps so the downstream heads
        # can be built with the correct source irreps in setup.
        self.gated_readout_irreps = e3nn.gate(
            e3nn.IrrepsArray(readout_irreps, jnp.zeros((1, readout_irreps.dim))),
            even_act=self.activation,
            even_gate_act=nn.sigmoid,
        ).irreps

        # Eq. 18-19: element-agnostic biased linear embedding into hidden irreps.
        self.potential_embedding_linear = self._make_linear(
            self.expected_potential_irreps, hidden
        )
        self.source_embedding_linear = self._make_linear(self.source_irreps, hidden)
        self.latent_embedding_linear = self._make_linear(hidden, hidden)
        # Learnable bias on the 0e block only (b_{k,lm} delta_{lm,00}).
        self.embedding_bias = self.param(
            "embedding_bias", nn.initializers.zeros, (self.num_channels,)
        )

        # Eq. 20: channel-wise (MAP) tensor product between latent and the
        # electrostatic embedding, keeping the 0e outputs -- the per-channel
        # invariant descriptors <h, V>.
        per_channel_irreps = str(e3nn.Irreps([(1, ir) for _, ir in hidden]))
        self.descriptor_tensor_product = e3j.core.TensorProduct(
            source=(per_channel_irreps, per_channel_irreps),
            target="0e",
            mode="MAP",
            layout="TRAILING_CHANNELS",
            normalization="NONE",
        )

        # Eq. 21: species embedding + descriptor MLP producing the gate scalars.
        # The descriptor tensor product emits one 0e slot per (l x l -> 0e) path, i.e.
        # one per irrep of `hidden`, each `num_channels` wide; the species embedding
        # e(z_i) is concatenated onto that before the MLP.
        self.species_embedding = nn.Embed(self.num_species, self.num_channels)
        descriptor_dim = len(hidden) * self.num_channels
        self.descriptor_mlp = MLP(
            layer_sizes=(
                descriptor_dim + self.num_channels,
                *self.mlp_hidden_dims,
                self.num_channels,
            ),
            activation=self.activation,
            kernel_init=nn.initializers.lecun_normal(),
            use_bias=True,
            use_layer_norm=True,
            layer_norm_epsilon=POLAR_LAYER_NORM_EPSILON,
        )

        # Eq. 22: channel-mixing linear applied to the scalar-gated latent.
        self.gate_mixing_linear = self._make_linear(hidden, hidden)

        # Eq. 23: gated readout followed by the source-update head.
        self.readout_linear = self._make_linear(hidden, readout_irreps)
        self.source_update_linear = self._make_linear(
            self.gated_readout_irreps, self.source_irreps
        )

        # Predict the Fukui weights from the readout scalars and use
        # them to equilibrate the updated source in one step.
        self.fukui_equilibration_block = FukuiEquilibrationBlock(
            weight_input_dim=e3nn.Irreps(self.gated_readout_irreps).count(
                e3nn.Irrep("0e")
            ),
            mlp_hidden_dims=(),
            activation=self.activation,
            apply_input_activation=False,
            kernel_init=nn.initializers.lecun_normal(),
            weight_mode=self.fukui_weight_mode,
            resolve_spin=self.resolve_spin,
        )

    def _input_shape_assertions(self, graph: Graph) -> None:
        latent_irreps = e3nn.Irreps(
            graph.nodes.features[self.latent_feature_name].irreps
        )
        if latent_irreps != self.hidden:
            raise ValueError(
                "PolarMultipoleUpdateBlock: latent irreps "
                f"{latent_irreps} do not match hidden_irreps {self.hidden}."
            )
        potential_irreps = e3nn.Irreps(
            graph.nodes.features["electrostatic_potential"].irreps
        )
        if potential_irreps != self.expected_potential_irreps:
            raise ValueError(
                "PolarMultipoleUpdateBlock: electrostatic_potential irreps "
                f"{potential_irreps} do not match potential_irreps "
                f"{self.expected_potential_irreps}."
            )

    def __call__(self, graph: Graph) -> Graph:
        """Run one field-update iteration on a featured graph.

        Builds the element-agnostic electrostatic embedding `V` from the
        potential, source and latent `h` (Eq. 18-19), forms the per-channel
        invariant descriptors `<h, V>` (Eq. 20), and combines them with the
        species embedding `e(z_i)` through an MLP to produce gating scalars
        (Eq. 21). Those scalars gate the latent before a channel-mixing
        linear (Eq. 22) and a gated readout (Eq. 23) produce the source
        update `dp`, added to the current source as the residual `p + dp`
        (Eq. 25). The readout scalars are then used to predict field-aware
        Fukui weights, which equilibrate the updated source in the same call.

        Args:
            graph: an input graph which should have the following features assigned:
                * `nodes.features['latent']` (the equivariant node latent `h`)
                * `nodes.features['electrostatic_potential']` (the field `v`)
                * `nodes.features['electrostatic_source']` (the current source `p`)
                * `nodes.features['species']` (species indices for `e(z_i)`)

        Returns:
            a graph with the following features updated:
                * `nodes.features['electrostatic_source']` (the equilibrated
                  `p + dp`)
                * `nodes.features['fukui_coefficients']`
        """
        self._input_shape_assertions(graph)

        latent = graph.nodes.features[self.latent_feature_name]
        potential = graph.nodes.features["electrostatic_potential"]
        source = graph.nodes.features["electrostatic_source"]
        species = graph.nodes.features["species"]

        # Eq. 18-19: element-agnostic biased linear electrostatic embedding V.
        electrostatic_embedding = (
            self._apply_linear(self.potential_embedding_linear, potential.array)
            + self._apply_linear(self.source_embedding_linear, source.array)
            + self._apply_linear(self.latent_embedding_linear, latent.array)
        )
        # Add the bias parameters to the electrostatic embedding V.
        scalars = (
            electrostatic_embedding.array[:, : self.num_channels]
            + self.embedding_bias[None, :]
        )
        electrostatic_embedding = e3nn.IrrepsArray(
            self.hidden,
            jnp.concatenate(
                [scalars, electrostatic_embedding.array[:, self.num_channels :]],
                axis=-1,
            ),
        )

        # Eq. 20: per-channel invariant descriptors <h, V> from the channel-wise
        # tensor product (0e outputs only).
        descriptors = self.descriptor_tensor_product(
            _to_trailing_channels(latent),
            _to_trailing_channels(electrostatic_embedding),
        )
        descriptors = descriptors.reshape(descriptors.shape[0], -1)

        # Eq. 21: concatenate the species embedding e(z_i) to the descriptors and pass
        # through the MLP to produce the gating scalars.
        species_embedding = self.species_embedding(species)
        gate_scalars = self.descriptor_mlp(
            jnp.concatenate([descriptors, species_embedding], axis=-1)
        )

        # Eq. 22: per-channel scalar gating of latent features, followed by a
        # channel-mixing linear layer.
        gated_latent = (latent.mul_to_axis() * gate_scalars[:, :, None]).axis_to_mul()
        gate_mixed = self._apply_linear(self.gate_mixing_linear, gated_latent.array)

        # Eq. 23: shared gated nonlinearity + the source-update head.
        readout_hidden = self._apply_linear(self.readout_linear, gate_mixed.array)
        readout_hidden = e3nn.gate(
            readout_hidden, even_act=self.activation, even_gate_act=nn.sigmoid
        )
        source_update = self._apply_linear(
            self.source_update_linear, readout_hidden.array
        )

        # Eq. 25: residual source update p + dp, zeroing padded nodes.
        node_mask = graph.node_mask()[:, None]
        new_source = e3nn.IrrepsArray(
            self.source_irreps,
            jnp.where(node_mask, (source + source_update).array, 0.0),
        )
        graph = graph.update_node_features(electrostatic_source=new_source)

        return self.fukui_equilibration_block(
            graph, readout_hidden.filter(keep="0e").array
        )


class ElectrostaticPotentialGTOBlock(nn.Module):
    """Compute electrostatic potential features (wavelets) from sources.

    Convolves each node's GTO source density (see
    :class:`~mlip.models.electrostatics.gaussian_type_orbitals.GaussianTypeOrbitals`)
    against the target GTO basis to produce the per-node electrostatic
    potential features consumed by `PolarMultipoleUpdateBlock`. Following
    MACE-POLAR [1], only `l=0` monopoles and `l=1` dipoles are supported.

    Attributes:
        source_basis: Density basis. MACE-POLAR uses only one radial
            gaussian, `l=0` monopoles and `l=1` dipoles.
        target_basis: Projection basis for the potential. MACE-POLAR uses
            num_radial Gaussians, with `l=0` and `l=1` multipoles.
        resolve_spin: Whether to resolve spin channels, true by default.
        dipole_epsilon: Finite-difference step in Angstrom. Following
            MACE-POLAR [1], the default is 0.1.

    References:
        * [1] Ilyes Batatia et al. MACE-POLAR-1: A Polarisable Electrostatic
          Foundation Model for Molecular Chemistry, 2026.
          URL: https://arxiv.org/abs/2602.19411
    """

    source_basis: GaussianTypeOrbitals
    target_basis: GaussianTypeOrbitals
    resolve_spin: bool = True
    dipole_epsilon: float = 0.1
    deterministic: bool = False

    def __call__(self, graph: Graph) -> Graph:
        """Project the source density onto the potential basis at each node.

        Each node-wise GTO source is convolved against the target GTO basis to
        produce potential coordinates in a (possibly larger, spin-resolved)
        basis of output GTOs. These coordinates are 2-body Coulomb integrals,
        computed:

        * using a closed form involving the error function for `l=0`
          monopoles;
        * using a finite-difference approximation of `l=1` dipoles by 4
          monopoles offset by `dipole_epsilon`, otherwise.

        Higher-order multipoles are not supported.

        Args:
            graph: an input graph which should have the following features assigned:
                * `nodes.features['electrostatic_source']`

        Returns:
            a graph with the following features updated:
                * `nodes.features['electrostatic_potential']`
        """
        if graph.nodes.features.get("electrostatic_source") is None:
            raise ValueError(
                "ElectrostaticPotentialGTOBlock requires 'electrostatic_source' "
                "in the graph node features."
            )

        num_radial = self.target_basis.num_radial
        source_gto_width = self.source_basis.sigmas[0]

        num_nodes = graph.nodes.positions.shape[0]
        senders = graph.senders_long_range
        receivers = graph.receivers_long_range

        edge_mask = long_range_edge_mask(graph)

        distances = copy_pair_distances(
            graph.long_range_edge_vectors(), self.dipole_epsilon
        )  # [num_edges, 4, 4]
        kernel = erf_coulomb_kernel(
            distances[..., None], source_gto_width, self.target_basis.sigmas
        )  # [num_edges, 4, 4, num_radial]

        l0_factors, l1_factors = projection_factors(
            self.target_basis.sigmas,
            self.target_basis.coefficients,
            self.dipole_epsilon,
        )

        def compute_electrostatic_potential(source_arr: jax.Array) -> jax.Array:
            """Map one spin channel's `1x0e + 1x1o` source `[num_nodes, 4]`
            to its `num_radial x0e + num_radial x1o` electrostatic potential
            `[num_nodes, 4 * num_radial]`.
            """
            # Expand each node into 4 separate monopoles for faster computing
            # of monopole-dipole and dipole-dipole interactions.
            expanded_source = expand_dipole_source_charges(
                source_arr, self.dipole_epsilon
            )  # [num_nodes, 4]
            source_charges = expanded_source[senders]  # [num_edges, 4]

            # In this step we compute and project the electrostatic potential onto each
            # atom-centered GTO.
            messages = jnp.einsum("es,ersk->erk", source_charges, kernel)
            messages = jnp.where(edge_mask[:, None, None], messages, 0.0)
            pot = segment_sum(
                messages,
                receivers,
                num_segments=num_nodes,
                deterministic=self.deterministic,
            )

            # Map the four expanded monopole points back onto a "1x0e + 1x1o" feature.
            return project_copy_potential(pot, l0_factors, l1_factors)

        source = graph.nodes.features["electrostatic_source"]
        if self.resolve_spin:
            # If spin is considered in the computation we expand the source irreps
            # with a spin channel of size 2.
            source = source.mul_to_axis().array  # [num_nodes, 2, 4]
            potential_by_spin = jax.vmap(
                compute_electrostatic_potential, in_axes=1, out_axes=1
            )(source)  # [num_nodes, 2, 4 * num_radial]
            electrostatic_potential = merge_spin_potentials(
                potential_by_spin, num_radial
            )  # [num_nodes, 8 * num_radial]
            out_mul = 2 * num_radial
        else:
            electrostatic_potential = compute_electrostatic_potential(source.array)
            # [num_nodes, 4 * num_radial]
            out_mul = num_radial

        out_irreps = e3nn.Irreps(f"{out_mul}x0e + {out_mul}x1o")
        node_mask = graph.node_mask()[:, None]
        electrostatic_potential = e3nn.IrrepsArray(
            out_irreps, jnp.where(node_mask, electrostatic_potential, 0.0)
        )

        return graph.update_node_features(
            electrostatic_potential=electrostatic_potential
        )


class ExternalPotentialGTOBlock(nn.Module):
    """Project the applied potential of external point charges onto the receiver basis.

    MACE-POLAR [1] eq. 16 adds `v_app / 2` to each spin channel's potential
    before it is projected onto the atom-centred receiver GTOs (eq. 17); with a
    single spin channel the full `v_app` is added. Here `v_app` is generated by
    external point monopoles (`globals.external_charges` at
    `globals.external_charge_positions`): every node is paired with every external
    charge of its graph, the node is expanded into the four offset copies of
    `ElectrostaticPotentialGTOBlock`, and the erf-damped Coulomb kernel is
    projected exactly as for the internal sources, so the output can be added to
    `electrostatic_potential` directly. The external charges are fixed, so the
    result is the same at every update iteration.

    Attributes:
        target_basis: Receiver basis of the potential features.
        external_gto_width: Gaussian width of the external charges; 0 (default)
            for point charges.
        resolve_spin: Whether the potential features are spin-resolved.
        dipole_epsilon: Finite-difference step in Angstrom; must match the
            internal `ElectrostaticPotentialGTOBlock`.
        external_chunk_size: If set, process the external charges in chunks of
            this size (see `PolarConfig.external_charge_chunk_size`). Default None.

    References:
        * [1] Ilyes Batatia et al. MACE-POLAR-1: A Polarisable Electrostatic
          Foundation Model for Molecular Chemistry, 2026.
          URL: https://arxiv.org/abs/2602.19411
    """

    target_basis: GaussianTypeOrbitals
    external_gto_width: float = 0.0
    resolve_spin: bool = True
    dipole_epsilon: float = 0.1
    external_chunk_size: int | None = None

    def __call__(self, graph: Graph) -> e3nn.IrrepsArray:
        """Compute the applied-potential features of every node.

        Args:
            graph: a graph carrying `globals.external_charges` `[n_graph, M]` and
                `globals.external_charge_positions` `[n_graph, M, 3]`.

        Returns:
            The applied-potential features, with the irreps of
            `nodes.features['electrostatic_potential']`.
        """
        num_radial = self.target_basis.num_radial

        def chunk_potential(charges: jax.Array, positions: jax.Array) -> jax.Array:
            distances, node_charges = external_charge_distances(
                graph, self.dipole_epsilon, charges, positions
            )
            kernel = erf_coulomb_kernel(
                distances[..., None], self.external_gto_width, self.target_basis.sigmas
            )  # [num_nodes, chunk, 4, num_radial]
            return jnp.einsum("nm,nmrk->nrk", node_charges, kernel)

        pot = sum_over_external_charge_chunks(
            graph, chunk_potential, self.external_chunk_size
        )
        l0_factors, l1_factors = projection_factors(
            self.target_basis.sigmas,
            self.target_basis.coefficients,
            self.dipole_epsilon,
        )
        potential = project_copy_potential(pot, l0_factors, l1_factors)
        if self.resolve_spin:
            half = 0.5 * potential
            potential = merge_spin_potentials(
                jnp.stack([half, half], axis=1), num_radial
            )
            out_mul = 2 * num_radial
        else:
            out_mul = num_radial
        return e3nn.IrrepsArray(e3nn.Irreps(f"{out_mul}x0e + {out_mul}x1o"), potential)


class NonLocalEnergyBlock(nn.Module):
    """MACE-POLAR non-local energy readout (paper eqs 28-31, `E_non-local`).

    The non-local energy is a learned, field- and charge-dependent correction to
    the total energy: it captures residual electrostatic effects that the
    closed-form Coulomb (Hartree) term does not, as a function of each atom's local
    latent and the non-local field it sits in. This block only computes the term
    and stores it in the graph global `non_local_energy`;
    :meth:`~mlip.models.electrostatics.polar.Polar.__call__` sums it with the
    Hartree term into the `electrostatic_energy` global, which the standard energy
    head adds to the per-node energies.

    Attributes:
        hidden_irreps: Irreps of `latent`. Must have a uniform multiplicity
            (num_channels) across its 0e and 1o irreps.
        potential_irreps: Irreps of `electrostatic_potential` (num_basis radial
            channels per spin channel).
        mlp_hidden_dims: Hidden widths of the readout MLP.
        activation: Scalar nonlinearity (default SiLU).
        resolve_spin: Whether the source is spin-resolved (num_spin_channels = 2,
            `2x0e + 2x1o`) or a single spin-unresolved channel (`1x0e + 1x1o`).
    """

    hidden_irreps: e3nn.Irreps | str
    potential_irreps: e3nn.Irreps | str
    mlp_hidden_dims: tuple[int, ...] = (128, 128, 128)
    activation: Callable = nn.silu
    resolve_spin: bool = True
    deterministic: bool = False
    latent_feature_name: str = "latent"

    def setup(self) -> None:
        hidden = e3nn.Irreps(self.hidden_irreps)
        if hidden.filter("0e").num_irreps == 0:
            raise ValueError(
                "NonLocalEnergyBlock: hidden_irreps must contain a 0e irrep, "
                f"got {hidden}."
            )
        if len({mul for mul, _ in hidden}) != 1:
            raise ValueError(
                "NonLocalEnergyBlock: hidden_irreps must have uniform "
                f"multiplicity across all irreps, got {hidden}."
            )
        self.hidden = hidden
        num_spin_channels = 2 if self.resolve_spin else 1
        self.source_irreps = e3nn.Irreps(
            f"{num_spin_channels}x0e + {num_spin_channels}x1o"
        )

        # Lift the source and the potential into the latent irreps so they can be
        # contracted channel-wise against the latent.
        self.source_embedding_linear = e3j.linen.Linear(
            source_irreps=str(e3nn.Irreps(self.source_irreps)),
            target_irreps=str(hidden),
            layout="E3NN",
            kernel_init="FAN_IN",
            rescale_gradients=True,
        )
        self.potential_embedding_linear = e3j.linen.Linear(
            source_irreps=str(e3nn.Irreps(self.potential_irreps)),
            target_irreps=str(hidden),
            layout="E3NN",
            kernel_init="FAN_IN",
            rescale_gradients=True,
        )

        # Per-channel invariant contraction <a, b> (0e outputs only), shared by the
        # source and potential descriptors since both operands are in `hidden`.
        per_channel_irreps = str(e3nn.Irreps([(1, ir) for _, ir in hidden]))
        self.descriptor_tensor_product = e3j.core.TensorProduct(
            source=(per_channel_irreps, per_channel_irreps),
            target="0e",
            mode="MAP",
            layout="TRAILING_CHANNELS",
            normalization="NONE",
        )

        # The source and potential descriptors are concatenated, each emitting one 0e
        # slot per (l x l -> 0e) path -- one per irrep of `hidden`, `num_channels` wide.
        num_channels = hidden.count(e3nn.Irrep("0e"))
        descriptor_dim = 2 * len(hidden) * num_channels
        self.energy_mlp = MLP(
            layer_sizes=(descriptor_dim, *self.mlp_hidden_dims, 1),
            activation=self.activation,
            kernel_init=nn.initializers.lecun_normal(),
            use_bias=True,
            use_layer_norm=True,
            layer_norm_epsilon=POLAR_LAYER_NORM_EPSILON,
        )

    def _descriptor(self, latent: e3nn.IrrepsArray, lifted: e3nn.IrrepsArray) -> Array:
        """Per-channel invariant descriptor <latent, lifted>.

        Flattened to shape `[num_nodes, num_channels * num_invariant_paths]`."""
        descriptor = self.descriptor_tensor_product(
            _to_trailing_channels(latent), _to_trailing_channels(lifted)
        )
        return descriptor.reshape(descriptor.shape[0], -1)

    def __call__(self, graph: Graph) -> Graph:
        """Compute the per-graph non-local energy from a featured graph.

        A one-body readout that turns each node's equilibrated source and the field
        it sits in into a scalar energy contribution. It lifts the source `p` and the
        potential `v` into the latent irreps (eq. 28), forms the per-channel invariant
        descriptors `<latent, p_lifted>` (eq. 29) and `<latent, v_lifted>` (eq. 30),
        and passes the concatenated descriptors through an MLP to a per-node energy
        that is summed per graph into the global `non_local_energy` (eq. 31).

        Args:
            graph: an input graph which should have the following features assigned:
                * `nodes.features['latent']`
                * `nodes.features['electrostatic_source']`
                * `nodes.features['electrostatic_potential']`

        Returns:
            a graph with the following global feature updated:
                * `globals.features['non_local_energy']` (per-graph scalar)
        """
        latent = graph.nodes.features[self.latent_feature_name]
        source = graph.nodes.features["electrostatic_source"]
        potential = graph.nodes.features["electrostatic_potential"]

        source_embedded = e3nn.IrrepsArray(
            self.hidden, self.source_embedding_linear(source.array)
        )
        potential_embedded = e3nn.IrrepsArray(
            self.hidden, self.potential_embedding_linear(potential.array)
        )

        descriptors = jnp.concatenate(
            [
                self._descriptor(latent, source_embedded),
                self._descriptor(latent, potential_embedded),
            ],
            axis=-1,
        )

        node_energy = self.energy_mlp(descriptors)[:, 0]
        node_energy = jnp.where(graph.node_mask(), node_energy, 0.0)

        non_local_energy = scatter_sum(
            node_energy,
            num_elements_per_segment=graph.n_node,
            deterministic=self.deterministic,
        )
        return graph.update_global_features(non_local_energy=non_local_energy)
