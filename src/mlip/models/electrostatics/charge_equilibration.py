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

import e3nn_jax as e3nn
import flax.linen as nn
import jax
import jax.numpy as jnp
from jax import Array
from jax.nn.initializers import Initializer

from mlip.graph import Graph
from mlip.models.blocks import MLP, BetaSwish
from mlip.models.options import Activation, GradientScaledKernelInit, parse_activation
from mlip.utils.safe_norm import safe_divide


class EquilibrationBlock(nn.Module):
    """Abstract base class for charge / electrostatic-source equilibration blocks.

    Equilibration rescales per-node monopole sources so that, per graph, they
    sum exactly to a global target set by the graph's total charge (and, for
    spin-resolved sources, its spin multiplicity) -- enforcing a physical
    conservation constraint that an unconstrained per-node prediction would
    not otherwise satisfy. Concrete subclasses implement `__call__` as a
    `graph -> graph` transform, choosing which node feature to equilibrate and
    how the redistribution weights are produced; the shared redistribution
    math lives in `equilibrate_electrostatic_sources`.
    """

    # `resolve_spin` is not declared here (so subclasses can order their own
    # required fields); the shared math reads `self.resolve_spin`, which every
    # concrete subclass declares.

    def _equilibrate_monopole(
        self, graph: Graph, monopole: jax.Array, weights: jax.Array | None
    ) -> jax.Array:
        """Redistribute the per-graph deficit over a `[num_nodes,
        num_spin_channels]` monopole.

        Each spin channel is redistributed independently so its equilibrated
        per-graph sum matches the target.

        Args:
            graph: The graph providing per-graph segmentation and the charge / spin
                targets (see `equilibrate_electrostatic_sources`).
            monopole: Per-node monopole of shape `[num_nodes,
                num_spin_channels]`, with `num_spin_channels` the number of spin
                channels (1 for charge only, 2 for spin-resolved).
            weights: Per-node redistribution weights, or `None` for uniform
                `1 / n_node` weights.

        Returns:
            The equilibrated monopole, of shape `[num_nodes, num_spin_channels]`.
        """
        num_nodes = graph.nodes.positions.shape[0]
        num_spin_channels = monopole.shape[-1]
        charge = graph.globals.charge
        if charge is None:
            raise ValueError(
                "Equilibration requires the graph.globals.charge field, but it is "
                "None. Set the total charge on input structures, or pass "
                "`set_none_charges_to_zero` / `set_none_charge_to_zero` where "
                "available."
            )

        # Compute the equilibration targets (Q or [(Q + S) / 2, (Q - S) / 2]).
        if not self.resolve_spin:
            target = charge[:, None]  # [n_graph, 1]
        else:
            spin_multiplicity = graph.globals.spin_multiplicity
            if spin_multiplicity is None:
                raise ValueError(
                    "Spin-resolved equilibration (2 monopole channels) requires "
                    "the graph.globals.spin_multiplicity field, but it is None. "
                    "Set the spin multiplicity on input structures, or pass "
                    "`set_none_spin_multiplicity_to_one` where available."
                )
            # Number of unpaired electrons S = multiplicity - 1 (M = 2 S_spin + 1).
            spin = spin_multiplicity - 1
            target = jnp.stack(
                [(charge + spin) / 2.0, (charge - spin) / 2.0], axis=-1
            )  # [n_graph, 2]

        # Regular charge equilibration case.
        if weights is None:
            # Uniform weights: each real atom carries 1 / n_node of the deficit.
            node_mask = graph.node_mask()
            ones = jnp.where(node_mask, 1.0, 0.0)
            expanded_count = jnp.repeat(
                graph.aggregate_per_graph(ones),
                graph.n_node,
                total_repeat_length=num_nodes,
            )
            weights = safe_divide(ones, expanded_count)[:, None]  # [num_nodes, 1]

        # Ensure the weights broadcast against the [num_nodes, num_spin_channels]
        # monopole: a single channel (1D or [num_nodes, 1]) broadcasts across spins.
        if weights.ndim == 1:
            if num_spin_channels == 2:
                raise ValueError(
                    f"Spin-resolved equilibration needs [num_nodes, 2] weights, "
                    f"got 1D weights of shape {weights.shape}."
                )
            weights = weights[:, None]
        elif weights.shape[1] not in (1, num_spin_channels):
            raise ValueError(
                f"weights channels ({weights.shape[1]}) must be 1 or match the "
                f"{num_spin_channels} monopole spin channels."
            )

        # Apply the charge correction.
        predicted = graph.aggregate_per_graph(monopole)  # [n_graph, num_spin_channels]
        expanded_deficit = jnp.repeat(
            target - predicted,
            graph.n_node,
            total_repeat_length=num_nodes,
            axis=0,
        )  # [num_nodes, num_spin_channels]

        return monopole + weights * expanded_deficit

    def equilibrate_electrostatic_sources(
        self,
        graph: Graph,
        sources: jax.Array | e3nn.IrrepsArray,
        weights: jax.Array | None = None,
    ) -> jax.Array | e3nn.IrrepsArray:
        """Equilibrate per-node electrostatic sources to satisfy global constraints.

        Redistributes each graph's deficit between its target and the predicted
        monopole sum `m_i` over the atoms, weighted by `w_i`, so the corrected
        monopoles sum exactly to the target (see `_equilibrate_monopole`)::

            m_i <- m_i + w_i * (target - sum_j m_j)

        The target is the graph's total charge `Q` (single channel) or the
        spin-resolved pair `[(Q + S) / 2, (Q - S) / 2]` (two channels, with
        `S = spin_multiplicity - 1`). Only the scalar `0e` monopole is touched;
        the input type and shape are preserved.

        Args:
            graph: The graph providing per-graph segmentation and the
                `globals.charge` / `globals.spin_multiplicity` used to build the
                targets.
            sources: The per-node sources to equilibrate, either a plain array
                (`[num_nodes]`, or `[num_nodes, 2]` for spin channels) or an
                `e3nn.IrrepsArray` laid out as `{num_spin_channels}x0e +
                {num_spin_channels}x1o` (only its `0e` block is equilibrated;
                the `1o` dipole passes through unchanged).
            weights: Optional per-node redistribution weights (should sum to one
                per graph for exact conservation); `None` uses uniform
                `1 / n_node` weights.

        Returns:
            The equilibrated sources, of the same type and shape as `sources`.
        """
        num_spin_channels = 2 if self.resolve_spin else 1

        if isinstance(sources, e3nn.IrrepsArray):
            # Only the 0e monopole block carries charge; the spin channels are its
            # multiplicities: [num_nodes, num_spin_channels].
            monopole = sources.filter(keep="0e").array
        else:
            # Plain per-node source; give it an explicit spin-channel axis.
            monopole = sources.reshape(sources.shape[0], num_spin_channels)

        equilibrated = self._equilibrate_monopole(graph, monopole, weights)

        if isinstance(sources, e3nn.IrrepsArray):
            # Rebuild the `{num_spin_channels}x0e + {num_spin_channels}x1o` source
            # by concatenating the equilibrated monopole with the untouched 1o
            # dipole block.
            dipole = sources.filter(
                keep="1o"
            ).array  # [num_nodes, 3 * num_spin_channels]
            out_irreps = e3nn.Irreps(f"{num_spin_channels}x0e + {num_spin_channels}x1o")
            return e3nn.IrrepsArray(
                out_irreps, jnp.concatenate([equilibrated, dipole], axis=-1)
            )

        # Plain array: return in the caller's original shape.
        return equilibrated.reshape(sources.shape)

    def __call__(self, graph: Graph) -> Graph:
        raise NotImplementedError(
            "EquilibrationBlock is abstract; instantiate a concrete subclass such "
            "as ChargeEquilibrationBlock or FukuiEquilibrationBlock."
        )


class ChargeEquilibrationBlock(EquilibrationBlock):
    """Uniformly equilibrate the per-node `partial_charges` feature.

    Rescales `partial_charges` with uniform weights so each graph's charges sum to
    its target total charge. This is the equilibration step used by the MACE /
    NequIP / ViSNet / eSEN networks that predict partial charges. `partial_charges`
    is a single per-node scalar, so `resolve_spin` is `False`.

    Attributes:
        resolve_spin: Kept `False` -- `partial_charges` is a single spin
            channel.
    """

    resolve_spin: bool = False

    def __call__(self, graph: Graph) -> Graph:
        """Record the uncorrected charge total, then equilibrate the charges.

        Args:
            graph: an input graph which should have the following features assigned:
                * `nodes.features['partial_charges']`

        Returns:
            a graph with the following features updated:
                * `nodes.features['partial_charges']` (equilibrated)
                * `globals.features['non_corrected_charge']` (pre-equilibration
                  per-graph total, used by the training loss)
        """
        partial_charges = graph.nodes.features["partial_charges"]
        # Store the uncorrected per-graph total (for the total-charge loss term)
        # before redistributing the deficit across the atoms.
        graph = graph.update_global_features(
            non_corrected_charge=graph.aggregate_per_graph(partial_charges)
        )
        equilibrated = self.equilibrate_electrostatic_sources(graph, partial_charges)
        return graph.update_node_features(partial_charges=equilibrated)


class FukuiEquilibrationBlock(EquilibrationBlock):
    """Predict per-node Fukui weights and equilibrate the electrostatic source.

    Predicts per-node Fukui weights with an MLP (following MACE-POLAR-1, Batatia et
    al., 2026, Eq. 12) from the invariant readout scalars, then uses those weights
    to equilibrate the electrostatic source so its per-graph monopole sums match
    the global target.

    Two weight normalisations are available via `weight_mode`: `"softmax"`
    (default; a per-graph softmax giving non-negative weights) and `"signed"`
    (raw MLP outputs divided by their signed per-graph sum with an exact-zero
    guard; weights may be negative). `"signed"` is the normalisation the
    MACE-POLAR implementation uses, but it is ill-conditioned when that sum is
    near zero.

    With `resolve_spin=True` (default) the MLP emits `2` spin channels
    (spin-up, spin-down) and the `electrostatic_source` is expected to carry a
    `2x0e` monopole; with `resolve_spin=False` it emits a single channel.

    Attributes:
        weight_input_dim: Number of invariant input features to the Fukui MLP
            (i.e. `weight_prediction_input.shape[-1]`). Declared so the MLP can
            be built in `setup`.
        mlp_hidden_dims: Hidden layer sizes of the readout MLP. Empty means the
            MLP is a single affine layer, in which case `activation` is unused
            inside it -- see `apply_input_activation`.
        activation: Activation applied between the MLP hidden layers, and to the
            MLP input when `apply_input_activation` is set.
        apply_input_activation: Whether to apply `activation` to
            `weight_prediction_input` before the MLP. Default `False`, for
            callers whose inputs are already nonlinear in the node features.
        kernel_init: Initializer for the MLP layers.
        weight_mode: Weight normalisation, `"softmax"` (default) or `"signed"`.
        resolve_spin: Whether to read out 2 spin channels (True, default) or 1.
    """

    weight_input_dim: int
    mlp_hidden_dims: tuple[int, ...]
    activation: Activation | Callable[[Array], Array] | str
    kernel_init: Initializer | GradientScaledKernelInit
    apply_input_activation: bool = False
    weight_mode: str = "softmax"
    resolve_spin: bool = True

    def setup(self) -> None:
        num_spin_channels = 2 if self.resolve_spin else 1
        self.fukui_mlp = MLP(
            layer_sizes=(
                self.weight_input_dim,
                *self.mlp_hidden_dims,
                num_spin_channels,
            ),
            activation=self.activation,
            kernel_init=self.kernel_init,
            use_bias=True,
        )
        # Resolved the same way `MLP` resolves its own activation, so that a
        # string, an `Activation` member and a bare callable all behave alike.
        # `BetaSwish` carries learnable parameters, hence a submodule.
        if not self.apply_input_activation:
            self.input_activation = None
        elif callable(self.activation):
            self.input_activation = self.activation
        elif self.activation == "beta_swish":
            self.input_activation = BetaSwish()
        else:
            self.input_activation = parse_activation(self.activation)

    @staticmethod
    def fukui_softmax_weights(graph: Graph, logits: jax.Array) -> jax.Array:
        """Per-graph softmax of per-node Fukui logits.

        Accepts `logits` of shape `[num_nodes]` (single channel) or
        `[num_nodes, num_spin_channels]` (one column per spin channel, with
        `num_spin_channels` either 1 or 2); each channel is softmaxed
        independently per graph. Padded nodes are forced to a large negative
        logit so they receive zero weight.

        Args:
            graph: The graph providing the per-graph segmentation and node mask.
            logits: Per-node Fukui logits, of shape `[num_nodes]` or
                `[num_nodes, num_spin_channels]` (`num_spin_channels` is 1 or 2).

        Returns:
            Per-node softmax weights, of the same shape as `logits`.
        """
        num_nodes = graph.nodes.positions.shape[0]
        n_graph = graph.num_graphs
        segment_ids = jnp.repeat(
            jnp.arange(n_graph), graph.n_node, total_repeat_length=num_nodes
        )
        node_mask = graph.node_mask()
        if logits.ndim == 2:
            node_mask = node_mask[:, None]
        masked_logits = jnp.where(node_mask, logits, -1e30)
        segment_max = jax.ops.segment_max(
            masked_logits, segment_ids, num_segments=n_graph
        )
        expanded_max = jnp.repeat(
            segment_max, graph.n_node, total_repeat_length=num_nodes, axis=0
        )
        exp_logits = jnp.where(node_mask, jnp.exp(masked_logits - expanded_max), 0.0)
        expanded_denom = jnp.repeat(
            graph.aggregate_per_graph(exp_logits),
            graph.n_node,
            total_repeat_length=num_nodes,
            axis=0,
        )
        return safe_divide(exp_logits, expanded_denom)

    @staticmethod
    def fukui_signed_weights(graph: Graph, sources: jax.Array) -> jax.Array:
        """Per-graph signed-sum-normalised Fukui weights.

        This is the normalisation used by the MACE-POLAR implementation.

        Accepts `sources` of shape `[num_nodes]` or `[num_nodes,
        num_spin_channels]` (with `num_spin_channels` either 1 or 2); each
        channel column is normalised independently by its signed per-graph sum,
        with the exact-zero denominator guard matching MACE-POLAR. Weights may
        be negative; they sum to one per graph per channel when that channel's
        per-graph sum is nonzero. Padded nodes contribute zero to the sum and
        receive zero weight.

        Args:
            graph: The graph providing the per-graph segmentation and node mask.
            sources: Per-node raw Fukui scalars, of shape `[num_nodes]` or
                `[num_nodes, num_spin_channels]` (`num_spin_channels` is 1 or 2).

        Returns:
            Per-node weights, of the same shape as `sources`.
        """
        num_nodes = graph.nodes.positions.shape[0]
        node_mask = graph.node_mask()
        if sources.ndim == 2:
            node_mask = node_mask[:, None]
        masked = jnp.where(node_mask, sources, 0.0)
        per_graph_sum = graph.aggregate_per_graph(masked)
        per_graph_sum = jnp.where(per_graph_sum == 0, 1.0, per_graph_sum)
        expanded = jnp.repeat(
            per_graph_sum, graph.n_node, total_repeat_length=num_nodes, axis=0
        )
        return jnp.where(node_mask, masked / expanded, 0.0)

    def _input_shape_assertions(
        self, graph: Graph, weight_prediction_input: Array
    ) -> None:
        if graph.nodes.features.get("electrostatic_source") is None:
            raise ValueError(
                "FukuiEquilibrationBlock requires 'electrostatic_source' in the "
                "graph node features."
            )
        if weight_prediction_input.shape[-1] != self.weight_input_dim:
            raise ValueError(
                "FukuiEquilibrationBlock: weight_prediction_input trailing dim "
                f"{weight_prediction_input.shape[-1]} does not match "
                f"weight_input_dim {self.weight_input_dim}."
            )

    def __call__(self, graph: Graph, weight_prediction_input: Array) -> Graph:
        """Predict Fukui weights and equilibrate the electrostatic source.

        Applies `activation` to `weight_prediction_input` when
        `apply_input_activation` is set, runs it through the Fukui MLP to get
        per-node logits (squeezed to a single channel when
        `resolve_spin=False`), normalises them into weights via
        `fukui_signed_weights` or `fukui_softmax_weights` (per `weight_mode`),
        then uses those weights to equilibrate the `electrostatic_source`
        monopole (see `equilibrate_electrostatic_sources`).

        Args:
            graph: an input graph which should have the following features assigned:
                * `nodes.features['electrostatic_source']`
            weight_prediction_input: Per-node invariant scalars fed to the Fukui
                MLP, of shape `[num_nodes, weight_input_dim]`.

        Returns:
            a graph with the following features updated:
                * `nodes.features['electrostatic_source']` (equilibrated)
                * `nodes.features['fukui_coefficients']`
        """
        self._input_shape_assertions(graph, weight_prediction_input)

        if self.input_activation is not None:
            weight_prediction_input = self.input_activation(weight_prediction_input)

        fukui_logits = self.fukui_mlp(
            weight_prediction_input
        )  # [num_nodes, num_spin_channels]
        if not self.resolve_spin:
            fukui_logits = jnp.squeeze(fukui_logits, axis=-1)  # [num_nodes]

        if self.weight_mode == "signed":
            fukui_weights = self.fukui_signed_weights(graph, fukui_logits)
        elif self.weight_mode == "softmax":
            fukui_weights = self.fukui_softmax_weights(graph, fukui_logits)
        else:
            raise ValueError(
                f"Unknown weight_mode '{self.weight_mode}'. "
                "Expected 'signed' or 'softmax'."
            )

        source = graph.nodes.features["electrostatic_source"]
        equilibrated_source = self.equilibrate_electrostatic_sources(
            graph, source, fukui_weights
        )
        return graph.update_node_features(
            electrostatic_source=equilibrated_source,
            fukui_coefficients=fukui_weights,
        )
