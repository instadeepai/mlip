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
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from mlip.graph.batching_helpers import batch_graphs, pad_with_graphs
from mlip.models.electrostatics.charge_equilibration import (
    ChargeEquilibrationBlock,
    EquilibrationBlock,
    FukuiEquilibrationBlock,
)


def _equilibrate(graph, sources, weights=None):
    """Run the shared equilibration math via a `ChargeEquilibrationBlock`
    instance, inferring `resolve_spin` from the source's monopole channel count
    (2 => spin-resolved)."""
    if isinstance(sources, e3nn.IrrepsArray):
        num_channels = sources.filter(keep="0e").array.shape[-1]
    else:
        num_channels = sources.shape[-1] if sources.ndim == 2 else 1
    block = ChargeEquilibrationBlock(resolve_spin=(num_channels == 2))
    return block.equilibrate_electrostatic_sources(graph, sources, weights)


def test_equilibrate_uniform_single_channel(setup_system):
    _, graph = setup_system
    n_nodes = int(graph.n_node[0])
    graph = graph.replace_globals(charge=jnp.array([1.0]))
    corrected = _equilibrate(graph, jnp.ones((n_nodes,)))
    assert corrected.shape == (n_nodes,)
    assert_allclose(jnp.sum(corrected), 1.0, atol=1e-5, rtol=1e-4)


def test_fukui_equilibration_conserves_total_charge(setup_system):
    """Equilibrated sources must sum to the target total charge."""
    _, graph = setup_system
    n_nodes = int(graph.n_node[0])
    rng = np.random.default_rng(0)
    logits = jnp.asarray(rng.standard_normal(n_nodes), dtype=jnp.float32)
    weights = FukuiEquilibrationBlock.fukui_softmax_weights(graph, logits)
    sources = jnp.asarray(rng.standard_normal(n_nodes), dtype=jnp.float32)
    graph = graph.replace_globals(charge=jnp.array([2.0]))

    corrected = _equilibrate(graph, sources, weights=weights)

    assert jnp.all(jnp.isfinite(corrected))
    assert_allclose(jnp.sum(corrected), 2.0, atol=1e-5, rtol=1e-4)


def test_fukui_equilibration_batched_and_padded(setup_system):
    """Charge is conserved per graph in a batched, padded graph, padded nodes
    stay zero, and no NaNs are produced."""
    _, graph = setup_system
    n1 = int(graph.n_node[0])
    rng = np.random.default_rng(2)
    single = graph.update_node_features(
        partial_charges=jnp.asarray(rng.standard_normal(n1), dtype=jnp.float32),
    )
    single = single.replace_globals(charge=jnp.array([1.0]))

    batched = batch_graphs([single, single])
    n_real = int(sum(batched.n_node))
    n_edge = int(sum(batched.n_edge))
    padded = pad_with_graphs(batched, n_node=n_real + 4, n_edge=n_edge + 10, n_graph=3)
    padded = padded.replace_globals(charge=jnp.array([1.0, 1.0, 0.0]))

    n_pad = padded.nodes.positions.shape[0]
    sources = padded.nodes.features["partial_charges"]
    weights = FukuiEquilibrationBlock.fukui_softmax_weights(
        padded, jnp.asarray(rng.standard_normal(n_pad), dtype=jnp.float32)
    )

    corrected = _equilibrate(padded, sources, weights=weights)

    assert jnp.all(jnp.isfinite(corrected))
    per_graph = padded.aggregate_per_graph(corrected)
    assert_allclose(per_graph, jnp.array([1.0, 1.0, 0.0]), atol=1e-5)
    node_mask = np.asarray(padded.node_mask())
    assert_allclose(corrected[~node_mask], 0.0, atol=1e-6)


def test_fukui_signed_weights_sum_to_one_and_conserves_charge(setup_system):
    """signed weights sum to one per real graph, padded nodes get zero
    weight, and the equilibration conserves total charge per graph."""
    _, graph = setup_system
    n1 = int(graph.n_node[0])
    rng = np.random.default_rng(3)

    single = graph.update_node_features(
        partial_charges=jnp.asarray(rng.standard_normal(n1), dtype=jnp.float32),
    )
    single = single.replace_globals(charge=jnp.array([1.0]))

    batched = batch_graphs([single, single])
    n_real = int(sum(batched.n_node))
    n_edge = int(sum(batched.n_edge))
    padded = pad_with_graphs(batched, n_node=n_real + 4, n_edge=n_edge + 10, n_graph=3)
    padded = padded.replace_globals(charge=jnp.array([1.0, 1.0, 0.0]))

    sources = jnp.asarray(
        rng.standard_normal(padded.nodes.positions.shape[0]), dtype=jnp.float32
    )
    weights = FukuiEquilibrationBlock.fukui_signed_weights(padded, sources)

    assert jnp.all(jnp.isfinite(weights))
    # Weights sum to one over the real graphs; the all-padding graph sums to zero.
    per_graph_w = padded.aggregate_per_graph(weights)
    assert_allclose(per_graph_w, jnp.array([1.0, 1.0, 0.0]), atol=1e-5)
    node_mask = np.asarray(padded.node_mask())
    assert_allclose(weights[~node_mask], 0.0, atol=1e-6)

    corrected = _equilibrate(
        padded, padded.nodes.features["partial_charges"], weights=weights
    )
    assert jnp.all(jnp.isfinite(corrected))
    per_graph_q = padded.aggregate_per_graph(corrected)
    assert_allclose(per_graph_q, jnp.array([1.0, 1.0, 0.0]), atol=1e-5)


def test_fukui_signed_weights_exact_zero_guard(setup_system):
    """When a graph's sources sum to exactly zero, the exact-zero guard keeps
    the output finite (no NaN/inf) rather than dividing by zero."""
    _, graph = setup_system
    n_nodes = graph.nodes.positions.shape[0]
    sources = jnp.zeros(n_nodes, dtype=jnp.float32)  # sums to exactly 0

    weights = FukuiEquilibrationBlock.fukui_signed_weights(graph, sources)

    assert jnp.all(jnp.isfinite(weights))
    assert_allclose(weights, 0.0, atol=1e-7)


def test_fukui_softmax_weights_two_channels_sum_to_one_per_channel(setup_system):
    """2-channel softmax weights: each column sums to one per graph over real
    nodes, padded nodes get zero in every channel."""
    _, graph = setup_system
    n1 = int(graph.n_node[0])
    single = graph.update_node_features(
        partial_charges=jnp.zeros((n1,), dtype=jnp.float32)
    )
    single = single.replace_globals(charge=jnp.array([1.0]))
    batched = batch_graphs([single, single])
    n_real = int(sum(batched.n_node))
    n_edge = int(sum(batched.n_edge))
    padded = pad_with_graphs(batched, n_node=n_real + 4, n_edge=n_edge + 10, n_graph=3)

    rng = np.random.default_rng(11)
    logits = jnp.asarray(
        rng.standard_normal((padded.nodes.positions.shape[0], 2)), dtype=jnp.float32
    )
    weights = FukuiEquilibrationBlock.fukui_softmax_weights(padded, logits)

    assert weights.shape == (padded.nodes.positions.shape[0], 2)
    assert jnp.all(jnp.isfinite(weights))
    per_graph = padded.aggregate_per_graph(weights)  # [3, 2]
    assert_allclose(
        per_graph, jnp.array([[1.0, 1.0], [1.0, 1.0], [0.0, 0.0]]), atol=1e-5
    )
    node_mask = np.asarray(padded.node_mask())
    assert_allclose(weights[~node_mask], 0.0, atol=1e-6)


def test_fukui_signed_weights_two_channels_sum_to_one_per_channel(setup_system):
    """2-channel signed weights: each column sums to one per graph."""
    _, graph = setup_system
    n1 = int(graph.n_node[0])
    single = graph.update_node_features(
        partial_charges=jnp.zeros((n1,), dtype=jnp.float32)
    )
    single = single.replace_globals(charge=jnp.array([1.0]))
    batched = batch_graphs([single, single])
    n_real = int(sum(batched.n_node))
    n_edge = int(sum(batched.n_edge))
    padded = pad_with_graphs(batched, n_node=n_real + 4, n_edge=n_edge + 10, n_graph=3)

    rng = np.random.default_rng(12)
    sources = jnp.asarray(
        rng.standard_normal((padded.nodes.positions.shape[0], 2)), dtype=jnp.float32
    )
    weights = FukuiEquilibrationBlock.fukui_signed_weights(padded, sources)

    assert weights.shape == (padded.nodes.positions.shape[0], 2)
    assert jnp.all(jnp.isfinite(weights))
    per_graph = padded.aggregate_per_graph(weights)  # [3, 2]
    assert_allclose(
        per_graph, jnp.array([[1.0, 1.0], [1.0, 1.0], [0.0, 0.0]]), atol=1e-5
    )
    node_mask = np.asarray(padded.node_mask())
    assert_allclose(weights[~node_mask], 0.0, atol=1e-6)


def _two_channel_setup(graph, rng, charge, multiplicity):
    """Build (graph, sources, weights) for a 2-channel spin-resolved case."""
    n = int(graph.n_node[0])
    sources = jnp.asarray(rng.standard_normal((n, 2)), dtype=jnp.float32)
    logits = jnp.asarray(rng.standard_normal((n, 2)), dtype=jnp.float32)
    weights = FukuiEquilibrationBlock.fukui_softmax_weights(graph, logits)
    graph = graph.replace_globals(
        charge=jnp.array([charge]),
        spin_multiplicity=jnp.array([multiplicity]),
    )
    return graph, sources, weights


def test_spin_resolved_fukui_conserves_per_channel_doublet(setup_system):
    """Doublet (M=2, S=1): up channel -> (Q+1)/2, down -> (Q-1)/2, total -> Q."""
    _, graph = setup_system
    rng = np.random.default_rng(20)
    graph, sources, weights = _two_channel_setup(graph, rng, charge=1.0, multiplicity=2)

    corrected = _equilibrate(graph, sources, weights=weights)

    assert corrected.shape == sources.shape
    assert jnp.all(jnp.isfinite(corrected))
    per_graph = graph.aggregate_per_graph(corrected)  # [1, 2]
    assert_allclose(per_graph[:, 0], jnp.array([1.0]), atol=1e-4)
    assert_allclose(per_graph[:, 1], jnp.array([0.0]), atol=1e-4)
    assert_allclose(jnp.sum(per_graph, axis=-1), jnp.array([1.0]), atol=1e-4)


def test_spin_resolved_fukui_singlet_equal_split(setup_system):
    """Singlet (M=1, S=0): both channels sum to Q/2."""
    _, graph = setup_system
    rng = np.random.default_rng(21)
    graph, sources, weights = _two_channel_setup(graph, rng, charge=2.0, multiplicity=1)

    corrected = _equilibrate(graph, sources, weights=weights)
    per_graph = graph.aggregate_per_graph(corrected)
    assert jnp.all(jnp.isfinite(corrected))
    assert_allclose(per_graph[:, 0], jnp.array([1.0]), atol=1e-4)
    assert_allclose(per_graph[:, 1], jnp.array([1.0]), atol=1e-4)


def test_spin_resolved_uniform_mode_conserves_per_channel(setup_system):
    """Uniform (weights=None) also meets the per-channel spin targets."""
    _, graph = setup_system
    n = int(graph.n_node[0])
    sources = jnp.ones((n, 2), dtype=jnp.float32)
    graph = graph.replace_globals(
        charge=jnp.array([3.0]), spin_multiplicity=jnp.array([2])
    )

    corrected = _equilibrate(graph, sources)
    per_graph = graph.aggregate_per_graph(corrected)
    assert_allclose(per_graph[:, 0], jnp.array([2.0]), atol=1e-4)  # (3+1)/2
    assert_allclose(per_graph[:, 1], jnp.array([1.0]), atol=1e-4)  # (3-1)/2


def test_spin_resolved_requires_spin_multiplicity(setup_system):
    """2-channel input with no spin_multiplicity global raises ValueError."""
    _, graph = setup_system
    n = int(graph.n_node[0])
    sources = jnp.ones((n, 2), dtype=jnp.float32)
    graph = graph.replace_globals(charge=jnp.array([0.0]), spin_multiplicity=None)
    with pytest.raises(ValueError):
        _equilibrate(graph, sources)


def test_fukui_equilibration_block_two_channels(setup_system, add_electrostatic_source):
    """resolve_spin=True predicts [n, 2] Fukui weights and equilibrates the
    `2x0e + 2x1o` electrostatic source to the per-spin charge targets."""
    _, graph = setup_system
    n = int(graph.n_node[0])
    rng = np.random.default_rng(40)
    up = rng.standard_normal((n, 4)).astype(np.float32)
    down = rng.standard_normal((n, 4)).astype(np.float32)
    graph = add_electrostatic_source(graph, up, down)  # 2x0e + 2x1o
    graph = graph.replace_globals(
        charge=jnp.array([1.0]), spin_multiplicity=jnp.array([2])
    )
    weight_input = jnp.ones((n, 4), dtype=jnp.float32)

    block = FukuiEquilibrationBlock(
        weight_input_dim=4,
        mlp_hidden_dims=(8,),
        activation=nn.silu,
        kernel_init=nn.initializers.lecun_normal(),
        weight_mode="softmax",
        resolve_spin=True,
    )
    params = block.init(jax.random.PRNGKey(0), graph, weight_input)
    out = block.apply(params, graph, weight_input)

    fukui = out.nodes.features["fukui_coefficients"]
    assert fukui.shape == (n, 2)
    assert jnp.all(jnp.isfinite(fukui))
    # Equilibrated source 0e sums to the spin targets (Q+S)/2 = 1, (Q-S)/2 = 0.
    monopole = out.nodes.features["electrostatic_source"].filter(keep="0e").array
    per_graph = graph.aggregate_per_graph(monopole)  # [1, 2]
    assert_allclose(per_graph[:, 0], jnp.array([1.0]), atol=1e-4)
    assert_allclose(per_graph[:, 1], jnp.array([0.0]), atol=1e-4)


def test_fukui_equilibration_block_single_channel(setup_system):
    """resolve_spin=False predicts [n] Fukui weights and equilibrates the
    `1x0e + 1x1o` electrostatic source to the target total charge."""
    _, graph = setup_system
    n = int(graph.n_node[0])
    rng = np.random.default_rng(41)
    source = e3nn.IrrepsArray(
        "1x0e + 1x1o", jnp.asarray(rng.standard_normal((n, 4)), dtype=jnp.float32)
    )
    graph = graph.update_node_features(electrostatic_source=source)
    graph = graph.replace_globals(charge=jnp.array([2.0]))
    weight_input = jnp.ones((n, 4), dtype=jnp.float32)

    block = FukuiEquilibrationBlock(
        weight_input_dim=4,
        mlp_hidden_dims=(8,),
        activation=nn.silu,
        kernel_init=nn.initializers.lecun_normal(),
        resolve_spin=False,
    )
    params = block.init(jax.random.PRNGKey(0), graph, weight_input)
    out = block.apply(params, graph, weight_input)

    fukui = out.nodes.features["fukui_coefficients"]
    assert fukui.shape == (n,)
    assert jnp.all(jnp.isfinite(fukui))
    monopole = out.nodes.features["electrostatic_source"].filter(keep="0e").array
    assert_allclose(
        graph.aggregate_per_graph(monopole)[:, 0], jnp.array([2.0]), atol=1e-4
    )


def _irreps_sources(graph, irreps, rng):
    """Build an IrrepsArray of the given irreps with materialised chunks."""
    n = int(graph.n_node[0])
    array = jnp.asarray(
        rng.standard_normal((n, e3nn.Irreps(irreps).dim)), dtype=jnp.float32
    )
    return e3nn.IrrepsArray(irreps, array)


def test_irreps_equilibration_spin_resolved_monopole(setup_system):
    """A 2x0e monopole in a `2x0e + 2x1o` IrrepsArray is equilibrated to the
    spin targets; the 1o dipole block passes through unchanged."""
    _, graph = setup_system
    rng = np.random.default_rng(30)
    sources = _irreps_sources(graph, "2x0e + 2x1o", rng)
    graph = graph.replace_globals(
        charge=jnp.array([1.0]), spin_multiplicity=jnp.array([2])
    )

    out = _equilibrate(graph, sources)

    assert isinstance(out, e3nn.IrrepsArray)
    assert out.irreps == sources.irreps
    # 0e monopole equilibrated to (Q+S)/2 = 1.0 and (Q-S)/2 = 0.0.
    monopole = out.filter(keep="0e").array  # [n_nodes, 2]
    per_graph = graph.aggregate_per_graph(monopole)  # [1, 2]
    assert_allclose(per_graph[:, 0], jnp.array([1.0]), atol=1e-4)
    assert_allclose(per_graph[:, 1], jnp.array([0.0]), atol=1e-4)
    # higher-l block byte-identical.
    assert jnp.array_equal(out.filter(drop="0e").array, sources.filter(drop="0e").array)


def test_irreps_equilibration_single_channel_monopole(setup_system):
    """A 1x0e monopole equilibrates to Q; higher-l unchanged."""
    _, graph = setup_system
    rng = np.random.default_rng(31)
    sources = _irreps_sources(graph, "1x0e + 1x1o", rng)
    graph = graph.replace_globals(charge=jnp.array([2.0]))

    out = _equilibrate(graph, sources)

    assert out.irreps == sources.irreps
    monopole = out.filter(keep="0e").array  # [n_nodes, 1]
    assert_allclose(
        graph.aggregate_per_graph(monopole)[:, 0], jnp.array([2.0]), atol=1e-4
    )
    assert jnp.array_equal(out.filter(drop="0e").array, sources.filter(drop="0e").array)


def test_irreps_equilibration_with_explicit_weights(setup_system):
    """Explicit fukui-style weights work through the IrrepsArray path."""
    _, graph = setup_system
    n = int(graph.n_node[0])
    rng = np.random.default_rng(32)
    sources = _irreps_sources(graph, "1x0e + 1x1o", rng)
    graph = graph.replace_globals(charge=jnp.array([1.0]))
    logits = jnp.asarray(rng.standard_normal(n), dtype=jnp.float32)
    weights = FukuiEquilibrationBlock.fukui_softmax_weights(graph, logits)

    out = _equilibrate(graph, sources, weights=weights)

    monopole = out.filter(keep="0e").array
    assert_allclose(
        graph.aggregate_per_graph(monopole)[:, 0], jnp.array([1.0]), atol=1e-4
    )
    assert jnp.all(jnp.isfinite(out.array))
    assert jnp.array_equal(out.filter(drop="0e").array, sources.filter(drop="0e").array)


def _single_channel_source_graph(graph, rng, charge=1.0):
    """Attach a 1x0e + 1x1o electrostatic source and set the target charge."""
    n = int(graph.n_node[0])
    source = e3nn.IrrepsArray(
        "1x0e + 1x1o", jnp.asarray(rng.standard_normal((n, 4)), dtype=jnp.float32)
    )
    graph = graph.update_node_features(electrostatic_source=source)
    return graph.replace_globals(charge=jnp.array([charge]))


def test_fukui_equilibration_block_default_is_softmax(setup_system):
    """The default weight_mode is 'softmax': it matches an explicit softmax block,
    and differs from signed given the same MLP parameters and non-uniform inputs."""
    _, graph = setup_system
    n = int(graph.n_node[0])
    rng = np.random.default_rng(42)
    graph = _single_channel_source_graph(graph, rng)
    weight_input = jnp.asarray(rng.standard_normal((n, 4)), dtype=jnp.float32)

    common = dict(
        weight_input_dim=4,
        mlp_hidden_dims=(8,),
        activation=nn.silu,
        kernel_init=nn.initializers.lecun_normal(),
        resolve_spin=False,
    )
    default_block = FukuiEquilibrationBlock(**common)  # no weight_mode -> softmax
    params = default_block.init(jax.random.PRNGKey(0), graph, weight_input)

    def _fukui(block):
        return block.apply(params, graph, weight_input).nodes.features[
            "fukui_coefficients"
        ]

    default_fukui = _fukui(default_block)
    softmax_fukui = _fukui(FukuiEquilibrationBlock(**common, weight_mode="softmax"))
    signed_fukui = _fukui(FukuiEquilibrationBlock(**common, weight_mode="signed"))

    assert jnp.all(jnp.isfinite(default_fukui))
    assert jnp.array_equal(default_fukui, softmax_fukui)
    assert not jnp.allclose(default_fukui, signed_fukui)


def test_fukui_equilibration_block_invalid_weight_mode_raises(setup_system):
    """An unknown weight_mode raises ValueError when the block runs."""
    _, graph = setup_system
    n = int(graph.n_node[0])
    rng = np.random.default_rng(43)
    graph = _single_channel_source_graph(graph, rng)
    weight_input = jnp.ones((n, 4), dtype=jnp.float32)

    block = FukuiEquilibrationBlock(
        weight_input_dim=4,
        mlp_hidden_dims=(8,),
        activation=nn.silu,
        kernel_init=nn.initializers.lecun_normal(),
        weight_mode="bogus",
        resolve_spin=False,
    )
    with pytest.raises(ValueError):
        block.init(jax.random.PRNGKey(0), graph, weight_input)


def test_fukui_equilibration_block_requires_electrostatic_source(setup_system):
    """Missing 'electrostatic_source' raises ValueError."""
    _, graph = setup_system
    n = int(graph.n_node[0])
    graph = graph.replace_globals(charge=jnp.array([0.0]))
    weight_input = jnp.ones((n, 4), dtype=jnp.float32)

    block = FukuiEquilibrationBlock(
        weight_input_dim=4,
        mlp_hidden_dims=(8,),
        activation=nn.silu,
        kernel_init=nn.initializers.lecun_normal(),
        resolve_spin=False,
    )
    with pytest.raises(ValueError):
        block.init(jax.random.PRNGKey(0), graph, weight_input)


def test_equilibration_block_call_is_abstract(setup_system):
    """The abstract base's __call__ raises NotImplementedError."""
    _, graph = setup_system
    with pytest.raises(NotImplementedError):
        EquilibrationBlock().apply({}, graph)


def test_charge_equilibration_block_updates_partial_charges_and_total(setup_system):
    """graph -> graph: partial_charges are equilibrated to the target total charge
    and the pre-equilibration per-graph total is stored in non_corrected_charge."""
    _, graph = setup_system
    n = int(graph.n_node[0])
    rng = np.random.default_rng(44)
    partial_charges = jnp.asarray(rng.standard_normal(n), dtype=jnp.float32)
    graph = graph.update_node_features(partial_charges=partial_charges)
    graph = graph.replace_globals(charge=jnp.array([1.0]))

    block = ChargeEquilibrationBlock()
    params = block.init(jax.random.PRNGKey(0), graph)
    out = block.apply(params, graph)

    # non_corrected_charge records the pre-equilibration per-graph total.
    assert_allclose(
        out.globals.features["non_corrected_charge"],
        graph.aggregate_per_graph(partial_charges),
        atol=1e-5,
    )
    # Equilibrated partial charges sum to the target total charge.
    equilibrated = out.nodes.features["partial_charges"]
    assert_allclose(out.aggregate_per_graph(equilibrated), jnp.array([1.0]), atol=1e-5)


@pytest.fixture
def partial_charge_force_fields(
    partial_charges_mace_force_field,
    partial_charges_nequip_force_field,
    partial_charges_visnet_force_field,
    partial_charges_esen_force_field,
):
    """The four partial-charge-predicting force fields, keyed by model name."""
    return {
        "mace": partial_charges_mace_force_field,
        "nequip": partial_charges_nequip_force_field,
        "visnet": partial_charges_visnet_force_field,
        "esen": partial_charges_esen_force_field,
    }


@pytest.mark.parametrize("model_name", ["mace", "nequip", "visnet", "esen"])
def test_charge_equilibration_on_model_output(
    model_name, partial_charge_force_fields, setup_system
):
    """Every charge-predicting model runs ChargeEquilibrationBlock internally, so
    its partial charges sum to the target total charge and the uncorrected total
    is recorded."""
    _, graph = setup_system
    graph = graph.replace_globals(charge=jnp.array([1.0]))
    out_graph = partial_charge_force_fields[model_name].calculate(graph)

    charges = out_graph.nodes.features["partial_charges"]
    assert jnp.all(jnp.isfinite(charges))
    assert_allclose(out_graph.aggregate_per_graph(charges), jnp.array([1.0]), atol=1e-4)
    assert "non_corrected_charge" in out_graph.globals.features


def test_fukui_input_activation_is_applied_without_hidden_layers(
    setup_system, add_electrostatic_source
):
    """`apply_input_activation` supplies the nonlinearity that `MLP` cannot.

    `MLP` runs its activation only *between* hidden layers, so with
    `mlp_hidden_dims=()` -- how both polar call sites build this block --
    `activation` never runs inside the MLP and the weights would be affine in the
    inputs. Affine logits are near zero-mean, which makes the signed per-graph
    sum that normalises them cancel. Same parameters, so any difference here is
    the input activation and nothing else.
    """
    _, graph = setup_system
    n = int(graph.n_node[0])
    rng = np.random.default_rng(7)
    up = rng.standard_normal((n, 4)).astype(np.float32)
    down = rng.standard_normal((n, 4)).astype(np.float32)
    graph = add_electrostatic_source(graph, up, down)
    graph = graph.replace_globals(
        charge=jnp.array([0.0]), spin_multiplicity=jnp.array([1])
    )
    weight_input = jnp.asarray(rng.standard_normal((n, 4)), dtype=jnp.float32)

    common = dict(
        weight_input_dim=4,
        mlp_hidden_dims=(),
        activation=nn.silu,
        kernel_init=nn.initializers.lecun_normal(),
        resolve_spin=True,
    )
    without = FukuiEquilibrationBlock(**common, apply_input_activation=False)
    with_activation = FukuiEquilibrationBlock(**common, apply_input_activation=True)

    params = without.init(jax.random.PRNGKey(0), graph, weight_input)
    # The activation carries no parameters, so the same tree binds to both.
    plain = without.apply(params, graph, weight_input).nodes.features[
        "fukui_coefficients"
    ]
    activated = with_activation.apply(params, graph, weight_input).nodes.features[
        "fukui_coefficients"
    ]

    assert jnp.all(jnp.isfinite(plain))
    assert jnp.all(jnp.isfinite(activated))
    assert not jnp.allclose(plain, activated)


def test_polar_fukui_nonlinearity_is_wired_at_both_sites(
    polar_tail_graph_and_network,
):
    """Both Fukui predictions must be nonlinear in the node features.

    The initial block reads the backbone's raw `latent` scalars, so it has to
    activate its own input. The field-update block's input is the `0e` block of a
    gated readout, which `e3nn.gate` has already passed through `activation`, so
    it must NOT activate again -- that would stack two nonlinearities instead of
    adding a missing one. Pinned here because neither choice is visible in the
    parameter tree: activations carry no weights.
    """
    graph, network = polar_tail_graph_and_network()
    polar = network.bind(network.init(jax.random.PRNGKey(0), graph))

    assert polar.initial_fukui.apply_input_activation is True
    for update_block in polar.update_blocks:
        assert update_block.fukui_equilibration_block.apply_input_activation is False
