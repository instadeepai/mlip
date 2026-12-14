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

import math

import e3nn_jax as e3nn
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.special import erf
from numpy.testing import assert_allclose

from mlip.graph.batching_helpers import batch_graphs, pad_with_graphs
from mlip.models.electrostatics.electrostatic_blocks import (
    ElectrostaticPotentialGTOBlock,
    ExternalPotentialGTOBlock,
    LinearElectrostaticSourceBlock,
    NonLocalEnergyBlock,
    PolarMultipoleUpdateBlock,
)
from mlip.models.electrostatics.electrostatic_utils import EPSILON_0

ELECTROSTATIC_SOURCE_BLOCK_OUT_IRREPS = "2x0e + 2x1o"


def _potential_by_spin(potential, num_radial):
    """Spin-axis view of a spin-outer `2*num_radial x0e + 2*num_radial x1o`
    potential, as `[n, 2, num_radial, 4]` (spin, radial, `[l0, l1_x, l1_y,
    l1_z]`). Uses `mul_to_axis` to expose the spin channels rather than a
    manual split; channel order is spin-outer (index 0 = up, 1 = down).
    """
    per_channel = potential.mul_to_axis().array  # [n, 2 * num_radial, 4]
    n = per_channel.shape[0]
    return per_channel.reshape(n, 2, num_radial, 4)


def _reference_to_radial(ref, num_radial):
    """Reshape a block `nr x0e + nr x1o` reference `[n, 4 * nr]` into
    `[n, nr, 4]` (radial, `[l0, l1_x, l1_y, l1_z]`) to match the per-channel
    layout of :func:`_potential_by_spin`."""
    l0 = ref[:, :num_radial]  # [n, nr]
    l1 = ref[:, num_radial:].reshape(-1, num_radial, 3)  # [n, nr, (x, y, z)]
    return np.concatenate([l0[:, :, None], l1], axis=-1)  # [n, nr, 4]


def _run_electrostatic_source_block(graph, latent, feature_name="latent"):
    g = graph.update_node_features(**{feature_name: latent})
    block = LinearElectrostaticSourceBlock(
        latent_irreps=latent.irreps, latent_feature_name=feature_name
    )
    params = block.init(jax.random.PRNGKey(0), g)
    return block.apply(params, g)


def test_electrostatic_source_block_outputs_irreps_and_shape(setup_system):
    _, graph = setup_system
    n = int(sum(graph.n_node))
    latent = e3nn.normal(e3nn.Irreps("8x0e + 8x1o"), jax.random.PRNGKey(1), (n,))
    out = _run_electrostatic_source_block(graph, latent)
    source = out.nodes.features["electrostatic_source"]
    # Both spin channels joined into one 2x0e + 2x1o array.
    assert source.irreps == e3nn.Irreps(ELECTROSTATIC_SOURCE_BLOCK_OUT_IRREPS)
    assert source.array.shape == (n, 8)


def test_electrostatic_source_block_is_equivariant(setup_system):
    _, graph = setup_system
    n = int(sum(graph.n_node))
    latent = e3nn.normal(e3nn.Irreps("8x0e + 8x1o"), jax.random.PRNGKey(3), (n,))
    g = graph.update_node_features(latent=latent)
    block = LinearElectrostaticSourceBlock(latent_irreps="8x0e + 8x1o")
    params = block.init(jax.random.PRNGKey(0), g)
    out = block.apply(params, g)

    a, b, c = 0.3, 0.7, 1.1
    g_rot = graph.update_node_features(latent=latent.transform_by_angles(a, b, c))
    out_rot = block.apply(params, g_rot)

    expected = out.nodes.features["electrostatic_source"].transform_by_angles(a, b, c)
    np.testing.assert_allclose(
        out_rot.nodes.features["electrostatic_source"].array, expected.array, atol=1e-5
    )


def test_electrostatic_source_block_scalar_only_latent_gives_zero_dipole(setup_system):
    _, graph = setup_system
    n = int(sum(graph.n_node))
    latent = e3nn.IrrepsArray("8x0e", jnp.ones((n, 8)))
    out = _run_electrostatic_source_block(graph, latent)
    source = out.nodes.features["electrostatic_source"].array
    # columns 0:2 are the 0e (monopole) part; columns 2:8 are the 1o (dipole) part.
    np.testing.assert_allclose(source[:, 2:], 0.0, atol=1e-6)


def test_electrostatic_source_block_padded_nodes_are_zeroed(setup_system, pad_graph):
    _, graph = setup_system
    n_real = int(sum(graph.n_node))
    max_n_node = n_real + 3
    max_n_edge = int(sum(graph.n_edge)) + 2
    padded = pad_graph(graph, 2, max_n_node, max_n_edge)
    latent = e3nn.normal(
        e3nn.Irreps("8x0e + 8x1o"), jax.random.PRNGKey(4), (max_n_node,)
    )
    out = _run_electrostatic_source_block(padded, latent)
    source = out.nodes.features["electrostatic_source"].array
    assert np.allclose(source[n_real:], 0.0)


def test_electrostatic_source_block_unresolved_spin_single_channel(setup_system):
    """With resolve_spin=False the block emits a single spin-unresolved
    `1x0e + 1x1o` source instead of the spin-outer `2x0e + 2x1o`."""
    _, graph = setup_system
    n = int(sum(graph.n_node))
    latent = e3nn.normal(e3nn.Irreps("8x0e + 8x1o"), jax.random.PRNGKey(5), (n,))
    g = graph.update_node_features(latent=latent)
    block = LinearElectrostaticSourceBlock(
        latent_irreps="8x0e + 8x1o", resolve_spin=False
    )
    params = block.init(jax.random.PRNGKey(0), g)
    out = block.apply(params, g)

    source = out.nodes.features["electrostatic_source"]
    assert source.irreps == e3nn.Irreps("1x0e + 1x1o")
    assert source.array.shape == (n, 4)


def _reference_electrostatic_potential(
    source,
    positions,
    senders,
    receivers,
    source_gto_width,
    sigmas_recv,
    offset,
    cl_sigma,
    numpy_copy_displacements,
    numpy_copy_charges,
):
    """Independent numpy reference for v_i on a single (unpadded) graph.

    `source` is [n, 4] in e3nn_jax order [q, p_x, p_y, p_z] (Cartesian); returns the
    packed e3nn `{nr}x0e + {nr}x1o` array of shape [n, 4*nr]. `cl_sigma`,
    `numpy_copy_displacements`, and `numpy_copy_charges` are the conftest
    factory-fixture callables, passed in explicitly since this is a plain
    module-level helper (not itself a fixture).
    """
    n = positions.shape[0]
    nr = len(sigmas_recv)
    k_e = 1.0 / (4.0 * math.pi * EPSILON_0)
    s_feat = np.sqrt((source_gto_width**2 + np.asarray(sigmas_recv) ** 2) / 2.0)  # [nr]
    disp = numpy_copy_displacements(offset)
    ch = numpy_copy_charges(source, offset)  # [centre, x, y, z]

    pot = np.zeros((n, 4, nr))
    for e in range(len(senders)):
        j, i = int(senders[e]), int(receivers[e])
        base = positions[i] - positions[j]
        for r in range(4):
            for s in range(4):
                d = float(np.linalg.norm(base + disp[r] - disp[s]))
                ker = k_e * np.asarray(erf(0.5 * d / s_feat)) / (d + 1e-6)  # [nr]
                pot[i, r, :] += ch[j, s] * ker

    l0 = np.array([
        cl_sigma(0, s, "receiver") / cl_sigma(0, s, "multipoles") for s in sigmas_recv
    ])
    l1 = np.array([
        math.sqrt(3)
        * s**2
        * cl_sigma(1, s, "receiver")
        / cl_sigma(0, s, "multipoles")
        / offset
        for s in sigmas_recv
    ])
    v_l0 = l0 * pot[:, 0, :]  # [n, nr]
    v_x = l1 * (pot[:, 1, :] - pot[:, 0, :])
    v_y = l1 * (pot[:, 2, :] - pot[:, 0, :])
    v_z = l1 * (pot[:, 3, :] - pot[:, 0, :])
    v1 = np.stack([v_x, v_y, v_z], axis=-1).reshape(n, nr * 3)  # (x,y,z) per radial
    return np.concatenate([v_l0, v1], axis=-1)


@pytest.fixture
def make_block(density_gto, receiver_gto):
    def _factory(source_gto_width=1.5, sigmas_recv=(1.0, 2.0), offset=0.1):
        return ElectrostaticPotentialGTOBlock(
            source_basis=density_gto(source_gto_width),
            target_basis=receiver_gto(sigmas_recv),
            dipole_epsilon=offset,
        )

    return _factory


def test_electrostatic_potential_block_raises_without_features(
    setup_system, make_block
):
    _, graph = setup_system
    block = make_block()
    with pytest.raises(ValueError):
        block.init(jax.random.PRNGKey(0), graph)


def test_electrostatic_potential_block_output_irreps_and_shape(
    two_atom_lr_graph, add_electrostatic_source, make_block
):
    graph = two_atom_lr_graph()
    rng = np.random.default_rng(0)
    up = rng.standard_normal((2, 4)).astype(np.float32)
    down = rng.standard_normal((2, 4)).astype(np.float32)
    graph = add_electrostatic_source(graph, up, down)
    block = make_block(sigmas_recv=(1.0, 2.0))

    params = block.init(jax.random.PRNGKey(0), graph)
    out = block.apply(params, graph)

    v = out.nodes.features["electrostatic_potential"]
    assert isinstance(v, e3nn.IrrepsArray)
    assert v.irreps == e3nn.Irreps("4x0e + 4x1o")  # 2 * num_radial, num_radial=2
    assert v.array.shape == (2, 16)  # 8 * num_radial

    by_spin = _potential_by_spin(v, num_radial=2)
    assert by_spin.shape == (2, 2, 2, 4)  # [n, spin, radial, comp]


def test_electrostatic_potential_block_matches_reference(
    two_atom_lr_graph,
    add_electrostatic_source,
    make_block,
    cl_sigma,
    numpy_copy_displacements,
    numpy_copy_charges,
):
    graph = two_atom_lr_graph(separation=2.3)
    rng = np.random.default_rng(1)
    up = rng.standard_normal((2, 4)).astype(np.float64)
    down = rng.standard_normal((2, 4)).astype(np.float64)
    graph = add_electrostatic_source(graph, up, down)
    source_gto_width, sigmas_recv, offset = 1.5, (1.0, 2.0), 0.1
    block = make_block(source_gto_width, sigmas_recv, offset)

    params = block.init(jax.random.PRNGKey(0), graph)
    out = block.apply(params, graph)

    positions = np.asarray(graph.nodes.positions)
    senders = np.asarray(graph.senders_long_range)
    receivers = np.asarray(graph.receivers_long_range)
    nr = len(sigmas_recv)
    actual_by_spin = _potential_by_spin(
        out.nodes.features["electrostatic_potential"], nr
    )  # [n, 2, nr, 4]
    for spin, feats in enumerate([up, down]):
        expected = _reference_electrostatic_potential(
            feats,
            positions,
            senders,
            receivers,
            source_gto_width,
            sigmas_recv,
            offset,
            cl_sigma,
            numpy_copy_displacements,
            numpy_copy_charges,
        )
        expected_by_radial = _reference_to_radial(expected, nr)  # [n, nr, 4]
        # Loose tolerance: the block runs in float32 and the l=1 channel is a
        # finite difference of near-equal potentials (catastrophic cancellation
        # amplified by 1/offset), so ~1e-3 is expected against the float64 ref.
        assert_allclose(
            np.asarray(actual_by_spin[:, spin]),
            expected_by_radial,
            rtol=3e-3,
            atol=1e-3,
        )


def test_electrostatic_potential_block_padded_nodes_zero(
    two_atom_lr_graph, add_electrostatic_source, make_block
):
    graph = two_atom_lr_graph(separation=2.0)
    rng = np.random.default_rng(2)
    up = rng.standard_normal((2, 4)).astype(np.float32)
    down = rng.standard_normal((2, 4)).astype(np.float32)
    single = add_electrostatic_source(graph, up, down)

    batched = batch_graphs([single, single])
    n_real = int(sum(batched.n_node))
    n_edge = int(sum(batched.n_edge))
    n_edge_lr = int(sum(batched.n_edge_long_range))
    padded = pad_with_graphs(
        batched,
        n_node=n_real + 3,
        n_edge=n_edge + 5,
        n_graph=3,
        n_edge_long_range=n_edge_lr + 4,
    )
    block = make_block()
    params = block.init(jax.random.PRNGKey(0), padded)
    out = block.apply(params, padded)

    node_mask = np.asarray(padded.node_mask())
    by_spin = np.asarray(
        _potential_by_spin(out.nodes.features["electrostatic_potential"], num_radial=2)
    )  # [n, 2, nr, 4]
    assert np.all(np.isfinite(by_spin))
    assert_allclose(by_spin[~node_mask], 0.0, atol=1e-7)


_UPDATE_HIDDEN = "8x0e + 8x1o"
_UPDATE_POTENTIAL = "4x0e + 4x1o"
_UPDATE_NUM_SPECIES = 5


def _make_update_block():
    return PolarMultipoleUpdateBlock(
        hidden_irreps=_UPDATE_HIDDEN,
        potential_irreps=_UPDATE_POTENTIAL,
        num_species=_UPDATE_NUM_SPECIES,
    )


def _graph_with_update_inputs(graph, key=0):
    n = graph.nodes.positions.shape[0]
    k = jax.random.PRNGKey(key)
    k1, k2, k3 = jax.random.split(k, 3)
    graph = graph.update_node_features(
        latent=e3nn.normal(e3nn.Irreps(_UPDATE_HIDDEN), k1, (n,)),
        electrostatic_potential=e3nn.normal(e3nn.Irreps(_UPDATE_POTENTIAL), k2, (n,)),
        electrostatic_source=e3nn.normal(e3nn.Irreps("2x0e + 2x1o"), k3, (n,)),
        species=jnp.zeros(n, dtype=jnp.int32),
    )
    # The block equilibrates the source, which needs the charge / spin globals.
    return graph.replace_globals(
        charge=jnp.array([1.0]), spin_multiplicity=jnp.array([2])
    )


def test_multipole_update_block_output_keys_and_shapes(setup_system):
    _, graph = setup_system
    g = _graph_with_update_inputs(graph)
    n = graph.nodes.positions.shape[0]
    block = _make_update_block()
    params = block.init(jax.random.PRNGKey(0), g)
    out = block.apply(params, g)

    source = out.nodes.features["electrostatic_source"]
    assert isinstance(source, e3nn.IrrepsArray)
    assert source.irreps == e3nn.Irreps("2x0e + 2x1o")
    assert source.array.shape == (n, 8)

    fukui = out.nodes.features["fukui_coefficients"]
    assert fukui.shape == (n, 2)
    assert jnp.all(jnp.isfinite(fukui))


def test_multipole_update_block_raises_without_latent(setup_system):
    """Test that PolarMultipoleUpdateBlock raises if latent is missing."""
    _, graph = setup_system
    n = graph.nodes.positions.shape[0]
    k = jax.random.PRNGKey(0)
    k2, k3 = jax.random.split(k, 2)
    # Build a graph missing the required `latent` feature.
    graph_without_latent = graph.update_node_features(
        electrostatic_potential=e3nn.normal(e3nn.Irreps(_UPDATE_POTENTIAL), k2, (n,)),
        electrostatic_source=e3nn.normal(e3nn.Irreps("2x0e + 2x1o"), k3, (n,)),
        species=jnp.zeros(n, dtype=jnp.int32),
    )
    graph_without_latent = graph_without_latent.replace_globals(
        charge=jnp.array([1.0]), spin_multiplicity=jnp.array([2])
    )
    block = _make_update_block()
    with pytest.raises((ValueError, KeyError)):
        block.init(jax.random.PRNGKey(0), graph_without_latent)


def test_multipole_update_block_unresolved_spin_single_channel(setup_system):
    """With resolve_spin=False the update block emits a single-channel
    `1x0e + 1x1o` source and `[n, 1]` Fukui coefficients."""
    _, graph = setup_system
    n = graph.nodes.positions.shape[0]
    potential_irreps = "2x0e + 2x1o"  # spin-unresolved: num_radial channels
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(0), 3)
    g = graph.update_node_features(
        latent=e3nn.normal(e3nn.Irreps(_UPDATE_HIDDEN), k1, (n,)),
        electrostatic_potential=e3nn.normal(e3nn.Irreps(potential_irreps), k2, (n,)),
        electrostatic_source=e3nn.normal(e3nn.Irreps("1x0e + 1x1o"), k3, (n,)),
        species=jnp.zeros(n, dtype=jnp.int32),
    )
    # Single-channel equilibration only needs the total charge.
    g = g.replace_globals(charge=jnp.array([1.0]))
    block = PolarMultipoleUpdateBlock(
        hidden_irreps=_UPDATE_HIDDEN,
        potential_irreps=potential_irreps,
        num_species=_UPDATE_NUM_SPECIES,
        resolve_spin=False,
    )
    params = block.init(jax.random.PRNGKey(1), g)
    out = block.apply(params, g)

    source = out.nodes.features["electrostatic_source"]
    assert source.irreps == e3nn.Irreps("1x0e + 1x1o")
    assert source.array.shape == (n, 4)

    fukui = out.nodes.features["fukui_coefficients"]
    # Single spin channel: FukuiEquilibrationBlock squeezes to [n_nodes].
    assert fukui.shape == (n,)
    assert jnp.all(jnp.isfinite(fukui))


def test_multipole_update_block_is_equivariant(setup_system):
    _, graph = setup_system
    g = _graph_with_update_inputs(graph, key=1)
    block = _make_update_block()
    params = block.init(jax.random.PRNGKey(0), g)
    out = block.apply(params, g)

    a, b, c = 0.3, 0.7, 1.1
    g_rot = g.update_node_features(
        latent=g.nodes.features["latent"].transform_by_angles(a, b, c),
        electrostatic_potential=g.nodes.features[
            "electrostatic_potential"
        ].transform_by_angles(a, b, c),
        electrostatic_source=g.nodes.features[
            "electrostatic_source"
        ].transform_by_angles(a, b, c),
    )
    out_rot = block.apply(params, g_rot)

    expected = out.nodes.features["electrostatic_source"].transform_by_angles(a, b, c)
    np.testing.assert_allclose(
        out_rot.nodes.features["electrostatic_source"].array,
        expected.array,
        atol=1e-4,
    )
    # Fukui coefficients are invariant scalars.
    np.testing.assert_allclose(
        out_rot.nodes.features["fukui_coefficients"],
        out.nodes.features["fukui_coefficients"],
        atol=1e-4,
    )


@pytest.fixture
def local_energy_graph(two_atom_lr_graph, add_electrostatic_source):
    def _factory(num_channels=4, num_gto_widths=2, seed=0):
        graph = two_atom_lr_graph()
        graph = graph.replace_globals(
            charge=jnp.array([0.0]), spin_multiplicity=jnp.array([1])
        )
        n = graph.nodes.positions.shape[0]
        keys = jax.random.split(jax.random.PRNGKey(seed), 4)
        latent = e3nn.normal(
            e3nn.Irreps(f"{num_channels}x0e + {num_channels}x1o"), keys[0], (n,)
        )
        potential = e3nn.normal(
            e3nn.Irreps(f"{2 * num_gto_widths}x0e + {2 * num_gto_widths}x1o"),
            keys[1],
            (n,),
        )
        up = jax.random.normal(keys[2], (n, 4))
        down = jax.random.normal(keys[3], (n, 4))
        graph = graph.update_node_features(
            latent=latent, electrostatic_potential=potential
        )
        graph = add_electrostatic_source(graph, up, down)
        return graph, num_channels, num_gto_widths

    return _factory


def test_non_local_energy_block_writes_global(local_energy_graph):
    graph, C, W = local_energy_graph()
    block = NonLocalEnergyBlock(
        hidden_irreps=f"{C}x0e + {C}x1o",
        potential_irreps=f"{2 * W}x0e + {2 * W}x1o",
        mlp_hidden_dims=(16, 16),
    )
    params = block.init(jax.random.PRNGKey(1), graph)
    out = block.apply(params, graph)
    energy = out.globals.features["non_local_energy"]
    assert energy.shape == (graph.num_graphs,)
    assert jnp.all(jnp.isfinite(energy))


def test_non_local_energy_block_is_rotation_invariant(local_energy_graph):
    graph, C, W = local_energy_graph()
    block = NonLocalEnergyBlock(
        hidden_irreps=f"{C}x0e + {C}x1o",
        potential_irreps=f"{2 * W}x0e + {2 * W}x1o",
        mlp_hidden_dims=(16, 16),
    )
    params = block.init(jax.random.PRNGKey(1), graph)
    energy = block.apply(params, graph).globals.features["non_local_energy"]

    rotation = e3nn.rand_matrix(jax.random.PRNGKey(2))

    def _rotate(feature):
        rotated = feature.array @ feature.irreps.D_from_matrix(rotation)
        return e3nn.IrrepsArray(feature.irreps, rotated)

    rotated_graph = graph.update_node_features(
        latent=_rotate(graph.nodes.features["latent"]),
        electrostatic_potential=_rotate(
            graph.nodes.features["electrostatic_potential"]
        ),
        electrostatic_source=_rotate(graph.nodes.features["electrostatic_source"]),
    )
    rotated_energy = block.apply(params, rotated_graph).globals.features[
        "non_local_energy"
    ]
    np.testing.assert_allclose(rotated_energy, energy, atol=1e-5)


@pytest.mark.parametrize("resolve_spin", [True, False])
def test_external_potential_matches_equivalent_atom(
    two_atom_lr_graph, add_electrostatic_source, density_gto, receiver_gto, resolve_spin
):
    """An external charge with the source width projects exactly like an atom.

    Atom 1 carries monopole q in the internal block; the external block puts q at
    atom 1's position. The features seen by atom 0 must agree (atom 1 itself is
    excluded: the internal sum has no self-edges).
    """
    q, separation = 0.8, 2.5
    source_basis, target_basis = density_gto(1.5), receiver_gto((1.5, 3.0))
    graph = two_atom_lr_graph(separation=separation)

    if resolve_spin:
        half = jnp.array([[0, 0, 0, 0], [q / 2, 0, 0, 0]])
        internal_graph = add_electrostatic_source(graph, half, half)
    else:
        internal_graph = graph.update_node_features(
            electrostatic_source=e3nn.IrrepsArray(
                "1x0e + 1x1o", jnp.array([[0, 0, 0, 0], [q, 0, 0, 0]])
            )
        )
    internal_block = ElectrostaticPotentialGTOBlock(
        source_basis=source_basis,
        target_basis=target_basis,
        resolve_spin=resolve_spin,
        dipole_epsilon=0.1,
    )
    internal = internal_block.apply({}, internal_graph).nodes.features[
        "electrostatic_potential"
    ]

    external_graph = graph.replace_globals(
        external_charges=jnp.array([[q]]),
        external_charge_positions=jnp.array([[[separation, 0.0, 0.0]]]),
    )
    external_block = ExternalPotentialGTOBlock(
        target_basis=target_basis,
        external_gto_width=1.5,
        resolve_spin=resolve_spin,
        dipole_epsilon=0.1,
    )
    external = external_block.apply({}, external_graph)

    assert external.irreps == internal.irreps
    np.testing.assert_allclose(external.array[0], internal.array[0], rtol=1e-5)


def test_external_potential_zero_without_charge(two_atom_lr_graph, receiver_gto):
    graph = two_atom_lr_graph(separation=2.0).replace_globals(
        external_charges=jnp.array([[0.0]]),
        external_charge_positions=jnp.array([[[0.0, 0.0, 3.0]]]),
    )
    block = ExternalPotentialGTOBlock(target_basis=receiver_gto((1.5, 3.0)))
    np.testing.assert_allclose(block.apply({}, graph).array, 0.0)


@pytest.mark.parametrize("external_chunk_size", [1, 2, 3])
def test_external_potential_chunked_matches_unchunked(
    two_atom_lr_graph, receiver_gto, external_chunk_size
):
    """Chunking over the external charges, including a ragged last chunk, gives
    the same potential features."""
    graph = two_atom_lr_graph(separation=2.0).replace_globals(
        external_charges=jnp.array([[1.0, -0.5, 0.25]]),
        external_charge_positions=jnp.array([
            [[0.0, 0.0, 4.0], [3.0, 1.0, 0.0], [-2.0, 2.0, 1.0]]
        ]),
    )
    target_basis = receiver_gto((1.5, 3.0))
    reference = ExternalPotentialGTOBlock(target_basis=target_basis).apply({}, graph)
    chunked = ExternalPotentialGTOBlock(
        target_basis=target_basis, external_chunk_size=external_chunk_size
    ).apply({}, graph)

    # Float32 rounding of the reordered sum, amplified by the dipole projection.
    np.testing.assert_allclose(chunked.array, reference.array, rtol=1e-4, atol=1e-5)
