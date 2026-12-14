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
from ase import Atoms
from jax.scipy.special import erf
from numpy.testing import assert_allclose

from mlip.data import ChemicalSystem
from mlip.graph import Graph
from mlip.graph.batching_helpers import batch_graphs, pad_with_graphs
from mlip.models.electrostatics.electrostatic_utils import (
    EPSILON_0,
    compute_coulomb_long_range_interactions,
    compute_external_charge_energy,
    compute_hartree_energy,
    copy_pair_distances,
    erf_coulomb_kernel,
    expand_dipole_source_charges,
    long_range_edge_mask,
    pack_scalar_vector_to_irreps,
    physnet_envelope_function,
    projection_factors,
)
from mlip.models.electrostatics.gaussian_type_orbitals import GaussianTypeOrbitals
from mlip.utils.safe_norm import safe_norm


def test_expand_dipole_source_charges_preserves_total_charge():
    offset = 0.1
    # e3nn 1o order [q, p_y, p_z, p_x].
    source = jnp.array([[2.0, -0.3, 0.5, 0.7], [-1.0, 0.2, 0.0, -0.4]])
    charges = expand_dipole_source_charges(source, offset)
    assert charges.shape == (2, 4)
    # The four copies of each node sum back to the node monopole q.
    assert_allclose(
        np.asarray(charges.sum(axis=-1)), np.asarray(source[:, 0]), atol=1e-6
    )


def test_expand_dipole_source_charges_recovers_dipole():
    offset = 0.1
    source = jnp.array([[2.0, 0.7, -0.3, 0.5]])  # [q, p_x, p_y, p_z] (e3nn_jax xyz)
    charges = expand_dipole_source_charges(source, offset)
    # copies are [centre, x, y, z]; recovered dipole = copy_charge * offset.
    assert_allclose(
        float(charges[0, 1] * offset), float(source[0, 1]), atol=1e-6
    )  # p_x
    assert_allclose(
        float(charges[0, 2] * offset), float(source[0, 2]), atol=1e-6
    )  # p_y
    assert_allclose(
        float(charges[0, 3] * offset), float(source[0, 3]), atol=1e-6
    )  # p_z


def test_expand_dipole_source_charges_pure_monopole():
    source = jnp.array([[1.5, 0.0, 0.0, 0.0]])
    charges = expand_dipole_source_charges(source, 0.1)
    assert_allclose(np.asarray(charges), np.array([[1.5, 0.0, 0.0, 0.0]]), atol=1e-7)


def test_copy_pair_distances_centre_and_displaced():
    offset = 0.1
    base = jnp.array([[2.0, 0.0, 0.0], [0.0, 3.0, 0.0]])  # [E=2, 3]
    d = copy_pair_distances(base, offset)
    assert d.shape == (2, 4, 4)
    # centre receiver, centre source (r=0, s=0): distance == |base|.
    assert_allclose(float(d[0, 0, 0]), 2.0, atol=1e-6)
    assert_allclose(float(d[1, 0, 0]), 3.0, atol=1e-6)
    # centre receiver, x-source (r=0, s=1): base - (offset, 0, 0).
    assert_allclose(
        float(d[0, 0, 1]),
        float(np.linalg.norm([2.0 - offset, 0.0, 0.0])),
        atol=1e-6,
    )
    # x-receiver, centre source (r=1, s=0): base + (offset, 0, 0).
    assert_allclose(
        float(d[0, 1, 0]),
        float(np.linalg.norm([2.0 + offset, 0.0, 0.0])),
        atol=1e-6,
    )


def test_erf_coulomb_kernel_matches_formula():
    d = jnp.array([1.0, 5.0])
    sigma_a, sigma_b = 1.0, 2.0
    sigma_eff = np.sqrt(sigma_a**2 + sigma_b**2)
    k_e = 1.0 / (4.0 * np.pi * EPSILON_0)
    expected = (
        k_e
        * np.asarray(erf(np.asarray(d) / (np.sqrt(2.0) * sigma_eff)))
        / (np.asarray(d) + 1e-6)
    )
    assert_allclose(
        np.asarray(erf_coulomb_kernel(d, sigma_a, sigma_b)), expected, rtol=1e-6
    )


def test_long_range_edge_mask_single_graph_all_true(two_atom_lr_graph):
    graph = two_atom_lr_graph()
    mask = long_range_edge_mask(graph)
    assert mask.shape[0] == graph.senders_long_range.shape[0]
    assert bool(jnp.all(mask))


def test_long_range_edge_mask_padded_edges_false(two_atom_lr_graph):
    single = two_atom_lr_graph()
    batched = batch_graphs([single, single])
    n_real = int(sum(batched.n_edge_long_range))
    padded = pad_with_graphs(
        batched,
        n_node=int(sum(batched.n_node)) + 3,
        n_edge=int(sum(batched.n_edge)) + 5,
        n_graph=3,
        n_edge_long_range=n_real + 4,
    )
    mask = np.asarray(long_range_edge_mask(padded))
    assert mask[:n_real].all()
    assert not mask[n_real:].any()


def test_compute_coulomb_long_range_interactions(setup_system):
    atoms, _ = setup_system
    chemical_system = ChemicalSystem.from_ase_atoms(atoms)
    graph = Graph.from_chemical_system(
        chemical_system,
        graph_cutoff_angstrom=3.0,
        long_range_cutoff_angstrom=10.0,
    )
    assert graph.n_edge_long_range is not None
    n_long_range_edges = int(graph.n_edge_long_range[0])
    assert n_long_range_edges > 0

    # add random partial charges to the graph
    n_nodes = int(graph.n_node[0])
    rng = np.random.default_rng(0)
    partial_charges = jnp.asarray(rng.standard_normal(n_nodes), dtype=jnp.float32)
    graph = graph.update_node_features(partial_charges=partial_charges)

    # compute long range interactions
    interactions = compute_coulomb_long_range_interactions(graph)

    # shape matches the number of long range edges and all values are finite
    assert interactions.shape == (n_long_range_edges,)
    assert jnp.all(jnp.isfinite(interactions))


def test_compute_coulomb_long_range_interactions_uses_minimum_image_distance():
    """In a periodic cell, the Coulomb sum must use minimum-image distances.

    Two atoms separated by 0.6 along x in a 1-Å cubic cell. Without PBC the
    raw distance is 0.6 (not the minimum). With PBC the minimum-image distance
    is 0.4 (across the boundary).
    """
    atoms = Atoms(
        "H2",
        positions=[[0.0, 0.0, 0.0], [0.6, 0.0, 0.0]],
        pbc=True,
        cell=[1.0, 1.0, 1.0],
    )
    chemical_system = ChemicalSystem.from_ase_atoms(atoms)
    graph = Graph.from_chemical_system(
        chemical_system,
        graph_cutoff_angstrom=0.5,
        long_range_cutoff_angstrom=0.5,
    )
    graph = graph.update_node_features(partial_charges=jnp.asarray([1.0, -1.0]))

    interactions = compute_coulomb_long_range_interactions(graph)

    # All long-range edges must reflect the minimum-image distance of 0.4 Å,
    # with charge product -1.0 for every directed edge.
    expected_distance = 0.4
    k_e = 1.0 / (4.0 * jnp.pi * EPSILON_0)
    expected_per_edge = (
        k_e
        * (-1.0)
        * float(physnet_envelope_function(jnp.asarray([expected_distance]))[0])
    )

    assert interactions.shape[0] >= 1
    assert jnp.all(jnp.isfinite(interactions))
    assert jnp.allclose(interactions, expected_per_edge, atol=1e-6)


def test_compute_coulomb_long_range_interactions_non_pbc_matches_raw_distance(
    setup_system,
):
    """For a non-PBC system with LRI enabled, the new implementation must
    produce results identical to the pre-change formula
    `safe_norm(positions[r] - positions[s])`."""
    atoms, _ = setup_system
    chemical_system = ChemicalSystem.from_ase_atoms(atoms)
    graph = Graph.from_chemical_system(
        chemical_system,
        graph_cutoff_angstrom=3.0,
        long_range_cutoff_angstrom=10.0,
    )
    n_nodes = int(graph.n_node[0])
    rng = np.random.default_rng(0)
    partial_charges = jnp.asarray(rng.standard_normal(n_nodes), dtype=jnp.float32)
    graph = graph.update_node_features(partial_charges=partial_charges)

    actual = compute_coulomb_long_range_interactions(graph)

    # Reference computation via the pre-change formula.
    positions = graph.nodes.positions
    s = graph.senders_long_range
    r = graph.receivers_long_range
    distances_ref = safe_norm(positions[r] - positions[s], axis=-1)
    k_e = 1.0 / (4.0 * jnp.pi * EPSILON_0)
    charge_interactions = partial_charges[s] * partial_charges[r]
    expected = k_e * charge_interactions * physnet_envelope_function(distances_ref)

    assert jnp.allclose(actual, expected, atol=1e-6)


def test_pack_scalar_vector_to_irreps():
    n, c = 4, 5
    scalars = jnp.arange(n * c, dtype=jnp.float32).reshape(n, c)
    vectors = jnp.arange(n * 3 * c, dtype=jnp.float32).reshape(n, 3, c)
    out = pack_scalar_vector_to_irreps(scalars, vectors)
    assert out.irreps == e3nn.Irreps(f"{c}x0e + {c}x1o")
    assert out.array.shape == (n, c + 3 * c)
    np.testing.assert_allclose(out.array[:, :c], scalars)
    expected_vec = jnp.transpose(vectors, (0, 2, 1)).reshape(n, 3 * c)
    np.testing.assert_allclose(out.array[:, c:], expected_vec)


@pytest.mark.parametrize("sigma", [0.8, 1.5])
def test_projection_factors_match_closed_form(sigma, cl_sigma):
    offset = 0.1
    gto = GaussianTypeOrbitals(sigmas=[sigma], max_l=1, normalization_scheme="receiver")
    l0, l1 = projection_factors(gto.sigmas, gto.coefficients, offset)

    expected_l0 = cl_sigma(0, sigma, "receiver") / cl_sigma(0, sigma, "multipoles")
    expected_l1 = (
        math.sqrt(3)
        * sigma**2
        * cl_sigma(1, sigma, "receiver")
        / cl_sigma(0, sigma, "multipoles")
        / offset
    )
    assert float(l0[0]) == pytest.approx(expected_l0, rel=1e-6)
    assert float(l1[0]) == pytest.approx(expected_l1, rel=1e-6)


def test_projection_factors_requires_l1():
    # A max_l=0 basis has only the l=0 coefficient column, so projection into
    # l=1 features is undefined.
    gto = GaussianTypeOrbitals(sigmas=[1.0], max_l=0, normalization_scheme="receiver")
    with pytest.raises(ValueError):
        projection_factors(gto.sigmas, gto.coefficients, 0.1)


# `compute_hartree_energy` is the polar electrostatic energy that `Polar`
# deposits in the `electrostatic_energy` graph global. The tests below call it
# directly, the way the network does.


@pytest.fixture
def reference_hartree_energy(
    numpy_copy_displacements, numpy_copy_charges, reference_self_energy_constants
):
    """Independent numpy reference for the single-graph Hartree energy."""

    def _reference(
        up, down, positions, senders, receivers, source_gto_width, offset, with_self
    ):
        p = np.asarray(up) + np.asarray(down)  # charge multipoles [num_nodes, 4]
        k_e = 1.0 / (4.0 * math.pi * EPSILON_0)
        disp = numpy_copy_displacements(offset)
        ch = numpy_copy_charges(p, offset)

        energy = 0.0
        for e in range(len(senders)):
            j, i = int(senders[e]), int(receivers[e])
            base = positions[i] - positions[j]
            for r in range(4):
                for s in range(4):
                    d = float(np.linalg.norm(base + disp[r] - disp[s]))
                    ker = (
                        k_e
                        * float(np.asarray(erf(0.5 * d / source_gto_width)))
                        / (d + 1e-6)
                    )
                    energy += 0.5 * ker * ch[i, r] * ch[j, s]

        if with_self:
            c0, c1 = reference_self_energy_constants(source_gto_width, 1)
            energy += 0.5 * float(
                np.sum(
                    c0 * p[:, 0] ** 2
                    + c1 * (p[:, 1] ** 2 + p[:, 2] ** 2 + p[:, 3] ** 2)
                )
            )
        return energy

    return _reference


def _hartree_energy(
    graph,
    gto,
    offset=0.02,
    include_self_interaction=True,
    edge_chunk_size=None,
    deterministic=False,
):
    """Call `compute_hartree_energy` the way `Polar` does."""
    return compute_hartree_energy(
        graph,
        graph.nodes.features["electrostatic_source"],
        gto.sigmas[0],
        offset,
        self_constants=(
            gto.self_energy_constants()[0] if include_self_interaction else None
        ),
        deterministic=deterministic,
        edge_chunk_size=edge_chunk_size,
    )


def test_compute_hartree_energy_point_charge_limit(
    two_atom_lr_graph, add_electrostatic_source, density_gto
):
    # At large separation, erf -> 1, so the monopole term -> k_e * q_i q_j / d.
    d = 8.0
    graph = two_atom_lr_graph(separation=d)
    up = np.array([[1.0, 0, 0, 0], [0.0, 0, 0, 0]])  # only node 0 carries q
    down = np.array([[0.0, 0, 0, 0], [-2.0, 0, 0, 0]])  # only node 1 carries q
    graph = add_electrostatic_source(graph, up, down)

    result = _hartree_energy(graph, density_gto(1.5), include_self_interaction=False)
    k_e = 1.0 / (4.0 * math.pi * EPSILON_0)
    q0, q1 = 1.0, -2.0
    assert result.shape == (1,)
    assert_allclose(float(result[0]), k_e * q0 * q1 / d, rtol=1e-3)


@pytest.mark.parametrize("with_self", [False, True])
def test_compute_hartree_energy_matches_reference(
    with_self,
    two_atom_lr_graph,
    add_electrostatic_source,
    density_gto,
    reference_hartree_energy,
):
    graph = two_atom_lr_graph(separation=2.6)
    rng = np.random.default_rng(0)
    up = rng.standard_normal((2, 4)).astype(np.float64)
    down = rng.standard_normal((2, 4)).astype(np.float64)
    graph = add_electrostatic_source(graph, up, down)
    source_gto_width, offset = 1.5, 0.02

    result = float(
        _hartree_energy(
            graph,
            density_gto(source_gto_width),
            offset=offset,
            include_self_interaction=with_self,
        )[0]
    )
    expected = reference_hartree_energy(
        up,
        down,
        np.asarray(graph.nodes.positions),
        np.asarray(graph.senders_long_range),
        np.asarray(graph.receivers_long_range),
        source_gto_width,
        offset,
        with_self,
    )
    assert_allclose(result, expected, rtol=1e-3, atol=1e-4)


def test_compute_hartree_energy_padded_matches_unpadded(
    two_atom_lr_graph, add_electrostatic_source, density_gto
):
    graph = two_atom_lr_graph(separation=2.4)
    rng = np.random.default_rng(1)
    up = rng.standard_normal((2, 4)).astype(np.float32)
    down = rng.standard_normal((2, 4)).astype(np.float32)
    single = add_electrostatic_source(graph, up, down)
    gto = density_gto()

    unpadded = np.asarray(_hartree_energy(single, gto))  # [1]

    batched = batch_graphs([single, single])
    padded = pad_with_graphs(
        batched,
        n_node=int(sum(batched.n_node)) + 3,
        n_edge=int(sum(batched.n_edge)) + 5,
        n_graph=3,
        n_edge_long_range=int(sum(batched.n_edge_long_range)) + 4,
    )
    result = np.asarray(_hartree_energy(padded, gto))  # [3]

    # Real graphs reproduce the unpadded energy; the padding graph contributes 0.
    assert_allclose(result[0], unpadded[0], rtol=1e-4, atol=1e-5)
    assert_allclose(result[1], unpadded[0], rtol=1e-4, atol=1e-5)
    assert_allclose(result[2], 0.0, atol=1e-6)


@pytest.mark.parametrize("edge_chunk_size", [1, 3, 4, 7, 16])
def test_compute_hartree_energy_chunked_matches_unchunked(
    two_atom_lr_graph, add_electrostatic_source, density_gto, edge_chunk_size
):
    graphs = [two_atom_lr_graph(separation=s) for s in (2.0, 2.6, 3.4)]
    batched = batch_graphs(graphs)
    n_edge_lr = int(sum(batched.n_edge_long_range))
    padded = pad_with_graphs(
        batched,
        n_node=int(sum(batched.n_node)) + 2,
        n_edge=int(sum(batched.n_edge)) + 2,
        n_graph=4,
        n_edge_long_range=n_edge_lr + 5,
    )
    assert padded.senders_long_range.shape[0] % 4 != 0

    n_padded = padded.nodes.positions.shape[0]
    rng = np.random.default_rng(3)
    up = rng.standard_normal((n_padded, 4)).astype(np.float32)
    down = rng.standard_normal((n_padded, 4)).astype(np.float32)
    graph = add_electrostatic_source(padded, up, down, add_energy=True)
    gto = density_gto()

    unchunked = np.asarray(_hartree_energy(graph, gto, edge_chunk_size=None))
    chunked = np.asarray(_hartree_energy(graph, gto, edge_chunk_size=edge_chunk_size))

    # High tolerance due to using `jax.lax.scan` with float32 precision
    assert_allclose(chunked, unchunked, atol=1e-3, rtol=1e-3)

    # The chunks are checkpointed, so the backward pass recomputes them.
    def energy_of(positions, chunk_size):
        g = graph.replace_nodes(positions=positions)
        return _hartree_energy(g, gto, edge_chunk_size=chunk_size).sum()

    unchunked_grad = jax.grad(energy_of)(graph.nodes.positions, None)
    chunked_grad = jax.grad(energy_of)(graph.nodes.positions, edge_chunk_size)
    # Float32 rounding of the cancelling dipole copies reaches ~1e-3 of the largest
    # gradient component (~7 here); with float64 they agree to 1e-3 overall.
    assert_allclose(chunked_grad, unchunked_grad, atol=1e-2, rtol=1e-3)


def test_compute_hartree_energy_does_not_scatter_edges_into_graphs(
    two_atom_lr_graph, add_electrostatic_source, density_gto
):
    # Scattering every long-range edge straight into its graph's total puts all
    # O(N^2) updates of a graph on one address; on GPU this serialises (45 s per
    # step at 1000 atoms). Edges must go through their receiver nodes first.
    graphs = [two_atom_lr_graph(separation=s) for s in (2.0, 2.6, 3.4)]
    batched = batch_graphs(graphs)
    padded = pad_with_graphs(
        batched,
        n_node=int(sum(batched.n_node)) + 2,
        n_edge=int(sum(batched.n_edge)) + 2,
        n_graph=4,
        n_edge_long_range=int(sum(batched.n_edge_long_range)) + 5,
    )
    n_padded = padded.nodes.positions.shape[0]
    rng = np.random.default_rng(4)
    up = rng.standard_normal((n_padded, 4)).astype(np.float32)
    down = rng.standard_normal((n_padded, 4)).astype(np.float32)
    graph = add_electrostatic_source(padded, up, down)
    gto = density_gto()
    n_edge_lr = graph.senders_long_range.shape[0]
    n_graph = graph.n_node.shape[0]
    assert len({n_edge_lr, n_padded, n_graph}) == 3

    jaxpr = jax.make_jaxpr(lambda g: _hartree_energy(g, gto))(graph)
    edge_to_graph_scatters = [
        eqn
        for eqn in jaxpr.jaxpr.eqns
        if eqn.primitive.name == "scatter-add"
        and eqn.outvars[0].aval.shape[0] == n_graph
        and eqn.invars[2].aval.shape[0] == n_edge_lr
    ]
    assert not edge_to_graph_scatters

    # The deterministic path reduces edges to graphs directly (no atomics) and
    # must give the same energies.
    assert_allclose(
        np.asarray(_hartree_energy(graph, gto, deterministic=True)),
        np.asarray(_hartree_energy(graph, gto)),
        rtol=1e-5,
        atol=1e-5,
    )


K_E = 1.0 / (4.0 * np.pi * EPSILON_0)


def _with_external(graph, charges, positions):
    return graph.replace_globals(
        external_charges=jnp.asarray([charges], dtype=jnp.float32),
        external_charge_positions=jnp.asarray([positions], dtype=jnp.float32),
    )


def test_external_energy_monopole_matches_erf_coulomb(
    two_atom_lr_graph, add_electrostatic_source
):
    """One atom monopole q in the potential of one external charge Q."""
    q, big_q, sigma, distance = 0.3, -0.5, 1.5, 3.0
    graph = two_atom_lr_graph(separation=2.0)
    up = jnp.array([[q / 2, 0, 0, 0], [0, 0, 0, 0]])
    graph = add_electrostatic_source(graph, up, up)
    graph = _with_external(graph, [big_q], [[0.0, 0.0, distance]])

    energy = compute_external_charge_energy(
        graph,
        graph.nodes.features["electrostatic_source"],
        source_gto_width=sigma,
        external_gto_width=0.0,
        offset=0.02,
    )

    expected = K_E * q * big_q * erf(distance / (np.sqrt(2) * sigma)) / distance
    np.testing.assert_allclose(energy, [expected], rtol=1e-5)


def test_external_energy_dipole_matches_point_dipole_far_field(
    two_atom_lr_graph, add_electrostatic_source
):
    """Dipole p_z at the origin, charge Q on the +z axis far away: E = k Q p_z / d^2."""
    p_z, big_q, distance = 0.2, 1.0, 10.0
    graph = two_atom_lr_graph(separation=2.0)
    # e3nn 1o order is (x, y, z)
    up = jnp.array([[0, 0, 0, p_z / 2], [0, 0, 0, 0]])
    graph = add_electrostatic_source(graph, up, up)
    graph = _with_external(graph, [big_q], [[0.0, 0.0, distance]])

    energy = compute_external_charge_energy(
        graph,
        graph.nodes.features["electrostatic_source"],
        source_gto_width=1.5,
        external_gto_width=0.0,
        offset=0.02,
    )

    expected = K_E * big_q * p_z / distance**2
    np.testing.assert_allclose(energy, [expected], rtol=5e-3)


def test_external_energy_equals_hartree_of_equivalent_atom(
    two_atom_lr_graph, add_electrostatic_source
):
    """An external charge with the source width interacts exactly like an atom."""
    sigma, offset, q1 = 1.5, 0.02, -0.7
    graph = two_atom_lr_graph(separation=2.5)
    source0 = jnp.array([0.2, 0.05, -0.1, 0.15])

    both = add_electrostatic_source(
        graph,
        jnp.stack([source0 / 2, jnp.array([q1 / 2, 0, 0, 0])]),
        jnp.stack([source0 / 2, jnp.array([q1 / 2, 0, 0, 0])]),
    )
    hartree = compute_hartree_energy(
        both, both.nodes.features["electrostatic_source"], sigma, offset
    )

    only_atom0 = add_electrostatic_source(
        graph,
        jnp.stack([source0 / 2, jnp.zeros(4)]),
        jnp.stack([source0 / 2, jnp.zeros(4)]),
    )
    only_atom0 = _with_external(only_atom0, [q1], [[2.5, 0.0, 0.0]])
    external = compute_external_charge_energy(
        only_atom0,
        only_atom0.nodes.features["electrostatic_source"],
        source_gto_width=sigma,
        external_gto_width=sigma,
        offset=offset,
    )

    np.testing.assert_allclose(external, hartree, rtol=1e-5)


def test_external_energy_padding_contributes_zero(
    two_atom_lr_graph, add_electrostatic_source
):
    graph = two_atom_lr_graph(separation=2.0)
    up = jnp.array([[0.3, 0, 0, 0.1], [-0.2, 0.1, 0, 0]])
    graph = add_electrostatic_source(graph, up, up)
    graph = _with_external(graph, [1.0], [[0.0, 0.0, 4.0]])
    reference = compute_external_charge_energy(
        graph, graph.nodes.features["electrostatic_source"], 1.5, 0.0, 0.02
    )

    padded = pad_with_graphs(graph, n_node=4, n_edge=4, n_graph=3, n_edge_long_range=4)
    energy = compute_external_charge_energy(
        padded, padded.nodes.features["electrostatic_source"], 1.5, 0.0, 0.02
    )

    np.testing.assert_allclose(energy[0], reference[0], rtol=1e-6)
    np.testing.assert_allclose(energy[1:], 0.0)


def test_external_energy_charge_on_atom_is_finite(
    two_atom_lr_graph, add_electrostatic_source
):
    """A point charge exactly on an atom: finite energy and position gradient."""
    graph = two_atom_lr_graph(separation=2.0)
    up = jnp.array([[0.3, 0, 0, 0.1], [0, 0, 0, 0]])
    graph = add_electrostatic_source(graph, up, up)
    graph = _with_external(graph, [1.0], [[0.0, 0.0, 0.0]])

    def energy_of(positions):
        g = graph.replace_nodes(positions=positions)
        return compute_external_charge_energy(
            g, g.nodes.features["electrostatic_source"], 1.5, 0.0, 0.02
        ).sum()

    energy, grad = jax.value_and_grad(energy_of)(graph.nodes.positions)
    assert jnp.isfinite(energy)
    assert jnp.all(jnp.isfinite(grad))


@pytest.mark.parametrize("external_chunk_size", [1, 2, 3, 5, 8])
def test_external_energy_chunked_matches_unchunked(
    two_atom_lr_graph, add_electrostatic_source, external_chunk_size
):
    """Chunking over the external charges, including a ragged last chunk, gives
    the same energy and node-position gradient."""
    graph = two_atom_lr_graph(separation=2.0)
    up = jnp.array([[0.3, 0.1, -0.05, 0.2], [-0.1, 0.0, 0.15, 0.05]])
    graph = add_electrostatic_source(graph, up, up)
    graph = _with_external(
        graph,
        [1.0, -0.5, 0.25, 0.8, -1.2],
        [[0, 0, 4.0], [3.0, 1.0, 0], [-2.0, 2.0, 1.0], [0, -5.0, 0], [1.0, 1.0, 1.0]],
    )

    def energy_of(positions, chunk_size):
        g = graph.replace_nodes(positions=positions)
        return compute_external_charge_energy(
            g,
            g.nodes.features["electrostatic_source"],
            1.5,
            0.0,
            0.02,
            external_chunk_size=chunk_size,
        ).sum()

    energy_and_grad = jax.value_and_grad(energy_of)
    reference, reference_grad = energy_and_grad(graph.nodes.positions, None)
    energy, grad = energy_and_grad(graph.nodes.positions, external_chunk_size)

    # The dipole copies cancel to within float32 rounding, which the chunked sum
    # reorders; with float64 they agree to the tighter default tolerances.
    np.testing.assert_allclose(energy, reference, rtol=1e-4)
    np.testing.assert_allclose(grad, reference_grad, rtol=1e-4, atol=1e-5)
