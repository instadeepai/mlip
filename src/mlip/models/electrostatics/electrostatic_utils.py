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

import functools
from collections.abc import Callable

import e3nn_jax as e3nn
import jax
import jax.numpy as jnp
from jax.scipy.special import gammaln

from mlip.graph import Graph
from mlip.utils.jax_utils import scatter_sum
from mlip.utils.safe_norm import safe_norm

# We want energies in eV and distances in Angstrom.
# Thus we compute epsilon_0 in e^2.eV^-1.Angstrom^-1
EPSILON_0 = 5.5263494e-3
# This cutoff value is used to smooth the long range interaction envelope function
# around 0 Angstrom. It is not linked to the long range cutoff distance.
# The action of this parameter on the long range interactions is that beyond half
# of this value in Angstrom, the Coulomb interaction is not affected by the close
# to zero smoothing.
PHYSNET_ENVELOPE_CUTOFF = 10.0


def expand_dipole_source_charges(source_feats: jax.Array, offset: float) -> jax.Array:
    """Expands each monopole+dipole source into four displaced point charges.

    Every node becomes a centre copy plus three copies displaced by `offset` along
    `x`, `y` and `z`, with charges reproducing the Cartesian dipole. This turns the
    monopole-dipole and dipole-dipole interactions into plain monopole sums.

    Args:
        source_feats: Per-node `1x0e + 1x1o` sources of shape
            `[num_nodes, 4]` in e3nn_jax `1o` order `[q, p_x, p_y, p_z]`
            (e3nn_jax orders `1o` as Cartesian `(x, y, z)`).
        offset: Finite-difference step (Angstrom).

    Returns:
        Copy charges of shape `[num_nodes, 4]` in copy order
        `[centre, x, y, z]`.
    """
    q = source_feats[:, 0]
    x_copy = source_feats[:, 1] / offset  # p_x -> x-displaced copy
    y_copy = source_feats[:, 2] / offset  # p_y -> y-displaced copy
    z_copy = source_feats[:, 3] / offset  # p_z -> z-displaced copy
    centre = q - (x_copy + y_copy + z_copy)
    return jnp.stack([centre, x_copy, y_copy, z_copy], axis=-1)


# Electrostatic multipole sources are truncated to monopole (0e) + dipole (1o);
# the downstream Coulomb-integral implementation only supports l <= 1.
def pack_scalar_vector_to_irreps(
    scalars: jax.Array, vectors: jax.Array
) -> e3nn.IrrepsArray:
    """Pack split scalar (l=0) and vector (l=1) features into one IrrepsArray.

    Args:
        scalars: Array of shape `[num_nodes, num_channels]` (the l=0 channels).
        vectors: Array of shape `[num_nodes, 3, num_channels]` (the l=1
            channels, with the 3 components in e3nn_jax `1o` order, i.e.
            Cartesian `(x, y, z)`).

    Returns:
        An `e3nn.IrrepsArray` with irreps `{num_channels}x0e + {num_channels}x1o`
        and array shape `[num_nodes, 4 * num_channels]`.
    """
    num_nodes, num_channels = scalars.shape
    # e3nn lays out the num_channels copies of 1o mul-major:
    # [mul_0 (3 comps), mul_1 (3 comps), ...].
    vec = jnp.transpose(vectors, (0, 2, 1)).reshape(num_nodes, 3 * num_channels)
    irreps = e3nn.Irreps(f"{num_channels}x0e + {num_channels}x1o")
    return e3nn.IrrepsArray(irreps, jnp.concatenate([scalars, vec], axis=-1))


def _copy_displacements(offset: float) -> jax.Array:
    """The four offset-monopole copy displacements: centre, x, y, z. Shape [4, 3]."""
    return jnp.array([
        [0.0, 0.0, 0.0],
        [offset, 0.0, 0.0],
        [0.0, offset, 0.0],
        [0.0, 0.0, offset],
    ])


def copy_pair_distances(base_edge_vectors: jax.Array, offset: float) -> jax.Array:
    """Site distances between the four receiver copies and four source copies.

    For each edge with base vector `base = pos[receiver] - pos[sender]`, the
    distance between receiver copy `r` and source copy `s` is
    `|base + disp[r] - disp[s]|` where `disp` are the four offset-monopole
    displacements (centre, x, y, z).

    Args:
        base_edge_vectors: Per-edge base vectors, shape `[num_edges, 3]`.
        offset: Finite-difference step (Angstrom).

    Returns:
        Site distances of shape `[num_edges, 4, 4]` (receiver copy, source
        copy).
    """
    disp = _copy_displacements(offset)  # [4, 3]
    delta = disp[:, None, :] - disp[None, :, :]  # [4, 4, 3]
    site_vectors = base_edge_vectors[:, None, None, :] + delta[None, :, :, :]
    return safe_norm(site_vectors, axis=-1)  # [num_edges, 4, 4]


def external_charge_distances(
    graph: Graph,
    offset: float,
    external_charges: jax.Array,
    external_positions: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Distances from each node's four offset copies to its graph's external charges.

    External charges are point monopoles, so only the node side is expanded into
    the four offset copies (centre, +x, +y, +z) of `copy_pair_distances`. Every
    node is paired with every external charge of its own graph: the applied
    potential decays as `1/r`, so no cutoff applies.

    Args:
        graph: Graph whose nodes see the external charges.
        offset: Finite-difference step (Angstrom) of the node copies.
        external_charges: Per-graph external charges `[n_graph, M]`, all of
            `globals.external_charges` or a chunk of them.
        external_positions: Their positions `[n_graph, M, 3]`.

    Returns:
        A tuple `(distances, charges)`: the copy-to-charge distances of shape
        `[num_nodes, M, 4]` and the external charges seen by each node,
        `[num_nodes, M]`, zeroed on padded nodes.
    """
    num_nodes = graph.nodes.positions.shape[0]
    node_graph = jnp.repeat(
        jnp.arange(graph.num_graphs), graph.n_node, total_repeat_length=num_nodes
    )
    charges = jnp.where(
        graph.node_mask()[:, None], external_charges[node_graph], 0.0
    )  # [num_nodes, M]
    base = (
        graph.nodes.positions[:, None, :] - external_positions[node_graph]
    )  # [num_nodes, M, 3]
    disp = _copy_displacements(offset)  # [4, 3]
    distances = safe_norm(base[:, :, None, :] + disp[None, None], axis=-1)
    return distances, charges


def sum_over_external_charge_chunks(
    graph: Graph,
    chunk_fn: Callable[[jax.Array, jax.Array], jax.Array],
    chunk_size: int | None = None,
) -> jax.Array:
    """Sum `chunk_fn` over chunks of a graph's external charges.

    Every node pairs with every external charge, so the external terms build
    `[num_nodes, M, ...]` intermediates; chunking bounds them to
    `[num_nodes, chunk_size, ...]`. Each chunk is recomputed in the backward pass
    (`jax.checkpoint`), so the bound also holds when differentiating for forces.

    Args:
        graph: Graph carrying `globals.external_charges` `[n_graph, M]` and
            `globals.external_charge_positions` `[n_graph, M, 3]`.
        chunk_fn: Maps a chunk of charges `[n_graph, c]` and positions
            `[n_graph, c, 3]` to its contribution, so that the result over all
            charges is the sum of the contributions of the chunks.
        chunk_size: Number of external charges per chunk; `None` (default)
            evaluates them all at once.

    Returns:
        The output of `chunk_fn`, summed over the chunks.
    """
    # Batching pads these globals with numpy; index them as JAX arrays so a traced
    # `n_node` (e.g. in JAX-MD) can gather from them.
    charges = jnp.asarray(graph.globals.external_charges)
    positions = jnp.asarray(graph.globals.external_charge_positions)
    num_graphs, num_charges = charges.shape
    if chunk_size is None or chunk_size >= num_charges:
        return chunk_fn(charges, positions)

    # Pad with zero charges, which contribute nothing, to whole chunks.
    pad = (-num_charges) % chunk_size
    charges = jnp.pad(charges, ((0, 0), (0, pad)))
    positions = jnp.pad(positions, ((0, 0), (0, pad), (0, 0)))
    num_chunks = (num_charges + pad) // chunk_size
    chunked = (
        jnp.moveaxis(charges.reshape(num_graphs, num_chunks, chunk_size), 1, 0),
        jnp.moveaxis(positions.reshape(num_graphs, num_chunks, chunk_size, 3), 1, 0),
    )

    checkpointed_fn = jax.checkpoint(chunk_fn)
    out = jax.eval_shape(chunk_fn, chunked[0][0], chunked[1][0])

    def scan_body(
        total: jax.Array, chunk: tuple[jax.Array, jax.Array]
    ) -> tuple[jax.Array, None]:
        return total + checkpointed_fn(*chunk), None

    total, _ = jax.lax.scan(scan_body, jnp.zeros(out.shape, out.dtype), chunked)
    return total


def erf_coulomb_kernel(
    distances: jax.Array, sigma_a: jax.Array, sigma_b: jax.Array
) -> jax.Array:
    """Pairwise Coulomb interaction between two overlapping Gaussian densities:

    Q_ij = k_e * erf(r_ij / (sqrt(2) * sigma_eff)) / r_ij

    where `sigma_eff = sqrt(sigma_a**2 + sigma_b**2)`. The `erf` factor damps the
    interaction as the two densities overlap, which removes the singularity at
    r_ij << 1.

    Args:
        distances: Pairwise distances (any shape), Angstrom.
        sigma_a: Gaussian width(s) of the first density, broadcastable against
            `distances`.
        sigma_b: Gaussian width(s) of the second density, broadcastable against
            `distances`.

    Returns:
        The kernel, broadcast to the common shape of the inputs.
    """
    k_e = 1.0 / (4.0 * jnp.pi * EPSILON_0)
    sigma_eff = jnp.sqrt(sigma_a**2 + sigma_b**2)
    return (
        k_e * jax.lax.erf(distances / (jnp.sqrt(2.0) * sigma_eff)) / (distances + 1e-6)
    )


def projection_factors(
    sigmas: jax.Array, coefficients: jax.Array, offset: float
) -> tuple[jax.Array, jax.Array]:
    """Per-radial `l=0` and `l=1` factors projecting site potentials onto multipoles.

    Used in the electrostatic potential computation to map the potential evaluated
    at the displaced copies back onto a `1x0e + 1x1o` feature. Assumes the source
    charges are `"multipoles"`-normalised, so that reference is re-derived here at
    `sigmas`::

        l0[k] = C_0(scheme, sigma_k) / C_0(multipoles, sigma_k)
        l1[k] = sqrt(3) * sigma_k**2 * C_1(scheme, sigma_k)
                / C_0(multipoles, sigma_k) / offset

    Args:
        sigmas: Gaussian widths of the receiver basis, shape `[num_radial]`.
        coefficients: The receiver basis' coefficients `C_l`, shape
            `[num_radial, >= 2]` (the `l=0` and `l=1` columns are used).
        offset: Finite-difference step (Angstrom) used by the feature block.

    Returns:
        A tuple `(l0_factors, l1_factors)`, each of shape `[num_radial]`.
    """
    if coefficients.shape[-1] < 2:
        raise ValueError(
            "projection_factors requires l=1 coefficients (a trailing dimension "
            f">= 2), got coefficients of shape {coefficients.shape}."
        )
    # l=0 "multipoles" normalization reference C_0(sigma), inlined to keep this
    # helper independent of GaussianTypeOrbitals.
    degree_part = jnp.sqrt(4 * jnp.pi) * 2**0.5 * jnp.exp(gammaln(1.5))
    c0_multipoles = 1.0 / (degree_part * sigmas**3)
    l0_factors = coefficients[:, 0] / c0_multipoles
    l1_factors = jnp.sqrt(3.0) * sigmas**2 * coefficients[:, 1] / c0_multipoles / offset
    return l0_factors, l1_factors


def project_copy_potential(
    pot: jax.Array, l0_factors: jax.Array, l1_factors: jax.Array
) -> jax.Array:
    """Map the potential at a node's four offset copies onto `1x0e + 1x1o`.

    The monopole feature is the centre-copy potential; the dipole feature along
    each axis is the finite difference against its displaced copy.

    Args:
        pot: Potential at the copies, shape `[num_nodes, 4, num_radial]`, in copy
            order `[centre, x, y, z]`.
        l0_factors: `l=0` projection factors, shape `[num_radial]`.
        l1_factors: `l=1` projection factors, shape `[num_radial]`.

    Returns:
        Features of shape `[num_nodes, 4 * num_radial]`, laid out
        `num_radial x0e + num_radial x1o`.
    """
    num_nodes, _, num_radial = pot.shape
    v_l0 = l0_factors * pot[:, 0, :]
    # e3nn_jax orders 1o as Cartesian (x, y, z); the copies are
    # [centre, +x, +y, +z], so the field component along each axis is the
    # finite difference against its displaced copy.
    v_x = l1_factors * (pot[:, 1, :] - pot[:, 0, :])
    v_y = l1_factors * (pot[:, 2, :] - pot[:, 0, :])
    v_z = l1_factors * (pot[:, 3, :] - pot[:, 0, :])
    v_l1 = jnp.stack([v_x, v_y, v_z], axis=-1).reshape(num_nodes, num_radial * 3)
    return jnp.concatenate([v_l0, v_l1], axis=-1)


def merge_spin_potentials(per_spin: jax.Array, num_radial: int) -> jax.Array:
    """Fold `[num_nodes, 2, 4 * num_radial]` per-spin features into the spin-outer
    `2R x0e + 2R x1o` layout of `electrostatic_potential`, `[num_nodes, 8R]`."""
    return (
        e3nn.IrrepsArray(e3nn.Irreps(f"{num_radial}x0e + {num_radial}x1o"), per_spin)
        .axis_to_mul()
        .array
    )


def long_range_edge_mask(graph: Graph) -> jax.Array:
    """Boolean mask over long-range edges: True for real edges, False for padded.

    Padded long-range edges (added by `pad_with_graphs`) carry
    `sender = receiver = 0` and would otherwise contribute spurious
    interactions once nodes are expanded into displaced copies.

    Args:
        graph: A (possibly batched/padded) graph with long-range edges.

    Returns:
        Boolean array of shape `[n_edge_long_range]`.
    """
    n_real_edges = jnp.sum(jnp.where(graph.graph_mask(), graph.n_edge_long_range, 0))
    return jnp.arange(graph.senders_long_range.shape[0]) < n_real_edges


def compute_coulomb_long_range_interactions(graph: Graph) -> jax.Array:
    """Computes the electrostatic interactions between pairs of atoms in eV.

    Calculates the Coulomb interaction energy between pairs of atoms using:

    Q_ij = k_e * q_i * q_j / r_ij

    where q_i, q_j are the partial charges on atoms i and j, and r_ij is their
    relative distance.

    To avoid the singularity at r_ij << 1, we use the smooth cutoff
    function `physnet_envelope_function()`.

    Args:
        graph: The graph to compute the long range interactions of. Reads
            `nodes.features['partial_charges']`.

    Returns:
        Array of long range interactions, one for each graph in the batch.
    """
    partial_charges = graph.nodes.features["partial_charges"]
    senders_long_range = graph.senders_long_range
    receivers_long_range = graph.receivers_long_range
    distances = safe_norm(
        graph.long_range_edge_vectors(),
        axis=-1,
    )  # [n_edge_long_range, ]

    k_e = 1 / (4 * jnp.pi * EPSILON_0)

    charge_interactions = (
        partial_charges[senders_long_range] * partial_charges[receivers_long_range]
    )

    return k_e * charge_interactions * physnet_envelope_function(distances)


def physnet_envelope_function(r: jax.Array) -> jax.Array:
    """Computes the long range interaction envelope function.

    This function is extracted from the PhysNet paper and prevents instability when
    computing the Coulomb interaction energy for radius r_ij << 1.

    Args:
        r: Array of distances between atom pairs

    Returns:
        Array of smoothed distance values that avoid singularities at small r.
    """

    def phi(x: float) -> float:
        output = 1 - 6 * x**5 + 15 * x**4 - 10 * x**3
        return output * (x < 1)

    phi_values = phi(2 * r / PHYSNET_ENVELOPE_CUTOFF)
    short_smooth_cutoff = phi_values / (jnp.sqrt(jnp.square(r) + 1))
    inverse_padded_distance = jnp.where(jnp.isclose(r, 0), jnp.zeros_like(r), 1 / r)
    long_smooth_cutoff = (1 - phi_values) * inverse_padded_distance

    return short_smooth_cutoff + long_smooth_cutoff


def _hartree_edge_energy_chunk(
    charges: jax.Array,
    senders: jax.Array,
    receivers: jax.Array,
    base_edge_vectors: jax.Array,
    edge_mask: jax.Array,
    source_gto_width: jax.Array,
    offset: float,
) -> jax.Array:
    """Per-edge Hartree energy for one edge chunk.

    Rebuilds distances/kernel from `base_edge_vectors` rather than slicing a
    precomputed full-size tensor.
    """
    distances = copy_pair_distances(base_edge_vectors, offset)  # [chunk, 4, 4]
    kernel = erf_coulomb_kernel(
        distances, source_gto_width, source_gto_width
    )  # [chunk, 4, 4]
    energy = 0.5 * jnp.einsum(
        "ers,er,es->e", kernel, charges[receivers], charges[senders]
    )
    return jnp.where(edge_mask, energy, 0.0)


def compute_hartree_long_range_interactions(
    graph: Graph,
    source: jax.Array,
    source_gto_width: jax.Array,
    offset: float,
    edge_chunk_size: int | None = None,
) -> jax.Array:
    """Per-edge Hartree (Coulomb) energies between long-range neighbours.

    Each node's monopole+dipole `source` is expanded into four offset point charges
    (`expand_dipole_source_charges`), and the energy of an edge sums the erf-damped
    Coulomb kernel over the 4x4 pairs of receiver/sender copies. Padded long-range
    edges contribute 0.

    Args:
        graph: Graph with long-range edges (`senders_long_range`,
            `receivers_long_range`, `long_range_edge_vectors()`).
        source: Per-node `[num_nodes, 4]` source in `1x0e + 1x1o` order (already
            summed over spin if the source was spin-resolved).
        source_gto_width: Gaussian width of the source (density) GTO basis.
        offset: Finite-difference step (Angstrom) for the offset-monopole expansion.
        edge_chunk_size: If set, process long-range edges in chunks of this size
            (see `PolarConfig.long_range_edge_chunk_size`). Default None.

    Returns:
        Per-edge energies of shape `[n_edge_long_range]` (0 on padded edges).
    """
    charges = expand_dipole_source_charges(source, offset)  # [num_nodes, 4]
    # Create tuple of all long-range edge information required
    edges = (
        graph.senders_long_range,
        graph.receivers_long_range,
        graph.long_range_edge_vectors(),
        long_range_edge_mask(graph),
    )
    energy_fn = functools.partial(
        _hartree_edge_energy_chunk,
        charges,
        source_gto_width=source_gto_width,
        offset=offset,
    )

    num_edges = edges[0].shape[0]
    if edge_chunk_size is None or edge_chunk_size >= num_edges:
        return energy_fn(*edges)

    # Pad edge information to a multiple of `edge_chunk_size`
    pad = (-num_edges) % edge_chunk_size
    if pad:
        edges = jax.tree.map(
            lambda x: jnp.pad(x, [(0, pad)] + [(0, 0)] * (x.ndim - 1)), edges
        )
    num_chunks = (num_edges + pad) // edge_chunk_size
    chunked_edges = jax.tree.map(
        lambda x: x.reshape((num_chunks, edge_chunk_size) + x.shape[1:]), edges
    )

    # Recompute each chunk in the backward pass, so that differentiating does not
    # keep every chunk's intermediates alive at once.
    checkpointed_fn = jax.checkpoint(energy_fn)

    def scan_body(carry: None, chunk: tuple[jax.Array, ...]) -> tuple[None, jax.Array]:
        return carry, checkpointed_fn(*chunk)

    _, energies = jax.lax.scan(scan_body, None, chunked_edges)
    return energies.reshape(-1)[:num_edges]


def compute_hartree_self_interactions(
    graph: Graph, source: jax.Array, self_constants: jax.Array
) -> jax.Array:
    """Per-node analytic Gaussian self-energy of the smeared source density.

    The pairwise long-range sum has no self-edges, so the on-site interaction of a
    node's own smeared density has to be added back as
    `0.5 * (c0 * q**2 + c1 * |p|**2)`. Padded nodes contribute 0.

    Args:
        graph: Graph providing the node mask.
        source: Per-node `[num_nodes, 4]` source in `1x0e + 1x1o` order.
        self_constants: Length-2 array `[c0, c1]` of the `l=0` / `l=1` self-energy
            constants for the density width.

    Returns:
        Per-node self-energies of shape `[num_nodes]` (0 on padded nodes).
    """
    node_self_interaction = 0.5 * (
        self_constants[0] * source[:, 0] ** 2
        + self_constants[1]
        * (source[:, 1] ** 2 + source[:, 2] ** 2 + source[:, 3] ** 2)
    )
    return jnp.where(graph.node_mask(), node_self_interaction, 0.0)


def total_source(source: e3nn.IrrepsArray, resolve_spin: bool) -> jax.Array:
    """Per-node `[num_nodes, 4]` source, summed over spin when spin-resolved."""
    if resolve_spin:
        # Sum the two spin channels folded into the multiplicity axis.
        return source.mul_to_axis().array.sum(axis=1)
    return source.array


def compute_hartree_energy(
    graph: Graph,
    source: e3nn.IrrepsArray,
    source_gto_width: jax.Array,
    offset: float,
    self_constants: jax.Array | None = None,
    resolve_spin: bool = True,
    deterministic: bool = False,
    edge_chunk_size: int | None = None,
) -> jax.Array:
    """Per-graph Hartree (Coulomb) energy of per-node source multipoles.

    Aggregates the long-range pairwise interactions and, when `self_constants` is
    given, the analytic Gaussian self-energy.

    Args:
        graph: Graph with long-range edges.
        source: Per-node `"electrostatic_source"` multipoles, either spin-resolved
            (`2x0e + 2x1o`, summed over spin here when `resolve_spin`) or
            spin-unresolved (`1x0e + 1x1o`).
        source_gto_width: Gaussian width of the source (density) GTO basis.
        offset: Finite-difference step (Angstrom) for the offset-monopole expansion.
        self_constants: Optional length-2 `[c0, c1]` self-energy constants; when
            `None` the on-site self-interaction term is omitted.
        resolve_spin: Whether `source` is spin-resolved and must be summed over spin.
        deterministic: Whether to use a deterministic `scatter_sum`.
        edge_chunk_size: If set, process long-range edges in chunks of this size
            (see `PolarConfig.long_range_edge_chunk_size`). Default None.

    Returns:
        Per-graph Hartree energies of shape `[n_graph]`.
    """
    source = total_source(source, resolve_spin)

    long_range_interactions = compute_hartree_long_range_interactions(
        graph, source, source_gto_width, offset, edge_chunk_size
    )
    # Sum the edges into their receivers before summing nodes into graphs: a direct
    # edge-to-graph scatter puts all O(N^2) updates of a graph on one address,
    # which serialises on GPU. The deterministic one-hot path has no atomics, and
    # its `[n_graph, n_edge]` one-hot is far smaller than a `[n_node, n_edge]` one.
    if deterministic:
        hartree_energies = scatter_sum(
            long_range_interactions,
            num_elements_per_segment=graph.n_edge_long_range,
            deterministic=True,
        )
        node_energies = jnp.zeros(source.shape[0], long_range_interactions.dtype)
    else:
        hartree_energies = jnp.zeros(
            graph.n_node.shape[0], long_range_interactions.dtype
        )
        node_energies = jax.ops.segment_sum(
            long_range_interactions,
            graph.receivers_long_range,
            num_segments=source.shape[0],
        )

    if self_constants is not None:
        node_energies = node_energies + compute_hartree_self_interactions(
            graph, source, self_constants
        )

    return hartree_energies + scatter_sum(
        node_energies,
        num_elements_per_segment=graph.n_node,
        deterministic=deterministic,
    )


def compute_external_charge_energy(
    graph: Graph,
    source: e3nn.IrrepsArray,
    source_gto_width: float | jax.Array,
    external_gto_width: float,
    offset: float,
    resolve_spin: bool = True,
    deterministic: bool = False,
    external_chunk_size: int | None = None,
) -> jax.Array:
    """Per-graph energy of the source multipoles in the applied potential.

    Implements `E_app = sum_i sum_lm p_i,lm B_i,lm` (MACE-POLAR eqs. 38-39) for
    the potential of external point monopoles: each node's monopole+dipole is
    expanded into four offset point charges (`expand_dipole_source_charges`),
    which interact with every external charge of the graph through the
    erf-damped Coulomb kernel. The external charges are fixed, so unlike the
    Hartree term there is no factor 1/2.

    Args:
        graph: Graph carrying `globals.external_charges` and
            `globals.external_charge_positions`.
        source: Per-node `"electrostatic_source"` multipoles, spin-resolved
            (`2x0e + 2x1o`, summed over spin here) or not (`1x0e + 1x1o`).
        source_gto_width: Gaussian width of the source (density) GTO basis.
        external_gto_width: Gaussian width of the external charges; 0 for point
            charges.
        offset: Finite-difference step (Angstrom) for the offset-monopole expansion.
        resolve_spin: Whether `source` is spin-resolved.
        deterministic: Whether to use a deterministic `scatter_sum`.
        external_chunk_size: If set, process the external charges in chunks of
            this size (see `PolarConfig.external_charge_chunk_size`). Default None.

    Returns:
        Per-graph energies of shape `[n_graph]`.
    """
    copy_charges = expand_dipole_source_charges(
        total_source(source, resolve_spin), offset
    )  # [num_nodes, 4]

    def chunk_energy(charges: jax.Array, positions: jax.Array) -> jax.Array:
        distances, node_charges = external_charge_distances(
            graph, offset, charges, positions
        )
        kernel = erf_coulomb_kernel(
            distances, source_gto_width, external_gto_width
        )  # [num_nodes, chunk, 4]
        return jnp.einsum("nms,ns,nm->n", kernel, copy_charges, node_charges)

    node_energy = sum_over_external_charge_chunks(
        graph, chunk_energy, external_chunk_size
    )
    return scatter_sum(
        node_energy,
        num_elements_per_segment=graph.n_node,
        deterministic=deterministic,
    )
