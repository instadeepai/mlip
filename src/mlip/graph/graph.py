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

from __future__ import annotations

import functools
import warnings
from typing import TYPE_CHECKING, Callable, Self, TypeAlias

import jax
import jax.numpy as jnp
import numpy as np
from ase.data import atomic_masses
from e3nn_jax import IrrepsArray
from flax import struct
from jax.typing import ArrayLike

from mlip.graph.edge_ordering import (
    DEFAULT_EDGE_ORDERING,
    EdgeOrdering,
    interleaved_edge_permutation,
)
from mlip.graph.mask_helpers import (
    get_graph_padding_mask,
    get_node_padding_mask,
)
from mlip.graph.neighborhood import get_neighborhood
from mlip.typing.fields import MultipoleOrigin
from mlip.typing.prediction import Prediction
from mlip.utils.safe_norm import numpy_safe_divide, safe_divide

if TYPE_CHECKING:
    from mlip.data.chemical_system import ChemicalSystem

Positions: TypeAlias = ArrayLike  # [num_nodes, 3]
DisplacementVectors: TypeAlias = ArrayLike  # [num_edges, 3]
ShiftVectors: TypeAlias = ArrayLike  # [num_edges, 3]
AtomicSpecies: TypeAlias = ArrayLike  # [num_nodes]
AtomicNumbers: TypeAlias = ArrayLike  # [num_nodes]
Forces: TypeAlias = ArrayLike  # [num_nodes, 3]
Cell: TypeAlias = ArrayLike  # [num_graphs, 3, 3]
Stress: TypeAlias = ArrayLike  # [num_graphs, 3, 3]
Energy: TypeAlias = ArrayLike  # [num_graphs]
Pressure: TypeAlias = ArrayLike  # [num_graphs]
WeightingFactors: TypeAlias = ArrayLike  # [num_graphs]
PartialCharges: TypeAlias = ArrayLike  # [num_nodes]
Charge: TypeAlias = ArrayLike  # [num_graphs]
DipoleMoment: TypeAlias = ArrayLike  # [num_graphs, 3]
DatasetIdx: TypeAlias = ArrayLike  # [num_graphs]
SpinMultiplicity: TypeAlias = ArrayLike  # [num_graphs]
HessianRows: TypeAlias = ArrayLike  # [num_graphs, num_rows] | Array(False)
ExternalCharges: TypeAlias = ArrayLike  # [num_graphs, num_external]
ExternalChargePositions: TypeAlias = ArrayLike  # [num_graphs, num_external, 3]
AtomicDipoles: TypeAlias = ArrayLike  # [num_nodes, 3]
ExternalChargeForces: TypeAlias = ArrayLike  # [num_graphs, num_external, 3]

# Atomic masses indexed by atomic number. ASE's entry 0 is a dummy 1.0; it is zeroed
# here so padding nodes (atomic number 0) carry no mass.
_ATOMIC_MASSES = np.concatenate([[0.0], atomic_masses[1:]])


def multipole_origin_weights(
    atomic_numbers: AtomicNumbers, origin: MultipoleOrigin, xp=jnp
) -> ArrayLike:
    """Per-node weights whose weighted mean position is the multipole origin.

    Args:
        atomic_numbers: The atomic numbers of the nodes.
        origin: `"barycenter"` (unit weights) or `"center_of_mass"` (atomic masses).
        xp: The array module to compute with, `jnp` or `np`.

    Returns:
        The weights, of the same shape as `atomic_numbers`.
    """
    if origin == "barycenter":
        return xp.ones(xp.shape(atomic_numbers))
    if origin == "center_of_mass":
        return xp.asarray(_ATOMIC_MASSES)[atomic_numbers]
    raise ValueError(
        f"Unknown multipole origin {origin!r}; expected 'barycenter' or "
        "'center_of_mass'."
    )


@struct.dataclass
class GraphNodes:
    """Features of the `Graph` object related to nodes.

    Attributes:
        atomic_numbers: The atomic numbers of the nodes.
        positions: The positions of the nodes.
        forces: The forces on the nodes.
        partial_charges: The partial charges of the nodes.
        hessian: The Hessian matrix (second derivatives of energy w.r.t. node positions.
        features: Any additional node features stored inside a dictionary / PyTree.
    """

    atomic_numbers: AtomicNumbers | None = None
    positions: Positions | None = None
    forces: Forces | None = None

    partial_charges: PartialCharges | None = None
    hessian: ArrayLike | None = None

    features: dict[str, ArrayLike | IrrepsArray] = struct.field(default_factory=dict)


@struct.dataclass
class GraphEdges:
    """Features of the `Graph` object related to edges.

    Attributes:
        shifts: Shift vectors to compute edge vectors from positions taking into account
                PBCs. For systems with PBCs, either this or the `displ_fun` attribute
                should be provided, but not both. For systems without PBCs, this should
                either be set to `None` or all-zeros.
        displ_fun: Alternative to `shifts` to compute edge vectors from positions
                   taking into account PBCs. The displacement function should be
                   vmapped already, meaning it can take in a position matrix for
                   senders and receivers and output the edge vector matrix. Moreover,
                   the displacement function must be wrapped in
                   `jax.tree_util.Partial` in order to be compatible with jitting.
                   Note that if the displacement function pathway is applied,
                   stress cannot be calculated as a property. In the future,
                   these two pathways may be unified.
        features: Any additional edge features stored inside a dictionary / PyTree.
    """

    shifts: ShiftVectors | None = None
    displ_fun: Callable[[Positions, Positions], DisplacementVectors] | None = None

    features: dict[str, ArrayLike | IrrepsArray] = struct.field(default_factory=dict)


@struct.dataclass
class GraphGlobals:
    """Global features of the `Graph` object.

    Attributes:
        cell: The cell definition. Important for PBCs.
        weight: The weight of the graph, which can be used inside a loss function.
        energy: The energy.
        stress: The stress.
        pressure: The pressure.
        charge: The total charge of the graph.
        non_corrected_charge: The total charge of the graph before correction. Required
                              for the total charge term of the loss during training.
        spin_multiplicity: The spin multiplicity of the graph.
        sample_hessian_rows: Indices of force terms to sample for sampled Hessian
                     prediction.
        dataset_idx: An index pointing to which dataset this graph belongs to.
        is_dummy_for_init: Whether this graph is a dummy graph just used for model
            initialization. By default, this is set to `None` which means false (but
            false is not used to allow shape-based evaluation of this field). Will be
            set to `np.array(True)` for the dummy initialization graph.
        external_charges: Charges of the external point monopoles applying a
            potential to the graph, padded with zeros to a common count.
        external_charge_positions: Positions of the external point monopoles.
        external_charge_forces: Reference forces on the external point monopoles,
            padded with zeros like `external_charges`.
        features: Any additional global features stored inside a dictionary / PyTree.
    """

    cell: Cell
    weight: WeightingFactors
    energy: Energy | None = None
    stress: Stress | None = None
    pressure: Pressure | None = None
    charge: Charge | None = None
    dipole_moment: DipoleMoment | None = None
    non_corrected_charge: Charge | None = None
    spin_multiplicity: SpinMultiplicity | None = None
    sample_hessian_rows: HessianRows | None = None
    is_dummy_for_init: ArrayLike | None = None
    dataset_idx: DatasetIdx | None = None
    external_charges: ExternalCharges | None = None
    external_charge_positions: ExternalChargePositions | None = None
    external_charge_forces: ExternalChargeForces | None = None

    features: dict[str, ArrayLike | IrrepsArray] = struct.field(default_factory=dict)


@struct.dataclass
class Graph:
    """The `Graph` class defining a single graph or a batch of graphs.

    Modeled after `jraph.GraphsTuple`, but with additional methods.

    Attributes:
        nodes: The node features of the graph.
        edges: The edge features of the graph.
        globals: The global features of the graph.
        n_node: The number of nodes in the graph (or a vector if a batch).
        n_edge: The number of edges in the graph (or a vector if a batch).
        senders: The sender indices of the edges of the graph.
        receivers: The receiver indices of the edges of the graph.
        n_edge_long_range: The number of long range edges in the graph.
        senders_long_range: The sender indices of the long range edges.
        receivers_long_range: The receiver indices of the long range edges.
        edges_long_range: Edge information for long-range edges if present.
    """

    # Graph properties
    nodes: GraphNodes
    edges: GraphEdges
    globals: GraphGlobals

    # Graph definition
    n_node: ArrayLike
    n_edge: ArrayLike
    senders: ArrayLike
    receivers: ArrayLike
    n_edge_long_range: ArrayLike | None = None
    senders_long_range: ArrayLike | None = None
    receivers_long_range: ArrayLike | None = None
    edges_long_range: GraphEdges | None = None

    # Ordering of the short-range edges: static (compile-time) metadata, not a traced
    # pytree leaf. Long-range edges are put in interleaved order by
    # `from_chemical_system`, `sort_edges` (except with NONE) and the JAX-MD
    # per-step update; see `interleaved_edge_permutation`.
    ordering: EdgeOrdering | None = struct.field(pytree_node=False, default=None)

    @classmethod
    def from_chemical_system(
        cls,
        chemical_system: ChemicalSystem,
        graph_cutoff_angstrom: float,
        long_range_cutoff_angstrom: float | None = None,
        ordering: EdgeOrdering | str = DEFAULT_EDGE_ORDERING,
        multipole_origin: MultipoleOrigin = "barycenter",
    ) -> Self:
        """Create a `Graph` object from a chemical system and dataset info.

        This includes computing the senders/receivers/shifts for the system and
        otherwise just transferring data 1-to-1 to the graph.

        Args:
            chemical_system: The chemical system object.
            graph_cutoff_angstrom: The graph distance cutoff in Angstrom.
            long_range_cutoff_angstrom: The long range distance cutoff in Angstrom.
                If None, long range interactions are not computed.
            ordering: Ordering of the output graph's short-range edges. Long-range
                edges are always in interleaved order (see
                :func:`~mlip.graph.edge_ordering.interleaved_edge_permutation`).
            multipole_origin: Reference point of the dipole moment derived from the
                partial charges when the chemical system has partial charges but no
                dipole moment. Irrelevant for neutral systems.

        Returns:
            The `Graph` object for the given chemical system.
        """
        ordering = EdgeOrdering.parse(ordering)

        senders, receivers, shift_vectors = get_neighborhood(
            positions=chemical_system.positions,
            cutoff=graph_cutoff_angstrom,
            pbc=chemical_system.pbc,
            cell=chemical_system.cell,
            ordering=ordering,
        )

        if long_range_cutoff_angstrom is not None:
            senders_long_range, receivers_long_range, shifts_long_range = (
                get_neighborhood(
                    positions=chemical_system.positions,
                    cutoff=long_range_cutoff_angstrom,
                    pbc=chemical_system.pbc,
                    cell=chemical_system.cell,
                )
            )
            n_edge_long_range = np.array([senders_long_range.shape[0]])
            long_range_edge_permutation = interleaved_edge_permutation(
                senders_long_range,
                receivers_long_range,
                n_node=np.array([len(chemical_system.atomic_numbers)]),
                n_edge=n_edge_long_range,
            )
            senders_long_range = senders_long_range[long_range_edge_permutation]
            receivers_long_range = receivers_long_range[long_range_edge_permutation]
            if shifts_long_range is not None:
                shifts_long_range = shifts_long_range[long_range_edge_permutation]
            edges_long_range = GraphEdges(shifts=shifts_long_range, displ_fun=None)
        else:
            senders_long_range = None
            receivers_long_range = None
            n_edge_long_range = None
            edges_long_range = None

        cell = (
            np.zeros((3, 3)) if chemical_system.cell is None else chemical_system.cell
        )
        energy = np.array(
            0.0 if chemical_system.energy is None else chemical_system.energy
        )

        partial_charges = chemical_system.partial_charges
        charge = chemical_system.charge
        dipole_moment = chemical_system.dipole_moment
        if partial_charges is not None:
            if charge is None:
                charge = round(np.sum(partial_charges))
            if dipole_moment is None:
                origin_weights = multipole_origin_weights(
                    chemical_system.atomic_numbers, multipole_origin, xp=np
                )
                origin_position = numpy_safe_divide(
                    origin_weights @ chemical_system.positions, origin_weights.sum()
                )
                centered_positions = chemical_system.positions - origin_position
                dipole_moment = np.einsum(
                    "i, ij -> j", partial_charges, centered_positions
                )

        graph = cls(
            nodes=GraphNodes(
                positions=chemical_system.positions,
                forces=chemical_system.forces,
                hessian=chemical_system.hessian,
                atomic_numbers=chemical_system.atomic_numbers,
                partial_charges=partial_charges,
            ),
            edges=GraphEdges(shifts=shift_vectors, displ_fun=None),
            globals=jax.tree.map(
                lambda x: x[None, ...],
                GraphGlobals(
                    cell=cell,
                    energy=energy,
                    stress=chemical_system.stress,
                    weight=np.asarray(chemical_system.weight),
                    charge=np.asarray(charge, dtype=np.int32)
                    if charge is not None
                    else None,
                    spin_multiplicity=np.asarray(
                        chemical_system.spin_multiplicity, dtype=np.int32
                    )
                    if chemical_system.spin_multiplicity is not None
                    else None,
                    dipole_moment=np.asarray(dipole_moment)
                    if dipole_moment is not None
                    else None,
                    external_charges=np.asarray(chemical_system.external_charges)
                    if chemical_system.external_charges is not None
                    else None,
                    external_charge_positions=np.asarray(
                        chemical_system.external_charge_positions
                    )
                    if chemical_system.external_charge_positions is not None
                    else None,
                    external_charge_forces=np.asarray(
                        chemical_system.external_charge_forces
                    )
                    if chemical_system.external_charge_forces is not None
                    else None,
                ),
            ),
            n_node=np.array([chemical_system.positions.shape[0]]),
            n_edge=np.array([senders.shape[0]]),
            receivers=receivers,
            senders=senders,
            n_edge_long_range=n_edge_long_range,
            senders_long_range=senders_long_range,
            receivers_long_range=receivers_long_range,
            edges_long_range=edges_long_range,
            ordering=ordering,
        )

        return graph

    @property
    def num_graphs(self) -> int:
        """Number of graphs in the (possibly batched, possibly padded) graph."""
        return self.n_node.shape[0]

    def has_nonzero_external_charges(self) -> bool:
        """Whether the graph carries an external field, i.e. any nonzero external
        charge.

        Absent and all-zero external charges both mean no applied field (zero
        charges are also the padding), so every check on external charges goes
        through this test rather than the field's presence. Reads the values on
        the host, so call it outside of `jit`.
        """
        charges = self.globals.external_charges
        return charges is not None and bool(np.any(np.asarray(charges) != 0))

    def compute_dipole_moment(
        self,
        origin: MultipoleOrigin = "barycenter",
        atomic_dipoles: AtomicDipoles | None = None,
    ) -> DipoleMoment:
        """Compute the dipole moments of structures in the graph.

        The dipole moment is the sum of the partial charges multiplied by the
        positions relative to `origin`, plus the sum of the `atomic_dipoles` when
        given::

            mu = sum_i q_i (r_i - R_0) + sum_i p_i

        The origin only matters for charged structures: shifting it by `d` changes
        the dipole moment by `-Q d`, with `Q` the total charge. The atomic dipoles
        do not depend on it.

        Args:
            origin: The reference point `R_0`, either the `"barycenter"` (mean
                position) or the `"center_of_mass"`.
            atomic_dipoles: Optional per-node dipoles `p_i`, of shape
                `[n_nodes, 3]` in Cartesian `(x, y, z)` order and units of the
                partial charges times length.

        Returns:
            The dipole moment of each graph, of shape `[n_graphs, 3]`.
        """
        if origin == "barycenter":
            # Unit weights sum to the node count, so the atomic numbers (optional
            # on a graph) are not needed.
            weighted_positions = self.nodes.positions
            total_weights = self.n_node
        else:
            if self.nodes.atomic_numbers is None:
                raise ValueError(
                    f"The {origin!r} multipole origin needs the graph's atomic "
                    "numbers, but it has none."
                )
            weights = multipole_origin_weights(self.nodes.atomic_numbers, origin)
            weighted_positions = weights[:, None] * self.nodes.positions
            total_weights = self.aggregate_per_graph(weights)
        origins = safe_divide(
            self.aggregate_per_graph(weighted_positions), total_weights[:, None]
        )  # [n_graphs, 3]
        expanded_origins = jnp.repeat(
            origins,
            self.n_node,
            total_repeat_length=self.nodes.positions.shape[0],
            axis=0,
        )  # [n_nodes, 3]
        centered_positions = self.nodes.positions - expanded_origins
        dipole_moment = self.aggregate_per_graph(
            self.nodes.partial_charges[:, None] * centered_positions
        )
        if atomic_dipoles is not None:
            dipole_moment = dipole_moment + self.aggregate_per_graph(atomic_dipoles)
        return dipole_moment

    # replace methods
    def replace_nodes(self, **kwargs) -> Self:
        """Returns the `Graph` object where `nodes` attribute are replaced.

        Keyword arguments are forwarded to the `.replace()` call on the nodes
        dataclass.
        """
        return self.replace(nodes=self.nodes.replace(**kwargs))

    def replace_edges(self, **kwargs) -> Self:
        """Returns the `Graph` object where `edges` attribute are replaced.

        Keyword arguments are forwarded to the `.replace()` call on the edges
        dataclass.
        """
        return self.replace(edges=self.edges.replace(**kwargs))

    def replace_globals(self, **kwargs) -> Self:
        """Returns the `Graph` object where `globals` attribute are replaced.

        Keyword arguments are forwarded to the `.replace()` call on the globals
        dataclass.
        """
        return self.replace(globals=self.globals.replace(**kwargs))

    def update_node_features(self, **kwargs) -> Self:
        """Returns the `Graph` object where `nodes` attribute are replaced.

        Keyword arguments are forwarded to the `.replace()` call on the nodes
        dataclass.
        """
        return self.replace_nodes(features=self.nodes.features | kwargs)

    def update_edge_features(self, **kwargs) -> Self:
        """Returns the `Graph` object where `edges` attribute are replaced.

        Keyword arguments are forwarded to the `.replace()` call on the nodes
        dataclass.
        """
        return self.replace_edges(features=self.edges.features | kwargs)

    def update_long_range_edge_features(self, **kwargs) -> Self:
        """Returns the `Graph` object where `edges_long_range` features are updated.

        Mirrors `update_edge_features` for the long-range edge set. Requires
        `edges_long_range` to already be present on the graph.
        """
        return self.replace(
            edges_long_range=self.edges_long_range.replace(
                features=self.edges_long_range.features | kwargs
            )
        )

    def update_global_features(self, **kwargs) -> Self:
        """Returns the `Graph` object where `globals` attribute are replaced.

        Keyword arguments are forwarded to the `.replace()` call on the globals
        dataclass.
        """
        return self.replace_globals(features=self.globals.features | kwargs)

    def node_mask(self) -> jax.Array:
        """Evaluates the node padding mask array for the graph.

        `True` refers to a real node, while `False` refers to a dummy node in
        the (batched) graph.

        Returns:
            The node padding mask.
        """
        return get_node_padding_mask(self)

    def edge_mask(self) -> jax.Array:
        """Evaluates the edge padding mask array for the graph.

        `True` refers to a real edge, while `False` refers to a dummy edge in
        the (batched) graph.

        .. note::
            Typically dummy edges *all point to the first dummy node*,
            which may produce very imbalanced neighbour aggregations
            in the message-passing step when not masked out.


        Returns:
            The edge padding mask.
        """
        return self.node_mask()[self.senders] & self.node_mask()[self.receivers]

    def graph_mask(self) -> jax.Array:
        """Evaluates the graph padding mask array for the batched graph.

        `True` refers to a real graph, while `False` refers to a dummy graph in
        the batched graph.

        Returns:
            The graph padding mask.
        """
        return get_graph_padding_mask(self)

    def to_prediction(self) -> Prediction:
        """Creates a `Prediction` object from the current graph, which contains all the
        properties of the graph that are also part of a prediction.

        Returns:
            The prediction.
        """
        return Prediction(
            energy=self.globals.energy,
            forces=self.nodes.forces,
            stress=self.globals.stress,
            hessian=self.nodes.hessian,
            pressure=self.globals.pressure,
            partial_charges=self.nodes.partial_charges,
        )

    def request_full_hessian(self) -> Self:
        """Returns the graph unchanged.

        .. deprecated:: 0.2.3
            This method is no longer necessary and now has no effect: the full
            Hessian is computed by default whenever the `hessian` property is
            requested. It will be removed in a future release.
        """
        warnings.warn(
            "`Graph.request_full_hessian` is deprecated since version 0.2.3 and "
            "now has no effect: the full Hessian is computed by default whenever "
            "the `hessian` property is requested. This method will be removed in "
            "a future release.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self

    def _compute_vectors(
        self,
        senders: ArrayLike,
        receivers: ArrayLike,
        edges: GraphEdges,
        n_edge: ArrayLike,
        use_np: bool = False,
    ) -> ArrayLike:
        """Compute relative edge vectors from senders to receivers, applying PBC
        shifts or `displ_fun` if provided."""
        np_ = np if use_np else jnp

        positions = np_.asarray(self.nodes.positions)
        vectors_senders = positions[senders]  # [n_edges, 3]
        vectors_receivers = positions[receivers]  # [n_edges, 3]

        if edges.displ_fun is not None:
            assert edges.shifts is None
            vectors = edges.displ_fun(
                vectors_senders, vectors_receivers, self.globals.cell
            )
            return vectors

        # If shifts are present, use them to transform vectors.
        if edges.shifts is not None:
            assert edges.displ_fun is None
            assert self.globals.cell is not None
            kwargs_num_edges = (
                {} if use_np else {"total_repeat_length": senders.shape[0]}
            )

            shifts = np_.einsum(
                "ei,eij->ej",
                edges.shifts,
                np_.repeat(
                    self.globals.cell,
                    n_edge,
                    axis=0,
                    **kwargs_num_edges,
                ),
            )
            vectors_senders -= shifts  # Minus sign to match results with ASE

        vectors = vectors_receivers - vectors_senders
        return vectors

    def edge_vectors(self, use_np: bool = False) -> ArrayLike:
        """Compute the relative edge vectors from senders to receivers.

        We use `displ_fun` if available, otherwise edge vectors are computed directly
        using the `positions` and optionally `shifts`. If using PBCs with `shifts`,
        sender nodes are translated from the unit cell to the receiver's nearest
        neighbouring cell:

        .. code-block:: python

            # If `displ_fun` is None, this method returns:
            vectors = positions[receivers] - (positions[senders] - shifts @ cell)

            # Equivalent to this line from the ASE docs:
            D = positions[j] - positions[i] + S.dot(cell)

        Args:
            use_np: Whether to use `numpy` or `jax.numpy` for the computation. Default
                    is `False`, which means `jax.numpy` is used.

        Returns:
            The relative edge vectors, labelled `D` by ASE.
        """
        return self._compute_vectors(
            self.senders,
            self.receivers,
            self.edges,
            self.n_edge,
            use_np,
        )

    def long_range_edge_vectors(self, use_np: bool = False) -> ArrayLike:
        """Compute the relative long-range edge vectors from senders to receivers.

        Mirrors `self.edge_vectors()` for the long range graph.

        Args:
            use_np: Whether to use `numpy` or `jax.numpy` for the
                    computation. Default is `False`, which means
                    `jax.numpy` is used.

        Returns:
            The relative long-range edge vectors.
        """
        return self._compute_vectors(
            self.senders_long_range,
            self.receivers_long_range,
            self.edges_long_range,
            self.n_edge_long_range,
            use_np,
        )

    def aggregate_per_graph(self, feature: jax.Array) -> jax.Array:
        """Aggregate a per node feature into a per graph feature for batched graphs.

        This function aggregates a batched graph feature into a single value per graph
        and returns the aggregated feature as a vector of length `n_graph`.

        Args:
            feature: The feature to aggregate, of shape [n_node, ...].

        Returns:
            The aggregated feature, of shape [n_graph, ...].
        """
        n_graph = self.num_graphs
        segment_ids = jnp.repeat(
            jnp.arange(n_graph),
            self.n_node,
            total_repeat_length=self.nodes.positions.shape[0],
        )
        feature_per_graph = jax.ops.segment_sum(
            feature, segment_ids, num_segments=n_graph
        )

        return feature_per_graph

    def sort_edges(self, ordering: EdgeOrdering | str = DEFAULT_EDGE_ORDERING) -> Graph:
        """Sort a graph's edges to enable optimized equivariant message passing.

        The requested ordering applies to the short-range edges. Long-range edges,
        if present, are put in interleaved order instead (see
        :func:`~mlip.graph.edge_ordering.interleaved_edge_permutation`), which keeps
        the scatters of their backward pass fast on GPU; they never reach the
        e3j kernels that need a sorted ordering.

        Note that this method should only be called at graph creation time, to avoid
        expensive re-ordering of edge features. All graphs created with `mlip` are by
        default ordered by sender node, for compatibility with `e3j` message-passing
        blocks on GPU and TPU.

        Args:
            ordering: One of SENDER, RECEIVER or NONE. See :class:`EdgeOrdering`.

        Returns:
            A new graph whose edges and edge features have been reordered,
            and whose `.ordering` attribute matches the requested ordering. With
            NONE, no edge is reordered, long-range edges included.

        .. note::

            Ordering a graph should only be done at data-processing time for
            efficiency, since sorting edge features incurs significant overhead.
        """

        ordering = EdgeOrdering.parse(ordering)

        if ordering == EdgeOrdering.NONE:
            return self.replace(ordering=ordering)

        def _take(sigma, array):
            return array[sigma]

        def _sigma_for(senders, receivers):
            if ordering == EdgeOrdering.SENDER:
                return jnp.argsort(senders)
            elif ordering == EdgeOrdering.RECEIVER:
                return jnp.argsort(receivers)
            else:
                raise ValueError(f"Unsupported ordering {ordering}")

        sigma = _sigma_for(self.senders, self.receivers)
        sort = functools.partial(_take, sigma)

        replace_kwargs = dict(
            edges=jax.tree.map(sort, self.edges),
            senders=sort(self.senders),
            receivers=sort(self.receivers),
            ordering=ordering,
        )

        if self.senders_long_range is not None:
            sigma_long_range = interleaved_edge_permutation(
                jnp.asarray(self.senders_long_range),
                jnp.asarray(self.receivers_long_range),
                jnp.asarray(self.n_node),
                jnp.asarray(self.n_edge_long_range),
                xp=jnp,
            )
            sort_long_range = functools.partial(_take, sigma_long_range)
            replace_kwargs.update(
                edges_long_range=jax.tree.map(sort_long_range, self.edges_long_range),
                senders_long_range=sort_long_range(self.senders_long_range),
                receivers_long_range=sort_long_range(self.receivers_long_range),
            )

        return self.replace(**replace_kwargs)
