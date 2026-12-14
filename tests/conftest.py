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

import os
from functools import partial
from pathlib import Path
from typing import Callable

import e3j
import e3nn_jax as e3nn
import flax.linen as nn
import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from ase import Atoms
from ase.io import read as ase_read_atoms
from e3j.utils.options import Layout

import mlip.models_v1 as models_v1
from mlip.data import ChemicalSystem, DatasetInfo
from mlip.data.helpers.dummy_init_graph import (
    get_dummy_graph_for_model_init as get_dummy_graph,  # noqa
)
from mlip.graph import Graph, GraphEdges, GraphGlobals, GraphNodes
from mlip.graph.edge_ordering import DEFAULT_EDGE_ORDERING
from mlip.models import Mace, Nequip, Visnet
from mlip.models.blocks import SpeciesAssignmentBlock
from mlip.models.config import MLIPNetworkConfig
from mlip.models.electrostatics.charge_equilibration import ChargeEquilibrationBlock
from mlip.models.electrostatics.configs import PolarConfig
from mlip.models.electrostatics.polar import Polar
from mlip.models.esen.config import EsenConfig
from mlip.models.esen.network import Esen
from mlip.models.force_field import ForceField
from mlip.models.inference_context import InferenceContext
from mlip.models.mlip_network import MLIPNetwork
from mlip.models.sequential_mlip_network import (
    SequentialMLIPNetwork,
    SequentialMLIPNetworkConfig,
)
from mlip.typing.properties import Properties

GRAPH_CUTOFF_ANGSTROM = 3.0
SAMPLE_DATA_DIR = Path(__file__).parent / "sample_data"
XYZ_FILE_PATH = SAMPLE_DATA_DIR / "Dimethyl_sulfoxide.xyz"
KEY = jax.random.key(123)
PARAM_SCALE = 0.5

# Cache compilations
jax.config.update(
    "jax_compilation_cache_dir",
    os.getenv(
        "JAX_COMPILATION_CACHE_DIR",
        str(Path.home() / ".cache" / "jax_compilation_cache"),
    ),
)
jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)

e3j.config(
    layout=Layout.E3NN,
    tensor_product="UNFUSED",
    convolution="UNFUSED",
)


def _make_customizable_graph(n_nodes: int, n_edges: int) -> Graph:
    """Create a minimal Graph with the given number of nodes and edges."""
    positions = np.random.default_rng(0).standard_normal((n_nodes, 3))
    senders = np.zeros(n_edges, dtype=np.int32)
    receivers = np.minimum(np.arange(n_edges, dtype=np.int32), np.int32(n_nodes - 1))
    return Graph(
        nodes=GraphNodes(
            positions=positions,
            forces=np.zeros((n_nodes, 3)),
            atomic_numbers=np.ones(n_nodes, dtype=np.int32),
        ),
        edges=GraphEdges(shifts=np.zeros((n_edges, 3)), displ_fun=None),
        globals=jax.tree.map(
            lambda x: x[None, ...],
            GraphGlobals(
                cell=np.eye(3) * 10.0,
                energy=np.array(0.0),
                stress=np.zeros((3, 3)),
                weight=np.asarray(1.0),
            ),
        ),
        senders=senders,
        receivers=receivers,
        n_node=np.array([n_nodes]),
        n_edge=np.array([n_edges]),
    )


@pytest.fixture
def make_customizable_graph():
    """Fixture that returns a factory function for creating minimal Graphs."""
    return _make_customizable_graph


def _assert_diagonal_order(senders, receivers, num_nodes: int) -> None:
    """All-pairs edges of one graph are in interleaved ("diagonal") order.

    Offset group `k` lists senders `0..n-1` and receivers `(i + k) mod n`, so
    neighbouring edges never share a sender or a receiver.
    """
    atoms = np.arange(num_nodes)
    senders = np.asarray(senders).reshape(num_nodes - 1, num_nodes)
    receivers = np.asarray(receivers).reshape(num_nodes - 1, num_nodes)
    for k in range(1, num_nodes):
        np.testing.assert_array_equal(senders[k - 1], atoms)
        np.testing.assert_array_equal(receivers[k - 1], (atoms + k) % num_nodes)


@pytest.fixture
def assert_diagonal_order():
    """Fixture that returns the check for interleaved long-range edge order."""
    return _assert_diagonal_order


@pytest.fixture(scope="session")
def dataset_info() -> DatasetInfo:
    """Returns a dataset info for H, C, N, O, Na, S, Cl atoms and 3 Ångström cutoff."""
    allowed_z_numbers = {1, 6, 7, 8, 11, 16, 17}
    available_total_charges = {1, 0, -1}
    return DatasetInfo(
        atomic_energies_map={k: float(-k) for k in allowed_z_numbers},
        total_charge_set=available_total_charges,
        avg_num_neighbors=1.0,
        avg_r_min_angstrom=0.1,
        graph_cutoff_angstrom=GRAPH_CUTOFF_ANGSTROM,
        scaling_mean=0.0,
        scaling_stdev=1.0,
    )


@pytest.fixture(scope="session")
def multi_head_dataset_info() -> DatasetInfo:
    """Returns a multi-dataset DatasetInfo with 2 datasets.

    Index 0 values match the single-head `dataset_info` fixture.
    """
    allowed_z_numbers = {1, 6, 7, 8, 11, 16, 17}
    e0_map_0 = {k: float(-k) for k in allowed_z_numbers}
    e0_map_1 = {k: float(-k + 1) for k in allowed_z_numbers}
    return DatasetInfo(
        dataset_name=["dataset_0", "dataset_1"],
        atomic_energies_map=[e0_map_0, e0_map_1],
        avg_num_neighbors=1.0,
        avg_r_min_angstrom=0.1,
        graph_cutoff_angstrom=GRAPH_CUTOFF_ANGSTROM,
        scaling_mean=0.0,
        scaling_stdev=1.0,
        atomic_energies_removed=False,
    )


@pytest.fixture(scope="session")
def setup_system(dataset_info) -> tuple[Atoms, Graph]:
    """Returns an `(atoms, graph)` triple for dimethyl sulfoxide.

    Allowed atomic numbers are [1,6,8,16] <=> ["H","C","O","S"].
    """
    atoms = ase_read_atoms(XYZ_FILE_PATH)
    graph_cutoff_angstrom = dataset_info.graph_cutoff_angstrom

    chemical_system = ChemicalSystem.from_ase_atoms(atoms)
    graph = Graph.from_chemical_system(
        chemical_system, graph_cutoff_angstrom, ordering=DEFAULT_EDGE_ORDERING
    )

    assert all(z in dataset_info.atomic_energies_map for z in atoms.numbers)

    return atoms, graph


@pytest.fixture(scope="session")
def salt_graph(dataset_info) -> Graph:
    """Returns an NaCl CFC lattice, with artifactual ~2A lattice parameter.

    The lattice parameter is chosen so that only Na-Cl bonds are within 3A cutoff.
    """
    # NaCl CFC lattice (artifactual lattice parameter)
    salt = ChemicalSystem(
        atomic_numbers=np.array([11, 17]),
        positions=np.array([[0.0, 0.0, 0.0], [1.5, 1.6, 1.6]]),
        cell=np.array([[3.2, 0.1, 0.0], [0.0, 3.2, 0.0], [0.0, 0.0, 3.1]]),
        pbc=(True, True, True),
    )
    # slightly smaller than lattice width:
    # only Na-Cl bond should be within cutoff.
    cutoff = GRAPH_CUTOFF_ANGSTROM

    graph = Graph.from_chemical_system(salt, cutoff, ordering=DEFAULT_EDGE_ORDERING)
    return graph


def _replace_v1_linear_weights(params: dict) -> dict:
    """Re-generate v1 Linear weights to match `e3j.linen.Linear` convention.

    Replaces the weights created for v1 linear layers by `standardize_parameters`.

    Uses of `e3nn_jax.FunctionalLinear` and `e3nn.flax.Linear` in v1 are replaced by
    `e3j.linen.Linear` in v2. The v1 modules both store weights with key `w[...` as
    `(m_in, m_out)`, while v2 stores weights with key `weight...` as `(m_out, m_in)`.
    """
    key = KEY

    def fix(path, p):
        leaf_key = path[-1].key if hasattr(path[-1], "key") else ""
        is_v1_linear_weights = (
            len(p.shape) == 2
            and isinstance(leaf_key, str)
            and leaf_key.startswith("w[")
        )
        if is_v1_linear_weights:
            return PARAM_SCALE * jax.random.normal(key, (p.shape[1], p.shape[0])).T
        return p

    return jax.tree_util.tree_map_with_path(fix, params)


def standardize_parameters(params: dict) -> dict:
    """Overwrite parameters with shape-determined random parameters.

    This step is useful to compare equivalent yet differently structured
    dictionary of parameters, e.g. to check V1 against V2 parameters.

    Args:
        params: Parameters to standardize.
        ref_v1_params: Optional v1 reference parameters. Only provided for
            NequIP v2, and used to identify merged paths in `Linear` that need fixing.
    """
    key = KEY
    standardized_params = jax.tree.map(
        lambda p: PARAM_SCALE * jax.random.normal(key, p.shape), params
    )
    standardized_params = _replace_v1_linear_weights(standardized_params)
    return standardized_params


@pytest.fixture(scope="session")
def standardize_params() -> Callable[[dict], dict]:
    """Overwrite parameters with shape-determined random parameters.

    This step is useful to compare equivalent yet differently structured
    dictionary of parameters, e.g. to check V1 against V2 parameters.
    """
    return standardize_parameters


@pytest.fixture(scope="session")
def mace_config():
    # radial_mlp_hidden must be [64, 64, 64] for v1 conversion (hardcoded in MACEv1).
    return Mace.Config(
        num_layers=2,
        num_rbf=8,
        radial_envelope="polynomial_envelope",
        activation="silu",
        num_channels=4,
        readout_irreps=("4x0e", "0e"),
        correlation=2,
        node_symmetry=2,
        l_max=2,
        gate_nodes=True,
        symmetric_contraction_backend="e3nn",  # needed for v1 matching
    )


@pytest.fixture(scope="session")
def visnet_config():
    return Visnet.Config(
        num_layers=2,
        num_channels=6,
        l_max=2,
        num_heads=2,
        num_rbf=4,
        activation="silu",
        attn_activation="silu",
        vecnorm_type="max_min",
    )


@pytest.fixture(scope="session")
def nequip_config():
    # v1 conversion only works when radial_mlp_hidden is constant (all layers equal).
    return Nequip.Config(
        num_layers=2,
        target_irreps="4x0e + 4x0o + 4x1o + 4x1e + 4x2e + 4x2o",
        l_max=2,
        num_rbf=8,
        radial_mlp_activation="swish",
        radial_mlp_hidden=[8, 8],
        radial_envelope="polynomial_envelope",
        radial_mlp_variance_scale=4.0,
    )


@pytest.fixture(scope="session")
def esen_config():
    return EsenConfig()


@pytest.fixture(scope="session")
def mace_force_field(mace_config, dataset_info):
    mace_model = Mace(mace_config, dataset_info)
    mace_ff = ForceField.from_mlip_network(
        mace_model,
        seed=42,
        required_properties=Properties(stress=True),
    )
    return ForceField(
        mace_ff.predictor,
        standardize_parameters(mace_ff.params),
        inference_context=mace_ff.inference_context,
    )


@pytest.fixture(scope="session")
def multi_head_mace_force_field(mace_config, multi_head_dataset_info):
    multi_head_config = mace_config.model_copy(update={"num_readout_heads": 2})
    mace_model = Mace(multi_head_config, multi_head_dataset_info)
    mace_ff = ForceField.from_mlip_network(
        mace_model,
        seed=42,
        required_properties=Properties(stress=True),
        inference_context=InferenceContext(
            dataset_name=multi_head_dataset_info.dataset_name[0]
        ),
    )
    return ForceField(
        mace_ff.predictor,
        standardize_parameters(mace_ff.params),
        inference_context=mace_ff.inference_context,
    )


@pytest.fixture(scope="session")
def partial_charges_mace_force_field(mace_config, dataset_info):
    partial_charges_config = mace_config.model_copy(
        update={"predict_partial_charges": True}
    )
    mace_model = Mace(partial_charges_config, dataset_info)
    mace_ff = ForceField.from_mlip_network(
        mace_model,
        seed=42,
        required_properties=Properties(stress=True, partial_charges=True),
    )
    return ForceField(
        mace_ff.predictor,
        mace_ff.params,
    )


@pytest.fixture(scope="session")
def lri_mace_force_field(mace_config, dataset_info):
    lri_config = mace_config.model_copy(
        update={"use_coulomb_term": True, "predict_partial_charges": True}
    )
    lri_dataset_info = dataset_info.model_copy(
        update={"long_range_cutoff_angstrom": 5.0}
    )
    mace_model = Mace(lri_config, lri_dataset_info)
    mace_ff = ForceField.from_mlip_network(
        mace_model,
        seed=42,
        required_properties=Properties(stress=True, partial_charges=True),
    )
    return ForceField(
        mace_ff.predictor,
        mace_ff.params,
    )


@pytest.fixture(scope="session")
def polar_num_channels():
    """Native canonical-latent channel width `C` for a backbone.

    MACE/ViSNet expose ``num_channels``, eSEN uses ``sphere_channels``, and
    NequIP's ``{C}x0e + {C}x1o`` latent is capped by the (non-accumulating) ``1o``
    multiplicity of its ``target_irreps`` (the scalar channels accumulate over
    layers, so ``1o`` is the binding count).
    """

    def _factory(backbone_type, backbone_config) -> int:
        name = backbone_type.__name__
        if name in ("Mace", "Visnet"):
            return backbone_config.num_channels
        if name == "Esen":
            return backbone_config.sphere_channels
        if name == "Nequip":
            return e3nn.Irreps(backbone_config.target_irreps).count(e3nn.Irrep("1o"))
        raise ValueError(f"Cannot derive polar num_channels for backbone {name!r}")

    return _factory


@pytest.fixture(scope="session")
def make_polar_config():
    """Standard polar step config used across the electrostatics tests."""

    def _factory(num_channels: int, **overrides) -> PolarConfig:
        return PolarConfig(**{
            "num_channels": num_channels,
            "source_gto_widths": [1.5],
            "field_gto_widths": [1.5, 3.0],
            "field_feature_norms": [20.0, 20.0, 0.5, 0.5],
            **overrides,
        })

    return _factory


@pytest.fixture(scope="session")
def build_polar_model(polar_num_channels, make_polar_config):
    """Assemble a polar model as a `SequentialMLIPNetwork`: backbone -> Polar.

    The backbone projects its final latent to `{C}x0e + {C}x1o` via
    `latent_projection`, and the `Polar` step consumes that `latent`. `num_channels`
    (`C`) defaults to each backbone's native width (see `polar_num_channels`).
    Extra keyword arguments override polar step hyperparameters.
    """

    def _factory(
        backbone_type,
        backbone_config,
        dataset_info,
        num_channels: int | None = None,
        **polar_overrides,
    ) -> SequentialMLIPNetwork:
        if num_channels is None:
            num_channels = polar_num_channels(backbone_type, backbone_config)
        polar_config = make_polar_config(num_channels=num_channels, **polar_overrides)
        backbone_config = backbone_config.model_copy(
            update={"latent_projection": f"{num_channels}x0e + {num_channels}x1o"}
        )
        return SequentialMLIPNetwork(
            config=SequentialMLIPNetworkConfig(
                subconfig=[backbone_config, polar_config]
            ),
            dataset_info=dataset_info,
            model_types=(backbone_type, Polar),
        )

    return _factory


@pytest.fixture(scope="session")
def two_atom_lr_graph():
    """A two-atom H2 graph with long-range edges."""

    def _factory(separation: float = 2.0, long_range_cutoff: float = 10.0) -> Graph:
        atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [separation, 0.0, 0.0]])
        return Graph.from_chemical_system(
            ChemicalSystem.from_ase_atoms(atoms),
            graph_cutoff_angstrom=3.0,
            long_range_cutoff_angstrom=long_range_cutoff,
        )

    return _factory


@pytest.fixture(scope="session")
def polar_force_field(mace_config, dataset_info, build_polar_model):
    """A small chained `[Mace, Polar]` force field with long-range edges enabled.

    One MACE layer and one field-update cycle keep compilation cheap for the tests
    that only need some chained model, so share it rather than building another.
    """
    lr_dataset_info = dataset_info.model_copy(
        update={"long_range_cutoff_angstrom": 5.0}
    )
    backbone_config = mace_config.model_copy(update={"num_layers": 1})
    return ForceField.from_mlip_network(
        build_polar_model(Mace, backbone_config, lr_dataset_info, num_layers=1),
        Properties(energy=True, forces=True),
        seed=0,
    )


@pytest.fixture(scope="session")
def visnet_force_field(visnet_config, dataset_info):
    visnet_model = Visnet(visnet_config, dataset_info)
    visnet_ff = ForceField.from_mlip_network(
        visnet_model,
        seed=42,
        required_properties=Properties(stress=True),
    )
    return ForceField(
        visnet_ff.predictor,
        standardize_parameters(visnet_ff.params),
    )


@pytest.fixture(scope="session")
def legacy_visnet_force_field(visnet_config, dataset_info):
    legacy_config = visnet_config.model_copy(update={"use_legacy_visnet": True})
    visnet_model = Visnet(legacy_config, dataset_info)
    visnet_ff = ForceField.from_mlip_network(
        visnet_model,
        seed=42,
        required_properties=Properties(stress=True),
    )
    return ForceField(
        visnet_ff.predictor,
        standardize_parameters(visnet_ff.params),
    )


@pytest.fixture(scope="session")
def partial_charges_visnet_force_field(visnet_config, dataset_info):
    partial_charges_config = visnet_config.model_copy(
        update={"predict_partial_charges": True}
    )
    visnet_model = Visnet(partial_charges_config, dataset_info)
    visnet_ff = ForceField.from_mlip_network(
        visnet_model,
        seed=42,
        required_properties=Properties(stress=True, partial_charges=True),
    )
    return ForceField(
        visnet_ff.predictor,
        visnet_ff.params,
    )


@pytest.fixture(scope="session")
def lri_visnet_force_field(visnet_config, dataset_info):
    lri_config = visnet_config.model_copy(
        update={"use_coulomb_term": True, "predict_partial_charges": True}
    )
    lri_dataset_info = dataset_info.model_copy(
        update={"long_range_cutoff_angstrom": 5.0}
    )
    visnet_model = Visnet(lri_config, lri_dataset_info)
    visnet_ff = ForceField.from_mlip_network(
        visnet_model,
        seed=42,
        required_properties=Properties(stress=True, partial_charges=True),
    )
    return ForceField(
        visnet_ff.predictor,
        visnet_ff.params,
    )


@pytest.fixture(scope="session")
def total_charge_embedding_visnet_force_field(visnet_config, dataset_info):
    total_charge_embedding_config = visnet_config.model_copy(
        update={"use_total_charge_embedding": True}
    )
    visnet_model = Visnet(total_charge_embedding_config, dataset_info)
    visnet_ff = ForceField.from_mlip_network(
        visnet_model,
        seed=42,
        required_properties=Properties(stress=True),
    )
    return ForceField(
        visnet_ff.predictor,
        standardize_parameters(visnet_ff.params),
    )


@pytest.fixture(scope="session")
def nequip_force_field(nequip_config, dataset_info):
    nequip_model = Nequip(nequip_config, dataset_info)
    nequip_ff = ForceField.from_mlip_network(
        nequip_model,
        seed=42,
        required_properties=Properties(stress=True),
    )
    return ForceField(
        nequip_ff.predictor,
        standardize_parameters(nequip_ff.params),
    )


@pytest.fixture(scope="session")
def multi_head_nequip_force_field(nequip_config, multi_head_dataset_info):
    multi_head_config = nequip_config.model_copy(update={"num_readout_heads": 2})
    nequip_model = Nequip(multi_head_config, multi_head_dataset_info)
    nequip_ff = ForceField.from_mlip_network(
        nequip_model,
        seed=42,
        required_properties=Properties(stress=True),
        inference_context=InferenceContext(
            dataset_name=multi_head_dataset_info.dataset_name[0]
        ),
    )
    return ForceField(
        nequip_ff.predictor,
        standardize_parameters(nequip_ff.params),
        inference_context=nequip_ff.inference_context,
    )


@pytest.fixture(scope="session")
def partial_charges_nequip_force_field(nequip_config, dataset_info):
    partial_charges_config = nequip_config.model_copy(
        update={"predict_partial_charges": True}
    )
    nequip_model = Nequip(partial_charges_config, dataset_info)
    nequip_ff = ForceField.from_mlip_network(
        nequip_model,
        seed=42,
        required_properties=Properties(stress=True, partial_charges=True),
    )
    return ForceField(
        nequip_ff.predictor,
        nequip_ff.params,
    )


@pytest.fixture(scope="session")
def lri_nequip_force_field(nequip_config, dataset_info):
    lri_config = nequip_config.model_copy(
        update={"use_coulomb_term": True, "predict_partial_charges": True}
    )
    lri_dataset_info = dataset_info.model_copy(
        update={"long_range_cutoff_angstrom": 5.0}
    )
    nequip_model = Nequip(lri_config, lri_dataset_info)
    nequip_ff = ForceField.from_mlip_network(
        nequip_model,
        seed=42,
        required_properties=Properties(stress=True, partial_charges=True),
    )
    return ForceField(
        nequip_ff.predictor,
        nequip_ff.params,
    )


@pytest.fixture(scope="session")
def esen_force_field(esen_config, dataset_info):
    esen_model = Esen(esen_config, dataset_info)
    esen_ff = ForceField.from_mlip_network(
        esen_model,
        seed=42,
        required_properties=Properties(stress=True),
    )
    return ForceField(
        esen_ff.predictor,
        standardize_parameters(esen_ff.params),
    )


@pytest.fixture(scope="session")
def partial_charges_esen_force_field(esen_config, dataset_info):
    partial_charges_config = esen_config.model_copy(
        update={"predict_partial_charges": True}
    )
    esen_model = Esen(partial_charges_config, dataset_info)
    esen_ff = ForceField.from_mlip_network(
        esen_model,
        seed=42,
        required_properties=Properties(stress=True, partial_charges=True),
    )
    return ForceField(esen_ff.predictor, esen_ff.params)


@pytest.fixture(scope="session")
def lri_esen_force_field(esen_config, dataset_info):
    lri_config = esen_config.model_copy(
        update={"use_coulomb_term": True, "predict_partial_charges": True}
    )
    lri_dataset_info = dataset_info.model_copy(
        update={"long_range_cutoff_angstrom": 5.0}
    )
    esen_model = Esen(lri_config, lri_dataset_info)
    esen_ff = ForceField.from_mlip_network(
        esen_model,
        seed=42,
        required_properties=Properties(stress=True, partial_charges=True),
    )
    return ForceField(
        esen_ff.predictor,
        esen_ff.params,
    )


@pytest.fixture(scope="session")
def mace_force_field_v1(mace_config, dataset_info):
    mace_kwargs = mace_config.model_dump(mode="json")
    num_bessel = mace_kwargs.pop("num_rbf")
    mace_kwargs.pop("radial_mlp_hidden")
    mace_kwargs.pop("radial_mlp_activation")
    symmetric_contraction_backend = mace_kwargs.pop("symmetric_contraction_backend")
    symmetric_basis = symmetric_contraction_backend == "e3nn_symmetric"
    mace_config_v1 = models_v1.Mace.Config(
        **mace_kwargs,
        num_bessel=num_bessel,
        symmetric_tensor_product_basis=symmetric_basis,
    )
    mace_model = models_v1.Mace(mace_config_v1, dataset_info)
    mace_predictor = models_v1.ForceFieldPredictorV1(
        required_properties=Properties(stress=True),
        mlip_network=mace_model,
    )
    params = mace_predictor.init(KEY, get_dummy_graph())
    params = standardize_parameters(params)
    return ForceField(mace_predictor, params)


@pytest.fixture(scope="session")
def visnet_force_field_v1(visnet_config, dataset_info):
    visnet_config_v1 = models_v1.Visnet.Config(**visnet_config.model_dump(mode="json"))
    visnet_model = models_v1.Visnet(visnet_config_v1, dataset_info)
    visnet_predictor = models_v1.ForceFieldPredictorV1(
        required_properties=Properties(stress=True),
        mlip_network=visnet_model,
    )
    params = visnet_predictor.init(KEY, get_dummy_graph())
    params = standardize_parameters(params)
    return ForceField(visnet_predictor, params)


@pytest.fixture(scope="session")
def nequip_force_field_v1(nequip_config, dataset_info):
    nequip_kwargs = nequip_config.model_dump(mode="json")
    num_bessel = nequip_kwargs.pop("num_rbf")
    mlp_hidden = nequip_kwargs.pop("radial_mlp_hidden")
    nequip_kwargs["node_irreps"] = nequip_kwargs.pop("target_irreps")
    nequip_kwargs["radial_net_nonlinearity"] = nequip_kwargs.pop(
        "radial_mlp_activation"
    )
    nequip_kwargs["radial_net_n_hidden"] = mlp_hidden[0]
    nequip_kwargs["radial_net_n_layers"] = len(mlp_hidden)
    nequip_kwargs["scalar_mlp_std"] = nequip_kwargs.pop("radial_mlp_variance_scale")
    nequip_config_v1 = models_v1.Nequip.Config(**nequip_kwargs, num_bessel=num_bessel)
    nequip_model = models_v1.Nequip(nequip_config_v1, dataset_info)
    nequip_predictor = models_v1.ForceFieldPredictorV1(
        required_properties=Properties(stress=True),
        mlip_network=nequip_model,
    )
    params = nequip_predictor.init(KEY, get_dummy_graph())
    params = standardize_parameters(params)
    return ForceField(nequip_predictor, params)


class QuadraticMLIP(MLIPNetwork):
    """A simple energy model with quadratic interaction potentials.

    Should be reused to isolate tests on `ForceFieldPredictor` variants
    from our larger `MLIPNetwork` architectures.

    Its simple form also allows for numerical checks, e.g. on Hessian predictions.
    """

    class Config(MLIPNetworkConfig):
        stiffness: list[float]
        length: list[float]
        predict_partial_charges: bool = False
        use_total_charge_embedding: bool = False

    config: Config
    dataset_info: DatasetInfo

    @property
    def available_properties(self) -> Properties:
        return Properties(
            energy=True,
            forces=True,
            stress=True,
            hessian=True,
            partial_charges=self.config.predict_partial_charges,
        )

    def setup(self):
        self.stiffness_scaling = self.param(
            "stiffness_scaling", nn.initializers.ones, (len(self.config.stiffness),)
        )
        if self.config.predict_partial_charges:
            self.charge_scaling = self.param(
                "charge_scaling",
                nn.initializers.normal(stddev=1.0),
                (len(self.config.stiffness),),
            )

    @nn.compact
    def __call__(self, graph: Graph) -> Graph:
        graph = SpeciesAssignmentBlock(self.dataset_info)(graph)
        species = graph.nodes.features["species"]
        node_features = self._compute_node_energies(
            graph.edge_vectors(),
            species,
            graph.senders,
            graph.receivers,
        )
        node_features = {"energy": node_features * graph.node_mask()}
        if self.config.predict_partial_charges:
            node_features["partial_charges"] = (
                self.charge_scaling[species] * graph.node_mask()
            )
        graph = graph.replace_nodes(features=node_features)
        if self.config.predict_partial_charges:
            graph = graph.update_global_features(
                non_corrected_charge=graph.aggregate_per_graph(
                    graph.nodes.features["partial_charges"]
                )
            )
            graph = ChargeEquilibrationBlock()(graph)
        return graph

    def _compute_node_energies(self, vectors, species, senders, receivers):
        stiffness = jnp.array(self.config.stiffness) * self.stiffness_scaling
        length = jnp.array(self.config.length)
        specie = species[senders]
        rij = jnp.sqrt(jnp.sum(vectors * vectors, axis=-1) + 1e-8)
        spring_terms = 0.5 * stiffness[specie] * (rij - length[specie]) ** 2
        node_energies = jnp.zeros(species.shape[0])
        node_energies = node_energies.at[receivers].add(spring_terms)
        return node_energies


@pytest.fixture(scope="session")
def quadratic_mlip(dataset_info) -> MLIPNetwork:
    num_species = len(dataset_info.allowed_atomic_numbers)
    cfg = QuadraticMLIP.Config(
        # Note that stiffness values significantly larger than 0.003 will cause rapid
        # implosion of the system during simulation, and hence lead to issues with
        # neighbor list reallocation.
        stiffness=[0.003] * num_species,
        length=[0.87] * num_species,
    )
    return QuadraticMLIP(cfg, dataset_info)


@pytest.fixture(scope="session")
def quadratic_force_field(quadratic_mlip) -> ForceField:
    required_properties = Properties(stress=True)
    return ForceField.from_mlip_network(quadratic_mlip, required_properties)


@pytest.fixture(scope="session")
def lri_quadratic_mlip(dataset_info) -> MLIPNetwork:
    num_species = len(dataset_info.allowed_atomic_numbers)
    cfg = QuadraticMLIP.Config(
        stiffness=[0.003] * num_species,
        length=[0.87] * num_species,
        use_coulomb_term=True,
        predict_partial_charges=True,
    )
    lri_dataset_info = dataset_info.model_copy(
        update={"long_range_cutoff_angstrom": 5.0}
    )
    return QuadraticMLIP(cfg, lri_dataset_info)


@pytest.fixture(scope="session")
def lri_quadratic_force_field(lri_quadratic_mlip) -> ForceField:
    """A `quadratic_force_field` extended with long-range (Coulomb) interactions.

    Cheaper substitute for `lri_mace_force_field` in tests that only need to
    exercise the long-range interaction machinery (e.g. simulation tests).
    """
    required_properties = Properties(stress=True, partial_charges=True)
    return ForceField.from_mlip_network(lri_quadratic_mlip, required_properties)


@pytest.fixture(scope="session")
def quadratic_hessian_force_field(quadratic_mlip):
    """`ForceField` using `ConservativePredictor` for (energy, forces, stress)."""
    force_field = ForceField.from_mlip_network(
        quadratic_mlip,
        Properties(energy=True, forces=True, stress=False, hessian=True),
        seed=2,
    )
    return force_field


@pytest.fixture(scope="session")
def pad_graph() -> Callable[[Graph, int, int, int], Graph]:
    """A fixture to pad a single graph with dummy graphs."""

    def pad(
        graph: Graph,
        n_graph: int,
        max_n_node: int,
        max_n_edge: int,
    ) -> Graph:

        def pad_feature(n_tot: int, x: jax.Array | None):
            if x is None:
                return None
            pad_shape = (n_tot - x.shape[0], *x.shape[1:])
            zeros = jnp.zeros_like(x, shape=pad_shape)
            return jnp.concat([x, zeros], axis=0)

        n_graph_in = graph.num_graphs

        n_node_in = jnp.sum(graph.n_node)
        n_edge_in = jnp.sum(graph.n_edge)

        # first dummy node repeated on senders and receivers
        dummy_node = jnp.full(max_n_node - n_node_in, n_node_in)
        # first dummy graph has all padding nodes and edges
        dummy_n_node = (max_n_node - n_node_in)[None]
        dummy_n_edge = (max_n_edge - n_edge_in)[None]

        dummies_empty = jnp.full(n_graph - n_graph_in - 1, 0)

        return Graph(
            nodes=jax.tree.map(partial(pad_feature, max_n_node), graph.nodes),
            edges=jax.tree.map(partial(pad_feature, max_n_edge), graph.edges),
            globals=jax.tree.map(partial(pad_feature, n_graph), graph.globals),
            n_node=jnp.concat([graph.n_node, dummy_n_node, dummies_empty]),
            n_edge=jnp.concat([graph.n_edge, dummy_n_edge, dummies_empty]),
            senders=jnp.concat([graph.senders, dummy_node]),
            receivers=jnp.concat([graph.receivers, dummy_node]),
            ordering=graph.ordering,
        )

    return pad


@pytest.fixture(scope="session")
def mm_layout_mapping() -> dict[str, str]:
    """Reader mapping from the mlmm-enzymology HDF5 layout to external charges."""
    return {"external_charges": "mm_charges", "external_charge_positions": "mm_coords"}


@pytest.fixture
def write_mm_layout_hdf5(setup_system):
    """Write structures in the mlmm-enzymology training layout (PR #185).

    Each structure is the DMSO molecule of `setup_system` with its own MM
    environment: `mm_charges` [M] and `mm_coords` [M, 3] datasets, plus the
    datasets mlip does not read (`mm_forces`, `dipole_moment_vector`,
    `quadrupole_moment`, `pbc`) and no `charge` attribute, as in that layout.
    The MM atoms sit on a 6 Angstrom shell around the molecule.
    """
    atoms = setup_system[0]

    def _write(filepath, mm_charges_per_structure):
        rng = np.random.default_rng(0)
        centre = atoms.positions.mean(axis=0)
        with h5py.File(filepath, "w") as h5file:
            for index, mm_charges in enumerate(mm_charges_per_structure):
                num_mm = len(mm_charges)
                directions = rng.normal(size=(num_mm, 3))
                directions /= np.linalg.norm(directions, axis=1, keepdims=True)
                group = h5file.create_group(f"structure_{index}")
                group.create_dataset("elements", data=atoms.numbers)
                group.create_dataset("positions", data=atoms.positions)
                group.create_dataset("forces", data=np.zeros((len(atoms), 3)))
                group.attrs["energy"] = -1.0
                group.create_dataset(
                    "mm_charges", data=np.asarray(mm_charges, dtype=float)
                )
                group.create_dataset("mm_coords", data=centre + 6.0 * directions)
                group.create_dataset("mm_forces", data=np.zeros((num_mm, 3)))
                group.create_dataset("dipole_moment_vector", data=np.zeros(3))
                group.create_dataset("quadrupole_moment", data=np.zeros((3, 3)))
                group.create_dataset("pbc", data=np.zeros(3, dtype=np.float32))
        return filepath

    return _write
