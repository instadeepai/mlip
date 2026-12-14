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
import jax
import jax.numpy as jnp
import pytest

from mlip.data.chemical_system import ChemicalSystem
from mlip.graph import Graph
from mlip.models.esen.network import Esen
from mlip.models.mace.network import Mace
from mlip.models.nequip.network import Nequip
from mlip.models.visnet.network import Visnet


def _lr_graph(atoms, dataset_info):
    cs = ChemicalSystem.from_ase_atoms(atoms)
    graph = Graph.from_chemical_system(
        cs, dataset_info.graph_cutoff_angstrom, long_range_cutoff_angstrom=5.0
    )
    return graph.replace_globals(
        charge=jnp.array([0.0]), spin_multiplicity=jnp.array([1])
    )


def test_polar_forward_runs(build_polar_model, mace_config, dataset_info, setup_system):
    atoms, _ = setup_system
    graph = _lr_graph(atoms, dataset_info)
    model = build_polar_model(Mace, mace_config, dataset_info)
    params = model.init(jax.random.PRNGKey(0), graph)
    out = model.apply(params, graph)
    c = mace_config.num_channels
    assert out.nodes.features["latent"].irreps == e3nn.Irreps(f"{c}x0e + {c}x1o")
    assert "electrostatic_source" in out.nodes.features
    assert "energy" in out.nodes.features
    assert jnp.all(jnp.isfinite(out.nodes.features["energy"]))


def test_nequip_polar_forward_runs(
    build_polar_model, nequip_config, dataset_info, setup_system
):
    atoms, _ = setup_system
    graph = _lr_graph(atoms, dataset_info)
    model = build_polar_model(Nequip, nequip_config, dataset_info)
    params = model.init(jax.random.PRNGKey(0), graph)
    out = model.apply(params, graph)
    assert "electrostatic_source" in out.nodes.features
    assert "fukui_coefficients" in out.nodes.features
    assert out.nodes.features["latent"].irreps.count(e3nn.Irrep("0e")) == (
        out.nodes.features["latent"].irreps.count(e3nn.Irrep("1o"))
    )


def test_visnet_polar_forward_runs(
    build_polar_model, polar_num_channels, visnet_config, dataset_info, setup_system
):
    atoms, _ = setup_system
    graph = _lr_graph(atoms, dataset_info)
    model = build_polar_model(Visnet, visnet_config, dataset_info)
    params = model.init(jax.random.PRNGKey(0), graph)
    out = model.apply(params, graph)
    assert "electrostatic_source" in out.nodes.features
    assert "fukui_coefficients" in out.nodes.features
    c = polar_num_channels(Visnet, visnet_config)
    assert out.nodes.features["latent"].irreps == e3nn.Irreps(f"{c}x0e + {c}x1o")


def test_esen_polar_forward_runs(
    build_polar_model, polar_num_channels, esen_config, dataset_info, setup_system
):
    atoms, _ = setup_system
    graph = _lr_graph(atoms, dataset_info)
    model = build_polar_model(Esen, esen_config, dataset_info)
    params = model.init(jax.random.PRNGKey(0), graph)
    out = model.apply(params, graph)
    assert "electrostatic_source" in out.nodes.features
    assert "fukui_coefficients" in out.nodes.features
    c = polar_num_channels(Esen, esen_config)
    assert out.nodes.features["latent"].irreps == e3nn.Irreps(f"{c}x0e + {c}x1o")


# MACE is left out: with `latent_projection` set, its last layer keeps the full node
# irreps (and a wider gate) rather than collapsing to scalars, so the chained
# backbone is not the plain one plus a projection.
@pytest.mark.parametrize(
    "backbone_type, config_fixture",
    [
        (Nequip, "nequip_config"),
        (Visnet, "visnet_config"),
        (Esen, "esen_config"),
    ],
)
def test_polar_tail_does_not_change_backbone_energies(
    build_polar_model,
    backbone_type,
    config_fixture,
    dataset_info,
    setup_system,
    request,
):
    """Chaining a polar tail must leave the backbone's per-node energies untouched.

    The chain's backbone carries a `latent_projection` that the plain backbone
    lacks, so the plain backbone, given the chain's backbone parameters minus the
    projection's, must reproduce the chain's per-node energies. This fails if the
    projection, or anything the tail adds, feeds into the energy readout.
    """
    backbone_config = request.getfixturevalue(config_fixture)
    assert backbone_config.latent_projection is None
    atoms, _ = setup_system
    graph = _lr_graph(atoms, dataset_info)

    chained = build_polar_model(backbone_type, backbone_config, dataset_info)
    params = chained.init(jax.random.PRNGKey(0), graph)
    chained_energies = chained.apply(params, graph).nodes.features["energy"]

    # NequIP builds the projection inline (`LatentProjectionBlock_0`); the other
    # backbones assign it to `self.latent_projection` in `setup`.
    backbone_params = params["params"]["networks_0"]
    plain_params = {
        name: value
        for name, value in backbone_params.items()
        if name != "latent_projection" and not name.startswith("LatentProjectionBlock")
    }
    assert len(plain_params) == len(backbone_params) - 1
    plain = backbone_type(config=backbone_config, dataset_info=dataset_info)
    plain_energies = plain.apply({"params": plain_params}, graph).nodes.features[
        "energy"
    ]

    assert jnp.allclose(chained_energies, plain_energies, atol=1e-6)
