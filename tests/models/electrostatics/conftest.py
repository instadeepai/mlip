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

"""Shared electrostatics test fixtures, scoped to this test folder."""

import math

import e3nn_jax as e3nn
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.integrate as si
import scipy.special as sp

from mlip.graph import Graph
from mlip.models.electrostatics.configs import PolarConfig
from mlip.models.electrostatics.electrostatic_utils import EPSILON_0
from mlip.models.electrostatics.gaussian_type_orbitals import GaussianTypeOrbitals
from mlip.models.electrostatics.polar import Polar


@pytest.fixture
def polar_tail_graph_and_network(two_atom_lr_graph, dataset_info):
    """A standalone `Polar` tail and an input graph carrying a random `latent`.

    For tests of the tail itself: the `latent` a backbone would project is drawn
    from a fixed seed instead, so no backbone is built or compiled. Keyword
    arguments override the `PolarConfig` fields.
    """

    def _factory(**config_overrides) -> tuple[Graph, Polar]:
        num_channels = 8
        graph = two_atom_lr_graph().replace_globals(
            charge=jnp.array([0.0]), spin_multiplicity=jnp.array([1])
        )
        n = graph.nodes.positions.shape[0]
        latent = e3nn.normal(
            e3nn.Irreps(f"{num_channels}x0e + {num_channels}x1o"),
            jax.random.PRNGKey(0),
            (n,),
        )
        graph = graph.update_node_features(
            latent=latent, species=jnp.zeros((n,), dtype=jnp.int32)
        )
        config = PolarConfig(**{
            "num_channels": num_channels,
            "source_gto_widths": [1.5],
            "field_gto_widths": [1.5, 3.0],
            "field_feature_norms": [20.0, 20.0, 0.5, 0.5],
            "non_local_energy_mlp_hidden_dims": (16, 16),
            **config_overrides,
        })
        return graph, Polar(config=config, dataset_info=dataset_info)

    return _factory


@pytest.fixture
def density_gto():
    """Single-width density GTO basis (`multipoles` scheme)."""

    def _factory(source_gto_width: float = 1.5) -> GaussianTypeOrbitals:
        return GaussianTypeOrbitals(
            sigmas=[source_gto_width], max_l=1, normalization_scheme="multipoles"
        )

    return _factory


@pytest.fixture
def receiver_gto():
    """Multi-width receiver/projection GTO basis (`receiver` scheme)."""

    def _factory(sigmas=(1.0, 2.0)) -> GaussianTypeOrbitals:
        return GaussianTypeOrbitals(
            sigmas=list(sigmas), max_l=1, normalization_scheme="receiver"
        )

    return _factory


@pytest.fixture
def add_electrostatic_source():
    """Attach a single `electrostatic_source` (`2x0e + 2x1o`) to a graph.

    `up` / `down` are per-spin `[n, 4]` arrays in `1x0e + 1x1o` order.
    When `add_energy` is set, also attaches a zero `energy` node feature so
    the standard energy head contributes nothing.
    """

    def _factory(graph, up, down, add_energy: bool = False) -> Graph:
        # Stack the two spin channels on a leading axis (0 = up, 1 = down) and
        # fold it into the multiplicity to build the spin-outer `2x0e + 2x1o`
        # source.
        per_spin = jnp.stack([jnp.asarray(up), jnp.asarray(down)], axis=1)  # [n, 2, 4]
        source = e3nn.IrrepsArray("1x0e + 1x1o", per_spin).axis_to_mul()  # 2x0e+2x1o
        updates = {
            "electrostatic_source": source,
        }
        if add_energy:
            updates["energy"] = jnp.zeros(graph.nodes.positions.shape[0])
        return graph.update_node_features(**updates)

    return _factory


@pytest.fixture
def cl_sigma():
    """Reference closed form for the GTO coefficient `C_l` (== 1 / denominator)."""

    def _factory(degree: int, sigma: float, scheme: str) -> float:
        if scheme == "multipoles":
            inverse = (
                math.sqrt(4 * math.pi / (2 * degree + 1))
                * 2 ** ((2 * degree + 1) / 2)
                * math.gamma((2 * degree + 3) / 2)
                * sigma ** (2 * degree + 3)
            )
        elif scheme == "receiver":
            inverse = (
                2 ** ((degree + 1) / 2)
                * math.gamma((degree + 3) / 2)
                * sigma ** (degree + 3)
            )
        else:
            raise ValueError(scheme)
        return 1.0 / inverse

    return _factory


@pytest.fixture
def numpy_copy_displacements():
    """The four offset-monopole copy displacements: centre, x, y, z. Shape [4, 3]."""

    def _factory(offset: float) -> np.ndarray:
        return np.array(
            [[0, 0, 0], [offset, 0, 0], [0, offset, 0], [0, 0, offset]], dtype=float
        )

    return _factory


@pytest.fixture
def numpy_copy_charges():
    """Reference offset-monopole copy charges `[n, 4]` = `[centre, x, y, z]`.

    `p` is `[n, 4]` in e3nn_jax `1o` order `[q, p_x, p_y, p_z]` (Cartesian).
    """

    def _factory(p, offset: float) -> np.ndarray:
        p = np.asarray(p)
        ch = np.zeros((p.shape[0], 4))
        ch[:, 1] = p[:, 1] / offset  # p_x -> x-copy
        ch[:, 2] = p[:, 2] / offset  # p_y -> y-copy
        ch[:, 3] = p[:, 3] / offset  # p_z -> z-copy
        ch[:, 0] = p[:, 0] - (ch[:, 1] + ch[:, 2] + ch[:, 3])
        return ch

    return _factory


@pytest.fixture
def reference_self_energy_constants(cl_sigma):
    """Independent scipy port of the reference GTO self-energy overlap constants."""

    def _factory(sigma: float, max_l: int = 1) -> np.ndarray:
        field_constant = 1.0 / EPSILON_0
        out = []
        for ll in range(max_l + 1):
            grid = np.linspace(1e-4, 10.0 * sigma, 10000)
            gammas = sp.gammainc((2 * ll + 3) / 2, 0.5 * grid**2 / sigma**2) * sp.gamma(
                (2 * ll + 3) / 2
            )
            f1 = 2 ** (ll + 0.5) * sigma ** (2 * ll + 3) * gammas * grid ** (-(ll + 1))
            f2 = sigma**2 * grid**ll * np.exp(-0.5 * grid**2 / sigma**2)
            integrand = grid ** (ll + 2) * np.exp(-0.5 * grid**2 / sigma**2) * (f1 + f2)
            value = si.trapezoid(integrand, grid)
            cl = cl_sigma(ll, sigma, "multipoles")
            out.append(cl * cl * field_constant / (2 * ll + 1) * value)
        return np.array(out)

    return _factory
