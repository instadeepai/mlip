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

"""Covers every branch of `LatentProjectionBlock.__call__`.

The block dispatches on the kind of each source feature, and each branch is
reached by at least one backbone: MACE and NequIP pass an `IrrepsArray`, while
ViSNet and eSEN pass raw `jax.Array` scalars and vectors.
"""

import e3nn_jax as e3nn
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mlip.models.blocks import LatentProjectionBlock

TARGET_IRREPS = "4x0e + 4x1o"


def _project(graph, **kwargs):
    block = LatentProjectionBlock(target_irreps=TARGET_IRREPS, layout="E3NN", **kwargs)
    params = block.init(jax.random.key(0), graph)
    return block.apply(params, graph).nodes.features["latent"]


def test_projects_an_irreps_array_source(setup_system):
    """The `IrrepsArray` branch -- how MACE and NequIP feed the block."""
    _, graph = setup_system
    num_nodes = graph.nodes.positions.shape[0]
    source = e3nn.normal("2x0e + 2x1o", jax.random.key(1), (num_nodes,))
    graph = graph.update_node_features(latent=source)

    latent = _project(graph, source_irreps=source.irreps)

    assert isinstance(latent, e3nn.IrrepsArray)
    assert latent.irreps == e3nn.Irreps(TARGET_IRREPS)
    assert latent.array.shape == (num_nodes, e3nn.Irreps(TARGET_IRREPS).dim)


def test_projects_raw_scalar_and_vector_sources(setup_system):
    """The `"0e"` and `"1o"` branches -- how ViSNet and eSEN feed the block."""
    _, graph = setup_system
    num_nodes = graph.nodes.positions.shape[0]
    num_channels = 3
    graph = graph.update_node_features(
        latent_scalars=jnp.ones((num_nodes, num_channels)),
        latent_vectors=jnp.ones((num_nodes, 3, num_channels)),
    )

    latent = _project(
        graph,
        source_irreps=("0e", "1o"),
        source_feature_name=("latent_scalars", "latent_vectors"),
    )

    assert latent.irreps == e3nn.Irreps(TARGET_IRREPS)
    assert latent.array.shape == (num_nodes, e3nn.Irreps(TARGET_IRREPS).dim)


def test_raw_vector_source_is_equivariant(setup_system):
    """`"1o"` must read its components as `(x, y, z)`, matching `e3nn_jax`.

    Guards the component ordering directly: a permutation here would leave shapes
    and finiteness intact while silently breaking rotation equivariance of every
    downstream electrostatic quantity.
    """
    _, graph = setup_system
    num_nodes = graph.nodes.positions.shape[0]
    num_channels = 2

    rotation = np.asarray(e3nn.rand_matrix(jax.random.key(2), ()))
    vectors = np.asarray(
        jax.random.normal(jax.random.key(3), (num_nodes, 3, num_channels))
    )
    rotated_vectors = np.einsum("ij,njc->nic", rotation, vectors)

    def project(vecs):
        featured = graph.update_node_features(
            latent_scalars=jnp.zeros((num_nodes, num_channels)),
            latent_vectors=jnp.asarray(vecs),
        )
        return _project(
            featured,
            source_irreps=("0e", "1o"),
            source_feature_name=("latent_scalars", "latent_vectors"),
        )

    latent = project(vectors)
    latent_from_rotated = project(rotated_vectors)

    # Rotating the input must equal rotating the output through the irreps' own
    # Wigner-D, which is the definition of the block being equivariant.
    expected = latent.transform_by_matrix(jnp.asarray(rotation))

    np.testing.assert_allclose(
        np.asarray(latent_from_rotated.array),
        np.asarray(expected.array),
        rtol=1e-4,
        atol=1e-5,
    )


def test_unsupported_source_kind_raises(setup_system):
    """The fallback branch: a raw array with an irreps flag it cannot interpret."""
    _, graph = setup_system
    num_nodes = graph.nodes.positions.shape[0]
    graph = graph.update_node_features(latent=jnp.ones((num_nodes, 3, 2)))

    with pytest.raises(ValueError, match="Cannot project"):
        _project(graph, source_irreps="2e")
