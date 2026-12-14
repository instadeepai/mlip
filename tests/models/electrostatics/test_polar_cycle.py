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

from mlip.models.electrostatics.configs import PolarConfig


def test_field_feature_norms_wrong_length_raises():
    with pytest.raises(ValueError):
        PolarConfig(
            source_gto_widths=[1.5],
            field_gto_widths=[1.5, 3.0],
            field_feature_norms=[20.0, 20.0, 0.5],  # length 3 != 2 * 2
        )


def test_cycle_runs_and_equilibrates_source(polar_tail_graph_and_network):
    graph, network = polar_tail_graph_and_network()
    params = network.init(jax.random.PRNGKey(3), graph)
    out = network.apply(params, graph)
    assert "electrostatic_source" in out.nodes.features
    assert "fukui_coefficients" in out.nodes.features
    src = out.nodes.features["electrostatic_source"]
    assert src.irreps == e3nn.Irreps("2x0e + 2x1o")
    assert jnp.all(jnp.isfinite(src.array))


def test_cycle_adds_non_local_energy_when_enabled(polar_tail_graph_and_network):
    graph, network = polar_tail_graph_and_network(add_non_local_energy=True)
    params = network.init(jax.random.PRNGKey(3), graph)
    out = network.apply(params, graph)
    energy = out.globals.features["non_local_energy"]
    assert energy.shape == (graph.num_graphs,)
    assert jnp.all(jnp.isfinite(energy))


def test_cycle_omits_non_local_energy_when_disabled(polar_tail_graph_and_network):
    graph, network = polar_tail_graph_and_network(add_non_local_energy=False)
    params = network.init(jax.random.PRNGKey(3), graph)
    out = network.apply(params, graph)
    assert "non_local_energy" not in out.globals.features


def test_non_local_energy_folds_into_the_electrostatic_energy(
    polar_tail_graph_and_network,
):
    """The learned non-local term is non-zero and adds to the Hartree energy.

    Both networks are initialised with the same key, and Flax derives each
    sub-module's parameters from its own path, so the parameters they share are
    identical and the electrostatic energies differ by exactly the non-local term.
    """

    def _globals(add_non_local_energy):
        graph, network = polar_tail_graph_and_network(
            add_non_local_energy=add_non_local_energy
        )
        params = network.init(jax.random.PRNGKey(0), graph)
        return network.apply(params, graph).globals.features

    with_term = _globals(True)
    without_term = _globals(False)

    non_local = with_term["non_local_energy"]
    assert not jnp.allclose(non_local, 0.0)
    assert jnp.allclose(
        with_term["electrostatic_energy"] - without_term["electrostatic_energy"],
        non_local,
    )
