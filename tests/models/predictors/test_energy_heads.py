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

from unittest.mock import MagicMock

import jax.numpy as jnp

from mlip.models.config import MLIPNetworkConfig
from mlip.models.force_field import ForceField
from mlip.models.mace.config import MaceConfig
from mlip.models.predictors.energy_heads import (
    coulomb_energy_computation_head,
    standard_energy_computation_head,
)

# The Coulomb electrostatic energy-head test lives in
# tests/models/electrostatics/test_electrostatic_energy_heads.py (it relies on the
# electrostatics fixtures scoped to that folder). This file keeps the general
# standard-head test and the get_energy_head dispatch tests.


def test_standard_energy_computation_head():
    """Test that the standard head sums per-node energies."""
    graph = MagicMock()
    graph.nodes.features = {"energy": jnp.array([1.0, 2.0, 4.0])}
    graph.globals.features = {}
    graph.n_node = jnp.array([2, 1])

    result = standard_energy_computation_head(graph)

    assert result.shape == (2,)
    assert jnp.allclose(result, jnp.array([3.0, 4.0]))


def test_standard_head_adds_electrostatic_energy_global():
    """A per-graph `electrostatic_energy` global is added on top of node energies."""
    graph = MagicMock()
    graph.nodes.features = {"energy": jnp.array([1.0, 2.0, 4.0])}
    graph.globals.features = {"electrostatic_energy": jnp.array([10.0, 20.0])}
    graph.n_node = jnp.array([2, 1])

    result = standard_energy_computation_head(graph)

    assert jnp.allclose(result, jnp.array([13.0, 24.0]))


def test_default_config_uses_standard_head():
    cfg = MLIPNetworkConfig()
    assert ForceField.get_energy_head(cfg, None) is standard_energy_computation_head


def test_coulomb_term_uses_coulomb_head():
    # use_coulomb_term is a per-model config attribute, so use a concrete config.
    cfg = MaceConfig(use_coulomb_term=True)
    assert ForceField.get_energy_head(cfg, None) is coulomb_energy_computation_head
