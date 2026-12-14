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


from mlip.models.mace.config import MaceConfig
from mlip.models.sequential_mlip_network import SequentialMLIPNetworkConfig


def test_flags_on_a_plain_config():
    plain = MaceConfig(use_coulomb_term=True)
    assert plain.use_coulomb_term is True
    assert plain.use_total_charge_embedding is False


def test_a_chained_config_exposes_its_steps_flags(make_polar_config, mace_config):
    """A chain holds the electrostatics flags on its steps, not on itself."""
    num_channels = mace_config.num_channels
    backbone = type(mace_config)(**{
        **mace_config.model_dump(),
        "latent_projection": f"{num_channels}x0e + {num_channels}x1o",
        "use_coulomb_term": True,
    })
    chained = SequentialMLIPNetworkConfig(
        subconfig=[backbone, make_polar_config(num_channels=num_channels)]
    )

    assert chained.use_coulomb_term is True
    assert chained.use_total_charge_embedding is False


def test_chained_flags_are_any_not_all_over_steps(make_polar_config, mace_config):
    """One step setting a flag is enough; the tail sets neither."""
    num_channels = mace_config.num_channels
    backbone = mace_config.model_copy(
        update={"latent_projection": f"{num_channels}x0e + {num_channels}x1o"}
    )
    chained = SequentialMLIPNetworkConfig(
        subconfig=[backbone, make_polar_config(num_channels=num_channels)]
    )

    assert chained.use_coulomb_term is False
    assert chained.use_total_charge_embedding is False


def test_chained_flags_tolerate_a_step_that_declares_neither(make_polar_config):
    """A tail config declares no electrostatics flags at all."""
    tail = make_polar_config(num_channels=8)
    assert not hasattr(tail, "use_coulomb_term")

    assert SequentialMLIPNetworkConfig(subconfig=[tail]).use_coulomb_term is False


def test_chained_flags_recurse_through_a_nested_chain():
    """A chain of chains answers by dispatch, at any depth."""
    nested = SequentialMLIPNetworkConfig(
        subconfig=[
            SequentialMLIPNetworkConfig(subconfig=[MaceConfig(use_coulomb_term=True)]),
            MaceConfig(),
        ]
    )

    assert nested.use_coulomb_term is True
    assert nested.use_total_charge_embedding is False


def test_an_empty_chain_sets_no_flags():
    """`any([])` is False, so no steps means no flags set."""
    empty = SequentialMLIPNetworkConfig(subconfig=[])

    assert empty.use_coulomb_term is False
    assert empty.use_total_charge_embedding is False
