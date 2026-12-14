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


import pytest

from mlip.models.mace.config import MaceConfig
from mlip.models.sequential_mlip_network import SequentialMLIPNetworkConfig


@pytest.fixture
def chain(make_polar_config):
    """A backbone + polar tail chain config factory, as the tail is used."""

    def _factory(**backbone_overrides) -> SequentialMLIPNetworkConfig:
        backbone = MaceConfig(
            num_channels=8, latent_projection="8x0e + 8x1o", **backbone_overrides
        )
        return SequentialMLIPNetworkConfig(
            subconfig=[backbone, make_polar_config(num_channels=8)]
        )

    return _factory


def test_a_leaf_config_updates_its_own_fields():
    assert MaceConfig().model_copy(update={"num_channels": 16}).num_channels == 16


def test_a_chain_routes_a_field_only_its_steps_declare(chain):
    """The case `create_high_precision_force_field` passes.

    `deterministic_scatter_ops` is a backbone field; setting it on the chain
    alone would leave the sub-network reading its own untouched `False`.
    """
    updated = chain().model_copy(update={"deterministic_scatter_ops": True})

    assert updated.subconfig[0].deterministic_scatter_ops is True


def test_a_chain_routes_a_shared_field_to_both_itself_and_its_steps(chain):
    """`add_atomic_energies` lives on the chain *and* on every step.

    The steps are what `mace/network.py` reads; the chain's own copy is what a
    caller reads back, as the training loop does when it saves the original
    setting to restore later. Both have to agree.
    """
    updated = chain().model_copy(update={"add_atomic_energies": False})

    assert updated.add_atomic_energies is False
    assert updated.subconfig[0].add_atomic_energies is False


def test_a_chain_leaves_a_step_that_lacks_the_field_alone(chain):
    """The polar tail declares no `correlation`, so routing must skip it."""
    updated = chain().model_copy(update={"correlation": 2})

    assert updated.subconfig[0].correlation == 2
    assert not hasattr(updated.subconfig[1], "correlation")


def test_a_chain_routes_a_flag_it_exposes_as_a_property(chain):
    """`use_coulomb_term` is a property on the chain, not a field."""
    updated = chain().model_copy(update={"use_coulomb_term": True})

    assert updated.subconfig[0].use_coulomb_term is True
    assert updated.use_coulomb_term is True


@pytest.mark.parametrize("field", ["num_channels", "num_layers"])
def test_a_chain_refuses_to_broadcast_a_field_several_steps_declare(chain, field):
    """The same name does not have to mean the same thing on every step.

    A backbone's `num_channels` is its feature multiplicity, the polar tail's is
    the latent width it consumes; `num_layers` counts message-passing layers on
    one and field-update iterations on the other. Broadcasting would silently
    build a different model than the caller asked for -- for `num_layers`
    nothing downstream would even notice -- so the ambiguity is an error.
    """
    with pytest.raises(ValueError, match="several steps declare"):
        chain().model_copy(update={field: 16})


@pytest.mark.parametrize("field", ["num_channels", "num_layers"])
def test_the_ambiguity_error_names_the_steps_and_the_way_out(chain, field):
    with pytest.raises(ValueError) as exc:
        chain().model_copy(update={field: 16})

    message = str(exc.value)
    assert f"{field}: MaceConfig, PolarConfig" in message
    assert 'update={"subconfig": [...]}' in message


def test_steps_can_be_updated_explicitly_past_the_ambiguity(chain, make_polar_config):
    """The way out the error points at has to actually work."""
    updated = chain().model_copy(
        update={
            "subconfig": [
                MaceConfig(num_channels=16, latent_projection="16x0e + 16x1o"),
                make_polar_config(num_channels=16),
            ]
        }
    )

    assert updated.subconfig[0].num_channels == 16
    assert updated.subconfig[1].num_channels == 16


def test_a_shared_base_field_still_broadcasts_to_every_step(chain):
    """`MLIPNetworkConfig`'s own fields mean the same thing on every step.

    They are the ones the barostat and the training loop set, so they must keep
    broadcasting -- including to the tail, not just the backbone.
    """
    updated = chain().model_copy(update={"add_atomic_energies": False})

    assert updated.add_atomic_energies is False
    assert all(step.add_atomic_energies is False for step in updated.subconfig)


def test_a_chain_rejects_a_field_neither_it_nor_its_steps_declare(chain):
    with pytest.raises(ValueError, match="num_chanels"):
        chain().model_copy(update={"num_chanels": 16})


def test_a_chain_replaces_its_steps_without_routing_into_them(chain):
    """`steps` is the chain's own field, as `prepare_experts_for_inference` uses."""
    replacement = MaceConfig(num_channels=8)
    updated = chain().model_copy(update={"subconfig": [replacement]})

    assert len(updated.subconfig) == 1
    assert updated.subconfig[0].num_channels == 8


def test_routing_recurses_through_a_nested_chain(chain):
    """A step that is itself a chain routes onwards rather than swallowing it."""
    nested = SequentialMLIPNetworkConfig(subconfig=[chain()])
    updated = nested.model_copy(update={"deterministic_scatter_ops": True})

    assert updated.subconfig[0].subconfig[0].deterministic_scatter_ops is True


def test_a_chain_still_copies_plainly(chain):
    config = chain()

    assert len(config.model_copy().subconfig) == 2
    assert len(config.model_copy(deep=True).subconfig) == 2


def test_a_chain_reports_deterministic_scatter_ops_from_its_steps(make_polar_config):
    """Built straight from step configs, not through `model_copy`.

    The predictor reads the flag off whichever config it holds, so a chain
    assembled from a step that asks for deterministic sums has to say so itself
    rather than reporting the `False` default.
    """
    chain = SequentialMLIPNetworkConfig(
        subconfig=[
            MaceConfig(
                num_channels=8,
                latent_projection="8x0e + 8x1o",
                deterministic_scatter_ops=True,
            ),
            make_polar_config(num_channels=8),
        ]
    )

    assert chain.deterministic_scatter_ops is True


def test_deterministic_scatter_ops_broadcasts_although_every_step_declares_it(chain):
    """Every step declares it with the same meaning, so it broadcasts rather than
    being refused."""
    updated = chain().model_copy(update={"deterministic_scatter_ops": True})

    assert updated.deterministic_scatter_ops is True
    assert all(step.deterministic_scatter_ops is True for step in updated.subconfig)


def test_a_name_the_chain_aggregates_broadcasts_across_several_backbones():
    """The exemption follows the chain's properties, not a hand-kept list."""
    two_backbones = SequentialMLIPNetworkConfig(
        subconfig=[MaceConfig(latent_projection="8x0e + 8x1o"), MaceConfig()]
    )

    updated = two_backbones.model_copy(update={"use_coulomb_term": True})

    assert updated.use_coulomb_term is True
    assert all(step.use_coulomb_term is True for step in updated.subconfig)
