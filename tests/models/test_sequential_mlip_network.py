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

import json
from collections.abc import Mapping

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mlip.models import ForceField, Mace, SequentialMLIPNetwork
from mlip.models.electrostatics import Polar
from mlip.models.esen.config import EsenConfig, EsenMoEConfig
from mlip.models.esen.network import Esen
from mlip.models.inference_context import InferenceContext
from mlip.models.predictors.energy_heads import coulomb_energy_computation_head
from mlip.typing.properties import Properties


def test_step_configs_survive_serialization(
    build_polar_model, mace_config, dataset_info
):
    """Each step must serialize with its own fields, not the base config's.

    `steps` is declared as `list[MLIPNetworkConfig]`, and pydantic serializes
    against the *declared* type, so without `SerializeAsAny` a `MaceConfig` step
    dumps as just `add_atomic_energies` and `latent_projection`. That loses every
    hyperparameter with no exception and no serializer warning.
    """
    model = build_polar_model(Mace, mace_config, dataset_info)

    backbone_dump, polar_dump = json.loads(model.config.model_dump_json())["subconfig"]

    assert set(backbone_dump) == set(Mace.Config.model_fields)
    assert set(polar_dump) == set(Polar.Config.model_fields)

    assert backbone_dump["num_layers"] == mace_config.num_layers
    assert backbone_dump["num_channels"] == mace_config.num_channels
    assert (
        polar_dump["source_gto_widths"] == model.config.subconfig[1].source_gto_widths
    )


def test_available_properties_is_the_union_over_steps(
    build_polar_model, make_polar_config, mace_config, dataset_info
):
    """A chain must advertise what any of its steps can compute.

    The inherited default advertises neither `partial_charges` nor anything a step
    adds, which would make `ForceField.validate_properties` reject a request for
    them from a chained model.
    """
    # The backbone alone cannot predict partial charges; the Polar tail can.
    assert not Mace(
        config=mace_config, dataset_info=dataset_info
    ).available_properties.partial_charges
    plain_chain = build_polar_model(Mace, mace_config, dataset_info)
    assert plain_chain.available_properties.partial_charges

    # The property is read by `validate_properties`, so requiring partial charges
    # from the chain must now be accepted rather than raising.
    ForceField.from_mlip_network(plain_chain, Properties(partial_charges=True), seed=0)


@pytest.mark.parametrize(
    "backbone_update", [{"predict_partial_charges": True}, {"use_coulomb_term": True}]
)
def test_chain_with_two_charge_sources_is_rejected(
    build_polar_model, mace_config, dataset_info, backbone_update
):
    """A polar tail must be the chain's only producer of partial charges.

    The steps share the `partial_charges` feature, so the tail would overwrite the
    backbone's charges, and the input of its Coulomb term with them.
    """
    chain = build_polar_model(
        Mace, mace_config.model_copy(update=backbone_update), dataset_info
    )
    with pytest.raises(ValueError, match="Only one network in a chain"):
        ForceField.from_mlip_network(chain, Properties(), seed=0)


@pytest.mark.parametrize(
    "backbone_update", [{"predict_partial_charges": True}, {"use_coulomb_term": True}]
)
def test_replace_config_cannot_add_a_second_charge_source(
    two_atom_lr_graph, polar_force_field, backbone_update
):
    graph = _neutral_singlet(two_atom_lr_graph())
    updated = polar_force_field.replace_config(**backbone_update)
    with pytest.raises(ValueError, match="Only one network in a chain"):
        updated.calculate(graph)


def _polar_networks(make_polar_config, mace_config, dataset_info) -> list:
    """A `[backbone, tail]` list, as a caller of `from_mlip_network` would build it."""
    num_channels = mace_config.num_channels
    backbone_config = mace_config.model_copy(
        update={"latent_projection": f"{num_channels}x0e + {num_channels}x1o"}
    )
    return [
        Mace(config=backbone_config, dataset_info=dataset_info),
        Polar(
            config=make_polar_config(num_channels=num_channels),
            dataset_info=dataset_info,
        ),
    ]


def test_from_mlip_network_chains_a_list_of_networks(
    make_polar_config, build_polar_model, mace_config, dataset_info
):
    """Passing a list must be equivalent to assembling the wrapper by hand.

    Callers should never have to know about `SequentialMLIPNetwork`, so the list
    form has to reproduce the same chain -- and crucially the same parameter tree,
    so checkpoints stay interchangeable between the two ways of building it.
    """
    from_list = ForceField.from_mlip_network(
        _polar_networks(make_polar_config, mace_config, dataset_info),
        Properties(),
        seed=0,
    )
    from_wrapper = ForceField.from_mlip_network(
        build_polar_model(Mace, mace_config, dataset_info), Properties(), seed=0
    )

    network = from_list.predictor.mlip_network
    assert isinstance(network, SequentialMLIPNetwork)
    assert network.model_types == (Mace, Polar)

    assert from_list.config == from_wrapper.config
    assert jax.tree.structure(from_list.params) == jax.tree.structure(
        from_wrapper.params
    )
    for from_list_leaf, from_wrapper_leaf in zip(
        jax.tree.leaves(from_list.params), jax.tree.leaves(from_wrapper.params)
    ):
        assert jnp.array_equal(from_list_leaf, from_wrapper_leaf)


def test_from_mlip_network_does_not_wrap_a_single_network(mace_config, dataset_info):
    """`[network]` and `network` must give the same model, not a wrapped variant.

    Otherwise the parameter tree would depend on how the caller happened to pass a
    single network, and the two checkpoints would not be loadable interchangeably.
    """
    from_list = ForceField.from_mlip_network(
        [Mace(config=mace_config, dataset_info=dataset_info)], Properties(), seed=0
    )
    from_network = ForceField.from_mlip_network(
        Mace(config=mace_config, dataset_info=dataset_info), Properties(), seed=0
    )

    assert isinstance(from_list.predictor.mlip_network, Mace)
    assert from_list.config == from_network.config
    assert jax.tree.structure(from_list.params) == jax.tree.structure(
        from_network.params
    )


def test_from_mlip_network_rejects_an_empty_list(mace_config, dataset_info):
    with pytest.raises(ValueError, match="empty list"):
        ForceField.from_mlip_network([], Properties(), seed=0)


def test_from_mlip_network_rejects_networks_with_different_dataset_info(
    make_polar_config, mace_config, dataset_info
):
    """The chain propagates one `dataset_info` to every step, so they must agree."""
    networks = _polar_networks(make_polar_config, mace_config, dataset_info)
    networks[1] = Polar(
        config=networks[1].config,
        dataset_info=dataset_info.model_copy(update={"avg_num_neighbors": 99.0}),
    )

    with pytest.raises(ValueError, match="same `dataset_info`"):
        ForceField.from_mlip_network(networks, Properties(), seed=0)


def test_from_mlip_network_rejects_a_leading_network_without_latent_projection(
    make_polar_config, mace_config, dataset_info
):
    """A step feeding another one must emit the `latent` that one reads.

    `latent` is the only boundary between chained networks, so a leading network
    left with `latent_projection=None` produces nothing for its successor. What
    the successor expects of that latent cannot be checked here, but its absence
    can, and failing at construction beats failing inside `init`.
    """
    networks = _polar_networks(make_polar_config, mace_config, dataset_info)
    networks[0] = Mace(
        config=networks[0].config.model_copy(update={"latent_projection": None}),
        dataset_info=dataset_info,
    )

    with pytest.raises(ValueError, match="no `latent_projection`"):
        ForceField.from_mlip_network(networks, Properties(), seed=0)


def test_from_mlip_network_allows_the_last_network_without_latent_projection(
    make_polar_config, mace_config, dataset_info
):
    """Nothing consumes the final step's latent, so it must stay exempt."""
    networks = _polar_networks(make_polar_config, mace_config, dataset_info)
    assert networks[-1].config.latent_projection is None

    ForceField.from_mlip_network(networks, Properties(), seed=0)


def test_mismatched_model_types_and_steps_raises(
    build_polar_model, make_polar_config, mace_config, dataset_info
):
    """`model_types` and `steps` are paired positionally, so lengths must match."""
    model = build_polar_model(Mace, mace_config, dataset_info)

    mismatched = SequentialMLIPNetwork(
        config=model.config, dataset_info=dataset_info, model_types=(Mace,)
    )

    # Any use of the steps triggers the check; `available_properties` is the
    # cheapest, as it needs no parameters.
    with pytest.raises(ValueError, match="paired positionally"):
        _ = mismatched.available_properties


def _contains_key(tree, key: str) -> bool:
    if isinstance(tree, Mapping):
        return key in tree or any(_contains_key(v, key) for v in tree.values())
    return False


def _moe_polar_force_field(
    make_polar_config, dataset_info, channels: int = 8
) -> ForceField:
    """A chain whose backbone is a mixture-of-experts eSEN."""
    backbone = Esen(
        EsenConfig(
            moe=EsenMoEConfig(num_experts=4, routing_globals=("charge",)),
            sphere_channels=channels,
            latent_projection=f"{channels}x0e + {channels}x1o",
        ),
        dataset_info,
    )
    tail = Polar(
        config=make_polar_config(num_channels=channels), dataset_info=dataset_info
    )
    force_field = ForceField.from_mlip_network([backbone, tail], Properties(), seed=0)
    return force_field.replace_inference_context(
        InferenceContext(charge=0, spin_multiplicity=1)
    )


def test_step_parameters_are_keyed_by_position(
    build_polar_model, mace_config, dataset_info
):
    """Pins the sub-network parameter naming `prepare_experts_for_inference` relies on.

    Flax derives these keys from the `networks` list that `setup` assigns, so the
    coupling is implicit; contraction would fail to find a step's parameters if it
    ever changed.
    """
    force_field = ForceField.from_mlip_network(
        build_polar_model(Mace, mace_config, dataset_info), Properties(), seed=0
    )
    step_params = force_field.params["params"]["mlip_network"]

    assert set(step_params) == {"networks_0", "networks_1"}


def test_prepare_experts_contracts_a_moe_step(make_polar_config, dataset_info):
    """A chain with an MoE step must actually contract it, not silently pass it through.

    `is_moe_model` delegates to the steps, so the chain advertises MoE support;
    inheriting the base no-op would leave the expert kernels in place while
    reporting the force field as prepared.
    """
    force_field = _moe_polar_force_field(make_polar_config, dataset_info)

    assert force_field.predictor.mlip_network.is_moe_model
    assert _contains_key(force_field.params, "expert_kernel")
    assert force_field.config.subconfig[0].moe is not None

    prepared = force_field.prepare_experts_for_inference()

    assert not prepared.predictor.mlip_network.is_moe_model
    assert not _contains_key(prepared.params, "expert_kernel")
    assert prepared.config.subconfig[0].moe is None
    # The non-MoE tail is untouched.
    assert prepared.config.subconfig[1] == force_field.config.subconfig[1]


def test_contraction_preserves_the_contracted_step_output(
    make_polar_config, two_atom_lr_graph, dataset_info
):
    """Contraction is exact: the contracted backbone's latent matches to float32
    round-off. (Asserted on the latent because the tail's LayerNorms amplify latent
    noise ~3000x in the energy.)
    """
    force_field = _moe_polar_force_field(make_polar_config, dataset_info)
    graph = two_atom_lr_graph()
    contracted = force_field.prepare_experts_for_inference()

    before = force_field.calculate(graph).nodes.features["latent"].array
    after = contracted.calculate(graph).nodes.features["latent"].array

    np.testing.assert_allclose(
        np.asarray(after), np.asarray(before), rtol=1e-5, atol=1e-6
    )


def test_chained_coulomb_backbone_gets_the_coulomb_energy_head(
    make_polar_config, mace_config, dataset_info
):
    """The energy head must be chosen from the steps' flags, not the chain's."""
    num_channels = mace_config.num_channels
    backbone = type(mace_config)(**{
        **mace_config.model_dump(),
        "latent_projection": f"{num_channels}x0e + {num_channels}x1o",
        "use_coulomb_term": True,
    })
    chained = SequentialMLIPNetwork.Config(
        subconfig=[backbone, make_polar_config(num_channels=num_channels)]
    )

    head = ForceField.get_energy_head(chained, Properties(energy=True, forces=True))

    # The head is wrapped in a functools.partial, so compare the wrapped func.
    assert getattr(head, "func", head) is coulomb_energy_computation_head


def _neutral_singlet(graph):
    return graph.replace_globals(
        charge=jnp.array([0.0]), spin_multiplicity=jnp.array([1])
    )


def test_replace_config_on_a_chained_force_field_changes_its_prediction(
    two_atom_lr_graph, polar_force_field, dataset_info
):
    """The update has to reach the steps, and the steps evaluated, through the API.

    A caller holding a chained force field updates a backbone field without knowing
    it is chained. The chain rebuilds its steps from `subconfig`, so an update
    reaching the step configs must also reach the prediction, reusing the
    parameters unchanged.
    """
    graph = _neutral_singlet(two_atom_lr_graph())

    updated = polar_force_field.replace_config(add_atomic_energies=False)

    assert updated.config.add_atomic_energies is False
    assert updated.config.subconfig[0].add_atomic_energies is False
    assert updated.params is polar_force_field.params
    assert updated.predictor.energy_head is polar_force_field.predictor.energy_head
    # H2: the atomic energies are added once, by the backbone only.
    atomic_energies = 2 * dataset_info.atomic_energies_map[1]
    np.testing.assert_allclose(
        polar_force_field(graph).energy - updated(graph).energy,
        atomic_energies,
        rtol=1e-5,
    )


@pytest.mark.parametrize(
    "charge,error", [(1.0, None), (42.0, "not seen"), (None, "graph.globals.charge`")]
)
def test_check_graph_compatible_reads_a_charge_embedding_set_on_a_step(
    two_atom_lr_graph, polar_force_field, charge, error
):
    """The flag lives on the backbone; the check reads it off the chain."""
    force_field = polar_force_field.replace_config(use_total_charge_embedding=True)
    graph = two_atom_lr_graph()
    if charge is not None:
        graph = graph.replace_globals(charge=jnp.array([charge]))

    if error is None:
        force_field.check_graph_compatible(graph)
    else:
        with pytest.raises(ValueError, match=error):
            force_field.check_graph_compatible(graph)


def test_replace_required_properties_on_a_chained_force_field(
    two_atom_lr_graph, polar_force_field
):
    graph = _neutral_singlet(two_atom_lr_graph())

    updated = polar_force_field.replace_required_properties(
        Properties(energy=True, forces=True, stress=True)
    )
    prediction = updated(graph)

    assert isinstance(updated.predictor.mlip_network, SequentialMLIPNetwork)
    assert prediction.stress is not None
    assert jnp.all(jnp.isfinite(prediction.stress))
