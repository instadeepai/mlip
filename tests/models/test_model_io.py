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
import logging
from zipfile import ZipFile

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mlip import __version__ as mlip_version
from mlip.models import Mace
from mlip.models.electrostatics import Polar
from mlip.models.inference_context import InferenceContext
from mlip.models.model_io import (
    MODEL_HYPERPARAMS_FILENAME,
    load_model_from_zip,
    save_model_to_zip,
)
from mlip.utils.dict_flatten import flatten_dict


def test_model_can_be_saved_and_loaded_in_zip_format_correctly(
    mace_force_field, tmp_path
):
    model_ff = mace_force_field

    filepath = tmp_path / "model.zip"

    save_model_to_zip(filepath, model_ff)
    loaded_model_ff = load_model_from_zip(Mace, filepath)

    assert loaded_model_ff.config == model_ff.config
    assert (
        loaded_model_ff.predictor.mlip_network.available_properties
        == model_ff.predictor.mlip_network.available_properties
    )

    assert jax.tree.map(np.shape, loaded_model_ff.params) == jax.tree.map(
        np.shape, model_ff.params
    )

    original_params_flattened = flatten_dict(model_ff.params)
    loaded_params_flattened = flatten_dict(loaded_model_ff.params)
    for key in original_params_flattened:
        np.testing.assert_array_equal(
            original_params_flattened[key], loaded_params_flattened[key]
        )

    # Assert that library version is saved alongside the model
    with ZipFile(filepath, "r") as zip_object:
        with zip_object.open(MODEL_HYPERPARAMS_FILENAME, "r") as json_file:
            hyperparams_raw = json.load(json_file)
    assert "version" in hyperparams_raw
    assert hyperparams_raw["version"] == mlip_version


def _polar_graph(two_atom_lr_graph):
    """A long-range graph carrying the globals `Polar` equilibrates against."""
    return two_atom_lr_graph().replace_globals(
        charge=jnp.array([0.0]), spin_multiplicity=jnp.array([1])
    )


def test_sequential_model_can_be_saved_and_loaded_in_zip_format_correctly(
    two_atom_lr_graph, polar_force_field, tmp_path
):
    model_ff = polar_force_field

    filepath = tmp_path / "polar_model.zip"

    save_model_to_zip(filepath, model_ff)
    loaded_model_ff = load_model_from_zip([Mace, Polar], filepath)

    # `SequentialMLIPNetworkConfig.subconfig` is declared as the base config type, so
    # each step must be serialized with `SerializeAsAny` and rebuilt through its
    # own `.Config`. Otherwise both directions silently collapse a step to the two
    # base-class fields, and the archive describes a default-hyperparameter model.
    assert [type(step).__name__ for step in loaded_model_ff.config.subconfig] == [
        "MaceConfig",
        "PolarConfig",
    ]
    assert loaded_model_ff.config == model_ff.config

    assert (
        loaded_model_ff.predictor.mlip_network.available_properties
        == model_ff.predictor.mlip_network.available_properties
    )
    assert jax.tree.map(np.shape, loaded_model_ff.params) == jax.tree.map(
        np.shape, model_ff.params
    )

    graph = _polar_graph(two_atom_lr_graph)
    np.testing.assert_allclose(
        loaded_model_ff(graph).energy, model_ff(graph).energy, rtol=1e-6
    )


@pytest.mark.parametrize(
    "model_types, expected_error",
    [
        # A single class for a sequential archive would build a default MACE silently.
        (Mace, "sequential model of 2 steps"),
        ([Mace, Polar, Mace], "2 steps but 3 model types"),
    ],
)
def test_load_sequential_model_rejects_wrong_model_types(
    polar_force_field, tmp_path, model_types, expected_error
):
    filepath = tmp_path / "polar_model.zip"
    save_model_to_zip(filepath, polar_force_field)

    with pytest.raises(ValueError, match=expected_error):
        load_model_from_zip(model_types, filepath)


def test_load_chain_with_two_charge_sources_logs_and_raises(
    polar_force_field, tmp_path, caplog
):
    """A chain saved with a backbone that also predicts partial charges is refused
    on load, and the reason is logged as well as raised."""
    saved_path = tmp_path / "polar_model.zip"
    save_model_to_zip(saved_path, polar_force_field)

    # Mimic a checkpoint saved before such chains were rejected.
    filepath = tmp_path / "two_charge_sources.zip"
    with ZipFile(saved_path) as source, ZipFile(filepath, "w") as target:
        for item in source.infolist():
            content = source.read(item.filename)
            if item.filename == MODEL_HYPERPARAMS_FILENAME:
                hyperparams = json.loads(content)
                hyperparams["config"]["subconfig"][0]["predict_partial_charges"] = True
                content = json.dumps(hyperparams)
            target.writestr(item, content)

    caplog.set_level(logging.ERROR, logger="mlip")
    with pytest.raises(ValueError, match="Only one network in a chain") as error:
        load_model_from_zip([Mace, Polar], filepath)
    assert str(error.value) in caplog.text


def test_load_single_network_model_rejects_a_list_of_model_types(
    mace_force_field, tmp_path
):
    filepath = tmp_path / "model.zip"
    save_model_to_zip(filepath, mace_force_field)

    with pytest.raises(ValueError, match="single-network config"):
        load_model_from_zip([Mace, Polar], filepath)


def test_load_model_from_zip_resolves_inference_context(
    multi_head_mace_force_field,
    tmp_path,
):
    filepath = tmp_path / "model.zip"

    save_model_to_zip(filepath, multi_head_mace_force_field)
    loaded_model_ff = load_model_from_zip(
        Mace,
        filepath,
        inference_context=InferenceContext(dataset_name="dataset_1"),
    )

    assert loaded_model_ff.inference_context == InferenceContext(
        dataset_name="dataset_1",
        dataset_idx=1,
    )
