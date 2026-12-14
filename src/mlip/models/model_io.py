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
import os
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from zipfile import ZipFile

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

from mlip import __version__ as mlip_version
from mlip.data import DatasetInfo
from mlip.data.helpers.dummy_init_graph import get_dummy_graph_for_model_init
from mlip.models import ForceField
from mlip.models.inference_context import InferenceContext
from mlip.models.sequential_mlip_network import check_single_charge_source
from mlip.models_v1.mlip_network_v1 import MLIPNetworkV1
from mlip.models_v1.predictor_v1 import ForceFieldPredictorV1
from mlip.typing.properties import Properties
from mlip.utils.dict_flatten import flatten_dict, unflatten_dict

logger = logging.getLogger("mlip")

PARAMETER_MODULE_DELIMITER = "#"
MODEL_HYPERPARAMS_FILENAME = "hyperparams.json"
MODEL_PARAMETERS_FILENAME = "params.npz"


def save_model_to_zip(
    save_path: str | os.PathLike,
    model: ForceField,
) -> None:
    """Saves a force field model to a zip archive in a
    lightweight format to be easily loaded back for inference later.

    Additionally, this function saves the current library version into the zip.

    Args:
        save_path: The target path to the zip archive. Should have extension ".zip".
        model: The force field model to save.
               Must be passed as type :class:`~mlip.models.force_field.ForceField`.
    """
    hyperparams = {
        "dataset_info": json.loads(model.dataset_info.model_dump_json()),
        "config": json.loads(model.config.model_dump_json()),
        "available_properties": asdict(
            model.predictor.mlip_network.available_properties
        ),
        "version": mlip_version,
    }

    params_flattened = {
        PARAMETER_MODULE_DELIMITER.join(key_as_tuple): array
        for key_as_tuple, array in flatten_dict(model.params).items()
    }

    with TemporaryDirectory() as tmpdir:
        hyperparams_path = Path(tmpdir) / MODEL_HYPERPARAMS_FILENAME
        params_path = Path(tmpdir) / MODEL_PARAMETERS_FILENAME

        with open(hyperparams_path, "w", encoding="utf-8") as json_file:
            json.dump(hyperparams, json_file)

        np.savez(params_path, **params_flattened)

        with ZipFile(save_path, "w") as zip_object:
            zip_object.write(hyperparams_path, os.path.basename(hyperparams_path))
            zip_object.write(params_path, os.path.basename(params_path))


def _process_loaded_dataset_info_for_v1_compatibility(
    loaded_dataset_info: dict[str, Any],
) -> dict[str, Any]:
    """The loaded dataset info dictionary needs to be transformed from its v1 to v2
    naming conventions if it is still using the old convention.
    """
    old_cutoff_name = "cutoff_distance_angstrom"
    new_cutoff_name = "graph_cutoff_angstrom"
    if old_cutoff_name in loaded_dataset_info:
        loaded_dataset_info[new_cutoff_name] = loaded_dataset_info[old_cutoff_name]
        del loaded_dataset_info[old_cutoff_name]
    return loaded_dataset_info


def _build_loaded_network(
    model_type: type[nn.Module] | list[type[nn.Module]],
    model_config_raw: dict[str, Any],
    dataset_info: DatasetInfo,
) -> nn.Module | list[nn.Module]:
    """Rebuild the saved network(s) from the `"config"` entry of the hyperparameter
    JSON file.

    A sequential model is stored with its ordered step configs nested under
    `"subconfig"`; this returns one network per step, and
    :meth:`~mlip.models.sequential_mlip_network.SequentialMLIPNetwork.chain_networks`
    reassembles them.
    Each step config is rebuilt through *its own* `.Config` class, taken from the
    `model_type` list the caller supplied. The archive records no class names,
    which keeps two things true: third-party `MLIPNetwork` subclasses stay
    loadable (the documented contract -- see the model-addition tutorial), and
    pydantic cannot silently coerce a step down to the declared base
    `MLIPNetworkConfig`, which is what would drop every subclass field.

    Args:
        model_type: The saved model's class, or the ordered list of classes for a
            sequential model.
        model_config_raw: The `"config"` dictionary read from the archive.
        dataset_info: The dataset info read from the archive.

    Returns:
        The reconstructed (unbound) network, or the ordered list of them for a
        sequential model.

    Raises:
        ValueError: If `model_type`'s arity does not match the archive, i.e. a
            single class for a sequential archive or vice versa, or a list whose
            length differs from the number of saved steps.
    """
    raw_steps = model_config_raw.get("subconfig")

    if not isinstance(model_type, (list, tuple)):
        if raw_steps is not None:
            raise ValueError(
                f"The archive holds a sequential model of {len(raw_steps)} steps, "
                f"but a single model type ({model_type.__name__}) was given. Pass "
                "the ordered list of model types, e.g. `[Mace, Polar]`."
            )
        return model_type(
            config=model_type.Config(**model_config_raw), dataset_info=dataset_info
        )

    if raw_steps is None:
        raise ValueError(
            f"{len(model_type)} model types were given, but the archive holds a "
            "single-network config (no 'subconfig' entry). Pass one model type."
        )
    if len(raw_steps) != len(model_type):
        raise ValueError(
            f"The archive holds {len(raw_steps)} steps but {len(model_type)} model "
            "types were given; they are paired positionally and must match."
        )

    return [
        step_type(config=step_type.Config(**raw_step), dataset_info=dataset_info)
        for step_type, raw_step in zip(model_type, raw_steps)
    ]


def load_model_from_zip(
    model_type: type[nn.Module] | list[type[nn.Module]],
    load_path: str | os.PathLike,
    required_properties: Properties | None = None,
    inference_context: InferenceContext | None = None,
) -> ForceField:
    """Loads a model from a zip archive and returns it wrapped as a `ForceField`.

    Args:
        model_type: The model class that corresponds to the saved model. For a
                    sequential model, pass the ordered list of the step classes
                    instead, e.g. `[Mace, Polar]` -- mirroring the
                    `model_types` given to
                    :class:`~mlip.models.sequential_mlip_network.SequentialMLIPNetwork`.
        load_path: The path to the zip archive to load.
        required_properties: The properties required from the loaded model. Default is
                             `None` which means that a default `Properties` object will
                             be used (i.e. energy and forces). Set explicitly if you
                             require stress, hessians, or other outputs.
        inference_context: Optional context to apply to the loaded force field for
                           inference. For MoE models, experts are contracted for this
                           context before the force field is returned.
    Returns:
        The loaded model wrapped
        as a :class:`~mlip.models.force_field.ForceField` object.
    """
    with ZipFile(load_path, "r") as zip_object:
        with zip_object.open(MODEL_HYPERPARAMS_FILENAME, "r") as json_file:
            hyperparams_raw = json.load(json_file)
        with zip_object.open(MODEL_PARAMETERS_FILENAME, "r") as params_file:
            params_raw = np.load(params_file)
            params = unflatten_dict({
                tuple(key.split(PARAMETER_MODULE_DELIMITER)): jnp.asarray(
                    params_raw[key]
                )
                for key in params_raw.files
            })

    if required_properties is None:
        required_properties = Properties()

    loaded_dataset_info = _process_loaded_dataset_info_for_v1_compatibility(
        hyperparams_raw["dataset_info"]
    )
    model = _build_loaded_network(
        model_type,
        hyperparams_raw["config"],
        DatasetInfo(**loaded_dataset_info),
    )
    # Chains saved before this check existed may carry a second charge source.
    if isinstance(model, list):
        try:
            check_single_charge_source(model)
        except ValueError as error:
            logger.error("Cannot load the model from %s: %s", load_path, error)
            raise

    # Loading an old v1 model
    if isinstance(model, MLIPNetworkV1):
        if inference_context is not None:
            raise ValueError(
                "Inference context is not supported when loading v1 models."
            )
        jax_init_key = jax.random.key(123)
        v1_predictor = ForceFieldPredictorV1(
            mlip_network=model, required_properties=required_properties
        )
        init_params = v1_predictor.init(jax_init_key, get_dummy_graph_for_model_init())

        # Remove leading device axis if V1 model was trained with pmap.
        def _drop_device_dim(loaded, ref):
            if loaded.ndim == ref.ndim + 1:
                return loaded[0]
            return loaded

        params = jax.tree.map(_drop_device_dim, params, init_params)
        return ForceField(v1_predictor, params)

    # Loading a v2 model
    force_field = ForceField.from_mlip_network(
        model,
        required_properties,
        inference_context=inference_context,
    )

    # Parameter blocks can be zero-size (e.g. unused irreps). Re-initialize zero-size
    # leaves from the freshly-constructed reference so the shape and dtype are correct.
    def _restore_empty(loaded, reference):
        return (
            jnp.empty(reference.shape, dtype=reference.dtype)
            if reference.size == 0
            else loaded
        )

    params = jax.tree.map(_restore_empty, params, force_field.params)

    loaded_force_field = ForceField(
        force_field.predictor,
        params,
        inference_context=force_field.inference_context,
    )
    if (
        loaded_force_field.inference_context is not None
        and loaded_force_field.predictor.mlip_network.is_moe_model
    ):
        return loaded_force_field.prepare_experts_for_inference()
    return loaded_force_field
