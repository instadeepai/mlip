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

import logging
import os
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock

import jax
import numpy as np
import optax
import pytest

from mlip.data.chemical_system import ChemicalSystem
from mlip.data.chemical_systems_readers.extxyz_reader import ExtxyzReader
from mlip.data.configs import GraphDatasetBuilderConfig
from mlip.data.graph_dataset import GraphDataset
from mlip.data.graph_dataset_builder import GraphDatasetBuilder
from mlip.data.helpers.dynamically_batch import dynamically_batch
from mlip.graph import Graph
from mlip.models import ForceField
from mlip.models.loss import HuberLoss, MSELoss
from mlip.models.params_loading import load_parameters_from_checkpoint
from mlip.training.training_io_handler import LogCategory, TrainingIOHandler
from mlip.training.training_loop import TrainingLoop
from mlip.utils.multihost import create_device_mesh

DATA_DIR = Path(__file__).parent.parent / "sample_data"
SMALL_ASPIRIN_DATASET_PATH = DATA_DIR / "small_aspirin_test.xyz"
LEARNING_RATE = 1e5  # Use large LR to ensure loss decreases for QuadraticMLIP


@pytest.fixture(params=[True, False], ids=["prefetch", "graphdataset"])
def setup_datasets_for_training(request):
    """Build train/valid dataset splits from the small aspirin dataset."""
    readers = {
        "train": ExtxyzReader(
            filepaths=SMALL_ASPIRIN_DATASET_PATH.resolve(),
        ),
        "valid": ExtxyzReader(
            filepaths=SMALL_ASPIRIN_DATASET_PATH.resolve(),
            num_to_load=2,
        ),
    }

    builder_config = GraphDatasetBuilderConfig(
        graph_cutoff_angstrom=2.0,
        use_formation_energies=False,
        max_n_node=None,
        max_n_edge=None,
        batch_size=4,
        num_batch_prefetch_host=1,
        num_batch_prefetch_device=1,
        avg_num_neighbors=None,
        avg_r_min_angstrom=None,
    )
    builder = GraphDatasetBuilder(readers, builder_config)
    mesh = create_device_mesh()
    if request.param:
        datasets = builder.get_datasets(prefetch=True, mesh=mesh)
    else:
        datasets = builder.get_datasets(prefetch=False)

    train_set, valid_set = datasets.values()
    return train_set, valid_set


def test_model_training_works_correctly_with_multiple_val_sets(
    quadratic_force_field,
    setup_system,
    setup_datasets_for_training,
    tmp_path,
):
    _, graph = setup_system
    train_set, valid_set = setup_datasets_for_training

    assert len(train_set) == 2
    assert len(valid_set) == 1

    # For this MACE test, let's use two validation sets
    valid_set = {"a": valid_set, "b": valid_set}

    training_config = TrainingLoop.Config(
        num_epochs=2,
        num_gradient_accumulation_steps=1,
        random_seed=42,
        ema_decay=0.99,
        use_ema_params_for_eval=True,
        eval_num_graphs=None,
        run_eval_at_start=True,
    )

    loss = MSELoss(
        lambda x: 1.0,
        lambda x: 1.0,
        lambda x: 0,
        extended_metrics=True,
    )

    log_container = []
    train_losses = []

    def _mock_logger(log_category, to_log, epoch_num):
        log_container.append((log_category, len(to_log), epoch_num))
        if log_category == LogCategory.TRAIN_METRICS:
            train_losses.append(to_log["loss"])
        if log_category == LogCategory.EVAL_METRICS:
            assert "a_loss" in to_log or "b_loss" in to_log
            assert "loss" not in to_log

    io_handler_config = TrainingIOHandler.Config(
        checkpoint_dir=tmp_path,
        max_to_keep=5,
        save_debiased_ema=True,
        ema_decay=0.99,
        restore_checkpoint_if_exists=False,
        epoch_to_restore=None,
        restore_optimizer_state=False,
        clear_previous_checkpoints=False,
    )
    io_handler = TrainingIOHandler(io_handler_config)
    io_handler.attach_logger(_mock_logger)

    training_loop = TrainingLoop(
        train_dataset=train_set,
        validation_dataset=valid_set,
        force_field=quadratic_force_field,
        loss=loss,
        optimizer=optax.sgd(learning_rate=LEARNING_RATE),
        config=training_config,
        io_handler=io_handler,
    )

    assert training_loop.epoch_number == 0

    training_loop.run()

    assert log_container == [
        (LogCategory.EVAL_METRICS, 7, 0),
        (LogCategory.EVAL_METRICS, 7, 0),
        (LogCategory.BEST_MODEL, 2, 0),
        (LogCategory.TRAIN_METRICS, 10, 1),
        (LogCategory.SYSTEM_METRICS, 3, 1),
        (LogCategory.EVAL_METRICS, 7, 1),
        (LogCategory.EVAL_METRICS, 7, 1),
        (LogCategory.BEST_MODEL, 2, 1),
        (LogCategory.TRAIN_METRICS, 10, 2),
        (LogCategory.SYSTEM_METRICS, 3, 2),
        (LogCategory.EVAL_METRICS, 7, 2),
        (LogCategory.EVAL_METRICS, 7, 2),
        (LogCategory.BEST_MODEL, 2, 2),
    ]
    assert train_losses[0] > train_losses[1]
    assert sorted(os.listdir(tmp_path)) == ["dataset_info.json", "model"]
    assert sorted(os.listdir(tmp_path / "model")) == ["1", "2"]

    for epoch_number in [1, 2]:
        checkpoint_contents = sorted(os.listdir(tmp_path / "model" / str(epoch_number)))
        assert "training_state" in checkpoint_contents
        assert "params_ema" in checkpoint_contents

    # Now test inference with trained model
    num_nodes = graph.nodes.positions.shape[0]
    num_edges = graph.senders.shape[0]
    batched_graph = next(
        dynamically_batch(
            [graph], n_node=num_nodes + 1, n_edge=num_edges + 1, n_graph=2
        )
    )

    loaded_params = load_parameters_from_checkpoint(
        tmp_path / "model", quadratic_force_field.params, epoch_to_load=2
    )

    loaded_ff = ForceField(quadratic_force_field.predictor, loaded_params)
    result = jax.jit(loaded_ff)(batched_graph)
    assert result.forces.shape == (num_nodes + 1, 3)
    assert result.energy.shape == (2,)
    assert result.stress.shape == (2, 3, 3)

    assert training_loop.epoch_number == 2

    # Make sure test set evaluation can be run without any exception raised
    training_loop.test(valid_set["a"])


def _switch_on_formation_energies(ff: ForceField) -> ForceField:
    """Small helper to update the DS info of a force field to have atomic
    energies removed.
    """
    _ds_info = deepcopy(ff.dataset_info)
    _ds_info.atomic_energies_removed = True
    new_mlip_network = replace(ff.predictor.mlip_network, dataset_info=_ds_info)
    return ForceField(replace(ff.predictor, mlip_network=new_mlip_network), ff.params)


@pytest.mark.parametrize("use_formation_energies", [True, False])
def test_model_training_works_correctly_with_single_val_set(
    quadratic_force_field,
    setup_system,
    setup_datasets_for_training,
    tmp_path,
    use_formation_energies,
):
    _, graph = setup_system
    train_set, valid_set = setup_datasets_for_training

    _quadratic_ff = deepcopy(quadratic_force_field)
    if use_formation_energies:
        _quadratic_ff = _switch_on_formation_energies(_quadratic_ff)

    assert len(train_set) == 2
    assert len(valid_set) == 1

    training_config = TrainingLoop.Config(
        num_epochs=2,
        num_gradient_accumulation_steps=1,
        random_seed=42,
        ema_decay=0.99,
        use_ema_params_for_eval=True,
        eval_num_graphs=None,
        run_eval_at_start=True,
    )

    loss = HuberLoss(
        lambda x: 1.0,
        lambda x: 1.0,
        lambda x: 0,
        extended_metrics=True,
    )

    log_container = []
    train_losses = []

    def _mock_logger(log_category, to_log, epoch_num):
        log_container.append((log_category, len(to_log), epoch_num))
        if log_category == LogCategory.TRAIN_METRICS:
            train_losses.append(to_log["loss"])

    io_handler_config = TrainingIOHandler.Config(
        checkpoint_dir=tmp_path,
        max_to_keep=5,
        save_debiased_ema=True,
        ema_decay=0.99,
        restore_checkpoint_if_exists=False,
        epoch_to_restore=None,
        restore_optimizer_state=False,
        clear_previous_checkpoints=False,
    )
    io_handler = TrainingIOHandler(io_handler_config)
    io_handler.attach_logger(_mock_logger)

    training_loop = TrainingLoop(
        train_dataset=train_set,
        validation_dataset=valid_set,
        force_field=_quadratic_ff,
        loss=loss,
        optimizer=optax.sgd(learning_rate=LEARNING_RATE),
        config=training_config,
        io_handler=io_handler,
    )

    # Check that the force field config was correctly updated
    assert training_loop.force_field.config.add_atomic_energies == (
        not use_formation_energies
    )

    training_loop.run()

    # Check that the best force field's config was restored
    assert training_loop.best_model.config.add_atomic_energies
    assert log_container == [
        (LogCategory.EVAL_METRICS, 7, 0),
        (LogCategory.BEST_MODEL, 2, 0),
        (LogCategory.TRAIN_METRICS, 10, 1),
        (LogCategory.SYSTEM_METRICS, 3, 1),
        (LogCategory.EVAL_METRICS, 7, 1),
        (LogCategory.BEST_MODEL, 2, 1),
        (LogCategory.TRAIN_METRICS, 10, 2),
        (LogCategory.SYSTEM_METRICS, 3, 2),
        (LogCategory.EVAL_METRICS, 7, 2),
        (LogCategory.BEST_MODEL, 2, 2),
    ]

    assert train_losses[0] > train_losses[1]
    assert sorted(os.listdir(tmp_path)) == ["dataset_info.json", "model"]
    assert sorted(os.listdir(tmp_path / "model")) == ["1", "2"]

    for epoch_number in [1, 2]:
        checkpoint_contents = sorted(os.listdir(tmp_path / "model" / str(epoch_number)))
        assert "training_state" in checkpoint_contents
        assert "params_ema" in checkpoint_contents

    # Now test inference with trained model
    num_nodes = graph.nodes.positions.shape[0]
    num_edges = graph.senders.shape[0]
    batched_graph = next(
        dynamically_batch(
            [graph], n_node=num_nodes + 1, n_edge=num_edges + 1, n_graph=2
        )
    )

    loaded_params = load_parameters_from_checkpoint(
        tmp_path / "model", _quadratic_ff.params, epoch_to_load=2
    )

    loaded_ff = ForceField(_quadratic_ff.predictor, loaded_params)
    result = jax.jit(loaded_ff)(batched_graph)
    assert result.forces.shape == (num_nodes + 1, 3)
    assert result.energy.shape == (2,)
    assert result.stress.shape == (2, 3, 3)

    # Make sure test set evaluation can be run without any exception raised
    training_loop.test(valid_set)


def test_best_params_saved_correctly(
    quadratic_force_field,
    setup_datasets_for_training,
    tmp_path,
):
    train_set, valid_set = setup_datasets_for_training

    training_config = TrainingLoop.Config(
        num_epochs=2,
        num_gradient_accumulation_steps=1,
        random_seed=42,
        ema_decay=0.99,
        use_ema_params_for_eval=True,
        eval_num_graphs=None,
        run_eval_at_start=True,
    )

    loss = MSELoss(lambda x: 1.0, lambda x: 1.0, lambda x: 0)

    log_container = []
    train_losses = []

    def _mock_logger(log_category, to_log, epoch_num):
        log_container.append((log_category, len(to_log), epoch_num))
        if log_category == LogCategory.TRAIN_METRICS:
            train_losses.append(to_log["loss"])

    io_handler_config = TrainingIOHandler.Config(
        checkpoint_dir=tmp_path,
        max_to_keep=5,
        save_debiased_ema=True,
        ema_decay=0.99,
        restore_checkpoint_if_exists=False,
        epoch_to_restore=None,
        restore_optimizer_state=False,
        clear_previous_checkpoints=False,
    )
    io_handler = TrainingIOHandler(io_handler_config)
    io_handler.attach_logger(_mock_logger)

    training_loop = TrainingLoop(
        train_dataset=train_set,
        validation_dataset=valid_set,
        force_field=quadratic_force_field,
        loss=loss,
        optimizer=optax.sgd(learning_rate=LEARNING_RATE),
        config=training_config,
        io_handler=io_handler,
    )

    training_loop.run()

    # Ensure that the training works
    assert train_losses[0] > train_losses[1]

    # Verify the best model params can be materialized without errors
    leaves, _ = jax.tree.flatten(training_loop.best_model.params)
    assert leaves[0] is not None


def test_graphdataset_multi_device_warning(caplog):
    """Multi-device mesh is collapsed to 1 device when a GraphDataset is present."""
    graph = Graph(
        nodes=np.zeros((2, 1), dtype=np.float32),
        edges=np.zeros((2, 1), dtype=np.float32),
        senders=np.array([0, 1], dtype=np.int32),
        receivers=np.array([1, 0], dtype=np.int32),
        n_node=np.array([2], dtype=np.int32),
        n_edge=np.array([2], dtype=np.int32),
        globals=np.array([0.0], dtype=np.float32),
    )
    dataset = GraphDataset(
        graphs=[graph],
        batch_size=1,
        max_n_node=3,
        max_n_edge=3,
        homogenize=False,
    )

    mock_mesh = MagicMock()
    mock_mesh.devices.flat = [MagicMock(), MagicMock()]

    is_parallel = TrainingLoop._dataset_yields_parallel_batches(dataset)
    assert is_parallel is False

    with caplog.at_level(logging.WARNING, logger="mlip"):
        new_mesh = TrainingLoop._restrict_mesh_for_graph_dataset(
            dataset, is_parallel, mock_mesh
        )

    assert "GraphDataset only supports single-device training" in caplog.text
    assert len(new_mesh.devices.flat) == 1


@pytest.mark.parametrize(
    "terminate_on_nan, expected_final_epoch",
    [(True, 1), (False, 3)],
    ids=["terminate", "keep_going"],
)
def test_training_stops_on_nan_when_enabled(
    quadratic_force_field,
    setup_datasets_for_training,
    tmp_path,
    terminate_on_nan,
    expected_final_epoch,
):
    """With `terminate_on_nan`, a non-finite training loss stops the loop after
    the current epoch instead of continuing to burn compute; when disabled, the
    loop runs to completion regardless."""
    train_set, valid_set = setup_datasets_for_training

    training_config = TrainingLoop.Config(
        num_epochs=3,
        run_eval_at_start=False,
        terminate_on_nan=terminate_on_nan,
    )

    loss = MSELoss(lambda x: 1.0, lambda x: 1.0, lambda x: 0, extended_metrics=True)

    io_handler = TrainingIOHandler(
        TrainingIOHandler.Config(
            checkpoint_dir=tmp_path,
            max_to_keep=5,
            save_debiased_ema=True,
            ema_decay=0.99,
            restore_checkpoint_if_exists=False,
            epoch_to_restore=None,
            restore_optimizer_state=False,
            clear_previous_checkpoints=False,
        )
    )

    training_loop = TrainingLoop(
        train_dataset=train_set,
        validation_dataset=valid_set,
        force_field=quadratic_force_field,
        loss=loss,
        optimizer=optax.sgd(learning_rate=LEARNING_RATE),
        config=training_config,
        io_handler=io_handler,
    )

    # Force every training step to report a non-finite loss.
    original_step = training_loop.training_step

    def nan_training_step(state, batch, epoch):
        new_state, metrics = original_step(state, batch, epoch)
        return new_state, {**metrics, "loss": float("nan")}

    training_loop.training_step = nan_training_step

    training_loop.run()

    assert training_loop.training_diverged is terminate_on_nan
    assert training_loop.epoch_number == expected_final_epoch


@pytest.mark.parametrize("step_settings", [[False, False], [True, False]])
def test_best_model_restores_each_chained_step_atomic_energies(
    polar_force_field, setup_datasets_for_training, tmp_path, step_settings
):
    """With atomic energies removed from the data, training switches them off on
    every step, and `best_model` must give each step of a chain its own setting
    back rather than the chain-level default."""
    train_set, valid_set = setup_datasets_for_training
    chained_ff = polar_force_field.replace_config(
        subconfig=[
            step.model_copy(update={"add_atomic_energies": setting})
            for step, setting in zip(polar_force_field.config.subconfig, step_settings)
        ]
    )
    chained_ff = _switch_on_formation_energies(chained_ff)

    training_loop = TrainingLoop(
        train_dataset=train_set,
        validation_dataset=valid_set,
        force_field=chained_ff,
        loss=HuberLoss(lambda x: 1.0, lambda x: 1.0, lambda x: 0),
        optimizer=optax.sgd(learning_rate=LEARNING_RATE),
        config=TrainingLoop.Config(num_epochs=1),
        io_handler=TrainingIOHandler(TrainingIOHandler.Config(checkpoint_dir=tmp_path)),
    )

    def _step_settings(force_field):
        return [step.add_atomic_energies for step in force_field.config.subconfig]

    assert _step_settings(training_loop.force_field) == [False, False]
    assert _step_settings(training_loop.best_model) == step_settings


def _external_charge_dataset(graph, charge):
    graph = graph.replace_globals(
        external_charges=np.array([[charge]]),
        external_charge_positions=np.array([[[0.0, 0.0, 6.0]]]),
    )
    return GraphDataset(
        [graph, graph], batch_size=1, max_n_node=25, max_n_edge=145, shuffle=False
    )


def _training_loop(force_field, train_set, validation_set, tmp_path):
    return TrainingLoop(
        train_dataset=train_set,
        validation_dataset=validation_set,
        force_field=force_field,
        loss=MSELoss(lambda x: 1.0, lambda x: 1.0, lambda x: 0),
        optimizer=optax.sgd(learning_rate=LEARNING_RATE),
        config=TrainingLoop.Config(num_epochs=1, run_eval_at_start=False),
        io_handler=TrainingIOHandler(TrainingIOHandler.Config(checkpoint_dir=tmp_path)),
    )


@pytest.mark.parametrize("split_with_charges", ["training", "validation", "test"])
def test_training_refuses_external_charges_for_a_model_that_ignores_them(
    quadratic_force_field, setup_system, tmp_path, split_with_charges
):
    """A model without a `Polar` step would silently fit, or be scored on, data
    whose external charges it never sees, while inference and simulation refuse
    them. Each split is checked once, before any batch is run."""
    _, graph = setup_system
    plain = _external_charge_dataset(graph, 0.0)
    charged = _external_charge_dataset(graph, 1.0)
    pick = {"training": plain, "validation": plain, "test": plain}
    pick[split_with_charges] = charged

    match = f"The {split_with_charges} dataset is incompatible.*external charges"
    with pytest.raises(ValueError, match=match):
        training_loop = _training_loop(
            quadratic_force_field, pick["training"], pick["validation"], tmp_path
        )
        training_loop.test(pick["test"])


def test_training_accepts_all_zero_external_charges_for_any_model(
    quadratic_force_field, setup_system, tmp_path
):
    """All-zero external charges apply no field, as in inference and simulation."""
    _, graph = setup_system
    dataset = _external_charge_dataset(graph, 0.0)
    training_loop = _training_loop(quadratic_force_field, dataset, dataset, tmp_path)
    training_loop.run()
    training_loop.test(dataset)


class _UnreportingDataset:
    """A dataset that does not report `has_nonzero_external_charges`, like a
    custom iterable of batches."""

    def __init__(self, dataset):
        self._dataset = dataset

    def __getattr__(self, name):
        if name == "has_nonzero_external_charges":
            raise AttributeError(name)
        return getattr(self._dataset, name)

    def __iter__(self):
        return iter(self._dataset)

    def __len__(self):
        return len(self._dataset)


@pytest.mark.parametrize("split_with_charges", ["training", "validation", "test"])
def test_training_checks_batches_of_a_dataset_that_does_not_report_charges(
    quadratic_force_field, setup_system, tmp_path, split_with_charges
):
    """A dataset that cannot report its external charges up front has its batches
    checked as they are run, rather than going unchecked."""
    _, graph = setup_system
    plain = _UnreportingDataset(_external_charge_dataset(graph, 0.0))
    charged = _UnreportingDataset(_external_charge_dataset(graph, 1.0))
    pick = {"training": plain, "validation": plain, "test": plain}
    pick[split_with_charges] = charged
    training_loop = _training_loop(
        quadratic_force_field, pick["training"], pick["validation"], tmp_path
    )

    match = f"The {split_with_charges} dataset is incompatible.*external charges"
    with pytest.raises(ValueError, match=match):
        training_loop.run()
        training_loop.test(pick["test"])


def test_polar_model_trains_on_external_charges(
    polar_force_field, setup_system, tmp_path
):
    """A chained `Polar` model trains on data carrying external charges."""
    atoms = setup_system[0].copy()
    atoms.info["external_charges"] = np.array([1.0, -0.5])
    atoms.info["external_charge_positions"] = atoms.positions.mean(0) + np.array([
        [0.0, 0.0, 6.0],
        [5.0, 0.0, 0.0],
    ])
    graph = Graph.from_chemical_system(
        ChemicalSystem.from_ase_atoms(atoms),
        polar_force_field.cutoff_distance,
        long_range_cutoff_angstrom=polar_force_field.long_range_cutoff_distance,
    ).replace_globals(charge=np.array([0.0]), spin_multiplicity=np.array([1]))
    dataset = GraphDataset(
        [graph, graph],
        batch_size=1,
        max_n_node=25,
        max_n_edge=145,
        max_n_edge_long_range=200,
        shuffle=False,
    )
    training_loop = TrainingLoop(
        train_dataset=dataset,
        validation_dataset=dataset,
        force_field=polar_force_field,
        loss=MSELoss(lambda x: 1.0, lambda x: 1.0, lambda x: 0),
        optimizer=optax.sgd(learning_rate=1e-3),
        config=TrainingLoop.Config(num_epochs=1, run_eval_at_start=False),
        io_handler=TrainingIOHandler(TrainingIOHandler.Config(checkpoint_dir=tmp_path)),
    )
    losses = []
    original_step = training_loop.training_step

    def recording_step(state, batch, epoch):
        new_state, metrics = original_step(state, batch, epoch)
        losses.append(float(metrics["loss"]))
        return new_state, metrics

    training_loop.training_step = recording_step

    training_loop.run()

    assert len(losses) == 2
    assert np.all(np.isfinite(losses))
