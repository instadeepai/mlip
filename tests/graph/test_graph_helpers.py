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

import dataclasses
from copy import deepcopy

import numpy as np
import pytest

import mlip.graph.batching_helpers as batching_helpers
from mlip.data.graph_dataset_builder import GraphDataset
from mlip.data.helpers.data_prefetching import ParallelGraphDataset
from mlip.graph.batching_helpers import (
    batch_graphs,
    pad_external_charges,
    pad_with_graphs,
)
from mlip.graph.graph import GraphGlobals
from mlip.graph.mask_helpers import get_graph_padding_mask, get_node_padding_mask


def test_graph_batching(setup_system):
    atoms, graph = setup_system

    _graph_mask = get_graph_padding_mask(graph)
    assert _graph_mask.shape == (1,)
    assert _graph_mask[0]

    _node_mask = get_node_padding_mask(graph)
    assert _node_mask.shape == (len(atoms),)
    assert _node_mask.all()

    batched_graph = batch_graphs([graph, deepcopy(graph), deepcopy(graph)])

    assert batched_graph.nodes.positions.shape == (len(atoms) * 3, 3)
    assert batched_graph.nodes.atomic_numbers.shape == (len(atoms) * 3,)
    assert batched_graph.globals.cell.shape == (3, 3, 3)
    assert batched_graph.globals.energy.shape == (3,)
    assert batched_graph.senders.shape == (len(graph.senders) * 3,)

    _graph_mask = get_graph_padding_mask(batched_graph)
    assert _graph_mask.shape == (3,)
    assert list(_graph_mask) == [True, True, False]  # last one is considered padding

    _node_mask = get_node_padding_mask(batched_graph)
    assert _node_mask.shape == (len(atoms) * 3,)
    # Nodes of last graph are considered padding
    assert list(_node_mask) == [True] * len(atoms) * 2 + [False] * len(atoms)


def test_graph_padding(setup_system):
    _, graph = setup_system

    # Original graph has 10 nodes and 68 edges.
    padded_graph = pad_with_graphs(graph, n_node=17, n_edge=84, n_graph=4)

    assert padded_graph.nodes.positions.shape == (17, 3)
    assert padded_graph.nodes.atomic_numbers.shape == (17,)
    assert padded_graph.senders.shape == (84,)
    assert padded_graph.receivers.shape == (84,)

    assert list(padded_graph.n_node) == [10, 7, 0, 0]
    assert list(padded_graph.n_edge) == [68, 16, 0, 0]

    assert list(get_graph_padding_mask(padded_graph)) == [True, False, False, False]
    assert list(get_node_padding_mask(padded_graph)) == [True] * 10 + [False] * 7


def test_global_pad_factories_covers_all_data_fields():
    """Guard against adding a new optional global field but forgetting to register
    it in `_GLOBAL_PAD_FACTORIES`, which would re-introduce the cryptic batching
    error for mixed datasets."""
    non_data_fields = {
        "cell",  # always present
        "weight",  # always present
        "non_corrected_charge",  # set by model during inference
        "dataset_idx",  # set in multi-dataset mode only
        "sample_hessian_rows",  # set by Hessian batching logic
        "is_dummy_for_init",  # internal init graph marker
        "external_charges",  # zero-padded to a common count by pad_external_charges
        "external_charge_positions",  # idem
        "external_charge_forces",  # idem
        "features",  # dict, handled separately
    }
    all_field_names = {f.name for f in dataclasses.fields(GraphGlobals)}
    assert (
        all_field_names - set(batching_helpers._GLOBAL_PAD_FACTORIES) - non_data_fields
        == set()
    )


def test_error_is_raised_if_mask_computed_on_stacked_graph(setup_system):
    _, graph = setup_system

    dataset = GraphDataset([graph] * 5, batch_size=2, max_n_node=25, max_n_edge=145)
    parallel_dataset = ParallelGraphDataset(dataset, 2)

    assert len(parallel_dataset) == 3

    for stacked_batch in parallel_dataset:
        with pytest.raises(ValueError):
            get_graph_padding_mask(stacked_batch)
        with pytest.raises(ValueError):
            get_node_padding_mask(stacked_batch)


def _with_external(graph, charges, positions):
    return graph.replace_globals(
        external_charges=np.asarray([charges], dtype=float),
        external_charge_positions=np.asarray([positions], dtype=float).reshape(
            1, -1, 3
        ),
    )


def test_pad_external_charges_noop_without_external(make_customizable_graph):
    graphs = [make_customizable_graph(3, 4), make_customizable_graph(2, 2)]
    assert pad_external_charges(graphs) is graphs


def test_pad_external_charges_common_count(make_customizable_graph):
    g_two = _with_external(
        make_customizable_graph(3, 4), [1.0, -1.0], [[0, 0, 5], [0, 0, -5]]
    )
    g_one = _with_external(make_customizable_graph(2, 2), [0.5], [[3, 0, 0]])
    g_none = make_customizable_graph(2, 2)

    padded = pad_external_charges([g_two, g_one, g_none])

    for g in padded:
        assert g.globals.external_charges.shape == (1, 2)
        assert g.globals.external_charge_positions.shape == (1, 2, 3)
    np.testing.assert_allclose(padded[1].globals.external_charges, [[0.5, 0.0]])
    np.testing.assert_allclose(padded[2].globals.external_charges, [[0.0, 0.0]])

    batched = batch_graphs(padded)
    assert batched.globals.external_charges.shape == (3, 2)
    padded_batch = pad_with_graphs(
        batched, n_node=int(batched.n_node.sum()) + 1, n_edge=20, n_graph=5
    )
    assert padded_batch.globals.external_charges.shape == (5, 2)
    np.testing.assert_allclose(padded_batch.globals.external_charges[3:], 0.0)


def test_pad_external_charges_pads_forces(make_customizable_graph):
    """Forces are zero-padded with the charges, and zero-filled for graphs whose
    external charges carry no forces, so all graphs batch together."""
    g_two = _with_external(
        make_customizable_graph(3, 4), [1.0, -1.0], [[0, 0, 5], [0, 0, -5]]
    )
    g_two = g_two.replace_globals(
        external_charge_forces=np.asarray([[[0.1, 0, 0], [0, 0.2, 0]]])
    )
    g_one = _with_external(make_customizable_graph(2, 2), [0.5], [[3, 0, 0]])
    g_one = g_one.replace_globals(external_charge_forces=np.asarray([[[0.1, 0, 0]]]))
    padded = pad_external_charges([g_two, g_one])

    for g in padded:
        assert g.globals.external_charge_forces.shape == (1, 2, 3)
    np.testing.assert_allclose(
        padded[0].globals.external_charge_forces, [[[0.1, 0, 0], [0, 0.2, 0]]]
    )
    np.testing.assert_allclose(
        padded[1].globals.external_charge_forces, [[[0.1, 0, 0], [0, 0, 0]]]
    )
    assert batch_graphs(padded).globals.external_charge_forces.shape == (2, 2, 3)


def test_pad_external_charges_fills_missing_forces_with_nan(
    make_customizable_graph, caplog
):
    """Graphs lacking external charge forces get NaN forces on their own charges
    (the sentinel losses mask) and zeros on the padding, with a warning."""
    g_with_forces = _with_external(
        make_customizable_graph(3, 4), [1.0, -1.0], [[0, 0, 5], [0, 0, -5]]
    ).replace_globals(external_charge_forces=np.asarray([[[0.1, 0, 0], [0, 0.2, 0]]]))
    g_without_forces = _with_external(make_customizable_graph(2, 2), [0.5], [[3, 0, 0]])
    g_without_charges = make_customizable_graph(2, 2)

    with caplog.at_level("WARNING", logger="mlip"):
        padded = pad_external_charges([
            g_with_forces,
            g_without_forces,
            g_without_charges,
        ])

    assert "2 of 3 graphs carry no external_charge_forces" in caplog.text
    np.testing.assert_allclose(
        padded[1].globals.external_charge_forces, [[[np.nan] * 3, [0, 0, 0]]]
    )
    np.testing.assert_allclose(
        padded[2].globals.external_charge_forces, np.zeros((1, 2, 3))
    )
    assert [g.globals.features["num_charges"].item() for g in padded] == [2, 1, 0]
    assert batch_graphs(padded).globals.external_charge_forces.shape == (3, 2, 3)


def test_pad_external_charges_twice_keeps_the_real_counts(make_customizable_graph):
    """Padding already padded graphs, as merging datasets does, keeps the count of
    real charges rather than recording the padded one."""
    g_two = _with_external(
        make_customizable_graph(3, 4), [1.0, -1.0], [[0, 0, 5], [0, 0, -5]]
    ).replace_globals(external_charge_forces=np.asarray([[[0.1, 0, 0], [0, 0.2, 0]]]))
    g_one = _with_external(
        make_customizable_graph(2, 2), [0.5], [[3, 0, 0]]
    ).replace_globals(external_charge_forces=np.asarray([[[0.1, 0, 0]]]))

    padded = pad_external_charges(pad_external_charges([g_two, g_one]), num_charges=4)

    assert [g.globals.features["num_charges"].item() for g in padded] == [2, 1]


def test_pad_external_charges_without_forces(make_customizable_graph):
    """When no graph carries forces, none are zero-filled, so the batch has no
    external charge force labels to train on."""
    g_two = _with_external(
        make_customizable_graph(3, 4), [1.0, -1.0], [[0, 0, 5], [0, 0, -5]]
    )
    g_one = _with_external(make_customizable_graph(2, 2), [0.5], [[3, 0, 0]])
    g_none = make_customizable_graph(2, 2)

    padded = pad_external_charges([g_two, g_one, g_none])

    for g in padded:
        assert g.globals.external_charge_forces is None
    assert batch_graphs(padded).globals.external_charge_forces is None


def test_pad_external_charges_to_given_count(make_customizable_graph):
    g_one = _with_external(make_customizable_graph(2, 2), [0.5], [[3, 0, 0]])
    g_none = make_customizable_graph(2, 2)

    padded = pad_external_charges([g_one, g_none], num_charges=4)

    for g in padded:
        assert g.globals.external_charges.shape == (1, 4)
        assert g.globals.external_charge_positions.shape == (1, 4, 3)
    np.testing.assert_allclose(padded[0].globals.external_charges, [[0.5, 0, 0, 0]])
    np.testing.assert_allclose(padded[1].globals.external_charges, 0.0)


def test_pad_external_charges_given_count_without_charges(make_customizable_graph):
    """A target count pads even when no graph carries external charges."""
    padded = pad_external_charges([make_customizable_graph(2, 2)], num_charges=2)

    assert padded[0].globals.external_charges.shape == (1, 2)


def test_pad_external_charges_refuses_to_truncate(make_customizable_graph):
    g_two = _with_external(
        make_customizable_graph(3, 4), [1.0, -1.0], [[0, 0, 5], [0, 0, -5]]
    )

    with pytest.raises(ValueError, match="num_charges"):
        pad_external_charges([g_two], num_charges=1)
