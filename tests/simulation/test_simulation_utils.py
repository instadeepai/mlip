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
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms

from mlip.models.inference_context import InferenceContext
from mlip.models.mace.config import MaceConfig
from mlip.models.sequential_mlip_network import SequentialMLIPNetworkConfig
from mlip.simulation.utils import resolve_charge_and_spin_multiplicity


def _make_atoms(charge=None, partial_charges=None, spin_multiplicity=None) -> Atoms:
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1]])
    if charge is not None:
        atoms.info["charge"] = charge
    if partial_charges is not None:
        atoms.info["partial_charges"] = partial_charges
    if spin_multiplicity is not None:
        atoms.info["spin_multiplicity"] = spin_multiplicity
    return atoms


def _force_field_with(config, inference_context=None):
    """Stand-in force field; only `inference_context` is read off it."""
    return SimpleNamespace(config=config, inference_context=inference_context)


def _plain_force_field():
    return _force_field_with(MaceConfig())


def _charge_force_field():
    return _force_field_with(MaceConfig(use_total_charge_embedding=True))


def _polar_force_field(make_polar_config, resolve_spin: bool = True):
    """A chained backbone + spin-resolved polar tail, as the tail is used."""
    backbone = MaceConfig(latent_projection="8x0e + 8x1o")
    tail = make_polar_config(num_channels=8, resolve_spin=resolve_spin)
    return _force_field_with(SequentialMLIPNetworkConfig(subconfig=[backbone, tail]))


def test_both_globals_resolved_for_a_plain_backbone():
    """Every graph is taken to carry a charge and a spin, whatever the model reads.

    A plain backbone consumes neither, but the structure still gets both so the
    graphs a simulation builds are uniform.
    """
    atoms = resolve_charge_and_spin_multiplicity(
        _make_atoms(), _plain_force_field(), True, True
    )

    assert atoms.info["charge"] == 0
    assert atoms.info["spin_multiplicity"] == 1


@pytest.mark.parametrize("set_none_to_zero,expected", [(True, 0), (False, None)])
def test_resolve_charge_when_input_has_none(set_none_to_zero, expected):
    """With the flag off, a missing charge is left for the model to reject."""
    result = resolve_charge_and_spin_multiplicity(
        _make_atoms(), _charge_force_field(), set_none_to_zero, True
    )
    assert result.info.get("charge") == expected


def test_resolve_charge_unchanged_when_already_set():
    atoms = _make_atoms(charge=2)
    resolve_charge_and_spin_multiplicity(
        atoms,
        _charge_force_field(),
        set_none_charge_to_zero=False,
        set_none_spin_multiplicity_to_one=True,
    )
    assert atoms.info["charge"] == 2


def test_resolve_charge_derives_from_partial_charges():
    atoms = _make_atoms(partial_charges=np.array([0.4, 0.7, -0.2]))
    resolve_charge_and_spin_multiplicity(
        atoms,
        _charge_force_field(),
        set_none_charge_to_zero=False,
        set_none_spin_multiplicity_to_one=True,
    )
    assert atoms.info["charge"] == 1


def test_resolve_charge_handles_list_of_atoms():
    atoms_list = [_make_atoms(), _make_atoms(charge=1)]
    result = resolve_charge_and_spin_multiplicity(
        atoms_list,
        _charge_force_field(),
        set_none_charge_to_zero=True,
        set_none_spin_multiplicity_to_one=True,
    )
    assert result[0].info["charge"] == 0
    assert result[1].info["charge"] == 1


def test_spin_resolved_model_gets_both_globals_defaulted(make_polar_config):
    """A spin-resolved polar tail reads both; both are defaulted here."""
    atoms = resolve_charge_and_spin_multiplicity(
        _make_atoms(), _polar_force_field(make_polar_config), True, True
    )

    assert atoms.info["charge"] == 0
    assert atoms.info["spin_multiplicity"] == 1


@pytest.mark.parametrize("model", ["polar", "plain"])
def test_spin_left_unset_when_not_defaulting_it(make_polar_config, model):
    """Opting out of the default leaves a missing spin for the model to reject."""
    force_field = (
        _polar_force_field(make_polar_config)
        if model == "polar"
        else _plain_force_field()
    )
    atoms = resolve_charge_and_spin_multiplicity(
        _make_atoms(charge=0),
        force_field,
        set_none_charge_to_zero=True,
        set_none_spin_multiplicity_to_one=False,
    )
    assert "spin_multiplicity" not in atoms.info


def test_explicit_globals_are_preserved(make_polar_config):
    atoms = _make_atoms(charge=-1, spin_multiplicity=3)
    result = resolve_charge_and_spin_multiplicity(
        atoms, _polar_force_field(make_polar_config), True, True
    )

    assert result.info["charge"] == -1
    assert result.info["spin_multiplicity"] == 3


def test_globals_supplied_by_an_inference_context_are_left_to_it():
    """A context tags the globals onto every graph, so the structure keeps none.

    Resolving them onto `atoms.info` as well would warn about defaults the
    context is about to override.
    """
    ff = _force_field_with(
        MaceConfig(), inference_context=InferenceContext(charge=-1, spin_multiplicity=3)
    )
    atoms = resolve_charge_and_spin_multiplicity(_make_atoms(), ff, True, True)

    assert "charge" not in atoms.info
    assert "spin_multiplicity" not in atoms.info


def test_a_context_supplying_only_the_charge_still_resolves_the_spin():
    ff = _force_field_with(MaceConfig(), inference_context=InferenceContext(charge=-1))
    atoms = resolve_charge_and_spin_multiplicity(_make_atoms(), ff, True, True)

    assert "charge" not in atoms.info
    assert atoms.info["spin_multiplicity"] == 1


def test_defaulting_warns_once_per_call_not_once_per_structure(caplog):
    """A batched simulation defaults many structures but says so once.

    The resolver runs per structure, so warning there would emit one line per
    input -- hundreds for a batched run, all identical.
    """
    caplog.set_level(logging.WARNING)
    atoms_list = [_make_atoms() for _ in range(5)]

    resolve_charge_and_spin_multiplicity(atoms_list, _plain_force_field(), True, True)

    charge_warnings = [
        record
        for record in caplog.records
        if "no total charge assigned" in record.getMessage()
    ]
    assert len(charge_warnings) == 1
    assert "5 structure(s)" in charge_warnings[0].getMessage()


def test_the_defaulting_warning_can_be_silenced(caplog):
    """Raising the `mlip` level silences it without changing behaviour."""
    caplog.set_level(logging.ERROR, logger="mlip")

    atoms = resolve_charge_and_spin_multiplicity(
        _make_atoms(), _plain_force_field(), True, True
    )

    assert caplog.records == []
    assert atoms.info["charge"] == 0
    assert atoms.info["spin_multiplicity"] == 1


def test_no_warning_for_structures_that_specify_their_globals(caplog):
    caplog.set_level(logging.WARNING)

    resolve_charge_and_spin_multiplicity(
        _make_atoms(charge=-1, spin_multiplicity=3), _plain_force_field(), True, True
    )

    assert caplog.records == []


def test_no_charge_warning_when_it_is_derived_from_partial_charges(caplog):
    """A derived total charge is not a defaulted one, so it is not warned about."""
    caplog.set_level(logging.WARNING)

    atoms = resolve_charge_and_spin_multiplicity(
        _make_atoms(partial_charges=np.array([0.4, 0.7, -0.2]), spin_multiplicity=1),
        _plain_force_field(),
        True,
        True,
    )

    assert atoms.info["charge"] == 1
    assert caplog.records == []
