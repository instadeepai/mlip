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

import jax
import numpy as np
import pytest
from ase import Atoms

from mlip.models import ForceField
from mlip.models.inference_context import InferenceContext
from mlip.models.mace.network import Mace
from mlip.simulation.ase.mlip_ase_calculator import MLIPForceFieldASECalculator
from mlip.typing.properties import Properties

EDGE_CAPACITY_MULTIPLIER = 1.5
PROPS = Properties(energy=True, forces=True)


@pytest.fixture
def water():
    return Atoms("OH2", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])


def _calculator(atoms, force_field):
    return MLIPForceFieldASECalculator(atoms, EDGE_CAPACITY_MULTIPLIER, force_field)


def test_calculator_applies_the_inference_context(mace_config, dataset_info, water):
    force_field = ForceField.from_mlip_network(
        Mace(
            config=mace_config.model_copy(update={"predict_partial_charges": True}),
            dataset_info=dataset_info,
        ),
        PROPS,
        seed=0,
    ).replace_inference_context(InferenceContext(charge=0))

    atoms = water
    atoms.calc = _calculator(atoms, force_field)

    assert np.isfinite(atoms.get_potential_energy())
    assert np.all(np.isfinite(atoms.get_forces()))


def _with_external_charges(atoms, num_charges):
    """A copy of `atoms` with `num_charges` external charges 6+ Angstrom away.

    `num_charges=None` gives a copy without the `atoms.info` keys at all.
    """
    atoms = atoms.copy()
    atoms.info["charge"] = 0
    atoms.info["spin_multiplicity"] = 1
    if num_charges is not None:
        offsets = np.zeros((num_charges, 3))
        offsets[:, 0] = 6.0
        offsets[:, 1] = np.arange(num_charges)
        atoms.info["external_charges"] = np.linspace(-0.5, 0.5, num_charges)
        atoms.info["external_charge_positions"] = atoms.positions.mean(0) + offsets
    return atoms


def _energy(calculator, atoms):
    calculator.calculate(atoms, ["energy"])
    return calculator.results["energy"]


def test_calculator_reuses_compilation_when_external_count_changes(
    polar_force_field, setup_system
):
    """Changing the number of external charges within the capacity (including to
    and from none) keeps the input shapes, so the model is traced once."""
    atoms = setup_system[0]
    calculator = _calculator(_with_external_charges(atoms, 4), polar_force_field)
    # Count traces of a function of this test's own: the jit cache size of the
    # calculator's function depends on what earlier tests compiled.
    num_traces = 0

    def counting_calculate(graph):
        nonlocal num_traces
        num_traces += 1
        return polar_force_field.calculate(graph)

    calculator.model_apply_fun = jax.jit(counting_calculate)

    # Capacity is ceil(1.5 * 4) = 6.
    for num_charges in (4, 2, 6, None, 3):
        energy = _energy(calculator, _with_external_charges(atoms, num_charges))
        assert np.isfinite(energy)
    assert calculator.current_external_charge_capacity == 6
    assert num_traces == 1

    _energy(calculator, _with_external_charges(atoms, 7))
    assert calculator.current_external_charge_capacity == 11
    assert num_traces == 2


def test_calculator_external_padding_leaves_energy_unchanged(
    polar_force_field, setup_system
):
    """Zero-charge padding contributes nothing: a structure evaluated within a
    large capacity matches one evaluated at a capacity close to its own count."""
    atoms = _with_external_charges(setup_system[0], 2)
    tight = _calculator(atoms, polar_force_field)
    roomy = _calculator(_with_external_charges(setup_system[0], 8), polar_force_field)

    # Capacities are sized from the constructor's structure, like the edges.
    assert tight.current_external_charge_capacity == 3
    assert roomy.current_external_charge_capacity == 12
    np.testing.assert_allclose(_energy(roomy, atoms), _energy(tight, atoms), rtol=1e-5)
    assert roomy.current_external_charge_capacity == 12


def test_calculator_recomputes_when_only_external_charges_change(
    polar_force_field, setup_system
):
    """ASE's change detection ignores `atoms.info`, where external charges live,
    so new charges on unmoved atoms must still invalidate the cached results."""
    atoms = _with_external_charges(setup_system[0], 2)
    atoms.calc = _calculator(atoms, polar_force_field)
    before = atoms.get_potential_energy()

    atoms.info["external_charges"] = 2.0 * atoms.info["external_charges"]

    assert not np.isclose(atoms.get_potential_energy(), before)


def test_calculator_warns_that_external_charge_forces_are_unused(
    polar_force_field, setup_system
):
    """The forces on the external charges are a reference label the simulation
    neither uses nor updates."""
    atoms = _with_external_charges(setup_system[0], 2)
    expected = _energy(_calculator(atoms, polar_force_field), atoms)

    atoms.info["external_charge_forces"] = np.zeros((2, 3))
    with pytest.warns(UserWarning, match="neither uses nor updates"):
        calculator = _calculator(atoms, polar_force_field)

    np.testing.assert_allclose(_energy(calculator, atoms), expected)


def test_calculator_rejects_mismatched_external_charge_forces(
    polar_force_field, setup_system
):
    atoms = _with_external_charges(setup_system[0], 2)
    atoms.info["external_charge_forces"] = np.zeros((3, 3))

    with pytest.raises(ValueError, match="External charge forces must have shape"):
        _calculator(atoms, polar_force_field)


@pytest.mark.parametrize("key", ["external_charges", "external_charge_positions"])
def test_calculator_recomputes_when_external_charges_change_in_place(
    polar_force_field, setup_system, key
):
    """`Atoms.copy` shares the `atoms.info` arrays, so the calculator must keep its
    own copy to notice charges or positions edited in place."""
    atoms = _with_external_charges(setup_system[0], 2)
    atoms.calc = _calculator(atoms, polar_force_field)
    before = atoms.get_potential_energy()

    atoms.info[key] *= 2.0

    assert not np.isclose(atoms.get_potential_energy(), before)


def test_calculator_rejects_external_charges_for_a_non_polar_model(
    mace_config, dataset_info, water
):
    """A model without a `Polar` step must refuse external charges on any
    structure, not only on the one the calculator was built with."""
    force_field = ForceField.from_mlip_network(
        Mace(config=mace_config, dataset_info=dataset_info), PROPS, seed=0
    )
    calculator = _calculator(water, force_field)

    with pytest.raises(ValueError, match="external charges"):
        calculator.calculate(_with_external_charges(water, 2), ["energy"])


def test_calculator_accepts_all_zero_external_charges_for_a_non_polar_model(
    mace_config, dataset_info, water
):
    """All-zero external charges apply no field, so any model takes them."""
    force_field = ForceField.from_mlip_network(
        Mace(config=mace_config, dataset_info=dataset_info), PROPS, seed=0
    )
    atoms = _with_external_charges(water, 2)
    atoms.info["external_charges"] = np.zeros(2)
    calculator = _calculator(water, force_field)

    assert np.isfinite(_energy(calculator, atoms))


def test_calculator_checks_external_charges_once(
    polar_force_field, setup_system, monkeypatch
):
    """Whether the model takes an external field cannot change between steps, so
    the check runs on the first structure carrying one only."""
    calls = []
    check = ForceField.check_external_charges_compatible

    def counting_check(self, *args, **kwargs):
        calls.append(1)
        return check(self, *args, **kwargs)

    monkeypatch.setattr(ForceField, "check_external_charges_compatible", counting_check)
    atoms = setup_system[0]
    calculator = _calculator(_with_external_charges(atoms, None), polar_force_field)
    for num_charges in (None, 2, 3, 2):
        _energy(calculator, _with_external_charges(atoms, num_charges))

    assert len(calls) == 1


@pytest.mark.parametrize("allow_nodes_to_change", [False, True])
@pytest.mark.parametrize("field_from_start", [True, False])
def test_calculator_accepts_external_charges_for_a_model_requiring_stress(
    polar_force_field, setup_system, allow_nodes_to_change, field_from_start
):
    """The calculator never returns a stress, so a model that computes one still
    takes an external field, whether on the structure it is built with or on a
    later one."""
    force_field = polar_force_field.replace_required_properties(
        Properties(energy=True, forces=True, stress=True)
    )
    with_field = _with_external_charges(setup_system[0], 2)
    initial = (
        with_field
        if field_from_start
        else _with_external_charges(setup_system[0], None)
    )
    calculator = MLIPForceFieldASECalculator(
        initial,
        EDGE_CAPACITY_MULTIPLIER,
        force_field,
        allow_nodes_to_change=allow_nodes_to_change,
    )

    assert np.isfinite(_energy(calculator, with_field))


@pytest.mark.parametrize("num_charges", [2, None])
def test_calculator_rejects_an_unseen_total_charge_on_a_later_structure(
    mace_config, dataset_info, build_polar_model, setup_system, num_charges
):
    """With fixed nodes, the total charge is the one input checked by the
    constructor that can still change on a later structure, with or without an
    external field, so a value the model never saw is refused rather than
    predicted for."""
    force_field = ForceField.from_mlip_network(
        build_polar_model(
            Mace,
            mace_config.model_copy(
                update={"num_layers": 1, "use_total_charge_embedding": True}
            ),
            dataset_info.model_copy(update={"long_range_cutoff_angstrom": 5.0}),
            num_layers=1,
        ),
        PROPS,
        seed=0,
    )
    atoms = _with_external_charges(setup_system[0], num_charges)
    calculator = _calculator(atoms, force_field)

    later = atoms.copy()
    later.info["charge"] = 5
    with pytest.raises(ValueError, match="total charge"):
        calculator.calculate(later, ["energy"])
