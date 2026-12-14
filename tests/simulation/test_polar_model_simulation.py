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

import numpy as np
import pytest

from mlip.models.inference_context import InferenceContext
from mlip.simulation.ase.ase_simulation_engine import ASESimulationEngine
from mlip.simulation.enums import SimulationType
from mlip.simulation.jax_md.jax_md_simulation_engine import JaxMDSimulationEngine

# A model with a long-range tail only reaches an engine if three separate pieces
# agree, and each has its own unit tests that pass without the others:
#
#   * the JAX-MD graph builder carries `globals.spin_multiplicity` at all,
#   * `resolve_charge_and_spin_multiplicity` puts charge/spin onto `atoms.info`,
#   * the ASE calculator routes through `ForceField.calculate` so an attached
#     `InferenceContext` is applied rather than silently dropped.
#
# Nothing else in the suite runs a polar model through an engine, so revert any
# one of those and the other two still look healthy. These tests are the only
# thing that fails.


def _ase_config():
    return ASESimulationEngine.Config(
        simulation_type=SimulationType.MD,
        num_steps=2,
        snapshot_interval=1,
        timestep_fs=0.5,
        temperature_kelvin=300.0,
    )


def _jax_md_config():
    return JaxMDSimulationEngine.Config(
        simulation_type=SimulationType.MD,
        num_steps=2,
        snapshot_interval=1,
        num_episodes=1,
        timestep_fs=0.5,
    )


@pytest.mark.parametrize(
    "engine_cls,make_config",
    [(ASESimulationEngine, _ase_config), (JaxMDSimulationEngine, _jax_md_config)],
)
def test_polar_model_simulates_with_globals_on_the_structure(
    engine_cls, make_config, polar_force_field, setup_system
):
    """The spin comes from `atoms.info`, so the strict default is satisfied."""
    atoms = setup_system[0].copy()
    atoms.info["charge"] = 0
    atoms.info["spin_multiplicity"] = 1

    engine = engine_cls(atoms, polar_force_field, make_config())
    engine.run()

    assert np.all(np.isfinite(engine.state.positions))


@pytest.mark.parametrize(
    "engine_cls,make_config",
    [(ASESimulationEngine, _ase_config), (JaxMDSimulationEngine, _jax_md_config)],
)
def test_polar_model_simulates_with_an_inference_context(
    engine_cls, make_config, polar_force_field, setup_system
):
    """The globals come from an `InferenceContext` instead of the structure.

    The structures carry neither, and both defaulting knobs are pinned off, so
    nothing else can be supplying them -- if the context were dropped this would
    raise rather than quietly simulate a neutral singlet.
    """
    atoms = setup_system[0].copy()
    # `setup_system` is session-scoped and the resolver writes into `atoms.info`,
    # so a test that handed it the shared object may have stamped these on. The
    # context has to be the only source of them here, or this passes vacuously.
    atoms.info.pop("charge", None)
    atoms.info.pop("spin_multiplicity", None)

    force_field = polar_force_field.replace_inference_context(
        InferenceContext(charge=0, spin_multiplicity=1)
    )
    config = make_config().model_copy(
        update={
            "set_none_charge_to_zero": False,
            "set_none_spin_multiplicity_to_one": False,
        }
    )

    engine = engine_cls(atoms, force_field, config)
    engine.run()

    assert np.all(np.isfinite(engine.state.positions))


@pytest.mark.parametrize(
    "engine_cls,make_config",
    [(ASESimulationEngine, _ase_config), (JaxMDSimulationEngine, _jax_md_config)],
)
def test_polar_model_simulates_when_defaulting_the_spin(
    engine_cls, make_config, polar_force_field, setup_system
):
    """Opting into the lenient defaults, with bare structures.

    The third route to the same place, and the one a user gets by flipping the
    config knobs rather than touching their inputs.
    """
    atoms = setup_system[0].copy()
    config = make_config().model_copy(
        update={
            "set_none_charge_to_zero": True,
            "set_none_spin_multiplicity_to_one": True,
        }
    )

    engine = engine_cls(atoms, polar_force_field, config)
    engine.run()

    assert np.all(np.isfinite(engine.state.positions))


def _strict(make_config):
    return make_config().model_copy(
        update={
            "set_none_charge_to_zero": False,
            "set_none_spin_multiplicity_to_one": False,
        }
    )


@pytest.mark.parametrize(
    "engine_cls,make_config",
    [(ASESimulationEngine, _ase_config), (JaxMDSimulationEngine, _jax_md_config)],
)
def test_plain_model_simulates_without_globals_when_not_defaulting(
    engine_cls, make_config, mace_force_field, setup_system
):
    """A model that reads neither global needs neither, even with defaulting off."""
    atoms = setup_system[0].copy()
    atoms.info.pop("charge", None)
    atoms.info.pop("spin_multiplicity", None)

    engine = engine_cls(atoms, mace_force_field, _strict(make_config))
    engine.run()

    assert np.all(np.isfinite(engine.state.positions))
    assert "charge" not in atoms.info
    assert "spin_multiplicity" not in atoms.info


@pytest.mark.parametrize(
    "engine_cls,make_config",
    [(ASESimulationEngine, _ase_config), (JaxMDSimulationEngine, _jax_md_config)],
)
@pytest.mark.parametrize(
    "info,missing",
    [({}, "charge"), ({"charge": 0}, "spin_multiplicity")],
)
def test_polar_model_rejects_a_missing_global_when_not_defaulting(
    engine_cls, make_config, polar_force_field, setup_system, info, missing
):
    """With defaulting off, the polar tail itself reports the missing global."""
    atoms = setup_system[0].copy()
    atoms.info.pop("charge", None)
    atoms.info.pop("spin_multiplicity", None)
    atoms.info.update(info)

    with pytest.raises(ValueError, match=f"globals.{missing} field, but it is None"):
        engine = engine_cls(atoms, polar_force_field, _strict(make_config))
        engine.run()


def test_polar_model_simulates_batched_systems_with_external_charges(
    polar_force_field, setup_system
):
    """Batched JAX-MD over systems with different (or no) external charges.

    Batching pads the external-charge globals with numpy, and the engine closes
    over that base graph while the per-graph node counts are traced, so the
    external-charge terms must index them as JAX arrays.
    """
    external = [
        ([1.0, -0.5], [[0.0, 0.0, 6.0], [5.0, 0.0, 0.0]]),
        ([0.7], [[0.0, 6.0, 0.0]]),
        None,
    ]
    systems = []
    for charges_and_offsets in external:
        atoms = setup_system[0].copy()
        atoms.info["charge"] = 0
        atoms.info["spin_multiplicity"] = 1
        if charges_and_offsets is not None:
            charges, offsets = charges_and_offsets
            atoms.info["external_charges"] = np.asarray(charges)
            atoms.info["external_charge_positions"] = atoms.positions.mean(
                axis=0
            ) + np.asarray(offsets)
        systems.append(atoms)

    engine = JaxMDSimulationEngine(systems, polar_force_field, _jax_md_config())
    engine.run()

    assert np.all(np.isfinite(engine.state.positions))


def test_jax_md_rejects_external_charges_with_a_cell(polar_force_field, setup_system):
    """JAX-MD treats any cell as a periodic box, even with `pbc=False`, while
    external charges are only defined for open boundaries."""
    atoms = setup_system[0].copy()
    atoms.info["charge"] = 0
    atoms.info["spin_multiplicity"] = 1
    atoms.info["external_charges"] = np.array([1.0])
    atoms.info["external_charge_positions"] = atoms.positions.mean(0) + [[6.0, 0, 0]]
    atoms.cell = np.eye(3) * 20.0
    atoms.pbc = False

    with pytest.raises(ValueError, match="external charges"):
        JaxMDSimulationEngine(atoms, polar_force_field, _jax_md_config())


@pytest.mark.parametrize("charges", [np.array([0.0]), None])
def test_jax_md_accepts_absent_or_all_zero_external_charges_with_a_cell(
    polar_force_field, setup_system, charges
):
    """All-zero external charges apply no field, nor do charges set to `None`,
    so a cell is no conflict."""
    atoms = setup_system[0].copy()
    atoms.info["charge"] = 0
    atoms.info["spin_multiplicity"] = 1
    atoms.info["external_charges"] = charges
    if charges is not None:
        atoms.info["external_charge_positions"] = atoms.positions.mean(0) + [
            [6.0, 0, 0]
        ]
    atoms.cell = np.eye(3) * 20.0
    atoms.pbc = False

    JaxMDSimulationEngine(atoms, polar_force_field, _jax_md_config())


def test_polar_model_simulates_a_single_system_with_external_charges(
    polar_force_field, setup_system
):
    """Single-system JAX-MD appends a dummy graph at every step, which needs its
    own (zero) row of external charges."""
    atoms = setup_system[0].copy()
    atoms.info["charge"] = 0
    atoms.info["spin_multiplicity"] = 1
    atoms.info["external_charges"] = np.array([1.0, -0.5])
    atoms.info["external_charge_positions"] = atoms.positions.mean(axis=0) + np.array([
        [0.0, 0.0, 6.0],
        [5.0, 0.0, 0.0],
    ])

    engine = JaxMDSimulationEngine(atoms, polar_force_field, _jax_md_config())
    engine.run()

    assert np.all(np.isfinite(engine.state.positions))
