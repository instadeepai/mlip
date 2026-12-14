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

from mlip.models.config import MLIPNetworkConfig
from mlip.models.electrostatics.configs import PolarConfig
from mlip.models.mace.config import MaceConfig


def test_backbone_electrostatic_defaults_are_off():
    cfg = MaceConfig()
    assert cfg.use_coulomb_term is False
    assert cfg.predict_partial_charges is False
    assert cfg.use_total_charge_embedding is False


def test_coulomb_term_forces_partial_charges():
    cfg = MaceConfig(use_coulomb_term=True)
    assert cfg.use_coulomb_term is True
    assert cfg.predict_partial_charges is True


def test_polar_config_requires_gto_widths():
    """The GTO widths have no defaults, so they must be supplied explicitly."""
    with pytest.raises(ValueError):
        PolarConfig()


def test_polar_config_is_mlip_network_config():
    cfg = PolarConfig(source_gto_widths=[1.5], field_gto_widths=[1.5, 3.0])
    assert isinstance(cfg, MLIPNetworkConfig)
    assert cfg.num_layers == 2


def test_polar_config_rejects_zero_layers(make_polar_config):
    """No field-update cycle leaves no potential for the non-local energy block."""
    with pytest.raises(ValueError, match="num_layers"):
        make_polar_config(num_channels=8, num_layers=0)


@pytest.mark.parametrize("source_gto_widths", [[], [1.5, 3.0]])
def test_polar_config_requires_a_single_source_width(
    make_polar_config, source_gto_widths
):
    """`Polar` only reads the first source width, so any other count is refused."""
    with pytest.raises(ValueError, match="exactly one width"):
        make_polar_config(num_channels=8, source_gto_widths=source_gto_widths)


def test_backbone_configs_do_not_use_external_charges(mace_config):
    """Every network config answers `uses_external_charges`; only `Polar` says yes."""
    assert mace_config.uses_external_charges is False
