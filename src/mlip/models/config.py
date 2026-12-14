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


from pydantic import BaseModel

from mlip.typing.fields import Irreps


class MLIPNetworkConfig(BaseModel):
    """Base class for all `MLIPNetwork` configs.

    Used (1) for typing wherever any of the `MLIPNetwork` configs are accepted, and
    (2) for shared config values that this library requires a model config to have.

    Attributes:
        add_atomic_energies: Whether to add atomic energies to the final energies.
                             Default is `True`.
        latent_projection: Optional target space to project final latent features to.
                           Different backbones may have different implementations,
                           e.g. when processing scalars / vectors separately. If None
                           (the default) does nothing.
    """

    add_atomic_energies: bool = True
    latent_projection: Irreps | None = None

    @property
    def uses_external_charges(self) -> bool:
        """Whether the network consumes `globals.external_charges`.

        `False` for backbones; overridden by
        :class:`~mlip.models.electrostatics.configs.PolarConfig` and aggregated over
        the steps of a
        :class:`~mlip.models.sequential_mlip_network.SequentialMLIPNetworkConfig`.
        """
        return False

    def _accepts_update(self, name: str) -> bool:
        """Whether updating `name` on this config would reach anything.

        Overridden by
        :class:`~mlip.models.sequential_mlip_network.SequentialMLIPNetworkConfig`,
        which routes an update to the steps that hold the field rather than
        declaring it itself.
        """
        return name in type(self).model_fields
