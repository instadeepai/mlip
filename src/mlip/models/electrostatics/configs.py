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

from typing import Literal

from pydantic import NonNegativeFloat, PositiveInt, model_validator
from typing_extensions import Self

from mlip.models.mlip_network import MLIPNetworkConfig


class PolarConfig(MLIPNetworkConfig):
    """Polar electrostatics hyperparameters.

    Attributes:
        num_channels: Multiplicity of the canonical `latent` this tail consumes,
            i.e. it expects `{num_channels}x0e + {num_channels}x1o`. The backbone's
            `latent_projection` must be set to match. Default is 64.
        source_gto_widths: Source (density) GTO widths; single-element list.
        field_gto_widths: Target/receiver GTO widths (e.g. [1.5, 3.0]).
        num_layers: Number of field-update iterations (U), at least 1. Default 2.
        resolve_spin: Whether sources/potentials are spin-resolved. Default True.
        source_dipole_epsilon: Finite-difference offset (Angstrom) for the
            potential/field convolution in the cycle. Default 0.1.
        field_dipole_epsilon: Finite-difference offset (Angstrom) for the Hartree
            energy. Default 0.02 -- the reference uses a smaller offset for the
            energy than for the field.
        external_charge_gto_width: Gaussian width (Angstrom) of the external
            charges in `globals.external_charges`. `None` (default) uses the
            source width, so an external charge acts exactly like an atom's
            monopole; 0 treats them as point charges.
        include_self_interaction: Add analytic Gaussian self-energy. Default True.
        readout_hidden_irreps: Gated-readout irreps of the update block.
        mlp_hidden_dims: Hidden widths of the update block's descriptor MLP.
        field_feature_norms: Per-(l, width) divisors for the potential features,
            indexed `[l*num_gto_widths + j]`
            (length `2 * len(field_gto_widths)`); None -> all ones.
        fukui_weight_mode: Fukui weight normalization for the field-update
            cycle. `softmax` (default) gives non-negative weights and is
            numerically robust. `signed` (signed-sum) reproduces the MACE-POLAR
            implementation, but it amplifies float32 rounding when the per-graph
            signed sum is near zero (see `fukui_signed_weights`), so its results
            can depend on which other structures share the batch.
        add_non_local_energy: Whether to emit the learned non-local energy
            correction. Default True.
        non_local_energy_mlp_hidden_dims: Hidden widths of the non-local energy
            readout MLP. Default (128, 128, 128).
        long_range_edge_chunk_size: If set, the long-range edges of the Hartree
            energy are summed in chunks of this size, avoiding XLA compilation errors
            on large long-range edge counts and bounding their memory (also when
            differentiating). Default is None.
        external_charge_chunk_size: If set, the applied potential and energy of
            `globals.external_charges` are computed over chunks of this many
            charges, which bounds their `[num_nodes, M, ...]` intermediates (also
            when differentiating) for large external environments, such as the MM
            charges of a QM/MM system. Default is None.
        deterministic_scatter_ops: Whether to use deterministic scatter operations
            in the forward pass, ensuring deterministic energy outputs. Setting to
            `True` makes prediction slower. Default is `False`.
    """

    resolve_spin: bool = True
    num_layers: PositiveInt = 2
    fukui_weight_mode: Literal["softmax", "signed"] = "softmax"

    num_channels: int = 64

    source_gto_widths: list[float]
    field_gto_widths: list[float]

    source_dipole_epsilon: float = 0.1
    field_dipole_epsilon: float = 0.02
    external_charge_gto_width: NonNegativeFloat | None = None

    include_self_interaction: bool = True
    readout_hidden_irreps: str = "64x0e + 32x1o"
    mlp_hidden_dims: tuple[int, ...] = (64, 64, 64)
    field_feature_norms: list[float] | None = None
    add_non_local_energy: bool = True
    non_local_energy_mlp_hidden_dims: tuple[int, ...] = (128, 128, 128)

    long_range_edge_chunk_size: PositiveInt | None = None
    external_charge_chunk_size: PositiveInt | None = None
    deterministic_scatter_ops: bool = False

    @model_validator(mode="after")
    def _validate_source_gto_widths(self) -> Self:
        # The source density is smeared by a single Gaussian: `Polar` reads only the
        # first width, so any further entry would be silently ignored.
        if len(self.source_gto_widths) != 1:
            raise ValueError(
                "source_gto_widths must hold exactly one width, got "
                f"{len(self.source_gto_widths)}."
            )
        return self

    @model_validator(mode="after")
    def _validate_field_feature_norms(self) -> Self:
        if self.field_feature_norms is not None:
            expected = 2 * len(self.field_gto_widths)
            if len(self.field_feature_norms) != expected:
                raise ValueError(
                    "field_feature_norms must have length "
                    f"2 * len(field_gto_widths) = {expected}, got "
                    f"{len(self.field_feature_norms)}."
                )
        return self

    @property
    def uses_external_charges(self) -> bool:
        """The polar tail couples its sources to `globals.external_charges`."""
        return True
