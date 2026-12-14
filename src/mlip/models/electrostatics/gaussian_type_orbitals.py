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

from collections.abc import Sequence

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from jax.scipy.special import gamma, gammainc, gammaln

from mlip.models.electrostatics.electrostatic_utils import EPSILON_0

_NORMALIZATION_SCHEMES = ("multipoles", "receiver", "none")


@struct.dataclass
class GaussianTypeOrbitals:
    r"""Parametrized Gaussian-Type-Orbital basis for the charge/spin density.

    Owns the *fixed* basis definition used by MACE-POLAR-style electrostatics: the
    Gaussian widths `sigmas` (one radial function `n=1` per width) and the
    precomputed, explicit coefficients `N_nl` (uniform across `l`).

    GTOs are more commonly parametrized by an exponent :math:`\alpha` via the
    radial factor :math:`\exp(-\alpha r^2)`. Here we instead store the Gaussian
    width :math:`\sigma`, which parametrizes the same radial factor as
    :math:`\exp(-r^2 / (2 \sigma^2))`. The two are therefore related by

    .. math::

        \alpha = \frac{1}{2 \sigma^2} \quad\Longleftrightarrow\quad
        \sigma = \frac{1}{\sqrt{2 \alpha}}

    so a large :math:`\sigma` (broad, diffuse orbital) corresponds to a small
    exponent :math:`\alpha`, and vice versa.

    This stage holds only the parametrization; the offset-monopole expansion,
    screened Coulomb kernel, field convolution, and Hartree energy are later stages.
    """

    sigmas: jax.Array  # [num_radial]
    coefficients: jax.Array  # [num_radial, max_l + 1]
    max_l: int = struct.field(pytree_node=False)
    normalization_scheme: str = struct.field(pytree_node=False)

    def __init__(
        self,
        sigmas: Sequence[float] | jax.Array,
        max_l: int,
        normalization_scheme: str = "multipoles",
        coefficients: jax.Array | None = None,
    ) -> None:
        """Build a basis, validating inputs and precomputing normalization.

        Intended for config/setup time, where `sigmas` is a concrete sequence.
        Input validation runs host-side (via `numpy`) so that this constructor
        is also safe when Flax `setup()` evaluates it inside a jit trace, where
        `jnp` operations on constant sigmas would otherwise become tracers.

        Args:
            sigmas: Gaussian widths, shape `[num_radial]` (strictly positive).
            max_l: Maximum angular momentum (inclusive, non-negative).
            normalization_scheme: One of `"multipoles"`, `"receiver"`, `"none"`.
            coefficients: Precomputed coefficients; not for user code. Exists only
                so JAX pytree reconstruction can round-trip them through this
                constructor. Leave `None` to derive them from `sigmas` and the
                scheme.
        """
        if coefficients is None:
            if max_l < 0:
                raise ValueError(f"max_l must be non-negative, got {max_l}.")
            if normalization_scheme not in _NORMALIZATION_SCHEMES:
                raise ValueError(
                    f"Unknown normalization scheme '{normalization_scheme}'. "
                    f"Expected one of {_NORMALIZATION_SCHEMES}."
                )
            # Validate host-side on the concrete input: this branch only runs
            # for fresh (config-time) construction, never on the pytree
            # round-trip (which supplies `coefficients`). Using `numpy` avoids
            # concretizing a tracer when Flax `setup()` runs this in a trace.
            sigmas_host = np.asarray(sigmas, dtype=float)
            if sigmas_host.ndim != 1:
                raise ValueError(f"sigmas must be 1D, got shape {sigmas_host.shape}.")
            if not np.all(sigmas_host > 0):
                raise ValueError("All sigmas must be strictly positive.")

        sigmas = jnp.asarray(sigmas, dtype=float)
        if coefficients is None:
            coefficients = self._compute_gto_coefficients(
                sigmas, max_l, normalization_scheme
            )
        object.__setattr__(self, "sigmas", sigmas)
        object.__setattr__(self, "coefficients", coefficients)
        object.__setattr__(self, "max_l", max_l)
        object.__setattr__(self, "normalization_scheme", normalization_scheme)

    @property
    def num_radial(self) -> int:
        """Number of radial functions (one per sigma)."""
        return self.sigmas.shape[0]

    @staticmethod
    def _compute_gto_coefficients(
        sigmas: jax.Array, max_l: int, scheme: str
    ) -> jax.Array:
        """Closed-form GTO normalization coefficients `N_nl`.

        Each coefficient depends on `(radial function, l)` only; consumers
        broadcast over `m`.

        Args:
            sigmas: Gaussian widths, shape `[num_radial]`.
            max_l: Maximum angular momentum (inclusive).
            scheme: One of `"multipoles"`, `"receiver"`, `"none"`.

        Returns:
            Coefficients, shape `[num_radial, max_l + 1]`.
        """
        degrees = jnp.arange(max_l + 1)  # [max_l + 1]
        sigmas = sigmas[:, None]  # [num_radial, 1]
        if scheme == "multipoles":
            degree_part = (
                jnp.sqrt(4 * jnp.pi / (2 * degrees + 1))
                * 2 ** ((2 * degrees + 1) / 2)
                * jnp.exp(gammaln((2 * degrees + 3) / 2))
            )
            denominator = degree_part * sigmas ** (2 * degrees + 3)
        elif scheme == "receiver":
            degree_part = 2 ** ((degrees + 1) / 2) * jnp.exp(gammaln((degrees + 3) / 2))
            denominator = degree_part * sigmas ** (degrees + 3)
        else:  # "none" — validated by the caller
            return jnp.ones((sigmas.shape[0], max_l + 1))
        return 1.0 / denominator

    @staticmethod
    def _gto_radial_overlap_f1(
        r: jax.Array, degree: int, sigma: jax.Array
    ) -> jax.Array:
        """Radial Gaussian-Coulomb overlap term `F1` (from Polar `gto_utils.py`).

        `F1` and `F2` are the two additive pieces of the radial Coulomb overlap of
        a GTO density with the potential it generates (its self-interaction),
        obtained by splitting the radial integral at the field point `r`. `F1` is
        the interior contribution (source density at radii `<= r`, hence the lower
        incomplete gamma weighted by `r**(-(l+1))`). It is used only by
        :meth:`self_energy_constants`, which evaluates `F1 + F2` on a radial grid
        and numerically integrates it to obtain the per-`(radial, l)` self-energy
        constants added back to the Hartree energy.

        The reference's `- gammainc(l+1.5, 0) * gamma(l+0.5)` term is dropped: the
        lower incomplete gamma at 0 vanishes.

        Args:
            r: Radial grid points.
            degree: Angular momentum `l`.
            sigma: Gaussian width.

        Returns:
            The `F1` overlap term evaluated on `r`.
        """
        lower_incomplete = gammainc(
            (2 * degree + 3) / 2, 0.5 * r**2 / sigma**2
        ) * gamma((2 * degree + 3) / 2)
        return (
            2 ** (degree + 0.5)
            * sigma ** (2 * degree + 3)
            * lower_incomplete
            * r ** (-(degree + 1))
        )

    @staticmethod
    def _gto_radial_overlap_f2(
        r: jax.Array, degree: int, sigma: jax.Array
    ) -> jax.Array:
        """Radial Gaussian-Coulomb overlap term `F2` (from Polar `gto_utils.py`).

        The counterpart of :meth:`_gto_radial_overlap_f1`: `F2` is the exterior
        contribution to the radial Coulomb self-overlap (source density at radii
        `> r`, the Gaussian tail). Summed with `F1` it forms the radial integrand
        that :meth:`self_energy_constants` integrates numerically; this helper is
        used nowhere else.

        Args:
            r: Radial grid points.
            degree: Angular momentum `l`.
            sigma: Gaussian width.

        Returns:
            The `F2` overlap term evaluated on `r`.
        """
        return sigma**2 * r**degree * jnp.exp(-0.5 * r**2 / sigma**2)

    def self_energy_constants(self) -> jax.Array:
        """Per-`(radial, l)` GTO self-energy overlap constants.

        The constants `c_l` add the analytic Gaussian self-energy back to the
        Hartree energy (see
        :func:`~mlip.models.electrostatics.electrostatic_utils.compute_hartree_energy`).
        Requires the `"multipoles"` scheme (both source and receiver of the self
        term are multipoles-normalised). Computed once host-side by numerical
        integration; call at setup time, not inside a jitted function.

        Returns:
            Constants of shape `[num_radial, max_l + 1]`.

        Raises:
            ValueError: If the basis is not `"multipoles"`-normalised, or if
                `max_l < 1`.
        """
        if self.normalization_scheme != "multipoles":
            raise ValueError(
                "self_energy_constants requires the 'multipoles' normalization "
                f"scheme, got '{self.normalization_scheme}'."
            )
        if self.max_l < 1:
            raise ValueError(
                f"self_energy_constants requires max_l >= 1, got {self.max_l}."
            )
        field_constant = 1.0 / EPSILON_0
        constants = []
        for i_s in range(self.num_radial):
            sigma = self.sigmas[i_s]
            grid = jnp.linspace(1e-4, 10.0 * sigma, 10000)
            per_l = []
            for degree in range(self.max_l + 1):
                overlap = self._gto_radial_overlap_f1(
                    grid, degree, sigma
                ) + self._gto_radial_overlap_f2(grid, degree, sigma)
                integrand = (
                    grid ** (degree + 2) * jnp.exp(-0.5 * grid**2 / sigma**2) * overlap
                )
                value = jnp.trapezoid(integrand, grid)
                prefactor = field_constant / (2 * degree + 1)
                c_l = self.coefficients[i_s, degree]  # C_l(sigma, multipoles)
                per_l.append(c_l * c_l * prefactor * value)
            constants.append(jnp.stack(per_l))
        return jnp.stack(constants)  # [num_radial, max_l + 1]
