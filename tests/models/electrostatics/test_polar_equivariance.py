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

import e3nn_jax as e3nn
import jax
import jax.numpy as jnp
import numpy as np

from mlip.data.chemical_system import ChemicalSystem
from mlip.graph import Graph
from mlip.models.mace.network import Mace

# The equilibrated `electrostatic_source` is not exactly rotation-equivariant, and
# cannot be: MACE-POLAR builds an l=1 Gaussian as a forward finite difference of two
# l=0 Gaussians displaced along the lab axes (Batatia et al. 2026, SI Eq. 58-60; our
# `expand_dipole_source_charges` / `copy_pair_distances`). That basis does not
# co-rotate with the molecule, so the error is first order in the offset `a` and
# vanishes as `a -> 0`. The reference implementation behaves identically: driven
# standalone on the same geometry, both converge as exactly O(a) with no residual
# floor.
#
# Hence this test asserts the convergence *order* rather than a fixed tolerance. The
# order is independent of both the fixture offset and each backbone's initialization
# magnitude, and it is what separates the benign truncation from a real bug: a
# lab-frame `1o` component convention error gives a constant error at every offset
# (slope ~0) that a tolerance would pass off as "somewhat too large".
_OFFSETS = (0.4, 0.2, 0.1, 0.05)

# First order is 1.0. The bound is loose downwards to tolerate the higher-order
# contamination carried by backbones furthest from the asymptotic regime, and has no
# upper bound: a faster scheme (e.g. a central difference, O(a^2)) is an improvement
# and must not fail. A constant error lands near slope 0 and fails.
_MIN_CONVERGENCE_ORDER = 0.8

# Do not extend the window below ~0.05: the `p / a` division in the offset-monopole
# expansion amplifies round-off, and in float32 the error stops converging and rises
# again below `a ~ 0.025`. That floor is numerical, not structural.


def _lr_graph(atoms, dataset_info):
    """Build a long-range graph (needed by the cycle) with charge/spin globals."""
    cs = ChemicalSystem.from_ase_atoms(atoms)
    graph = Graph.from_chemical_system(
        cs, dataset_info.graph_cutoff_angstrom, long_range_cutoff_angstrom=5.0
    )
    return graph.replace_globals(
        charge=jnp.array([0.0]), spin_multiplicity=jnp.array([1])
    )


def _source_equivariance_error(
    build_polar_model, network, cfg, dataset_info, graph, rotation, offset
):
    """Relative deviation of `electrostatic_source` from Wigner-D covariance.

    Only `source_dipole_epsilon` is varied: it is the offset used by the potential
    convolution, which is the only path feeding the source. (`field_dipole_epsilon`
    belongs to the Hartree energy, which the source does not depend on.)

    Normalised by the source magnitude, since equivariance is scale-invariant and
    the backbones' source magnitudes span three orders of magnitude.
    """
    model = build_polar_model(network, cfg, dataset_info, source_dipole_epsilon=offset)
    params = model.init(jax.random.PRNGKey(42), graph)
    rotated = graph.replace_nodes(positions=graph.nodes.positions @ rotation)

    original = model.apply(params, graph).nodes.features["electrostatic_source"]
    turned = model.apply(params, rotated).nodes.features["electrostatic_source"]

    expected = original.array @ original.irreps.D_from_matrix(rotation)
    scale = float(np.max(np.abs(original.array)))
    return float(np.max(np.abs(turned.array - expected))) / scale


def test_electrostatic_source_equivariance_is_first_order_in_the_offset(
    build_polar_model, mace_config, dataset_info, setup_system
):
    """The source's rotational error must vanish (at least) first order in the offset.

    A structural symmetry break elsewhere in the cycle, or a lab-frame component
    convention error, produces an error that does not shrink with the offset and so
    fails here regardless of its absolute size.

    Run on MACE only: the tail is backbone-agnostic, and the one backbone-specific
    step, reading each backbone's `1o` latent components, is pinned per source kind
    by `test_raw_vector_source_is_equivariant`.
    """
    atoms, _ = setup_system
    graph = _lr_graph(atoms, dataset_info)

    # Random proper rotation, passive convention: p_row @ R (e3nn's D_from_matrix(R)
    # encodes the Wigner-D for the active rotation R, matching p -> p @ R).
    rotation = e3nn.rand_matrix(jax.random.PRNGKey(7))

    errors = [
        _source_equivariance_error(
            build_polar_model, Mace, mace_config, dataset_info, graph, rotation, offset
        )
        for offset in _OFFSETS
    ]
    reported = ", ".join(f"a={o:g}: {e:.2e}" for o, e in zip(_OFFSETS, errors))

    assert all(np.isfinite(errors)), f"non-finite error ({reported})"
    assert all(e > 0.0 for e in errors), f"zero error ({reported})"

    # Fitted log-log slope over the whole window, rather than per-step ratios, so a
    # single noisy step cannot fail an otherwise first-order sequence.
    order = float(np.polyfit(np.log(_OFFSETS), np.log(errors), 1)[0])
    assert order > _MIN_CONVERGENCE_ORDER, (
        "Source equivariance error does not vanish with the "
        f"finite-difference offset (fitted order {order:.2f}, expected "
        f">{_MIN_CONVERGENCE_ORDER}). A constant error means a symmetry break "
        f"that is not the offset-monopole truncation -- suspect a lab-frame `1o` "
        f"component convention error. Measured: {reported}"
    )
