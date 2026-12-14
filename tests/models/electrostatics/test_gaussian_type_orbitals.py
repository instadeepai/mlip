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
from numpy.testing import assert_allclose

from mlip.models.electrostatics.gaussian_type_orbitals import GaussianTypeOrbitals


@pytest.mark.parametrize("sigma", [1.0, 0.5])
@pytest.mark.parametrize("degree", [0, 1])
def test_gto_multipoles_normalization_matches_closed_form(sigma, degree, cl_sigma):
    gto = GaussianTypeOrbitals(
        sigmas=[sigma], max_l=1, normalization_scheme="multipoles"
    )
    value = float(gto.coefficients[0, degree])
    assert value == pytest.approx(cl_sigma(degree, sigma, "multipoles"), rel=1e-6)


def test_gto_none_scheme_is_unit():
    gto = GaussianTypeOrbitals(sigmas=[0.7, 1.3], max_l=1, normalization_scheme="none")
    np.testing.assert_allclose(np.asarray(gto.coefficients), np.ones((2, 2)))


def test_gto_num_radial():
    gto = GaussianTypeOrbitals(sigmas=[0.5, 1.0, 2.0], max_l=1)
    assert gto.num_radial == 3


@pytest.mark.parametrize("sigma", [1.0, 1.5])
def test_self_energy_constants_match_reference(sigma, reference_self_energy_constants):
    gto = GaussianTypeOrbitals(
        sigmas=[sigma], max_l=1, normalization_scheme="multipoles"
    )
    got = np.asarray(gto.self_energy_constants())
    assert got.shape == (1, 2)
    assert_allclose(got[0], reference_self_energy_constants(sigma, 1), rtol=1e-4)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sigmas": [1.0], "max_l": -1},
        {"sigmas": [1.0], "max_l": 1, "normalization_scheme": "bogus"},
        {"sigmas": [-1.0], "max_l": 1},
    ],
)
def test_gto_create_validation_raises(kwargs):
    with pytest.raises(ValueError):
        GaussianTypeOrbitals(**kwargs)
