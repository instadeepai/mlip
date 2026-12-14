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
import jax.numpy as jnp
import numpy as np


def safe_norm(
    x: jax.Array, axis: int | None = None, keepdims: bool = False
) -> jax.Array:
    """nan-safe norm."""
    x2 = jnp.sum(x**2, axis=axis, keepdims=keepdims)
    return jnp.where(x2 == 0.0, 0.0, jnp.where(x2 == 0, 1.0, x2) ** 0.5)


def safe_divide(x: jax.Array, y: jax.Array) -> jax.Array:
    """Divide two arrays but return zero where the denominator is zero."""
    return jnp.where(y == 0.0, 0.0, x / y)


def numpy_safe_divide(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """NumPy `safe_divide`: zero where the denominator is zero, without warnings."""
    out = np.zeros(np.broadcast(x, y).shape, dtype=np.result_type(x, y, float))
    return np.divide(x, y, out=out, where=y != 0)
