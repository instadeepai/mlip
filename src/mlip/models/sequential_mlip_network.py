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


import dataclasses
from collections.abc import Mapping
from typing import Any, Self

import flax.linen as nn
from pydantic import SerializeAsAny

from mlip.data.dataset_info import DatasetInfo
from mlip.graph import Graph
from mlip.models.config import MLIPNetworkConfig
from mlip.models.inference_context import InferenceContext
from mlip.models.mlip_network import MLIPNetwork
from mlip.typing import ModelParameters
from mlip.typing.properties import Properties

# Flax names each sub-network after the `networks` list `setup` assigns them to,
# so step `i`'s parameters live under `networks_{i}`.
_STEP_PARAM_PREFIX = "networks_"


def check_single_charge_source(networks: list[MLIPNetwork]) -> None:
    """Refuse a chain in which several steps produce partial charges.

    The steps share the single `partial_charges` node feature, so a later charge
    source would silently overwrite an earlier one, along with the input of a
    Coulomb term computed from it. Two charge-based electrostatics methods (e.g. a
    Coulomb term and a polar tail) would also count the long-range energy twice.

    Raises:
        ValueError: If more than one step predicts partial charges or uses a
            Coulomb term.
    """
    charge_sources = [
        type(network).__name__
        for network in networks
        if network.available_properties.partial_charges
        or getattr(network.config, "use_coulomb_term", False)
    ]
    if len(charge_sources) > 1:
        raise ValueError(
            "Only one network in a chain may produce partial charges, got "
            f"{', '.join(charge_sources)}. With a polar tail, set "
            "`predict_partial_charges=False` and `use_coulomb_term=False` on the "
            "backbone."
        )


class SequentialMLIPNetworkConfig(MLIPNetworkConfig):
    """Config for :class:`SequentialMLIPNetwork`.

    Wraps the ordered configs of the sub-networks in a proper Pydantic model
    (rather than a bare list) so it behaves like every other model config,
    e.g. it supports `model_copy` as used by `ForceField.replace_config`.

    The `add_atomic_energies` and `latent_projection` fields inherited from
    :class:`MLIPNetworkConfig` are unused on the chain itself: each step reads its
    own. Read them from `subconfig`; updating them through `model_copy` reaches
    the steps.

    Attributes:
        subconfig: The configs of the sub-networks, in evaluation order. Each
               entry is paired positionally with `SequentialMLIPNetwork`'s
               `model_types` to build the corresponding sub-network.
    """

    subconfig: list[SerializeAsAny[MLIPNetworkConfig]]

    @property
    def deterministic_scatter_ops(self) -> bool:
        """Whether any step asks for deterministic scatter operations."""
        return any(
            getattr(step, "deterministic_scatter_ops", False) for step in self.subconfig
        )

    @property
    def use_coulomb_term(self) -> bool:
        """Whether any step contributes a Coulomb energy term."""
        return any(getattr(step, "use_coulomb_term", False) for step in self.subconfig)

    @property
    def use_total_charge_embedding(self) -> bool:
        """Whether any step embeds the total charge; see :attr:`use_coulomb_term`."""
        return any(
            getattr(step, "use_total_charge_embedding", False)
            for step in self.subconfig
        )

    @property
    def uses_external_charges(self) -> bool:
        """Whether any step consumes `globals.external_charges`."""
        return any(step.uses_external_charges for step in self.subconfig)

    def model_copy(
        self, *, update: Mapping[str, Any] | None = None, deep: bool = False
    ) -> Self:
        """Return a copy of this chain, routing `update` to the steps."""
        if not update:
            return super().model_copy(update=update, deep=deep)

        own = {
            name: value
            for name, value in update.items()
            if name in type(self).model_fields
        }
        for_steps = {
            name: value for name, value in update.items() if name != "subconfig"
        }

        unreachable = {name for name in for_steps if not self._accepts_update(name)}
        if unreachable:
            raise ValueError(
                "Neither this chain nor any of its steps declares the field(s) "
                f"{sorted(unreachable)}, so updating them would have no effect."
            )

        shared_fields = set(MLIPNetworkConfig.model_fields)
        ambiguous = {
            name
            for name in for_steps
            if name not in shared_fields
            and not isinstance(getattr(type(self), name, None), property)
            and sum(step._accepts_update(name) for step in self.subconfig) > 1
        }
        if ambiguous:
            declared_by = "; ".join(
                f"{name}: "
                + ", ".join(
                    type(step).__name__
                    for step in self.subconfig
                    if step._accepts_update(name)
                )
                for name in sorted(ambiguous)
            )
            raise ValueError(
                "Refusing to broadcast a field that several steps declare "
                "themselves, since the same name need not mean the same thing on "
                f"each of them ({declared_by}). Only the fields "
                "`MLIPNetworkConfig` declares, and those this chain aggregates "
                "in a property, are known to be shared. Update "
                'the steps explicitly instead, e.g. `update={"subconfig": [...]}`.'
            )

        if for_steps:
            own["subconfig"] = [
                step.model_copy(
                    update={
                        name: value
                        for name, value in for_steps.items()
                        if step._accepts_update(name)
                    }
                )
                for step in update.get("subconfig", self.subconfig)
            ]

        return super().model_copy(update=own, deep=deep)

    def _accepts_update(self, name: str) -> bool:
        """A field the chain itself declares, or one any step can take."""
        return name in type(self).model_fields or any(
            step._accepts_update(name) for step in self.subconfig
        )


class SequentialMLIPNetwork(MLIPNetwork):
    """Chains several :class:`MLIPNetwork` instances, applied in order.

    Each step receives the graph the previous one returned, so a step's inputs
    are whatever features its predecessors added. This wrapper stays agnostic
    about what those features are: a step that requires one (e.g.
    :class:`~mlip.models.electrostatics.polar.Polar` needs `latent`)
    validates its own input rather than having the contract encoded here.

    Attributes:
        config: The :class:`SequentialMLIPNetworkConfig` holding the ordered
                nested configs in its `subconfig` field.
        dataset_info: The single :class:`DatasetInfo` object that will be
                      propagated across all steps.
        model_types: The :class:`MLIPNetwork` subclasses to instantiate for each
                     step, in the same order.
    """

    Config = SequentialMLIPNetworkConfig

    config: SequentialMLIPNetworkConfig
    dataset_info: DatasetInfo
    model_types: tuple[type[MLIPNetwork], ...]

    @classmethod
    def chain_networks(cls, mlip_networks: list[MLIPNetwork]) -> Self:
        """Build the chain that evaluates the given networks in order.

        This is an alternative constructor letting callers pass the networks they
        want evaluated rather than assembling the wrapper themselves: the `subconfig`
        configs and the `model_types` they pair with are derived here from the
        networks' own configs and types, and the single `dataset_info` the chain
        propagates to every step is taken from the first network.

        Args:
            mlip_networks: The networks to evaluate in order.

        Returns:
            The chain wrapping the given networks.

        Raises:
            ValueError: If the list is empty; if the networks do not all share the
                same :class:`~mlip.data.dataset_info.DatasetInfo`, which the chain
                propagates to every step; or if a network other than the last has
                no `latent_projection`, leaving the next one without a `latent` to
                read.
        """
        if not mlip_networks:
            raise ValueError("`mlip_networks` cannot be an empty list of networks.")

        dataset_info = mlip_networks[0].dataset_info
        for network in mlip_networks[1:]:
            if network.dataset_info != dataset_info:
                raise ValueError(
                    "All chained networks must share the same `dataset_info`, but "
                    f"{type(network).__name__} differs from "
                    f"{type(mlip_networks[0]).__name__}."
                )

        # We ensure that all chained networks but the last have latent_projection set.
        for network in mlip_networks[:-1]:
            if network.config.latent_projection is None:
                raise ValueError(
                    f"{type(network).__name__} is chained before another network but "
                    "has no `latent_projection`. Set `latent_projection` on its "
                    "config to the irreps the following network expects."
                )

        return cls(
            config=SequentialMLIPNetworkConfig(
                subconfig=[network.config for network in mlip_networks]
            ),
            dataset_info=dataset_info,
            model_types=tuple(type(network) for network in mlip_networks),
        )

    @nn.nowrap
    def _build_steps(self) -> list[MLIPNetwork]:
        """Build the sub-networks from `model_types` and `config.subconfig`.

        Shared by `setup` and by the properties below, which are queried while the
        module is still unbound (e.g. `ForceField.from_mlip_network` reads
        `available_properties` before `init`) and so cannot use `self.networks`.

        `@nn.nowrap` is required, not decorative: Flax manages ordinary module
        methods, and a sub-module constructed inside a managed method adopts
        `self` as its parent -- which fails with a bare `AssertionError` when
        `self` has no scope yet. Opting out keeps this a plain Python helper.
        """
        steps = self.config.subconfig
        if len(self.model_types) != len(steps):
            raise ValueError(
                f"Got {len(steps)} step configs but {len(self.model_types)} "
                "model types; they are paired positionally and must match."
            )
        networks = [
            model_type(config=cfg, dataset_info=self.dataset_info)
            for model_type, cfg in zip(self.model_types, steps)
        ]
        check_single_charge_source(networks)
        return networks

    @property
    def available_properties(self) -> Properties:
        """The union of what the steps can compute.

        Delegated rather than inherited: the base default advertises neither
        `partial_charges` nor anything a step adds, so requiring those from a
        chained model would be rejected by `ForceField.validate_properties`.
        """
        per_step = [network.available_properties for network in self._build_steps()]
        return Properties(**{
            field.name: any(getattr(props, field.name) for props in per_step)
            for field in dataclasses.fields(Properties)
        })

    @property
    def is_moe_model(self) -> bool:
        """Whether any step uses mixture-of-experts parameters."""
        return any(network.is_moe_model for network in self._build_steps())

    @nn.nowrap
    def prepare_experts_for_inference(
        self,
        params: ModelParameters,
        inference_context: InferenceContext,
    ) -> tuple["SequentialMLIPNetwork", ModelParameters]:
        """Contract every mixture-of-experts step for a fixed inference context.

        Each step contracts itself; the chain only routes the right parameter
        sub-tree to each one and reassembles the results, so it needs to know
        nothing about how experts are stored. Steps that do not use MoE
        parameters are left untouched, along with their parameters.

        Overriding this is required rather than optional: `is_moe_model`
        delegates to the steps, so a chain containing an MoE step passes
        `ForceField.prepare_experts_for_inference`'s guard and would otherwise
        reach the base no-op, returning a force field that reports itself as
        prepared while still carrying its `expert_kernel` parameters.

        Args:
            params: The chain's parameters, keyed by sub-network.
            inference_context: The context whose routing globals the experts are
                contracted for.

        Returns:
            The contracted chain (whose MoE steps now have `moe=None`) and its
            contracted parameters.

        Raises:
            KeyError: If a step's parameters are not found under the expected key,
                which means the sub-network naming changed.
        """
        step_types: list[type[MLIPNetwork]] = []
        step_configs: list[MLIPNetworkConfig] = []
        contracted_params = dict(params)

        for index, network in enumerate(self._build_steps()):
            step = network
            if step.is_moe_model:
                key = f"{_STEP_PARAM_PREFIX}{index}"
                if key not in params:
                    raise KeyError(
                        f"Expected step {index}'s parameters under {key!r}, but the "
                        f"chain's parameters hold {sorted(params)}. Flax names the "
                        "sub-networks after the list `setup` assigns them to; if "
                        "that changed, this method needs updating."
                    )
                step, contracted_params[key] = step.prepare_experts_for_inference(
                    params[key], inference_context
                )
            step_types.append(type(step))
            step_configs.append(step.config)

        contracted_chain = SequentialMLIPNetwork(
            config=self.config.model_copy(update={"subconfig": step_configs}),
            dataset_info=self.dataset_info,
            model_types=tuple(step_types),
        )
        return contracted_chain, contracted_params

    def setup(self) -> None:
        self.networks = self._build_steps()

    def __call__(self, graph: Graph) -> Graph:
        """Evaluate the sub-networks sequentially, threading the graph."""
        for network in self.networks:
            graph = network(graph)
        return graph
