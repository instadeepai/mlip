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

from dataclasses import dataclass, replace

import jax
import numpy as np
from jax import Array
from typing_extensions import Callable, Self

from mlip.data import DatasetInfo
from mlip.data.helpers.dummy_init_graph import get_dummy_graph_for_model_init
from mlip.graph import Graph
from mlip.models.config import MLIPNetworkConfig
from mlip.models.inference_context import (
    InferenceContext,
    apply_inference_context_to_graph,
)
from mlip.models.mlip_network import MLIPNetwork
from mlip.models.predictors import (
    ConservativePredictor,
    ForceFieldPredictor,
    HessianPredictor,
)
from mlip.models.predictors.energy_heads import (
    coulomb_energy_computation_head,
    standard_energy_computation_head,
)
from mlip.models.sequential_mlip_network import SequentialMLIPNetwork
from mlip.typing import ModelParameters, Prediction
from mlip.typing.properties import Properties


@dataclass(frozen=True)
class ForceField:
    """An initialized force field, wrapping a
    :class:`~mlip.models.predictor.ForceFieldPredictor` with parameters.

    Only the `cutoff_distance` and `allowed_atomic_numbers` properties are subject
    to duck-typing in the simulation engine. Users are therefore free to provide
    any other force field callable that provides this simple interface.

    Attributes:
        predictor: The :class:`~mlip.models.predictor.ForceFieldPredictor`
                   which derives forces and stress from the
                   underlying :class:`~mlip.models.mlip_network.MLIPNetwork`
                   energy model.
        params: The dictionary of learnable parameters. If an integer is passed
                instead, it will be used as seed for the random number generator
                to initialize model parameters.
        inference_context: Optional context used by MoE multi-head models to configure
                          graph-level routing globals (e.g. charge, dataset index)
                          at inference time. When set,
                          :meth:`prepare_experts_for_inference` uses it to contract
                          MOE expert parameters into a single-expert model.
    """

    predictor: ForceFieldPredictor
    params: ModelParameters
    inference_context: InferenceContext | None = None

    @classmethod
    def from_mlip_network(
        cls,
        mlip_network: MLIPNetwork | list[MLIPNetwork],
        required_properties: Properties | None = None,
        seed: int = 42,
        inference_context: InferenceContext | None = None,
    ) -> Self:
        """Initializes a force field from an
        :class:`~mlip.models.mlip_network.MLIPNetwork` instance with random parameters.

        This is an alternative constructor to this dataclass, but the preferred one in
        a typical MLIP pipeline.

        Args:
            mlip_network: The MLIP network to use in this force field, or a list of
                          networks to evaluate in order (e.g. a backbone followed by
                          a long-range tail). If networks are chained (i.e. list of
                          networks), they must specify a `latent_projection` shape in
                          :class:`~mlip.models.config.MLIPNetworkConfig` to ensure
                          coherent output/input latent feature shapes between networks.
            required_properties: The properties that are required from this model, which
                                 means these will end up in the `Prediction` objects
                                 that are returned from the `__call__` method. Error
                                 is raised if the `MLIPNetwork` is not able to compute
                                 these required properties. Default is `None` which
                                 means that a default `Properties` object will be
                                 constructed (i.e., energy and forces).
            seed: The initialization seed for the parameters. Default is 42.
            inference_context: Additional context that will be placed on the graph
                during inference, such as dataset_idx.


        Returns:
            The initialized instance of the force field.
        """
        if required_properties is None:
            required_properties = Properties()

        if isinstance(mlip_network, list):
            mlip_network = (
                mlip_network[0]
                if len(mlip_network) == 1
                else SequentialMLIPNetwork.chain_networks(mlip_network)
            )

        # Check that the selected mlip network is suited to the required properties.
        cls.validate_properties(required_properties, mlip_network.available_properties)

        if inference_context is not None:
            inference_context = inference_context.resolve(mlip_network.dataset_info)

        predictor_cls = cls.get_predictor_class(
            required_properties, mlip_network.config
        )
        energy_head = cls.get_energy_head(
            mlip_network.config, required_properties, mlip_network
        )

        predictor = predictor_cls(
            mlip_network=mlip_network,
            required_properties=required_properties,
            energy_head=energy_head,
        )
        return cls.init(
            predictor=predictor, seed=seed, inference_context=inference_context
        )

    @classmethod
    def get_energy_head(
        cls,
        config: MLIPNetworkConfig,
        required_properties: Properties,
        mlip_network: MLIPNetwork | None = None,
    ) -> Callable[[Graph], Array]:
        """Returns the appropriate energy computation head function.

        A model trained with `use_coulomb_term=True` uses the Coulomb head,
        otherwise the standard energy head is used.

        Args:
            config: The configuration of the model.
            required_properties: The properties required by the predictor.
            mlip_network: The MLIP network the head will be used with.

        Returns:
            The selected function for computing the energy from a graph object.
        """
        if getattr(config, "use_coulomb_term", False):
            return coulomb_energy_computation_head
        return standard_energy_computation_head

    @classmethod
    def validate_properties(
        cls, required_properties: Properties, mlip_available_properties: Properties
    ) -> None:
        """Validates that the mlip network provides all properties required by the user.

        Raises an error if any required property is not available in the mlip network.

        Args:
            required_properties: The set of properties needed.
            mlip_available_properties: The set of properties the mlip network supports.

        Raises:
            ValueError: If a required property is unavailable.
        """
        required_properties_list = required_properties.true_fields()
        mlip_properties_list = mlip_available_properties.true_fields()
        non_compatible_properties = []
        for prop in required_properties_list:
            if prop not in mlip_properties_list:
                non_compatible_properties.append(prop)

        if len(non_compatible_properties) > 0:
            raise ValueError(
                "The mlip network is not compatible with the required properties. "
                "The following properties are not available: "
                f"{non_compatible_properties}."
            )

    @classmethod
    def get_predictor_class(
        cls,
        required_properties: Properties,
        config: MLIPNetworkConfig,
    ) -> type[ForceFieldPredictor]:
        """Returns the appropriate predictor class based on the required properties.

        This method can be used to customize which predictor class is instantiated,
        depending on the properties needed for the force field.

        Args:
            required_properties: The properties required by the predictor.
            config: The configuration of the model.

        Returns:
            The selected predictor class.
        """
        if required_properties.hessian:
            return HessianPredictor
        return ConservativePredictor

    def calculate(self, graph: Graph) -> Graph:
        """Computes a forward pass of the predictor and returns the updated graph.

        See documentation of the
        :meth:`~mlip.models.predictors.predictor.ForceFieldPredictor.__call__` method of
        :class:`~mlip.models.predictors.predictor.ForceFieldPredictor` for more
        information on the returned object.

        Args:
            graph: The input graph.

        Returns:
            The graph updated with the calculated properties.
        """
        return self.predictor.apply(self.params, self._apply_inference_context(graph))

    def _apply_inference_context(self, graph: Graph) -> Graph:
        """Populate the graph globals supplied by the attached inference context.

        Args:
            graph: The input graph.

        Returns:
            The graph with the context's globals applied.
        """
        if self.inference_context is None:
            return graph
        return apply_inference_context_to_graph(
            graph, inference_context=self.inference_context.resolve(self.dataset_info)
        )

    def predict(self, graph: Graph) -> Prediction:
        """Computes a forward pass of the predictor and returns predicted properties.

        Args:
            graph: The input graph.

        Returns:
            The predicted properties as a `Prediction` object extracted from the graph.
        """
        graph = self.calculate(graph)
        return graph.to_prediction()

    def __call__(self, graph: Graph) -> Prediction:
        """Predict physical properties of an input graph from current parameters.

        See documentation of the
        :meth:`~mlip.models.force_field.ForceField.predict` method for more
        information.

        Args:
            graph: The input graph.

        Returns:
            The predicted properties as a `Prediction` object extracted from the graph.
        """
        return self.predict(graph)

    @classmethod
    def init(
        cls,
        predictor: ForceFieldPredictor,
        seed: int = 42,
        inference_context: InferenceContext | None = None,
    ) -> Self:
        """Initialize force field parameters using a random seed.

        Args:
            predictor: The force field predictor.
            seed: The seed to use for generating initial random parameters.
            inference_context: Additional context that will be placed on the graph
                during inference, such as dataset_idx.

        Returns:
            The initialized instance of the force field with random parameters.
        """
        params = predictor.init(
            jax.random.key(seed),
            get_dummy_graph_for_model_init(),
        )
        return cls(
            predictor=predictor, params=params, inference_context=inference_context
        )

    def check_graph_compatible(
        self, graph: Graph, stress_is_returned: bool = True
    ) -> None:
        """Check that the input graph is compatible with this force field.

        Should be used before prediction to avoid returning inaccurate or invalid
        outputs from the model due to out-of-bounds indexing. Checks that all atomic
        numbers and total charges were seen by the model during training.

        Any attached inference context is applied first, so the globals it supplies
        are validated rather than reported as missing.

        Args:
            graph: The input graph to validate against this force field.
            stress_is_returned: Whether the caller hands out a stress required by
                the predictor. Callers that never do (the ASE calculator, JAX-MD)
                pass `False`; see `check_external_charges_compatible`.

        Raises:
            ValueError: If `graph` contains unseen atomic numbers or total charge,
                or carries nonzero external charges this force field cannot take
                (see `check_external_charges_compatible`).
        """
        graph = self._apply_inference_context(graph)

        atomic_numbers = graph.nodes.atomic_numbers[graph.node_mask()]
        unseen_atomic_numbers = (
            set(np.asarray(atomic_numbers).tolist()) - self.allowed_atomic_numbers
        )
        if len(unseen_atomic_numbers) > 0:
            raise ValueError(
                "Structure contains atomic numbers not seen during training: "
                f"{sorted(unseen_atomic_numbers)}. Model supports: "
                f"{sorted(self.allowed_atomic_numbers)}."
            )

        self._check_total_charge_compatible(graph)

        if graph.has_nonzero_external_charges():
            self.check_external_charges_compatible(
                stress_is_returned=stress_is_returned
            )

    def check_total_charge_compatible(self, graph: Graph) -> None:
        """Check that the total charge of the input graph was seen in training.

        The part of `check_graph_compatible` that can change from one step of a
        simulation to the next while the atoms stay the same, so a caller that
        has checked the atoms once can check only this on later structures. Any
        attached inference context is applied first. A no-op unless the model
        embeds the total charge.

        Args:
            graph: The input graph to validate against this force field.

        Raises:
            ValueError: If the model embeds the total charge and `graph` carries
                none, or one not seen during training.
        """
        if not getattr(self.config, "use_total_charge_embedding", False):
            return
        self._check_total_charge_compatible(self._apply_inference_context(graph))

    def _check_total_charge_compatible(self, graph: Graph) -> None:
        """`check_total_charge_compatible` on a graph that already has the
        inference context applied."""
        if not getattr(self.config, "use_total_charge_embedding", False):
            return
        if graph.globals.charge is None:
            raise ValueError(
                "Model was configured with `use_total_charge_embedding=True` "
                "but `graph.globals.charge` is None. Set the total charge on input "
                "structures, or pass `set_none_charges_to_zero` / "
                "`set_none_charge_to_zero` where available."
            )
        allowed_charges = set(self.dataset_info.available_total_charges)
        charges = set(np.asarray(graph.globals.charge).tolist())
        unseen_charges = charges - allowed_charges
        if len(unseen_charges) > 0:
            raise ValueError(
                "Structure has total charge(s) not seen during training: "
                f"{sorted(unseen_charges)}. Model supports: "
                f"{sorted(allowed_charges)}."
            )

    def check_external_charges_compatible(
        self, stress_is_returned: bool = True
    ) -> None:
        """Check that this force field can take a structure with an external field.

        The single rule set for nonzero external charges, shared by inference,
        simulation and training (absent and all-zero charges need no check, see
        `Graph.has_nonzero_external_charges`):

        - the model must consume them, i.e. have a `Polar` electrostatics step;
          whether it saw external charges during training does not matter, as its
          response to them is physical rather than learned;
        - external charges only apply to non-periodic systems, so the model must
          not return a stress (or pressure): its strain derivative would deform the
          nodes but not the external charges.

        Args:
            stress_is_returned: Whether a stress required by the predictor is handed
                out. `False` where it is not: the ASE calculator does not
                implement stress, JAX-MD returns zero stress, and training only
                compares it to stress labels, which a non-periodic structure does
                not carry.

        Raises:
            ValueError: If the model ignores external charges, or returns a stress.
        """
        # Legacy v1 configs do not derive from `MLIPNetworkConfig`, which declares
        # this property.
        if not getattr(self.config, "uses_external_charges", False):
            raise ValueError(
                "Structure carries external charges, but this model ignores them: "
                "only models with a `Polar` electrostatics step consume "
                "`globals.external_charges`."
            )
        if stress_is_returned and self.predictor.required_properties.stress:
            raise ValueError(
                "Stress and pressure are not defined for a structure carrying "
                "external charges, which only apply to non-periodic systems. "
                "Drop `stress` from the required properties, e.g. with "
                "`force_field.replace_required_properties(...)`."
            )

    def prepare_experts_for_inference(self) -> Self:
        """Contract MoE expert parameters for a fixed inference context.

        Only models that advertise `is_moe_model` support this operation.
        Routes through the model's MoE router using the context's globals and
        linearly combines expert kernels into standard dense kernels. The
        returned force field has `config.moe=None`, no `expert_kernel`
        parameters, and routing coefficients baked in.

        `load_model_from_zip` and `load_trained_force_field` call
        this method for MoE models when an `inference_context` is provided.
        """
        if not self.predictor.mlip_network.is_moe_model:
            raise ValueError(
                "Cannot prepare experts for inference because this model does not "
                "use mixture-of-experts parameters."
            )
        if self.inference_context is None:
            raise ValueError(
                "Cannot prepare experts for inference without an inference context."
            )
        inference_context = self.inference_context.resolve(self.dataset_info)

        mlip_network, mlip_params = (
            self.predictor.mlip_network.prepare_experts_for_inference(
                self.params["params"]["mlip_network"],
                inference_context,
            )
        )

        root_params = dict(self.params)
        predictor_params = dict(root_params["params"])
        predictor_params["mlip_network"] = mlip_params
        root_params["params"] = predictor_params

        return replace(
            self,
            predictor=replace(self.predictor, mlip_network=mlip_network),
            params=root_params,
            inference_context=inference_context,
        )

    def replace_config(self, **kwargs) -> Self:
        """Returns an updated force field object with updated fields in
        the model config.

        Updates fields in the config according to the passed kwargs.

        Returns:
            An updated force field instance.
        """
        updated_network = replace(
            self.predictor.mlip_network, config=self.config.model_copy(update=kwargs)
        )
        updated_predictor = replace(self.predictor, mlip_network=updated_network)
        return replace(self, predictor=updated_predictor)

    def replace_required_properties(self, required_properties: Properties) -> Self:
        """Returns an updated force field object with updated required properties.

        This function re-evaluates the energy head and predictor class based on the
        new required properties, so be aware that these might have changed for the
        returned force field instance.

        Args:
            required_properties: The required properties to set.

        Returns:
            An updated force field instance.
        """
        predictor_cls = self.get_predictor_class(required_properties, self.config)
        energy_head = self.get_energy_head(
            self.config, required_properties, self.predictor.mlip_network
        )

        updated_predictor = predictor_cls(
            mlip_network=self.predictor.mlip_network,
            required_properties=required_properties,
            energy_head=energy_head,
        )
        return replace(self, predictor=updated_predictor)

    def replace_inference_context(self, inference_context: InferenceContext) -> Self:
        """Return a copy of this force field with `inference_context` attached.

        The context is resolved against the model's
        :class:`~mlip.data.dataset_info.DatasetInfo` so callers can pass a
        partial spec (e.g. just `dataset_name`) and have complementary fields
        populated.

        Args:
            inference_context: The context to attach.

        Returns:
            A new force field instance with the resolved context attached.
        """
        resolved = inference_context.resolve(self.dataset_info)
        return replace(self, inference_context=resolved)

    @property
    def cutoff_distance(self) -> float:
        """Cutoff distance in Angstrom the model was built for."""
        dataset_info = self.predictor.mlip_network.dataset_info
        return dataset_info.graph_cutoff_angstrom

    @property
    def long_range_cutoff_distance(self) -> float | None:
        """Long-range cutoff in Angstrom, or `None` if the model has no
        long-range interactions."""
        dataset_info = self.predictor.mlip_network.dataset_info
        return dataset_info.long_range_cutoff_angstrom

    @property
    def allowed_atomic_numbers(self) -> set[int]:
        """Set of atomic numbers supported by the model."""
        return set(self.predictor.mlip_network.dataset_info.allowed_atomic_numbers)

    @property
    def config(self) -> MLIPNetworkConfig:
        """Return configuration of the underlying MLIP model."""
        return self.predictor.mlip_network.config

    @property
    def dataset_info(self) -> DatasetInfo:
        """Return dataset info stored in the MLIP network."""
        return self.predictor.mlip_network.dataset_info

    def __hash__(self):
        """Simple hashing function to allow for jitting `self.__call__`."""
        return id(self)

    def __eq__(self, other):
        """Simple comparison based on IDs to allow for jitting `self.__call__`."""
        return id(other) == id(self)
