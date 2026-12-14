.. _sequential_mlip_network:

.. module:: mlip.models.sequential_mlip_network

SequentialMLIPNetwork
=====================

.. autoclass:: SequentialMLIPNetworkConfig

    .. autoproperty:: use_coulomb_term

    .. autoproperty:: use_total_charge_embedding

    .. autoproperty:: deterministic_scatter_ops

    .. autoproperty:: uses_external_charges

    .. automethod:: model_copy

.. autoclass:: SequentialMLIPNetwork

    .. automethod:: chain_networks

    .. automethod:: __call__

    .. automethod:: prepare_experts_for_inference

    .. autoproperty:: available_properties

    .. autoproperty:: is_moe_model
