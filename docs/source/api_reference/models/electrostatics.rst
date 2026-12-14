.. _electrostatics:

Electrostatics
==============

.. module:: mlip.models.electrostatics.gaussian_type_orbitals

    .. autoclass:: GaussianTypeOrbitals

        .. autoproperty:: num_radial

        .. automethod:: self_energy_constants

.. module:: mlip.models.electrostatics.electrostatic_blocks

    .. autoclass:: LinearElectrostaticSourceBlock

        .. automethod:: __call__

    .. autoclass:: PolarMultipoleUpdateBlock

        .. automethod:: __call__

    .. autoclass:: ElectrostaticPotentialGTOBlock

        .. automethod:: __call__

    .. autoclass:: ExternalPotentialGTOBlock

        .. automethod:: __call__

    .. autoclass:: NonLocalEnergyBlock

        .. automethod:: __call__

.. module:: mlip.models.electrostatics.configs

    .. autoclass:: PolarConfig

.. module:: mlip.models.electrostatics.polar

    .. autoclass:: Polar

        .. automethod:: __call__

.. module:: mlip.models.electrostatics.charge_equilibration

    .. autoclass:: EquilibrationBlock

        .. automethod:: __call__

        .. automethod:: equilibrate_electrostatic_sources

    .. autoclass:: ChargeEquilibrationBlock

        .. automethod:: __call__

    .. autoclass:: FukuiEquilibrationBlock

        .. automethod:: __call__

        .. automethod:: fukui_softmax_weights

        .. automethod:: fukui_signed_weights

.. module:: mlip.models.electrostatics.electrostatic_utils

    .. autofunction:: expand_dipole_source_charges

    .. autofunction:: pack_scalar_vector_to_irreps

    .. autofunction:: copy_pair_distances

    .. autofunction:: external_charge_distances

    .. autofunction:: sum_over_external_charge_chunks

    .. autofunction:: erf_coulomb_kernel

    .. autofunction:: projection_factors

    .. autofunction:: project_copy_potential

    .. autofunction:: merge_spin_potentials

    .. autofunction:: long_range_edge_mask

    .. autofunction:: compute_coulomb_long_range_interactions

    .. autofunction:: compute_hartree_energy

    .. autofunction:: compute_external_charge_energy

    .. autofunction:: compute_hartree_long_range_interactions

    .. autofunction:: compute_hartree_self_interactions

    .. autofunction:: physnet_envelope_function
