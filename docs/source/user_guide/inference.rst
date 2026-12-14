.. _batched_inference:

Batched Inference
=================

The function
:py:func:`run_batched_inference() <mlip.inference.batched_inference.run_batched_inference>`
can be used to efficiently compute model predictions on a collection of structures.

As in :ref:`simulation <simulations>` workflows, a trained model is passed via the
:py:class:`ForceField <mlip.models.force_field.ForceField>` container, wrapping
the `nn.Module` predictor with its learned parameters.
See :py:func:`load_model_from_zip() <mlip.models.model_io.load_model_from_zip>` for more
details on our recommended model loading strategy.

The :py:func:`run_batched_inference() <mlip.inference.batched_inference.run_batched_inference>`
function returns a list of :py:class:`Prediction <mlip.typing.prediction.Prediction>`
objects.

Data processing
---------------

There are two ways a user can provide input data:

* a list of `ase.Atoms` can be passed for convenience, e.g., for interoperability
  with simulation workflows.
* a :py:class:`GraphDataset <mlip.data.graph_dataset.GraphDataset>` or
  :py:class:`PrefetchIterator <mlip.data.helpers.data_prefetching.PrefetchIterator>`
  can alternatively be passed
  to support a variety of data sources via the
  :py:class:`SingleGraphDatasetBuilder <mlip.data.single_graph_dataset_builder.SingleGraphDatasetBuilder>`
  data processing pathway described :ref:`here <single_split_builder>`.

See the :ref:`data processing <data_processing>` section of this documentation
for more information on graph dataset creation.
Note that internally, passing `list[ase.Atoms]` will also reuse the
:py:class:`SingleGraphDatasetBuilder <mlip.data.single_graph_dataset_builder.SingleGraphDatasetBuilder>`
pathway, and that the `max_n_node`, `max_n_edge` and `batch_size` arguments
are only used when `list[ase.Atoms]` are given.

**Total charge and spin multiplicity:** Every input graph is expected to carry a total
charge and a spin multiplicity, which charge-aware models and the
:ref:`polar tail <long_range_electrostatics>` consume. When passing `list[ase.Atoms]`,
they are read from `atoms.info["charge"]` and `atoms.info["spin_multiplicity"]`. For
structures that do not specify them, the `set_none_charges_to_zero` and
`set_none_spin_multiplicity_to_one` arguments (both `True` by default) set the charge
to 0 and the spin multiplicity to 1 (a closed-shell singlet), and a single warning
reporting the number of affected structures is emitted on the `mlip` logger.
Alternatively, attach an
:py:class:`InferenceContext <mlip.models.inference_context.InferenceContext>` with a
fixed `charge` and `spin_multiplicity` to the force field, which then tags every graph
it predicts on. These two arguments are ignored if a `GraphDataset` or
`PrefetchIterator` is passed, in which case the equivalent options of the
:ref:`dataset builder <charge_and_spin_inputs>` apply. The long-range cutoff is read
from the model's dataset info, so long-range edges are built automatically for models
that need them.

**External point charges:** When passing `list[ase.Atoms]`, external point charges are
read from `atoms.info["external_charges"]` (shape `[M]`, in e) and
`atoms.info["external_charge_positions"]` (shape `[M, 3]`, in Angstrom). Structures in
one call may carry different numbers of them, see
:ref:`external point charges <external_charges_inputs>`.

Example
-------

.. code-block:: python

    import ase.io
    from mlip.inference import run_batched_inference
    from mlip.models import Visnet
    from mlip.models.model_io import load_model_from_zip

    # 1. Load model
    force_field = load_model_from_zip(Visnet, "/path/to/visnet_model.zip")

    # 2. Prepare input data
    structures = ase.io.read("/path/to/molecules.xyz", index=":")

    # 3. Run batched inference
    predictions = run_batched_inference(
        structures,
        force_field,
        batch_size=8,
    )

    # Example: Get energy and forces for 4-th structure (indexing starts at 0)
    energy = predictions[3].energy
    forces = predictions[3].forces


For models that require graph-level inference metadata, pass it at loading time:

.. code-block:: python

    from mlip.models import InferenceContext, Visnet
    from mlip.models.model_io import load_model_from_zip

    force_field = load_model_from_zip(
        Visnet,
        "/path/to/visnet_model.zip",
        inference_context=InferenceContext(dataset_name="organics")
    )

See the :ref:`model user guide <models>` for details on the concept of the
:py:class:`InferenceContext <mlip.models.inference_context.InferenceContext>` class.

For a chained model, such as a backbone with a
:ref:`polar tail <long_range_electrostatics>`, pass the ordered list of network classes
to the loader, e.g., `load_model_from_zip([Mace, Polar], "/path/to/model.zip")`.

If additional properties are required that are not among the defaults
of the :py:class:`Properties <mlip.typing.properties.Properties>` class (e.g.,
atomic partial charges or Hessians), make sure to request those properties when
loading the model:

.. _code_block_req_properties:

.. code-block:: python

    from mlip.models import Visnet
    from mlip.models.model_io import load_model_from_zip
    from mlip.typing.properties import Properties

    force_field = load_model_from_zip(
        Visnet,
        "/path/to/visnet_model.zip",
        required_properties=Properties(partial_charges=True, hessian=True)
    )

Note that the required properties must be among the `available_properties` stored in
the model, otherwise an exception will be raised.
