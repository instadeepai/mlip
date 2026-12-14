.. _models:

Models
======

.. _model_init:

Create a model and force field
--------------------------------

This section discusses how to initialize an MLIP model for subsequent training.
If you are just interested in loading a pre-trained model for application in simulations,
please see the dedicated section :ref:`below <load_zip_model>`.

Our MLIP models exist in two abstraction levels:

* On the one hand, we have the **pure neural networks**,
  which are classes derived from
  :py:class:`MLIPNetwork <mlip.models.mlip_network.MLIPNetwork>`. These models take in
  as input a :py:class:`Graph <mlip.graph.Graph>` and output a
  :py:class:`Graph <mlip.graph.Graph>`. In the networks implemented in the library, we
  populate at least the `"energy"` field in the `Graph.nodes.features` dictionary
  with the node energies, optionally additional fields for other property predictions,
  such as atomic partial charges. However, the `Graph`-to-`Graph` signature is designed
  in a general way so that a newly added
  :py:class:`MLIPNetwork <mlip.models.mlip_network.MLIPNetwork>` can decide to populate
  other fields, as long as the next abstraction level described below is adapted to
  handle this downstream. Note that many of the layers and blocks inside the
  networks are implemented with the `Graph`-to-`Graph` signature.

* On the other hand, we **wrap these models into force fields**
  which take care of computing properties such as total energy, forces, stress,
  Hessians, or atomic partial charges
  from the MLIP network's output. These also take a :py:class:`Graph <mlip.graph.Graph>`
  object as input and can output either an output :py:class:`Graph <mlip.graph.Graph>`
  or :py:class:`Prediction <mlip.typing.prediction.Prediction>` (more details later).
  The flax module that implements this is
  :py:class:`ForceFieldPredictor <mlip.models.predictors.predictor.ForceFieldPredictor>`
  (or actually, its derived classes), however,
  we recommend interacting with the class
  :py:class:`ForceField <mlip.models.force_field.ForceField>`, which makes handling a
  force field as one object (that is aware of its parameters) easier and is the main
  class for passing a model between training and simulation. More information on
  how the
  :py:class:`ForceFieldPredictor <mlip.models.predictors.predictor.ForceFieldPredictor>`
  classes work internally can be found in a dedicated section
  :ref:`below <predictor_details>`.

The library currently interfaces four MLIP model architectures, i.e., MLIP network
implementations:

* `MACE <https://arxiv.org/abs/2206.07697>`_
  (class: :py:class:`Mace <mlip.models.mace.network.Mace>`),
* `NequIP <https://www.nature.com/articles/s41467-022-29939-5>`_
  (class: :py:class:`Nequip <mlip.models.nequip.network.Nequip>`),
* `ViSNet <https://www.nature.com/articles/s41467-023-43720-2>`_
  (class: :py:class:`Visnet <mlip.models.visnet.network.Visnet>`), and
* `eSEN <https://arxiv.org/abs/2502.12147>`_
  (class: :py:class:`Esen <mlip.models.esen.network.Esen>`).

In addition, it provides a backbone-agnostic long-range electrostatics network,
:py:class:`Polar <mlip.models.electrostatics.polar.Polar>`, which is not used on its own
but chained after one of the four architectures above (see
:ref:`below <long_range_electrostatics>`).

These networks can be created from their configuration
(:py:class:`MaceConfig <mlip.models.mace.config.MaceConfig>`,
:py:class:`NequipConfig <mlip.models.nequip.config.NequipConfig>`,
:py:class:`VisnetConfig <mlip.models.visnet.config.VisnetConfig>`, or
:py:class:`EsenConfig <mlip.models.esen.config.EsenConfig>`) and a
:py:class:`DatasetInfo <mlip.data.dataset_info.DatasetInfo>` object
that one obtained after the :ref:`data processing step <get_dataset_info>`. For the
sake of simplified usage, the config objects can be directly accessed from the network
classes via their `.Config` attribute (see example below).

For example, to create a force field that uses MACE, one can simply execute:

.. code-block:: python

    from mlip.models import Mace, ForceField

    dataset_info = _get_from_data_processing()  # placeholder

    # with default config
    mace = Mace(Mace.Config(), dataset_info)
    force_field = ForceField.from_mlip_network(mace)

    # with modified config
    mace = Mace(Mace.Config(num_channels=64), dataset_info)
    force_field = ForceField.from_mlip_network(mace)

The :py:class:`ForceField <mlip.models.force_field.ForceField>` class stores the
parameters of the model (random parameters after initialization) and acts as the input
to all downstream tasks. However, it is also possible for advanced users to interact
with the underlying flax modules directly.
We recommend to visit the `flax documentation <https://flax.readthedocs.io/>`_
for more details on how to work with
`flax modules <https://flax-linen.readthedocs.io/en/latest/api_reference/flax.linen/module.html>`_.

Make predictions
----------------

We can run a prediction with an MLIP force field like this:

.. code-block:: python

    graph = _get_graph_from_somewhere()  # placeholder

    # Optional: check that the force field is suitable for predicting on this graph
    force_field.check_graph_compatible(graph)

    # Option 1: output a prediction
    prediction = force_field(graph)

    # Option 2: output a prediction graph
    output_graph = force_field.calculate(graph)

For option 1, the ``prediction`` includes several properties and is a dataclass of type
:py:class:`Prediction <mlip.typing.prediction.Prediction>`.

.. note::

    To speedup compilation and silence long compilation warnings, we recommend
    exporting `JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS=True`. This flag opts in to
    the newer constant folding strategy which prevents JAX from trying to inline very
    large constants in the HLO. See also `JAX_CAPTURED_CONSTANTS_WARN_BYTES`.

.. caution::

    **NequIP on TPU:** when running inference on a single graph, you must set
    `JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS=True` to avoid an internal XLA/libtpu
    compilation error.

Which properties are predicted depends on the ones requested via the
`required_properties` attribute of the
:py:class:`ForceFieldPredictor <mlip.models.predictors.predictor.ForceFieldPredictor>`.
By default, this includes energies and forces, but additional required properties
can be passed either when creating a force field via the
:py:meth:`ForceField.from_mlip_network <mlip.models.force_field.ForceField.from_mlip_network>`
method or when loading an already trained force field
(see :ref:`below <load_zip_model>`). Required properties are passed and stored as
a :py:class:`Properties <mlip.typing.properties.Properties>` dataclass.

For Hessian matrix predictions, Hessians are computed whenever the `hessian` property
is requested, both when predicting on a graph directly and when running :ref:`batched inference <batched_inference>`.
See the `Hessian tutorial notebook <https://github.com/instadeepai/mlip/blob/main/tutorials/hessian_model_training_tutorial.ipynb>`_
for an explicit example.

.. note::

    :py:meth:`Graph.request_full_hessian <mlip.graph.Graph.request_full_hessian>` is
    deprecated since version 0.2.3 and no longer needs to be called before running a
    prediction, it will be removed in a future release.

If the input `Graph` object contains multiple subgraphs,
for example, if it represents a batch, we can get the energy and forces of the `i`-th
subgraph like this:

.. code-block:: python

    # For i-th energy
    energy_i = float(prediction.energy[i])

    # For i-th forces
    num_nodes_before_i = sum(graph.n_node[j] for j in range(0, i))
    forces_i = prediction.forces[num_nodes_before_i : num_nodes_before_i + graph.n_node[i]]

In option 2, the `calculate()` method yields a prediction `Graph` that stores the
resulting properties in its attributes. Note that a `Prediction` can be created from
a `Graph` easily via
:py:meth:`Graph.to_prediction <mlip.graph.Graph.to_prediction>`.

**Easiest way to create a single input graph from an XYZ file:**

The following example demonstrates how to create a simple `Graph` object for a molecule
stored in the common XYZ file format:

.. code-block:: python

    import ase.io
    from mlip.data import ChemicalSystem
    from mlip.graph import Graph

    molecule = ase.io.read("/path/to/molecule.xyz")

    chem_system = ChemicalSystem.from_ase_atoms(molecule)
    graph = Graph.from_chemical_system(chem_system, graph_cutoff_angstrom=5.0)

For a model with long-range electrostatics (a Coulomb term or a polar tail), also pass
`long_range_cutoff_angstrom` (e.g., `force_field.long_range_cutoff_distance`) to build
the long-range edges. Graphs created this way, and by the dataset builder, have their
edges ordered by sender, as MACE and NequIP require; a graph assembled by hand must be
reordered with :py:meth:`Graph.sort_edges <mlip.graph.Graph.sort_edges>` first.

.. _load_zip_model:

Load a model from a zip archive
-------------------------------

To load a model (e.g., MACE) from our lightweight zip format that we ship our
pre-trained models with, you can use the function
:py:func:`load_model_from_zip <mlip.models.model_io.load_model_from_zip>`:

.. code-block:: python

    from mlip.models import Mace
    from mlip.models.model_io import load_model_from_zip

    force_field = load_model_from_zip(Mace, "path/to/model.zip")

The required properties can also be passed to
:py:func:`load_model_from_zip <mlip.models.model_io.load_model_from_zip>` as
a :py:class:`Properties <mlip.typing.properties.Properties>` dataclass. Note that
by default, the required properties are only energy and forces.

The zip archive stores the config of each network but not its class. Hence, for a
:ref:`chained model <long_range_electrostatics>` (e.g., a backbone with a polar tail),
pass the ordered list of network classes instead of a single class:

.. code-block:: python

    from mlip.models import Mace
    from mlip.models.electrostatics import Polar
    from mlip.models.model_io import load_model_from_zip

    force_field = load_model_from_zip([Mace, Polar], "path/to/model.zip")

If the model needs graph-level metadata during inference, pass an
:py:class:`InferenceContext <mlip.models.inference_context.InferenceContext>` while
loading. The returned force field stores the resolved context. For
Mixture-of-Experts (MoE) models, the
loader also contracts experts for that fixed context. See example code below:

.. code-block:: python

    from mlip.models import InferenceContext, Mace
    from mlip.models.model_io import load_model_from_zip

    force_field = load_model_from_zip(
        Mace,
        "path/to/model.zip",
        inference_context=InferenceContext(dataset_name="organics"),
    )

Subsequently, you can use the returned force field
(type: :py:class:`ForceField <mlip.models.force_field.ForceField>`) for
any downstream tasks (e.g., MD simulations or batched inference).

.. _load_trained_model:

Load a trained model from an Orbax checkpoint
---------------------------------------------

To load a trained model from an `Orbax <https://orbax.readthedocs.io/en/latest/>`_
checkpoint, one can use the
:py:func:`load_parameters_from_checkpoint() <mlip.models.params_loading.load_parameters_from_checkpoint>`
function:

.. code-block:: python

    from mlip.models import ForceField
    from mlip.models.params_loading import load_parameters_from_checkpoint

    initial_force_field = _create_initial_force_field()  # placeholder

    # Load parameters
    loaded_params = load_parameters_from_checkpoint(
        checkpoint_dir="path/to/checkpoint/directory",
        initial_params=initial_force_field.params,
        epoch_to_load=157,
        load_ema_params=False,
    )

    # Create new force field with those loaded parameters
    force_field = ForceField(initial_force_field.predictor, loaded_params)

In the final line of the example above, it is assumed that the
:py:class:`InferenceContext <mlip.models.inference_context.InferenceContext>` is
`None`.

.. _long_range_electrostatics:

Charges and long-range electrostatics
-------------------------------------

A short-range MLIP truncates every interaction at its graph cutoff. To account for
charged systems and long-range electrostatics, *mlip* offers total charge conditioning,
partial charge predictions, and two alternative long-range energy terms. See the
`electrostatics tutorial notebook <https://github.com/instadeepai/mlip/blob/main/tutorials/electrostatics_tutorial.ipynb>`_
for an end-to-end example.

**Charge conditioning and partial charges:** Every backbone config (e.g.,
:py:class:`MaceConfig <mlip.models.mace.config.MaceConfig>`) exposes the fields
`use_total_charge_embedding`, which embeds the total charge of each graph
(`graph.globals.charge`) alongside the atomic species, and `predict_partial_charges`,
which adds a per-atom charge readout. The predicted charges are equilibrated
such that they sum to the total charge of each graph.

**Long-range edges:** Both long-range terms below operate on a second, wider neighbor
list, which only exists if `long_range_cutoff_angstrom` is set on the
:py:class:`GraphDatasetBuilderConfig <mlip.data.configs.GraphDatasetBuilderConfig>`
(see :ref:`data processing <data_processing>`). Note that this is a larger real-space
cutoff, not an Ewald summation. The cutoff is stored in the
:py:class:`DatasetInfo <mlip.data.dataset_info.DatasetInfo>`, so it travels with the
model into inference and simulations.

The two long-range terms are alternatives and cannot be combined. Both are built on
the single `partial_charges` node feature, so a chain in which more than one network
produces partial charges is rejected:

* **Coulomb term:** setting `use_coulomb_term=True` on the backbone config adds a
  PhysNet-inspired screened Coulomb pair sum of the predicted partial charges over the
  long-range edges. It implies `predict_partial_charges=True`.

* **Polar tail:** the
  :py:class:`Polar <mlip.models.electrostatics.polar.Polar>` network, following
  `MACE-POLAR-1 <https://arxiv.org/abs/2602.19411>`_, predicts per-atom (optionally
  spin-resolved) monopoles and dipoles from the backbone's features. It equilibrates
  them against the total charge and spin with learned Fukui weights, refines them over
  `num_layers` field-update cycles, and adds their Hartree energy (plus an optional
  learned non-local correction) to the total energy. It is configured via
  :py:class:`PolarConfig <mlip.models.electrostatics.configs.PolarConfig>`. It is the
  chain's only source of partial charges, so the backbone must not set
  `predict_partial_charges` or `use_coulomb_term`.

The polar tail is a separate
:py:class:`MLIPNetwork <mlip.models.mlip_network.MLIPNetwork>` evaluated after the
backbone. Passing a list of networks to
:py:meth:`ForceField.from_mlip_network <mlip.models.force_field.ForceField.from_mlip_network>`
chains them into a
:py:class:`SequentialMLIPNetwork <mlip.models.sequential_mlip_network.SequentialMLIPNetwork>`,
which evaluates them in order and passes the graph from one to the next. The tail's only
input is the backbone's `latent` node feature, so every network but the last in a chain
must set `latent_projection` on its config to the irreps the next one expects. For the
polar tail, this is `"{C}x0e + {C}x1o"` with `C` being its `num_channels`:

.. code-block:: python

    from mlip.models import ForceField, Mace
    from mlip.models.electrostatics import Polar

    dataset_info = _get_from_data_processing()  # placeholder, with long-range cutoff

    num_channels = 128  # width of the latent consumed by the tail

    backbone = Mace(
        Mace.Config(
            use_total_charge_embedding=True,
            latent_projection=f"{num_channels}x0e + {num_channels}x1o",
        ),
        dataset_info,
    )
    polar_tail = Polar(
        Polar.Config(
            num_channels=num_channels,
            source_gto_widths=[1.5],
            field_gto_widths=[1.5, 3.0],
        ),
        dataset_info,
    )

    force_field = ForceField.from_mlip_network([backbone, polar_tail])

All four backbones (MACE, NequIP, ViSNet, and eSEN) support `latent_projection`, so any
of them can carry a polar tail. Hyperparameters of a chained model can still be
modified through
:py:meth:`ForceField.replace_config <mlip.models.force_field.ForceField.replace_config>`,
which forwards each update to the networks whose config declares that field. An
update to a field that several networks declare themselves (such as `num_channels`) is
rejected as ambiguous. In that case, update the configs in `subconfig` explicitly.

.. note::

    With `resolve_spin=True` (the default), the polar tail reads the spin multiplicity
    (`graph.globals.spin_multiplicity`) in addition to the total charge. Both must be
    present on every input graph. See :ref:`here <charge_and_spin_inputs>` for how
    they are resolved during data processing, inference, and simulations.

**Partial charges and dipole moments:** requiring `partial_charges` in the
:py:class:`Properties <mlip.typing.properties.Properties>` of a force field outputs the
charges of whichever network provides them: the backbone's charge readout, or the polar
tail's monopoles (summed over spin channels). It also sets the predicted dipole moment
:math:`\boldsymbol\mu = \sum_i q_i (\mathbf r_i - \mathbf R_0) + \sum_i \mathbf p_i`,
where the atomic dipoles :math:`\mathbf p_i` are only present with a polar tail. The
origin :math:`\mathbf R_0` is the `multipole_origin` of the
:py:class:`DatasetInfo <mlip.data.dataset_info.DatasetInfo>` (`"barycenter"` by default,
or `"center_of_mass"`), set through the
:py:class:`GraphDatasetBuilderConfig <mlip.data.configs.GraphDatasetBuilderConfig>` to
match the convention of the reference dipoles. It only matters for charged systems.
The dipole moment is set as `globals.dipole_moment` on the graph returned by
:py:meth:`ForceField.calculate() <mlip.models.force_field.ForceField.calculate>`; it is
not part of the :py:class:`Prediction <mlip.typing.prediction.Prediction>` returned by
calling the force field.

The partial charge, total charge, and dipole moment losses are all weighted zero by
default. Training a polar tail against reference partial charges (whose definition,
e.g. Mulliken or Hirshfeld, need not match its monopoles) is therefore opt-in through
the partial charge weight. The total charge loss has no effect with a polar tail, which
equilibrates its monopoles exactly.

.. _predictor_details:

Details on `ForceFieldPredictor`
--------------------------------

This section reports additional details on the design of the
:py:class:`ForceFieldPredictor <mlip.models.predictors.predictor.ForceFieldPredictor>`
class and its derived classes. While it is not necessary to understand the design as
an applied user that interacts mostly with the
:py:class:`ForceField <mlip.models.force_field.ForceField>` directly, it can still be
useful, and furthermore, it is absolutely crucial to understand for users that aim to
develop new models and plan to implement their own derived predictor classes.

The purpose of the
:py:class:`ForceFieldPredictor <mlip.models.predictors.predictor.ForceFieldPredictor>`
is to convert the raw output of a
:py:class:`MLIPNetwork <mlip.models.mlip_network.MLIPNetwork>` to a prediction
:py:class:`Graph <mlip.graph.Graph>` that contains all required properties in the
intended fields, for example, forces in `Graph.nodes.forces` and energy in
`Graph.globals.energy`. This conversion typically contains two parts, (1)
**differentiation** and (2) **applying an energy head** that may compute the final graph
energy differently based on the raw node energies (e.g., with or without long-range
interactions).

While the base
:py:class:`ForceFieldPredictor <mlip.models.predictors.predictor.ForceFieldPredictor>`
class contains a `compute_energy` implementation (it calls the MLIP network, applies
the energy head, and evaluates the final energy and optionally partial charges),
it delegates the implementation of
its `compute_forces_and_stress` method, which remains abstract because it is one of the
two custom behaviors of a predictor implementation (see (1) above). For (2), the
energy head is an attribute of the predictor
(`energy_head: Callable[[Graph], Array] | None = None`) with `None` resulting in a
default energy head. The energy head is a unit that takes in a `Graph` and returns
an energy array (i.e., total energy for each graph in a potentially batched graph).

The current state of the library contains **two predictor implementations**:

* The :py:class:`ConservativePredictor <mlip.models.predictors.conservative_predictor.ConservativePredictor>`
  that computes energies, forces, and stress conservatively, i.e., the forces are
  the derivative of the energy with respect to the atomic coordinates. The name hints
  at the fact that future versions of the library are planned to include a
  direct force predictor.

* The :py:class:`HessianPredictor <mlip.models.predictors.hessian_predictor.HessianPredictor>`
  that, in addition to energies, forces, and stress, also computes the Hessian matrix
  (or, during training, a subset of rows subsampled from the Hessian).

Two energy heads are included in *mlip* currently: the
**standard energy head** and a **long-range interaction variant** that applies an
additional Coulomb potential (selected when `use_coulomb_term=True`). The standard
energy head sums the node energies and adds any per-graph energy that a network
deposited in the `"electrostatic_energy"` graph global. This is how the Hartree
energy of the :ref:`polar tail <long_range_electrostatics>` reaches the total energy,
which is why the polar tail does not need a dedicated energy head.

**Important:** When interacting with our models via the
:py:class:`ForceField <mlip.models.force_field.ForceField>` class, as is typically
the case, the force field automatically takes care of selecting the correct predictor
class and energy head that matches the required properties and MLIP network config.

However, user-defined energy heads can be useful, for instance, for adding surrogate
potentials to a force field. A custom force field with a custom energy head can easily
be defined via inheritance by overriding the `get_energy_head` method, like this:

.. code-block:: python

    from mlip.models import ForceField

    def custom_energy_head(graph):
        # custom energy head implementation

    class CustomForceField(ForceField):

        @classmethod
        def get_energy_head(cls, *args, **kwargs):
            return custom_energy_head
