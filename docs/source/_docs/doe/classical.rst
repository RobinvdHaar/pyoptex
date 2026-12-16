.. |link-cl-pre| raw:: html

  <a href="https://github.com/mborn1/pyoptex/blob/

.. |link-cl-mid0| raw:: html

  /examples/doe/classical/

.. |link-cl-mid1| raw:: html

  ">

.. |link-cl-post| raw:: html

  </a>

.. _classical:

Classical designs
=================

.. _cl_why:

Why classical designs in pyoptex?
---------------------------------

pyoptex is built primarily around optimal design, but it also provides
classical designs in the :py:mod:`pyoptex.doe.classical` module. These are
the established designs from the literature that have been widely studied
and used in practice. Most of them come from published tables or follow a
design-specific construction. We used the published reference designs and
values to verify that every classical design pyoptex returns is the design
proposed by its original authors.

The main drawback of classical designs is that each was proposed for a
specific type of problem. Apart from options such as center points,
blocks or the choice of fraction, they offer little flexibility: if your
problem differs from the intended setting, you have to adapt the
experiment to the design rather than the design to the experiment.
Optimal designs can be tailored to the constraints and objectives of a
particular problem. Classical designs fit especially poorly when:

* some factor combinations are impossible, unsafe or not worthwhile;
* there is a budget, or some factors are hard to change;
* you want to test more levels than the design provides;
* your run budget does not match one of the standard design sizes
  (often a power of 2, or a multiple of 3 or 4).

A classical design remains a good choice when the experimental region,
run size and model match its assumptions, typically a rectangular region
(or a simplex for mixtures) without further constraints. Classical
designs also have familiar, well-documented properties, such as
orthogonality, rotatability or a known resolution.

The module is therefore primarily intended for comparison: it lets you
benchmark the designs you generated with pyoptex against established
classical designs, and quantify the benefit of the optimal design on the
metrics that matter for your experiment. Factors, models and metrics are
specified in the same way as in the other pyoptex modules, and the
evaluation functions in :py:mod:`pyoptex.doe.classical.evaluate` use the
same definitions as the optimal design criteria (see :ref:`cl_evaluate`
and :ref:`cl_compare`).

.. _cl_conventions:

Conventions
-----------

Factors
^^^^^^^

To compare a classical design with an optimal design, use the same
factors for both. The classical design functions accept the Factor objects
of :py:mod:`pyoptex.doe.fixed_structure`, :py:mod:`pyoptex.doe.cost_optimal`
and the generic :py:class:`pyoptex.utils.Factor <pyoptex.utils.factor.Factor>`, which is also available
as ``pyoptex.doe.classical.Factor``. Because each optimizer only accepts
its own Factor class, create the factors with the optimizer's class and
pass the same list to the optimizer and to the classical design
function.

Continuous factors are specified with ``min`` and ``max``, categorical
factors with their ``levels``. Some designs determine their own coded
levels, for example the axial points of a central composite design or
the strata of a Latin hypercube. These designs ignore explicit ``levels``
of continuous factors; the documentation of each function states which
levels it uses.

.. code-block:: python

   from pyoptex.doe.fixed_structure import Factor

   factors = [
       Factor("Temperature", min=150, max=200),
       Factor("Pressure", min=1, max=5),
       Factor("Time", min=10, max=60),
   ]

Output
^^^^^^

Like the other modules of pyoptex, every classical design function
returns the design as a :py:class:`pandas.DataFrame`. Each row is a run
and each factor has its own column: continuous factors in their original
units, categorical factors with their level names. Where applicable,
the design has an extra column: ``Block`` for blocked designs and
``WholePlot`` for split-plot designs.

For mixture designs, the returned DataFrame omits the last component,
because its proportion equals one minus the sum of the other components.
This follows the convention of the rest of pyoptex.

Randomization and reproducibility
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Classical designs are returned in the standard order in which they were
published. If you want to run a classical design as an experiment, always
randomize the run order first. This prevents time trends and other
uncontrolled changes during the experiment, measured or not, from being
confounded with the factor effects.

:py:func:`randomize <pyoptex.doe.classical.randomize>` returns the same
runs in a random order. For blocked designs, it shuffles the runs within
each block and keeps the blocks intact. Set ``shuffle_blocks=True`` to
randomize the order of the blocks as well. For a split-plot design, pass
the whole-plot column with ``block_column="WholePlot"``.

You can also pass a list of hard-to-change factors as ``block_column``.
Runs with the same settings of those factors are then kept together and
run consecutively, which gives the experiment a split-plot structure. It
must then be analysed accordingly (see :ref:`cl_split_plot`).

The module uses NumPy's global random generator for the random designs
and for the sampled points of the evaluation metrics. Call
:py:func:`set_seed <pyoptex._seed.set_seed>` for reproducible results.

.. code-block:: python

   from pyoptex._seed import set_seed
   from pyoptex.doe.classical import full_factorial, randomize

   set_seed(42)
   Y = randomize(full_factorial(factors, n_center=3))

.. _cl_choose:

Which design for which goal?
----------------------------

Classical designs generally serve three goals:

* **Screening**: finding the few factors that matter among many, usually
  by estimating main effects only.
* **Optimization**: modelling the response with a second-order model, to
  find the settings that minimize or maximize it or hit a specific target
  (response surface methodology).
* **Exploration**: spreading the runs over the region without assuming a
  model, for example for computer experiments.

A traditional experimental program starts with screening, then
characterizes the important factors and their interactions, and finally
moves to optimization. The table below groups the supported designs by
their primary goal. The next sections describe each design in more
detail.

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - Goal
     - Design
     - Function
   * - All effects and interactions, few factors
     - Full factorial
     - :py:func:`full_factorial <pyoptex.doe.classical.full_factorial>`
   * - Main effects and some interactions, more factors
     - Fractional factorial (minimum aberration)
     - :py:func:`fractional_factorial <pyoptex.doe.classical.fractional_factorial>`,
       :py:func:`min_aberration_generators <pyoptex.doe.classical.min_aberration_generators>`
   * - Screening of main effects
     - Plackett-Burman
     - :py:func:`plackett_burman <pyoptex.doe.classical.plackett_burman>`
   * - Follow-up of a screening design
     - Fold-over
     - :py:func:`foldover <pyoptex.doe.classical.foldover>`
   * - Screening with curvature
     - Definitive screening design
     - :py:func:`definitive_screening <pyoptex.doe.classical.definitive_screening>`
   * - Screening with fewer runs than factors
     - Supersaturated design
     - :py:func:`supersaturated <pyoptex.doe.classical.supersaturated>`
   * - Second-order model
     - Central composite, Box-Behnken, Doehlert
     - :py:func:`central_composite <pyoptex.doe.classical.central_composite>`,
       :py:func:`add_axial_block <pyoptex.doe.classical.add_axial_block>`,
       :py:func:`box_behnken <pyoptex.doe.classical.box_behnken>`,
       :py:func:`doehlert <pyoptex.doe.classical.doehlert>`
   * - Second-order model in the minimum number of runs
     - Minimum-point design
     - :py:func:`minimum_point <pyoptex.doe.classical.minimum_point>`
   * - Robust design, main effects at several levels
     - Taguchi orthogonal arrays, crossed arrays
     - :py:func:`taguchi <pyoptex.doe.classical.taguchi>`,
       :py:func:`choose_orthogonal_array <pyoptex.doe.classical.choose_orthogonal_array>`,
       :py:func:`crossed_array <pyoptex.doe.classical.crossed_array>`
   * - Two nuisance variables (rows and columns)
     - Latin and Graeco-Latin squares
     - :py:func:`latin_square <pyoptex.doe.classical.latin_square>`
   * - Exploration, no model assumed
     - Space-filling designs
     - :py:func:`latin_hypercube <pyoptex.doe.classical.latin_hypercube>`,
       :py:func:`sliced_latin_hypercube <pyoptex.doe.classical.sliced_latin_hypercube>`,
       :py:func:`sobol <pyoptex.doe.classical.sobol>`,
       :py:func:`halton <pyoptex.doe.classical.halton>`,
       :py:func:`uniform <pyoptex.doe.classical.uniform>`
   * - Mixtures
     - Simplex lattice and centroid, uniform mixture, extreme vertices
     - :py:func:`simplex_lattice <pyoptex.doe.classical.simplex_lattice>`,
       :py:func:`simplex_centroid <pyoptex.doe.classical.simplex_centroid>`,
       :py:func:`uniform_mixture <pyoptex.doe.classical.uniform_mixture>`,
       :py:func:`extreme_vertices <pyoptex.doe.classical.extreme_vertices>`
   * - Hard-to-change factors
     - Split-plot fractional factorial and central composite
     - :py:func:`split_plot_fractional_factorial <pyoptex.doe.classical.split_plot_fractional_factorial>`,
       :py:func:`split_plot_central_composite <pyoptex.doe.classical.split_plot_central_composite>`
   * - Few level changes
     - Gray code run order
     - :py:func:`gray_code_order <pyoptex.doe.classical.gray_code_order>`,
       :py:func:`level_changes <pyoptex.doe.classical.level_changes>`

Every design has an example script in the
|link-cl-pre|\ |version|\ |link-cl-mid0|\ |link-cl-mid1|\ examples folder\ |link-cl-post|.

.. _cl_factorial:

Factorial designs
-----------------

Full factorial
^^^^^^^^^^^^^^

A full factorial design contains every combination of the factor levels.
For two three-level factors this takes only 3\ :sup:`2` = 9 runs. The
number of runs grows quickly, however: six three-level factors need
3\ :sup:`6` = 729 runs, and seven two-level factors need 128.

The factors are the only required input of
:py:func:`full_factorial <pyoptex.doe.classical.full_factorial>`.
``n_levels`` sets the number of levels of the continuous factors without
explicit levels (default 2); categorical factors use all their levels.
``n_center`` adds center points, which give a test for curvature and an
estimate of the pure error, and ``n_blocks`` splits a two-level design
into blocks (a power of 2). The blocks are confounded with the
highest-order interactions possible, which are listed in
``Y.attrs['confounded_with_blocks']``.

The advantage of a full factorial is that every effect, up to the
interaction of all factors, can be estimated. In a two-level full
factorial, all these effects are also mutually orthogonal.

.. code-block:: python

   from pyoptex.doe.classical import full_factorial

   Y = full_factorial(factors, n_center=3, n_blocks=2)

Fractional factorial
^^^^^^^^^^^^^^^^^^^^

When a full factorial is too large, a fractional factorial runs a specific
fraction of it, such as a half or a quarter. Generators define which
fraction: for example, in a 2\ :sup:`4-1` design the generator
``D = ABC`` sets the level of factor D from the levels of A, B and C. The
design keeps the
orthogonality of the full factorial, but some effects become aliased: they
can no longer be distinguished from each other. The smaller the fraction,
the more effects are aliased, and the lower the order of the aliased
effects.

The resolution summarizes the lowest-order aliasing in the design:

* Resolution III: main effects are aliased with two-factor interactions.
* Resolution IV: main effects are free of two-factor interactions, but
  two-factor interactions are aliased with each other.
* Resolution V: main effects and two-factor interactions are all free of
  each other.

You can give your own generators to
:py:func:`fractional_factorial <pyoptex.doe.classical.fractional_factorial>`,
or look up the standard ones with
:py:func:`min_aberration_generators <pyoptex.doe.classical.min_aberration_generators>`.
It returns the minimum aberration design for a given number of runs or a
minimum resolution, from the tables of Mee (2009) for 8 to 128 runs and
up to 31 factors. Minimum aberration is the standard criterion: among the
designs with the same number of runs, it first maximizes the resolution
and then minimizes the number of lowest-order aliases. Three-level
fractions are supported with modulo-3 generators.

Center points and blocks work as for the full factorial. With blocks, the
block effect is confounded with the highest-order effects possible
(minimum aberration blocking).

.. code-block:: python

   from pyoptex.doe.classical import fractional_factorial, min_aberration_generators

   generators = min_aberration_generators(factors, n_runs=16)
   Y = fractional_factorial(factors, generators, n_center=2)

.. _cl_screening:

Screening designs
-----------------

Plackett-Burman
^^^^^^^^^^^^^^^

Plackett-Burman designs are two-level designs for screening main effects
in as few runs as possible: N runs for up to N - 1 factors. Regular
two-level fractional factorials come in powers of 2, whereas N is a
multiple of 4, which gives many more sizes to choose from (12, 20, 24,
28, ...).
:py:func:`plackett_burman <pyoptex.doe.classical.plackett_burman>`
supports every multiple of 4 up to 64, and 128, 256 and 512. By default
it uses the smallest size that fits the factors; ``n_runs`` gives a
larger one.

The sizes that are not a power of 2 have a complex aliasing structure:
every two-factor interaction is partially aliased with many main effects,
instead of fully aliased with one. This makes them a poor choice when
interactions are expected. On the other hand, these designs have useful
projection properties: any three columns of the 12-run design contain a
full 2\ :sup:`3` factorial (Lin and Draper, 1992), so the interactions of
a few active factors may still be estimable. For a power-of-2 size, a minimum aberration fractional factorial
of the same size has a higher resolution and is usually the better
choice.

Fold-over
^^^^^^^^^

A fold-over is the classical follow-up of a resolution III fractional
factorial or Plackett-Burman design. It adds the original runs again with
the signs of some or all factors reversed, which separates effects that
were aliased in the original design.
:py:func:`foldover <pyoptex.doe.classical.foldover>` switches all factors
by default, which frees all main effects from the two-factor interactions
(the design becomes resolution IV). With ``fold=["A"]`` only factor A is
switched, which frees A and all its two-factor interactions. The two
stages are added as two blocks.

Definitive screening design
^^^^^^^^^^^^^^^^^^^^^^^^^^^

A definitive screening design (Jones and Nachtsheim, 2011) puts every
factor at three levels, in only about twice as many runs as factors
(2m + 1 runs, with m the number of factors rounded up to an even
number). The main effects are orthogonal to each other and to all
two-factor interactions and quadratic effects. In addition, no two
second-order effects are fully aliased with each other. When only a few
factors are
active, their second-order effects can therefore still be estimated,
which makes these designs a popular bridge between screening and
optimization.

``n_fake`` builds the design for extra fake factors and drops their
columns, which adds runs and improves model selection; Jones and
Nachtsheim (2017) recommend two fake factors. For 21–22, 33–36 and 45–46
factors no design of the usual size is available, and the next size up is
used. Only continuous factors are supported, at ``min``, mid-range and
``max``.

Supersaturated designs
^^^^^^^^^^^^^^^^^^^^^^

A supersaturated design has fewer runs than factors, so the main effects
cannot all be estimated at once. Use one only when you expect very few
active factors (effect sparsity); these then have to be identified with a
variable selection method such as stepwise regression. :py:func:`supersaturated <pyoptex.doe.classical.supersaturated>`
uses the construction of Lin (1993), half of a Plackett-Burman design,
with 6 to 24 runs for up to 46 factors.

.. _cl_rsm:

Response surface designs
------------------------

Response surface designs support the full second-order model: main
effects, two-factor interactions and quadratic effects. Because this
model captures curvature, it can be used to find the settings that
minimize, maximize or target a response. These designs use fixed coded
levels, so explicit ``levels`` of continuous factors are ignored.

Central composite
^^^^^^^^^^^^^^^^^

A central composite design (CCD) combines three parts: a two-level
factorial or fractional factorial (the cube), 2k axial points and center
points. In each axial point one factor is at ±α and all other factors are
at the center. It is the most widely used response surface design.

The axial distance ``alpha`` determines its properties:

* ``'rotatable'`` gives the same prediction variance at the same distance
  from the center in every direction;
* ``'face-centered'`` (α = 1) keeps all runs within the factor ranges, with
  three levels per factor;
* ``'inscribed'`` scales the rotatable design inward so that the axial
  points lie at the factor bounds;
* ``'orthogonal'`` makes the blocks of a blocked design orthogonal to the
  model;
* a number sets α directly.

The cube can be the full factorial, a half fraction (``cube='half'``, for
5 factors or more) or a custom fraction. A fractional cube needs at least
resolution V to estimate all two-factor interactions. ``n_blocks`` puts the axial points in their
own block and can split the cube into further blocks. By default the
number of center points follows the textbook values of Box and Hunter
(1957).

.. code-block:: python

   from pyoptex.doe.classical import central_composite

   Y = central_composite(factors, alpha="face-centered")

A CCD can also be built sequentially, as in classical response surface
methodology. First run a two-level factorial with center points. If the
comparison of the center points with the factorial runs indicates
curvature, add the axial points as a second block with
:py:func:`add_axial_block <pyoptex.doe.classical.add_axial_block>`.

.. code-block:: python

   from pyoptex.doe.classical import add_axial_block, full_factorial

   Y1 = full_factorial(factors, n_center=4)
   # ... run Y1, the center points show curvature ...
   Y = add_axial_block(Y1, factors)

Box-Behnken
^^^^^^^^^^^

A Box-Behnken design uses three levels per factor and has no runs at the
corners of the region: all runs are at the midpoints of the edges and at
the center. This is useful when combinations of extreme settings are
infeasible, unsafe or expensive. :py:func:`box_behnken <pyoptex.doe.classical.box_behnken>`
gives the tabulated designs of Box and Behnken (1960) for 3 to 7, 9 to 12
and 16 factors, including their orthogonal blocks. For other numbers of
factors it constructs a design from all pairs of factors, which requires
more runs.

Doehlert
^^^^^^^^

A Doehlert design spreads k\ :sup:`2` + k + 1 runs uniformly over a
sphere around the center, fewer runs than a CCD with a full cube. The
factors use different numbers of levels: 5 for the first factor, 3 for
the last and 7 for the factors in between. Order the factors accordingly,
for example with the factor that is hardest to vary last.

Minimum-point design
^^^^^^^^^^^^^^^^^^^^

The minimum-point design of Box and Draper (1974) has exactly as many runs
as the second-order model has parameters, (k + 1)(k + 2) / 2. For two and
three factors it is the D-optimal design of that size within the cube. For
more factors it is only the best design within its restricted construction:
a better design is known for four factors, and theoretical results imply
that better designs exist for seven or more factors.
:py:func:`minimum_point <pyoptex.doe.classical.minimum_point>` supports 2
to 15 factors. Because the design leaves no residual degrees of freedom,
Box and Draper suggest adding a few center points, with ``n_center``.
It is a natural design to compare with an optimal design of the same
size.

.. _cl_taguchi:

Taguchi and Latin square designs
--------------------------------

Taguchi orthogonal arrays
^^^^^^^^^^^^^^^^^^^^^^^^^

:py:func:`taguchi <pyoptex.doe.classical.taguchi>` gives the standard
orthogonal arrays of Taguchi's robust design method, as tabulated by
Phadke (1989), from the L4 to the L81. They include arrays with two to five
levels and mixed-level arrays such as the L18. In every pair of columns,
each combination of their levels occurs equally often, so all main effects
are orthogonal. The arrays keep Taguchi's row and column order, so factors can
be assigned to columns with his linear graphs and interaction tables.

:py:func:`choose_orthogonal_array <pyoptex.doe.classical.choose_orthogonal_array>`
picks the smallest array that fits the factors, and a column for each
factor. In the two-level arrays these columns follow the minimum
aberration design, which gives a higher resolution than simply using the
first columns.

.. code-block:: python

   from pyoptex.doe.classical import choose_orthogonal_array, taguchi

   name, columns = choose_orthogonal_array(factors)
   Y = taguchi(name, factors, columns=columns)

Crossed arrays
^^^^^^^^^^^^^^

In Taguchi's robust parameter design, an inner array with the control
factors is crossed with an outer array with the noise factors: every
run of the inner array is run at every run of the outer array, so the
variation over the noise settings shows how sensitive each control
setting is to noise.
:py:func:`crossed_array <pyoptex.doe.classical.crossed_array>` crosses any
two designs. The alternative is a combined array: a single design for the
control and noise factors that estimates their interactions directly. An
optimal combined array often needs considerably fewer runs.

Latin squares
^^^^^^^^^^^^^

A Latin square controls two nuisance variables, represented by the rows
and the columns, while testing a treatment factor in t\ :sup:`2` runs.
Every treatment level appears exactly once in every row and every
column.
:py:func:`latin_square <pyoptex.doe.classical.latin_square>` takes the row
factor, the column factor and one or more treatment factors, all
categorical with the same number of levels t. With two treatment factors
it gives a Graeco-Latin square, and with more a hyper-Graeco-Latin square;
both require t to be a prime power. These designs assume that there are
no interactions. Traditionally, the rows, columns and treatment labels are
permuted at random before running the experiment, rather than only the run
order.

.. _cl_space_filling:

Space-filling designs
---------------------

Space-filling designs spread the runs evenly over the region instead of
placing them at the extremes, and do not assume a model. They are mostly
used for deterministic computer experiments and simulations, where the
response can be strongly nonlinear.

* :py:func:`latin_hypercube <pyoptex.doe.classical.latin_hypercube>`
  divides the range of every factor into n strata and uses each stratum
  once. It combines the factors by maximizing the minimum distance between
  runs (``'maximin'``) or by minimizing the discrepancy
  (``'discrepancy'``).
* :py:func:`sliced_latin_hypercube <pyoptex.doe.classical.sliced_latin_hypercube>`
  handles categorical factors as well: every level combination of the
  categorical factors gets its own slice of m runs, which is itself a Latin
  hypercube, while the whole design is a Latin hypercube in the continuous
  factors (Qian, 2012).
* :py:func:`sobol <pyoptex.doe.classical.sobol>` and
  :py:func:`halton <pyoptex.doe.classical.halton>` give low-discrepancy
  sequences; the Sobol' sequence works best with a power of 2 runs, the
  Halton sequence with any number.
* :py:func:`uniform <pyoptex.doe.classical.uniform>` gives a uniform
  design in the sense of Fang, with every factor at n equally spaced
  levels.

Apart from the sliced Latin hypercube, the space-filling functions only take
continuous factors.

Space-filling designs are not intended for fitting a low-order
polynomial, so their D- and I-efficiency is usually much lower than that of
a model-based optimal design. Keep this in mind when comparing them.

.. _cl_mixture:

Mixture designs
---------------

In a mixture experiment the factors are the proportions of the components
of a mixture, which sum to one, so the region is a simplex instead of a
cube. Specify the first q - 1 components as mixture factors; the last
one follows from the sum-to-one constraint. Mixture designs are
analysed with a Scheffé model, without an intercept, so use the same model
when comparing them with an optimal mixture design.

Simplex lattice and simplex centroid
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A {q, m} :py:func:`simplex_lattice <pyoptex.doe.classical.simplex_lattice>`
contains every blend whose proportions are multiples of 1/m, and supports
a Scheffé model of degree m. A
:py:func:`simplex_centroid <pyoptex.doe.classical.simplex_centroid>`
contains the equal-parts blend of every subset of components: the pure
components, all 50/50 blends, and so on up to the overall centroid. With
lower
bounds on the components, both designs are built in pseudocomponents.
``augment=True`` adds check blends inside the simplex to test the fit of
the model (Cornell, 2002).

Uniform mixture design
^^^^^^^^^^^^^^^^^^^^^^

:py:func:`uniform_mixture <pyoptex.doe.classical.uniform_mixture>` spreads n
points evenly over the simplex instead of on a grid, for any number of runs.
It transforms a uniform design on the cube to the simplex (Wang and Fang,
1990; Fang et al., 2018). Lower bounds are handled with pseudocomponents;
with upper bounds the region is no longer a simplex, and an extreme vertices
or optimal mixture design is the alternative.

Extreme vertices
^^^^^^^^^^^^^^^^

With both lower and upper bounds on the components, the region is no
longer a simplex. The extreme vertices design of McLean and Anderson
(1966),
:py:func:`extreme_vertices <pyoptex.doe.classical.extreme_vertices>`,
consists of the vertices of the region, optionally with the centroids of
its edges or faces and the overall centroid. The number of vertices can
grow quickly with the number of components. With additional constraints
or a fixed run budget, consider an optimal mixture design instead.

.. _cl_split_plot:

Split-plot designs
------------------

When some factors are hard to change, an experiment is often run as a
split-plot design: the hard-to-change factors are set once per whole plot,
and the easy-to-change factors are varied within each whole plot. The
analysis must account for this structure: the whole-plot factors are
tested against the whole-plot error, and ordinary least squares generally
gives incorrect standard errors for them. The designs have a
``WholePlot`` column;
randomize them with
``randomize(Y, block_column="WholePlot", shuffle_blocks=True)``.

Fractional factorial split-plot
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:py:func:`split_plot_fractional_factorial <pyoptex.doe.classical.split_plot_fractional_factorial>`
gives the minimum aberration fractional factorial split-plot designs of
Bingham and Sitter (1999). The generators of the whole-plot factors only
contain other whole-plot factors, which keeps their settings constant
within each whole plot. The designs were found by exhaustive search for 4,
8, 16 and 32 runs. If no design exists for the given numbers of runs and
whole plots, the error message lists the alternatives.

.. code-block:: python

   from pyoptex.doe.classical import split_plot_fractional_factorial

   Y = split_plot_fractional_factorial(wp_factors, sp_factors, n_runs=16, n_whole_plots=8)

Split-plot central composite
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:py:func:`split_plot_central_composite <pyoptex.doe.classical.split_plot_central_composite>`
arranges the runs of a CCD in whole plots of equal size with the
equivalent estimation property (Vining, Kowalski and Montgomery, 2005;
Parker, Kowalski and Vining, 2007): the ordinary least squares estimates
of the second-order model equal the split-plot estimates, whatever the
variance components. Ordinary regression can therefore estimate the
coefficients, but standard errors and tests must still account for the
split-plot error structure. ``method='vkm'`` uses more whole plots and leaves
the axial distances free; ``method='mwp'`` uses the minimum number of
whole plots. The designs are tabulated for 1 to 3 whole-plot and 1 to 4
subplot factors.

To evaluate a split-plot design with the split-plot model, use the
metrics of :py:mod:`pyoptex.doe.fixed_structure` with a random effect for
the whole plots; the docstrings show how. These are the same factors and
parameters as for an optimal split-plot design, so the two can be compared
directly.

.. _cl_run_order:

Run order with few level changes
--------------------------------

Another way to deal with hard-to-change factors is to order the runs so
that those factors change as rarely as possible.
:py:func:`gray_code_order <pyoptex.doe.classical.gray_code_order>` puts a
full factorial or a regular two-level fraction in Gray code order, in
which the first factor in ``priority`` changes the fewest times.
:py:func:`level_changes <pyoptex.doe.classical.level_changes>` counts the
level changes of every factor in any design, for example to compare with a
cost-optimal design.

.. warning::

   Because a systematic run order is not randomized, time trends can be
   confounded with the factors that change often. The randomized
   alternative is a split-plot design.

.. _cl_evaluate:

Evaluating a design
-------------------

:py:mod:`pyoptex.doe.classical.evaluate` computes the standard quality
metrics of a design for a given model. It works for any design, classical
or optimal, as long as the model has no random effects. The functions use
the same definitions as the corresponding optimal design criteria. For
example, ``d_efficiency`` equals ``100 * Dopt / n`` and
``average_prediction_variance`` equals ``-Iopt``.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Function
     - Description
   * - :py:func:`d_efficiency <pyoptex.doe.classical.evaluate.d_efficiency>`
     - Computes (det X'X)\ :sup:`1/p` / n as a percentage. It is 100 % for
       an orthogonal two-level design and 0 when the model cannot be
       estimated.
   * - :py:func:`a_efficiency <pyoptex.doe.classical.evaluate.a_efficiency>`
     - Computes p / trace((X'X)\ :sup:`-1`) as a percentage, based on the
       average variance of the estimates.
   * - :py:func:`g_efficiency <pyoptex.doe.classical.evaluate.g_efficiency>`
     - Computes the G-efficiency from the maximum prediction variance over
       the region.
   * - :py:func:`average_prediction_variance <pyoptex.doe.classical.evaluate.average_prediction_variance>`
     - Computes the average prediction variance over the region (the
       I-criterion). The ratio for two designs is their relative
       I-efficiency.
   * - :py:func:`estimation_variance <pyoptex.doe.classical.evaluate.estimation_variance>`
     - Returns the variance of every coefficient, for unit error
       variance.
   * - :py:func:`variance_inflation <pyoptex.doe.classical.evaluate.variance_inflation>`
     - Returns the variance inflation factor of every coefficient. A value
       of 1 means the term is orthogonal to the other terms; values above
       5, or more conservatively 10, are commonly considered problematic.
   * - :py:func:`power <pyoptex.doe.classical.evaluate.power>`
     - Computes the power of the test of every term (an F-test for terms
       with several columns), for given effect sizes. It is the same as
       :py:func:`fixed_structure.evaluate.power <pyoptex.doe.fixed_structure.evaluate.power>`
       without random effects.
   * - :py:func:`alias_matrix <pyoptex.doe.classical.evaluate.alias_matrix>`
     - Shows how terms that are not in the model bias the estimates of the
       model terms.
   * - :py:func:`design_info <pyoptex.doe.classical.evaluate.design_info>`
     - Returns a summary: the numbers of runs and parameters, the D-, A- and
       G-efficiency, the average prediction variance and the estimation
       variances.

The G-efficiency and the average prediction variance are computed from
random points of the region. Call ``set_seed`` with the same seed before
evaluating each design, so that all designs are evaluated on the same
points. For mixtures these points lie inside the constrained simplex.

.. code-block:: python

   from pyoptex.doe.classical.evaluate import design_info
   from pyoptex.utils.model import model2Y2X, partial_rsm_names

   Y2X = model2Y2X(partial_rsm_names({f.name: "quad" for f in factors}), factors)
   info = design_info(Y, factors, Y2X)

.. _cl_compare:

Comparing with an optimal design
--------------------------------

The example
|link-cl-pre|\ |version|\ |link-cl-mid0|\ example_classical_vs_optimal.py\ |link-cl-mid1|\ example_classical_vs_optimal.py\ |link-cl-post|
compares two 20-run designs for three factors and the full second-order
model: a face-centered CCD and an I-optimal design. For a fair
comparison, both designs use the same factors, created with the Factor
class of the optimizer, the same model and the same number of runs, and
``set_seed(0)`` is called before evaluating each design. The result:

.. code-block:: none

                               Face-centered CCD  I-optimal
   D-efficiency (%)                       36.673     42.149
   G-efficiency (%)                       63.037     66.667
   Avg. prediction variance                0.299      0.268
   Max VIF                                 1.818      1.050
   Max |alias| with 3rd order              0.800      0.667
   Sum of squared aliases                  3.840      2.667
   Power, main effects                     0.813      0.876
   Power, interactions                     0.722      0.722
   Power, quadratic                        0.323      0.489

In this example the I-optimal design is at least as good as the CCD on
every metric, and better on all of them except the power for the
interactions, which is equal. It is better not only on the average
prediction variance it was optimized for: the largest gain is the power
for the quadratic effects. Part of the difference is that the CCD spends
six of its 20 runs on replicated center points. These provide a pure-error
estimate and a test for lack of fit, which the metrics above do not
reward.

When a problem fits a classical design, as here, the differences are
moderate and the classical design is a good baseline. They can become
larger when the problem does not match a standard design: when factor
combinations are constrained, when the run budget falls between the
standard sizes, or when hard-to-change factors come with a budget, for
which pyoptex offers cost-optimal designs (see :ref:`qc_cost`).

.. _cl_limits:

Limitations
-----------

* The classical designs are tabulated or constructed for specific
  numbers of factors and runs. Each function documents its supported
  range; for other inputs, it raises an error that names the
  alternatives, which may include an optimal design.
* The classical design functions do not support arbitrary constraints on
  the factor combinations.
* The Taguchi arrays do not include the assignment of interactions with
  linear graphs, merging of columns or dummy levels.
* Definitive screening designs of orders 36 and 46 are not implemented;
  the next size up is used.
* The split-plot designs are only available for the tabulated ranges.
  Split-plot Box-Behnken designs are not included.
* The evaluation functions do not include random effects; for split-plot
  designs use the metrics of :py:mod:`pyoptex.doe.fixed_structure`.

References
----------

* Bingham, D. and Sitter, R. R. (1999). Minimum-aberration two-level fractional factorial split-plot designs. *Technometrics* 41(1), 62-70.
* Box, G. E. P. and Behnken, D. W. (1960). Some new three level designs for the study of quantitative variables. *Technometrics* 2(4), 455-475.
* Box, G. E. P. and Hunter, J. S. (1957). Multi-factor experimental designs for exploring response surfaces. *Annals of Mathematical Statistics* 28(1), 195-241.
* Box, M. J. and Draper, N. R. (1974). On minimum-point second-order designs. *Technometrics* 16(4), 613-616.
* Cornell, J. A. (2002). *Experiments with Mixtures*, 3rd ed. Wiley.
* Doehlert, D. H. (1970). Uniform shell designs. *Journal of the Royal Statistical Society, Series C* 19(3), 231-239.
* Fang, K.-T., Liu, M.-Q., Qin, H. and Zhou, Y.-D. (2018). *Theory and Application of Uniform Experimental Designs*. Springer.
* Jones, B. and Nachtsheim, C. J. (2011). A class of three-level designs for definitive screening in the presence of second-order effects. *Journal of Quality Technology* 43(1), 1-15.
* Jones, B. and Nachtsheim, C. J. (2017). Effective design-based model selection for definitive screening designs. *Technometrics* 59(3), 319-329.
* Lin, D. K. J. (1993). A new class of supersaturated designs. *Technometrics* 35(1), 28-31.
* Lin, D. K. J. and Draper, N. R. (1992). Projection properties of Plackett and Burman designs. *Technometrics* 34(4), 423-428.
* McLean, R. A. and Anderson, V. L. (1966). Extreme vertices design of mixture experiments. *Technometrics* 8(3), 447-454.
* Mee, R. W. (2009). *A Comprehensive Guide to Factorial Two-Level Experimentation*. Springer.
* Parker, P. A., Kowalski, S. M. and Vining, G. G. (2007). Construction of balanced equivalent estimation second-order split-plot designs. *Technometrics* 49(1), 56-65.
* Phadke, M. S. (1989). *Quality Engineering Using Robust Design*. Prentice Hall.
* Plackett, R. L. and Burman, J. P. (1946). The design of optimum multifactorial experiments. *Biometrika* 33(4), 305-325.
* Qian, P. Z. G. (2012). Sliced Latin hypercube designs. *Journal of the American Statistical Association* 107(497), 393-399.
* Vining, G. G., Kowalski, S. M. and Montgomery, D. C. (2005). Response surface designs within a split-plot structure. *Journal of Quality Technology* 37(2), 115-129.
* Wang, Y. and Fang, K.-T. (1990). Number theoretic method in applied statistics. *Chinese Annals of Mathematics, Series B* 11(1), 51-65.
