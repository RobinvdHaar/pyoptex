.. |link-qc-pre| raw:: html

  <a href="https://github.com/mborn1/pyoptex/blob/

.. |link-qc-mid0-cost-codex| raw:: html

  /examples/doe/cost_optimal/codex/

.. |link-qc-mid1| raw:: html

  ">

.. |link-qc-post| raw:: html

  </a>

Saving and loading a design
===========================

A design can be saved to one JSON file together with the problem it was made for,
and loaded again later, for example to evaluate it, to compare it with other designs,
or to augment it. This works for the cost-optimal, fixed-structure and
split\ :sup:`k`\ -plot designs.

>>> from pyoptex.utils.io import save_design, load_design
>>> save_design('design.json', Y, params, info={'name': 'screening', 'seed': 42})
>>> Y, params, info = load_design('design.json')
>>> info['name']
'screening'

The loaded `params` are built again with the module's `default_fn` and `create_parameters`,
so they work with every evaluation function, such as
:py:func:`evaluate_metrics <pyoptex.doe.cost_optimal.evaluate.evaluate_metrics>`.
`info` is returned as it was given (an empty dict when none was); if you do not need it,
write ``Y, params, _ = load_design(...)``.
A complete example is |link-qc-pre|\ |version|\ |link-qc-mid0-cost-codex|\ example_save_load.py\ |link-qc-mid1|\ example_save_load.py\ |link-qc-post|.

What the file holds
-------------------

The file holds the design and the problem it was made for. Matrices computed from them,
such as the model matrix or `Vinv`, are not stored: loading computes them again.

* the design, in real units, as `create_*_design` returned it;
* the factors, and the prior design in real units;
* the model, the cost function, the criterion with its covariate function,
  and the constraints script;
* the arguments of `create_parameters` of the module, such as the number of runs,
  the block effects, the plots of a prior design, or the groups to optimize;
* `info`, plain values of your own, such as a name, a description, the seed or the run time.
  The versions of Python, pyoptex, numpy, scipy, pandas and numba, and the date, are added
  next to it, not in it, so they cannot clash with a key of your own.

The file lets you evaluate and reuse a design, not run the search again. To rerun a search,
note in `info` what it needs, such as the seed, `nsims` and `nreps`; the same pyoptex and
numpy versions are needed as well.

Before writing, `save_design` builds the parameters again from what the file will hold and
compares them with `params`, so a file that is written loads into the same parameters.

Constraints are saved as their script, so they must have been made with
:py:func:`parse_constraints_script <pyoptex.doe.constraints.parse_constraints_script>`.
The operators of the CODEX algorithm (sampling, temperature, ...) are not saved:
loading uses the defaults of `default_fn`, which serve to evaluate the design.

Check values
------------

The file also stores the criterion value of the design and, for a cost-optimal design,
every cost and budget. Loading computes them again and gives a warning that names any
value that differs, together with the versions of the packages that differ between the file
and now, for example when the file was edited, or saved with another version of pyoptex,
numpy or scipy. Criteria that draw random samples, such as I-optimality, are computed under
a fixed random seed for this check, without changing the random state of your script.

Your own functions
------------------

Functions of pyoptex, such as
:py:func:`fixed_runs_cost <pyoptex.doe.cost_optimal.cost.fixed_runs_cost>`,
:py:func:`cov_time_trend <pyoptex.doe.cost_optimal.cov.cov_time_trend>` or the model of
:py:func:`model2Y2X <pyoptex.utils.model.model2Y2X>`, and the criteria of pyoptex are saved
as their name and their arguments.

A function you wrote yourself, such as a cost function or a covariate function, is saved
as its name and its source text. Pass it again when loading, by name:

>>> Y, params, info = load_design('design.json', functions={'my_cost': my_cost})

Or save it with the file, pickled with `cloudpickle` (``pip install pyoptex[save]``),
so that loading does not need it:

>>> save_design('design.json', Y, params, pickle_functions=True)
>>> Y, params, info = load_design('design.json', allow_pickle=True)

The cost functions of pyoptex that are compiled with numba, such as
:py:func:`parallel_worker_cost <pyoptex.doe.cost_optimal.cost.parallel_worker_cost>`,
are saved in the same way as your own functions. ``pickle_functions=True`` pickles what it can:
a function that cannot be pickled, for example one compiled with numba inside another function,
or whose pickle does not load, is saved by name with a warning, and is passed with ``functions=`` when loading.

.. warning::
    Unpickling a function runs code from the file. Only pass ``allow_pickle=True`` for
    files you trust, such as your own. Without it, loading runs no code from the file:
    it only rebuilds the functions and criteria of pyoptex, and a constraints script that
    is not a constraint is refused.
