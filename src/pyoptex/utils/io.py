"""
Saving a design to one JSON file, with the problem it was made for, and loading it again.

The file holds what the parameters were built from: the factors, the model, the cost
function, the criterion, the constraints script, the prior and the module's own
arguments of ``create_parameters``. It does not hold derived matrices: loading builds
the parameters again with the module's ``default_fn`` and ``create_parameters``.

A function or object is saved in one of three ways:

1. A recipe: a function of pyoptex, or a ``functools.partial`` of one with plain data
   as arguments (what pyoptex's own factories such as
   :py:func:`fixed_runs_cost <pyoptex.doe.cost_optimal.cost.fixed_runs_cost>` or
   :py:func:`model2Y2X <pyoptex.utils.model.model2Y2X>` return), saved as its name and
   arguments.
2. A criterion of pyoptex, saved as its class and its constructor's arguments.
3. Anything else, such as a function the user wrote: saved as its name (and its source
   text, for reading), and with ``pickle_functions=True`` also pickled with
   ``cloudpickle``. Loading takes it from ``functions=``, or unpickles it when
   ``allow_pickle=True``.

Only the functions and classes listed in this module are rebuilt from a file. Together
with :py:func:`parse_constraints_script <pyoptex.doe.constraints.parse_constraints_script>`,
which refuses a script that is not a constraint, loading a file runs no code from it,
unless ``allow_pickle=True`` is passed.
"""

import base64
import datetime
import functools
import inspect
import json
import os
import pickle
import platform
import warnings
from collections.abc import Callable, Mapping
from typing import Any

import numba
import numpy as np
import pandas as pd
import scipy

from .. import __version__
from ..doe.constraints import parse_constraints_script
from ..doe.cost_optimal import cost as _co_cost
from ..doe.cost_optimal import cov as _co_cov
from ..doe.cost_optimal import metric as _co_metric
from ..doe.cost_optimal.codex import wrapper as _co_wrapper
from ..doe.cost_optimal.evaluate import evaluate_metrics as _co_evaluate_metrics
from ..doe.cost_optimal.utils import Factor as _CoFactor
from ..doe.cost_optimal.utils import Parameters as _CoParameters
from ..doe.fixed_structure import cov as _fs_cov
from ..doe.fixed_structure import metric as _fs_metric
from ..doe.fixed_structure import wrapper as _fs_wrapper
from ..doe.fixed_structure.evaluate import evaluate_metrics as _fs_evaluate_metrics
from ..doe.fixed_structure.splitk_plot import metric as _sp_metric
from ..doe.fixed_structure.splitk_plot import wrapper as _sp_wrapper
from ..doe.fixed_structure.splitk_plot.utils import Parameters as _SpParameters
from ..doe.fixed_structure.splitk_plot.utils import Plot as _Plot
from ..doe.fixed_structure.splitk_plot.utils import extend_design as _extend_design
from ..doe.fixed_structure.utils import Factor as _FsFactor
from ..doe.fixed_structure.utils import Parameters as _FsParameters
from ..doe.fixed_structure.utils import RandomEffect as _RandomEffect
from . import design as _design
from . import model as _model
from .design import decode_design, encode_design

#: The version of the file layout, raised when a change makes old files unreadable.
FORMAT = 1

_COST_OPTIMAL = "pyoptex.doe.cost_optimal.codex"
_FIXED_STRUCTURE = "pyoptex.doe.fixed_structure"
_SPLITK_PLOT = "pyoptex.doe.fixed_structure.splitk_plot"

# The relative difference allowed between a stored check value and the recomputed one: rounding only, since the
# random samples of a criterion are drawn under a fixed seed
_CHECK_RTOL = 1e-9

# The difference allowed between the arrays of the saved parameters and the ones rebuilt from the file
# (a prior goes through denormalizing and normalizing again)
_REBUILD_TOL = 1e-12


################################################
# The registry: what a file can name


def _named(module, *names):
    """Pairs each object with its name as it is imported: '<module>.<name>'."""
    return {f"{module.__name__}.{name}": getattr(module, name) for name in names}


#: Case 1: the functions a recipe can name, those that pyoptex's own factories bind with ``functools.partial``.
#: Only module-level functions that compute a value from their arguments; nothing that writes, evaluates
#: or imports.
_FUNCTIONS: dict[str, Callable[..., Any]] = {
    **_named(_design, "x2fx"),
    **_named(_model, "identityY2X", "_mixture_x2fx"),
    **_named(_co_cost, "_fn_no_params", "_combined", "_fixed_runs", "_max_changes_cost"),
    **_named(_co_cov, "no_cov", "_time_trend", "_double_time_trend", "_block"),
    **_named(_fs_cov, "no_cov", "_time_trend", "_double_time_trend"),
}

#: Case 2: the criteria, saved as their class and the arguments of their constructor.
_CRITERIA: dict[str, type] = {
    **_named(_co_metric, "Dopt", "Aopt", "Iopt", "Coverage", "Aliasing"),
    **_named(_fs_metric, "Dopt", "Aopt", "Iopt", "Coverage", "Maximin", "Aliasing"),
    **_named(_sp_metric, "Dopt", "Aopt", "Iopt", "Coverage", "Maximin", "Aliasing"),
}

#: The namedtuples that can appear as data: the random effects and plots of a factor.
_TUPLES: dict[str, type] = {
    "pyoptex.doe.fixed_structure.RandomEffect": _RandomEffect,
    "pyoptex.doe.fixed_structure.splitk_plot.Plot": _Plot,
}

_FUNCTION_NAMES = {id(f): name for name, f in _FUNCTIONS.items()}
_CRITERION_NAMES = {c: name for name, c in _CRITERIA.items()}
_TUPLE_NAMES = {c: name for name, c in _TUPLES.items()}


################################################
# Encoding


class _NotPlain(Exception):
    """Raised by the encoder for an object that is neither plain data nor in the registry."""


class _Custom:
    """
    Collects the functions and objects saved under case 3 while a document is written.

    Attributes
    ----------
    pickle_functions : bool
        Whether to pickle them with cloudpickle.
    objects : dict(str, obj)
        The objects by the name under which they are saved.
    not_pickled : dict(str, str)
        The objects saved without a pickle although asked for, with the reason.
    """

    def __init__(self, pickle_functions):
        self.pickle_functions = pickle_functions
        self.objects = {}
        self.not_pickled = {}

    def encode(self, obj, slot):
        """
        Saves `obj` under case 3, as its name, its source text if there is one,
        and its pickle if asked for and the pickle loads.

        Parameters
        ----------
        obj : obj
            The function or object.
        slot : str
            Where it is used, its name when it has no ``__name__``.

        Returns
        -------
        data : dict
            The record in the file.
        """
        name = getattr(obj, "__name__", None)
        name = name if isinstance(name, str) and name not in ("", "<lambda>") else slot
        if name in self.objects and self.objects[name] is not obj:
            raise ValueError(
                f"Two different functions are named {name!r}, so loading could not tell them apart. "
                "Give them different names."
            )
        self.objects[name] = obj

        try:
            source = inspect.getsource(obj)
        except (TypeError, OSError):
            source = None
        record = {"name": name, "source": source}

        if not self.pickle_functions:
            return record

        # What cannot be pickled, or whose pickle does not load, is saved by name only, so that a long search
        # still ends with a file; save_design warns about them
        try:
            import cloudpickle
        except ImportError:
            self.not_pickled[name] = "cloudpickle is not installed: pip install pyoptex[save]"
            return record
        try:
            pickled = cloudpickle.dumps(obj)
        except Exception as e:
            self.not_pickled[name] = f"cannot be pickled: {type(e).__name__}: {e}"
            return record
        try:
            pickle.loads(pickled)
        except Exception as e:
            self.not_pickled[name] = f"its pickle does not load: {type(e).__name__}: {e}"
            return record
        record["pickle"] = base64.b64encode(pickled).decode("ascii")
        return record


def _encode_scalar(x):
    """A Python or numpy scalar as plain JSON data; inf and nan as a tag, since JSON has neither."""
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return x if np.isfinite(x) else {"float": repr(x)}
    if isinstance(x, str):
        return x
    raise _NotPlain(x)


def _encode_array(a):
    """A numpy array of numbers, booleans or texts."""
    if a.dtype.kind not in "biufUO":
        raise _NotPlain(a)
    if a.dtype.kind == "f" and not np.all(np.isfinite(a)):
        raise ValueError("An array with inf or nan cannot be saved")
    if a.dtype.kind == "O":
        for x in a.ravel():
            _encode_scalar(x)
    data = {"array": a.tolist(), "dtype": "str" if a.dtype.kind == "U" else str(a.dtype)}
    if a.size == 0:
        data["shape"] = list(a.shape)
    return data


def _encode(obj, custom=None, slot="function"):
    """
    Encodes `obj` as plain JSON data.

    Plain data are None, booleans, numbers, texts, lists, tuples, numpy arrays, slices
    and the registered namedtuples. Functions are saved as a recipe (case 1), criteria as
    their class and arguments (case 2). Anything else raises `_NotPlain`, unless `custom`
    is given: then it is saved under case 3.

    Parameters
    ----------
    obj : obj
        The object to encode.
    custom : None or :py:class:`_Custom`
        Where case 3 objects go; None to refuse them.
    slot : str
        Where the object is used, for the name of a case 3 object without one.

    Returns
    -------
    data : obj
        Plain JSON data.
    """
    try:
        return _encode_known(obj, custom)
    except _NotPlain:
        if custom is None:
            raise
        return custom.encode(obj, slot)


def _encode_known(obj, custom):
    """Encodes plain data, a recipe or a criterion; raises `_NotPlain` for anything else."""
    if obj is None or isinstance(obj, (bool, int, float, str, np.generic)):
        return _encode_scalar(obj) if obj is not None else None
    if isinstance(obj, np.ndarray):
        return _encode_array(obj)
    if type(obj) in _TUPLE_NAMES:
        return {"tuple_class": _TUPLE_NAMES[type(obj)], "fields": {k: _encode(v) for k, v in obj._asdict().items()}}
    if isinstance(obj, list):
        return [_encode(x) for x in obj]
    if isinstance(obj, tuple) and not hasattr(obj, "_fields"):
        return {"tuple": [_encode(x) for x in obj]}
    if isinstance(obj, slice):
        return {"slice": [_encode(obj.start), _encode(obj.stop), _encode(obj.step)]}

    # Case 1: a function of the registry, or a partial of one with plain arguments (no case 3 inside a recipe,
    # since the user has no name for a function a pyoptex factory wrapped)
    if id(obj) in _FUNCTION_NAMES:
        return {"function": _FUNCTION_NAMES[id(obj)]}
    if isinstance(obj, functools.partial) and id(obj.func) in _FUNCTION_NAMES:
        data = {"function": _FUNCTION_NAMES[id(obj.func)]}
        if obj.args:
            data["args"] = [_encode(x) for x in obj.args]
        if obj.keywords:
            data["kwargs"] = {k: _encode(v) for k, v in obj.keywords.items()}
        return data

    # Case 2: a criterion of the registry, with the attributes named after its constructor's parameters;
    # an argument may be a function of the user (a covariate function)
    if type(obj) in _CRITERION_NAMES:
        names = list(inspect.signature(type(obj)).parameters)
        if not all(hasattr(obj, p) for p in names):
            raise _NotPlain(obj)
        return {
            "class": _CRITERION_NAMES[type(obj)],
            "arguments": {p: _encode(getattr(obj, p), custom, slot=p) for p in names},
        }

    raise _NotPlain(obj)


################################################
# Decoding


class _Resolver:
    """
    Finds the objects saved under case 3 while a document is read.

    Attributes
    ----------
    functions : dict(str, obj)
        The objects given by the caller, by name.
    allow_pickle : bool
        Whether pickled objects may be unpickled.
    """

    def __init__(self, functions, allow_pickle):
        self.functions = dict(functions or {})
        self.allow_pickle = allow_pickle

    def check(self, records):
        """
        Raises one error that names every case 3 object that cannot be found,
        before anything is rebuilt.

        Parameters
        ----------
        records : list(dict)
            The case 3 records of the document.
        """
        missing = [r["name"] for r in records if r["name"] not in self.functions and "pickle" not in r]
        pickled = [
            r["name"] for r in records if r["name"] not in self.functions and "pickle" in r and not self.allow_pickle
        ]
        message = []
        if missing:
            message.append(
                f"The file names functions it does not contain: {', '.join(sorted(set(missing)))}. "
                "Pass them as load_design(..., functions={name: function})."
            )
        if pickled:
            message.append(
                f"The file contains pickled functions: {', '.join(sorted(set(pickled)))}. Unpickling runs code, "
                "so pass them as load_design(..., functions={name: function}), or allow_pickle=True if you "
                "trust the file."
            )
        if message:
            raise ValueError(" ".join(message))

    def resolve(self, record):
        """
        The object of a case 3 record.

        Parameters
        ----------
        record : dict
            The record in the file.

        Returns
        -------
        obj : obj
            The object from `functions`, or unpickled.
        """
        name = record["name"]
        if name in self.functions:
            return self.functions[name]
        if "pickle" in record and self.allow_pickle:
            try:
                # Runs code from the file: only with allow_pickle=True, for files the caller trusts
                return pickle.loads(base64.b64decode(record["pickle"]))
            except Exception as e:
                # A file from another machine or with other versions can still fail here
                raise ValueError(
                    f"The function {name!r} could not be unpickled ({type(e).__name__}: {e}). "
                    f"Pass it as load_design(..., functions={{{name!r}: ...}})."
                ) from e
        raise ValueError(f"The function {name!r} is not available")  # check() raises first


def _custom_records(data):
    """All case 3 records in (a part of) a document."""
    if isinstance(data, dict):
        if "name" in data and "source" in data:
            return [data]
        return [r for v in data.values() for r in _custom_records(v)]
    if isinstance(data, list):
        return [r for v in data for r in _custom_records(v)]
    return []


_TAGS = ("float", "array", "tuple", "slice", "tuple_class", "function", "class", "name")


def _decode(data, resolver=None):
    """
    The inverse of `_encode`. Rebuilds only what the registry lists.

    Parameters
    ----------
    data : obj
        Plain JSON data.
    resolver : None or :py:class:`_Resolver`
        Finds case 3 objects; None to refuse them.

    Returns
    -------
    obj : obj
        The object.
    """
    if data is None or isinstance(data, (bool, int, float, str)):
        return data
    if isinstance(data, list):
        return [_decode(x, resolver) for x in data]
    if not isinstance(data, dict):
        raise ValueError(f"Not a value pyoptex wrote: {data!r}")

    tag = next((t for t in _TAGS if t in data), None)
    if tag is None:
        raise ValueError(f"Not a value pyoptex wrote: {sorted(data)}")
    if tag == "float":
        return float(data["float"])
    if tag == "array":
        dtype = object if data["dtype"] == "O" or data["dtype"] == "object" else data["dtype"]
        a = np.array(data["array"], dtype=dtype)
        return a.reshape(data["shape"]) if "shape" in data else a
    if tag == "tuple":
        return tuple(_decode(x, resolver) for x in data["tuple"])
    if tag == "slice":
        return slice(*(_decode(x, resolver) for x in data["slice"]))
    if tag == "tuple_class":
        cls = _lookup(_TUPLES, data["tuple_class"], "namedtuple")
        return cls(**{k: _decode(v, resolver) for k, v in data["fields"].items()})
    if tag == "function":
        f = _lookup(_FUNCTIONS, data["function"], "function")
        args = [_decode(x, resolver) for x in data.get("args", [])]
        kwargs = {k: _decode(v, resolver) for k, v in data.get("kwargs", {}).items()}
        if not args and not kwargs and "args" not in data and "kwargs" not in data:
            return f
        p = functools.partial(f, *args, **kwargs)
        # The name and docs, as pyoptex's factories give them with functools.wraps (combine_costs reads __name__)
        return functools.update_wrapper(p, args[0] if args and callable(args[0]) else f)
    if tag == "class":
        cls = _lookup(_CRITERIA, data["class"], "criterion")
        return cls(**{k: _decode(v, resolver) for k, v in data["arguments"].items()})
    # tag == "name": case 3
    if resolver is None:
        raise ValueError(f"The function {data['name']!r} cannot be read here")
    return resolver.resolve(data)


def _lookup(registry, name, kind):
    """The object of the registry with this name, or an error: a file can only name what pyoptex saves."""
    if name not in registry:
        raise ValueError(
            f"The file names the {kind} {name!r}, which pyoptex does not save: only what save_design writes "
            "can be read."
        )
    return registry[name]


################################################
# Tables and the parts of each module


def _table(df, factors):
    """A design or prior in real units as a table: the factors' columns, one list per run."""
    if df is None:
        return None
    cols = [str(f.name) for f in factors]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"The design has no column for the factors {missing}")
    rows = df[cols].to_numpy(dtype=object).tolist()
    data = [[_encode_scalar(x) for x in row] for row in rows]
    if any(isinstance(x, dict) for row in data for x in row):
        raise ValueError("A design with missing or infinite values cannot be saved")
    return {"columns": cols, "data": data}


def _from_table(data):
    """The inverse of `_table`."""
    if data is None:
        return None
    df = pd.DataFrame(data["data"], columns=data["columns"])
    return df.infer_objects() if len(df) > 0 else df


def _denormalized(Y, factors):
    """A normalized, decoded design as a dataframe in real units."""
    df = pd.DataFrame(Y, columns=[str(f.name) for f in factors])
    for f in factors:
        df[str(f.name)] = f.denormalize(df[str(f.name)])
    return df


class _CostOptimal:
    """The cost-optimal CODEX module."""

    name = _COST_OPTIMAL
    params_type = _CoParameters
    factor = _CoFactor
    fields = ("colstart", "coords", "ratios", "effect_types", "grouped_cols", "prior", "use_formulas")

    @staticmethod
    def parameters(params):
        prior = None
        if len(params.prior) > 0:
            prior = _denormalized(
                decode_design(params.prior, params.effect_types, coords=params.coords), params.factors
            )
        return {"use_formulas": bool(params.use_formulas)}, prior, {"cost": params.fn.cost}

    @staticmethod
    def build(factors, fn, parameters, prior, constraints):
        fnset = _co_wrapper.default_fn(1, factors, fn["cost"], fn["metric"], fn["Y2X"], constraints=constraints)
        return _co_wrapper.create_parameters(factors, fnset, prior=prior, use_formulas=parameters["use_formulas"])

    @staticmethod
    def check(Y, params):
        (value,) = _co_evaluate_metrics(Y, params, [params.fn.metric])
        Yn = Y.copy()
        for f in params.factors:
            Yn[str(f.name)] = f.normalize(Yn[str(f.name)])
        Yenc = encode_design(
            Yn[[str(f.name) for f in params.factors]].astype(float).to_numpy(), params.effect_types, params.coords
        )
        costs = [{"cost": float(np.sum(c)), "budget": m} for c, m, _ in params.fn.cost(Yenc, params)]
        return {"metric": value, "costs": costs}


class _FixedStructure:
    """The fixed-structure module."""

    name = _FIXED_STRUCTURE
    params_type: type = _FsParameters
    factor = _FsFactor
    fields: tuple[str, ...] = (
        "nruns",
        "effect_types",
        "effect_levels",
        "grps",
        "ratios",
        "coords",
        "prior",
        "colstart",
        "Zs",
        "Vinv",
        "nprior",
    )

    @staticmethod
    def parameters(params):
        prior = None if params.nprior == 0 else _denormalized(params.prior[: params.nprior], params.factors)
        parameters = {
            "nruns": int(params.nruns),
            "block_effects": list(params.block_effects),
            "grps": params.extra_grps,
        }
        return parameters, prior, {}

    @staticmethod
    def build(factors, fn, parameters, prior, constraints):
        fnset = _fs_wrapper.default_fn(factors, fn["metric"], fn["Y2X"], constraints=constraints)
        return _fs_wrapper.create_parameters(
            factors,
            fnset,
            parameters["nruns"],
            block_effects=parameters["block_effects"],
            prior=prior,
            grps=parameters["grps"],
        )

    @staticmethod
    def check(Y, params):
        (value,) = _fs_evaluate_metrics(Y, params, [params.fn.metric])
        return {"metric": value}


class _SplitkPlot(_FixedStructure):
    """The split-plot module."""

    name = _SPLITK_PLOT
    params_type = _SpParameters
    fields = (*_FixedStructure.fields, "plot_sizes", "c", "alphas", "thetas", "thetas_inv", "compute_update")

    @staticmethod
    def parameters(params):
        prior = None
        if params.nprior > 0:
            # The rows of the prior as given: create_parameters extends it to the new plot sizes, inserting the
            # new runs between its own, so they are found by extending a column of run numbers the same way
            old_plot_sizes = np.ones(len(params.plot_sizes), dtype=np.int64) * -1
            for p in params.prior_plots:
                old_plot_sizes[p.level] = p.size
            runs = np.arange(1, params.nprior + 1, dtype=np.float64)[:, None]
            extended = _extend_design(runs, old_plot_sizes, params.plot_sizes, np.zeros(1, dtype=np.int64))
            prior = _denormalized(params.prior[np.flatnonzero(extended[:, 0] > 0)], params.factors)
        parameters = {
            "use_formulas": bool(params.compute_update),
            "prior_plots": params.prior_plots,
            "grps": params.extra_grps,
        }
        return parameters, prior, {}

    @staticmethod
    def build(factors, fn, parameters, prior, constraints):
        fnset = _sp_wrapper.default_fn(factors, fn["metric"], fn["Y2X"], constraints=constraints)
        return _sp_wrapper.create_parameters(
            factors,
            fnset,
            prior=None if prior is None else (prior, parameters["prior_plots"]),
            grps=parameters["grps"],
            use_formulas=parameters["use_formulas"],
        )


_MODULES = {m.name: m for m in (_CostOptimal, _FixedStructure, _SplitkPlot)}
_MODULE_OF = {m.params_type: m for m in (_CostOptimal, _FixedStructure, _SplitkPlot)}


################################################
# Check values and versions


def _check_values(module, Y, params):
    """The check values of a design, computed under numpy's seed 0; numpy gets its random state back."""
    state = np.random.get_state()
    try:
        np.random.seed(0)
        return module.check(Y, params)
    finally:
        np.random.set_state(state)


def _plain_checks(values):
    """Check values as plain JSON data, for the file."""
    if isinstance(values, dict):
        return {k: _plain_checks(v) for k, v in values.items()}
    if isinstance(values, list):
        return [_plain_checks(v) for v in values]
    return _encode(values)


def _check_numbers(data):
    """The check values stored in a file, as numbers."""
    if isinstance(data, dict) and not any(t in data for t in ("float", "array")):
        return {k: _check_numbers(v) for k, v in data.items()}
    if isinstance(data, list):
        return [_check_numbers(v) for v in data]
    return _decode(data)


def _compare_checks(stored, computed, path="check"):
    """The names of the check values that differ, with both values."""
    if isinstance(stored, dict):
        return [d for k in stored for d in _compare_checks(stored[k], computed[k], f"{path}.{k}")]
    if isinstance(stored, list):
        if len(stored) != len(computed):
            return [f"{path}: {len(computed)} values, the file stores {len(stored)}"]
        return [d for i, (s, c) in enumerate(zip(stored, computed)) for d in _compare_checks(s, c, f"{path}[{i}]")]
    if np.allclose(stored, computed, rtol=_CHECK_RTOL, atol=0, equal_nan=True):
        return []
    return [f"{path} is {computed}, the file stores {stored}"]


def _versions():
    """The versions of Python and of the packages the check values depend on."""
    return {
        "pyoptex": __version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "numba": numba.__version__,
    }


def _same(a, b):
    """Whether two parts of the parameters are equal, up to the rounding of a denormalized prior."""
    if isinstance(a, (list, tuple)) and not isinstance(a, np.ndarray):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if a is None or b is None:
        return a is None and b is None
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False
    if a.dtype.kind == "f" or b.dtype.kind == "f":
        return bool(np.allclose(a, b, rtol=_REBUILD_TOL, atol=_REBUILD_TOL, equal_nan=True))
    return bool(np.array_equal(a, b))


################################################
# The document


def _dumps(data, indent=0):
    """
    JSON text with an indent of two per level, but a list of numbers and texts, or of such lists
    (a row of a table, an array), on one line.
    """
    pad, inner = "  " * indent, "  " * (indent + 1)
    if isinstance(data, dict) and data:
        items = [f"{inner}{json.dumps(k)}: {_dumps(v, indent + 1)}" for k, v in data.items()]
        return "{\n" + ",\n".join(items) + "\n" + pad + "}"
    if isinstance(data, list) and data:
        if all(not isinstance(x, (dict, list)) for x in data):
            return json.dumps(data, allow_nan=False)
        if all(isinstance(x, list) and all(not isinstance(y, (dict, list)) for y in x) for x in data):
            return "[\n" + ",\n".join(inner + json.dumps(x, allow_nan=False) for x in data) + "\n" + pad + "]"
        return "[\n" + ",\n".join(inner + _dumps(x, indent + 1) for x in data) + "\n" + pad + "]"
    return json.dumps(data, allow_nan=False)


def _read(doc, resolver):
    """The design and the parameters of a document."""
    if doc.get("format") != FORMAT:
        raise ValueError(
            f"The file has format {doc.get('format')!r}, this version of pyoptex ({__version__}) reads format {FORMAT}"
        )
    if doc.get("module") not in _MODULES:
        raise ValueError(f"The file names the module {doc.get('module')!r}, which pyoptex does not save")
    module = _MODULES[doc["module"]]

    # Every function the file needs, before anything is built
    resolver.check(_custom_records(doc["fn"]))

    factors = [module.factor(**{k: _decode(v) for k, v in f.items()}) for f in doc["factors"]]
    fn = {k: _decode(v, resolver) for k, v in doc["fn"].items() if k != "constraints"}
    script = doc["fn"]["constraints"]
    constraints = None if script == "" else parse_constraints_script(script, factors)
    parameters = {k: _decode(v) for k, v in doc["parameters"].items()}
    params = module.build(factors, fn, parameters, _from_table(doc["prior"]), constraints)
    return _from_table(doc["design"]), params, module


################################################
# Public functions


def save_design(
    path: str | os.PathLike[str],
    Y: pd.DataFrame,
    params: Any,
    info: Mapping[str, Any] | None = None,
    pickle_functions: bool = False,
) -> None:
    """
    Saves a design with the problem it was made for to one JSON file.

    The file holds the design and the prior in real units, the factors, the model, the cost function,
    the criterion with its covariates, the constraints script and the module's own arguments of
    ``create_parameters``. :py:func:`load_design <pyoptex.utils.io.load_design>` builds the parameters
    again from them. Works for the parameters of the cost-optimal, fixed-structure and split-plot
    modules.

    Functions of pyoptex and its criteria are saved as their name and arguments. A function of your
    own is saved as its name and source text; pass it to ``load_design(..., functions=...)`` when
    loading, or save it with ``pickle_functions=True``.

    Before writing, the parameters are built again from what the file will hold and compared with
    `params`: their arrays, and the criterion value (and for a cost-optimal design, every cost and
    budget) on both, computed under a fixed random seed. So a file that is written loads into the same
    parameters. These check values are stored as well, with the versions of Python, pyoptex, numpy,
    scipy, pandas and numba, so that loading can check them.

    Parameters
    ----------
    path : str or os.PathLike
        The file to write. An existing file is overwritten.
    Y : pd.DataFrame
        The design, denormalized and decoded, as the ``create_*_design`` functions return it.
    params : Parameters
        The parameters the design was made with.
    info : None or dict
        Information of your own to keep with the design, such as a name, a description,
        the seed or the run time. Only plain values (numbers, texts, lists, dicts).
    pickle_functions : bool
        Whether to pickle the functions of your own with cloudpickle (``pip install pyoptex[save]``),
        so that loading does not need them. Loading pickled functions runs code from the file.
        A function that cannot be pickled, or whose pickle does not load, is saved by name only,
        with one warning that lists them.

    Raises
    ------
    ValueError
        If a part of the problem cannot be saved: constraints without a script, a design with
        missing values, or `info` that is not plain data.
    RuntimeError
        If the parameters built again from the file differ from `params`, before anything is
        written. This would be a bug in pyoptex.
    """
    info = dict(info or {})
    try:
        json.dumps(info, allow_nan=False)
    except (TypeError, ValueError) as e:
        raise ValueError(f"info must hold plain values only (numbers, texts, lists, dicts): {e}") from e

    module = _MODULE_OF.get(type(params))
    if module is None:
        raise TypeError(f"Not the parameters of a pyoptex design: {type(params)}")

    script = getattr(params.fn.constraints, "script", None)
    if script is None:
        raise ValueError(
            "The constraints have no script, so they cannot be saved: write them as a script with "
            "parse_constraints_script and make the parameters again with default_fn."
        )

    # The document, without its check values
    custom = _Custom(pickle_functions)
    parameters, prior, extra = module.parameters(params)
    doc = {
        "format": FORMAT,
        "versions": _versions(),
        "saved": datetime.datetime.now().isoformat(timespec="seconds"),
        "module": module.name,
        "info": info,
        "factors": [{k: _encode(v) for k, v in f._asdict().items()} for f in params.factors],
        "design": _table(Y, params.factors),
        "prior": _table(prior, params.factors),
        "parameters": {k: _encode(v) for k, v in parameters.items()},
        "fn": {
            "Y2X": _encode(params.fn.Y2X, custom, slot="Y2X"),
            **{k: _encode(v, custom, slot=k) for k, v in extra.items()},
            "metric": _encode(params.fn.metric, custom, slot="metric"),
            "constraints": script,
        },
    }

    # Build the parameters again from the document (with the caller's own functions) and compare
    Yr, rebuilt, _ = _read(json.loads(json.dumps(doc)), _Resolver(custom.objects, allow_pickle=False))
    for field in module.fields:
        if not _same(getattr(params, field), getattr(rebuilt, field)):
            raise RuntimeError(
                f"The parameters built again from the file differ in {field}, so the file would not load as "
                "saved. This is a bug in pyoptex: please report it."
            )

    # The same check values on the caller's own parameters: the comparison above covers the arrays, not the
    # functions, so a recipe or criterion that rebuilds differently would otherwise store its own values, and
    # loading would agree with them. The criterion is made anew from the caller's arguments, since the
    # caller's one holds the samples drawn during the search; one saved whole is the caller's own object.
    metric = rebuilt.fn.metric
    if rebuilt.fn.metric is not params.fn.metric:
        names = inspect.signature(type(params.fn.metric)).parameters
        metric = type(params.fn.metric)(**{p: getattr(params.fn.metric, p) for p in names})
    check = _check_values(module, Yr, rebuilt)
    own = _check_values(module, Yr, params._replace(fn=params.fn._replace(metric=metric)))
    differences = _compare_checks(check, own)
    if differences:
        raise RuntimeError(
            "params and the parameters built again from the file evaluate differently: "
            + "; ".join(differences)
            + ". So the file would not load as saved. This is a bug in pyoptex: please report it."
        )

    doc["check"] = _plain_checks(check)
    text = _dumps(doc) + "\n"
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)

    if custom.not_pickled:
        warnings.warn(
            "These functions are saved by name only, so pass them as load_design(..., functions={...}): "
            + ", ".join(f"{name!r} ({reason})" for name, reason in custom.not_pickled.items())
            + ".",
            stacklevel=2,
        )


def load_design(
    path: str | os.PathLike[str],
    functions: Mapping[str, Any] | None = None,
    allow_pickle: bool = False,
) -> tuple[pd.DataFrame, Any, dict[str, Any]]:
    """
    Loads a design saved with :py:func:`save_design <pyoptex.utils.io.save_design>`.

    The parameters are built again with the module's ``default_fn`` and ``create_parameters``,
    with the default operators of ``default_fn``: they serve to evaluate the design. The criterion
    value and the costs stored in the file are computed again, and a difference gives a warning
    that names it, with the versions of the packages that differ between the file and now (an
    edited file, or other versions of pyoptex, numpy or scipy).

    Only what ``save_design`` writes is rebuilt: the functions and criteria of pyoptex, and the
    constraints script, which must be a constraint. Loading runs no code from the file, unless
    ``allow_pickle=True``.

    Parameters
    ----------
    path : str or os.PathLike
        The file to read.
    functions : None or dict(str, func)
        The functions of your own that the file names, by name: the cost function, the
        ``Y2X`` function, a covariate function or a criterion, as they were when saving.
        They take precedence over pickled ones in the file.
    allow_pickle : bool
        Whether to unpickle the functions the file contains, those saved with
        ``pickle_functions=True``. Unpickling runs code from the file: only for files you trust.

    Returns
    -------
    Y : pd.DataFrame
        The design, denormalized and decoded.
    params : Parameters
        The parameters, of the module the design was made with.
    info : dict
        The information given to ``save_design``, as it was given; an empty dict when none was.
        The versions and the date are kept apart from it, in the file.

    Raises
    ------
    ValueError
        If the file names a function that is neither in `functions` nor allowed to be unpickled
        (listing them all), names a function or class pyoptex does not save, or has a constraints
        script that is not a constraint.
    """
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    Y, params, module = _read(doc, _Resolver(functions, allow_pickle))
    info = dict(doc.get("info") or {})

    if "check" in doc:
        differences = _compare_checks(_check_numbers(doc["check"]), _check_values(module, Y, params))
        if differences:
            saved, now = doc.get("versions", {}), _versions()
            changed = [f"{k} {saved.get(k)} then, {v} now" for k, v in now.items() if saved.get(k) != v]
            cause = (
                "Saved with other versions: " + ", ".join(changed)
                if changed
                else "The versions are the same, so the file was probably edited"
            )
            warnings.warn(
                "The loaded design does not evaluate as saved: " + "; ".join(differences) + f". {cause}.",
                stacklevel=2,
            )
    return Y, params, info
