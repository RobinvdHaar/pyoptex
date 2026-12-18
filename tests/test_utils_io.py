"""Saving and loading a design: round trips of the three modules, the functions of the user, the check values,
and what a file is allowed to name."""

import inspect
import json
import warnings

import numpy as np
import pandas as pd
import pytest

from pyoptex.doe.constraints import Col, parse_constraints_script
from pyoptex.doe.cost_optimal import Factor
from pyoptex.doe.cost_optimal import cost as co_cost
from pyoptex.doe.cost_optimal import cost_fn
from pyoptex.doe.cost_optimal import cov as co_cov
from pyoptex.doe.cost_optimal import metric as co_metric
from pyoptex.doe.cost_optimal.codex import create_parameters, default_fn
from pyoptex.doe.cost_optimal.evaluate import evaluate_metrics
from pyoptex.doe.fixed_structure import Factor as FsFactor
from pyoptex.doe.fixed_structure import RandomEffect
from pyoptex.doe.fixed_structure import cov as fs_cov
from pyoptex.doe.fixed_structure import create_parameters as fs_create_parameters
from pyoptex.doe.fixed_structure import default_fn as fs_default_fn
from pyoptex.doe.fixed_structure import metric as fs_metric
from pyoptex.doe.fixed_structure.evaluate import evaluate_metrics as fs_evaluate_metrics
from pyoptex.doe.fixed_structure.splitk_plot import Plot
from pyoptex.doe.fixed_structure.splitk_plot import create_parameters as sp_create_parameters
from pyoptex.doe.fixed_structure.splitk_plot import default_fn as sp_default_fn
from pyoptex.doe.fixed_structure.splitk_plot import metric as sp_metric
from pyoptex.utils import io
from pyoptex.utils import model as model_module
from pyoptex.utils.design import encode_design
from pyoptex.utils.io import load_design, save_design
from pyoptex.utils.model import mixture_scheffe_model, mixtureY2X, model2Y2X, partial_rsm_names


@cost_fn(denormalize=False, decoded=False, contains_params=False)
def my_cost(Y):
    """A cost function of the user: two per run."""
    return [(np.full(len(Y), 2.0), 20, np.arange(len(Y)))]


def _seeded(compute):
    """The value of `compute` under numpy's seed 0, as save_design and load_design compute their check values."""
    np.random.seed(0)
    return compute()


def _encoded(Y, params):
    """The encoded, normalized design of a decoded one in real units."""
    Y = Y.copy()
    for f in params.factors:
        Y[str(f.name)] = f.normalize(Y[str(f.name)])
    return encode_design(
        Y[[str(f.name) for f in params.factors]].astype(float).to_numpy(), params.effect_types, params.coords
    )


def _assert_equal(a, b, name):
    """Two parts of the parameters are equal (floats up to the rounding of a denormalized prior)."""
    if isinstance(a, (list, tuple)):
        assert len(a) == len(b), name
        for i, (x, y) in enumerate(zip(a, b)):
            _assert_equal(x, y, f"{name}[{i}]")
    elif a is None:
        assert b is None, name
    else:
        np.testing.assert_allclose(
            np.asarray(a, dtype=float), np.asarray(b, dtype=float), rtol=1e-12, atol=1e-12, err_msg=name
        )


def _assert_factors_equal(factors, factors2):
    """The factors have the same fields (levels and coords may be arrays)."""
    assert len(factors) == len(factors2)
    for f, f2 in zip(factors, factors2):
        assert type(f2) is type(f)
        for (k, v), v2 in zip(f._asdict().items(), f2):
            if isinstance(v, (str, type(None))):
                assert v2 == v, k
            elif hasattr(v, "_fields"):
                _assert_factors_equal([v], [v2])
            else:
                np.testing.assert_array_equal(np.asarray(v2), np.asarray(v), err_msg=k)


def _round_trip(tmp_path, Y, params, **load_kwargs):
    """Saves and loads, with any warning an error: an unedited file loads without one."""
    path = tmp_path / "design.json"
    save_design(path, Y, params, info={"name": "test"})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Y2, params2, info = load_design(path, **load_kwargs)
    assert info == {"name": "test"}
    return path, Y2, params2


def _edit(path, change):
    """Edits the saved file as JSON."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    change(doc)
    path.write_text(json.dumps(doc), encoding="utf-8")


################################################
# Cost-optimal designs


def _cost_optimal_problem(cost=None):
    """Factors of every kind, a model, a time-trend covariate, a combined cost, constraints and a prior."""
    factors = [
        Factor("A", min=0, max=10, levels=[0, 2.5, 5, 7.5, 10]),
        Factor(
            "B",
            type="categorical",
            levels=["x", "y", "z"],
            grouped=False,
            coords=np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]]),
        ),
        Factor("C", min=-1, max=1, ratio=[0.5, 2.0]),
    ]
    Y2X = model2Y2X(partial_rsm_names({"A": "quad", "B": "lin", "C": "lin"}), factors)
    if cost is None:
        cost = co_cost.combine_costs([co_cost.fixed_runs_cost(10), co_cost.max_changes_cost("C", factors, 4)])
    metric = co_metric.Iopt(n=500, cov=co_cov.cov_time_trend(time=3))
    constraints = parse_constraints_script('(`A` > 7.5) & (`B` == "z")', factors)
    prior = pd.DataFrame({"A": [0.0, 10.0], "B": ["x", "y"], "C": [-1.0, -1.0]})
    params = create_parameters(factors, default_fn(1, factors, cost, metric, Y2X, constraints=constraints), prior=prior)
    Y = pd.DataFrame(
        {
            "A": [0.0, 10.0, 5.0, 2.5, 10.0, 5.0, 0.0, 10.0],
            "B": ["x", "y", "z", "z", "z", "y", "y", "x"],
            "C": [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
        }
    )
    return Y, params


def test_cost_optimal_round_trip(tmp_path):
    Y, params = _cost_optimal_problem()
    _, Y2, params2 = _round_trip(tmp_path, Y, params)

    pd.testing.assert_frame_equal(Y2, Y)
    for field in ("colstart", "coords", "ratios", "effect_types", "grouped_cols", "prior", "use_formulas"):
        _assert_equal(getattr(params, field), getattr(params2, field), field)
    _assert_factors_equal(params2.factors, params.factors)
    assert params2.fn.constraints.script == params.fn.constraints.script

    # The same costs, constraints and criterion value as the parameters the design was made with
    Yenc = _encoded(Y, params)
    for (c, m, i), (c2, m2, i2) in zip(params.fn.cost(Yenc, params), params2.fn.cost(Yenc, params2), strict=True):
        np.testing.assert_array_equal(c2, c)
        assert m2 == m
        np.testing.assert_array_equal(i2, i)
    np.testing.assert_array_equal(params2.fn.constraints(Yenc), params.fn.constraints(Yenc))
    assert params.fn.constraints(Yenc).any()  # the constraints exclude a run of this design
    value = _seeded(lambda: evaluate_metrics(Y, params, [co_metric.Iopt(n=500, cov=params.fn.metric.cov)]))
    value2 = _seeded(lambda: evaluate_metrics(Y2, params2, [params2.fn.metric]))
    assert value2 == value


def test_cost_optimal_mixture_saved_twice_is_the_same_file(tmp_path):
    factors = [
        Factor("M1", type="mixture", grouped=False, levels=np.arange(0, 1.0001, 0.25)),
        Factor("M2", type="mixture", grouped=False, levels=np.arange(0, 1.0001, 0.25)),
        Factor("P", min=20, max=40),
    ]
    Y2X = mixtureY2X(factors, mixture_effects=(("M1", "M2"), "lin"), process_effects={"P": "lin"})
    constraints = parse_constraints_script("`M1` > 0.6", factors)
    params = create_parameters(
        factors, default_fn(1, factors, co_cost.fixed_runs_cost(6), co_metric.Dopt(), Y2X, constraints=constraints)
    )
    Y = pd.DataFrame(
        {
            "M1": [0.0, 0.25, 0.5, 0.0, 0.5, 0.25],
            "M2": [0.5, 0.75, 0.25, 1.0, 0.5, 0.0],
            "P": [20.0, 40.0, 30.0, 40.0, 20.0, 30.0],
        }
    )

    path, Y2, params2 = _round_trip(tmp_path, Y, params)
    path2 = tmp_path / "again.json"
    save_design(path2, Y2, params2, info={"name": "test"})

    # The mixture constraint is added once on loading, not saved as part of the user's script
    doc, doc2 = json.loads(path.read_text()), json.loads(path2.read_text())
    del doc["saved"], doc2["saved"]
    assert doc2 == doc
    assert doc["fn"]["constraints"] == "`M1` > 0.6"
    Yenc = np.array([[0.75, 0.5, 0.0], [0.5, 0.25, 0.0], [0.75, 0.0, 0.0]])  # over 1, the user's, and allowed
    np.testing.assert_array_equal(params2.fn.constraints(Yenc), [True, False, True])
    np.testing.assert_array_equal(params2.fn.constraints(Yenc), params.fn.constraints(Yenc))


def test_constraints_without_a_script_are_refused(tmp_path):
    factors = [Factor("A", min=0, max=10)]
    constraints = Col(0, factors[0]) > Col(5.0, None)  # built in Python, so it has no script
    Y2X = model2Y2X(partial_rsm_names({"A": "lin"}), factors)
    params = create_parameters(
        factors, default_fn(1, factors, co_cost.fixed_runs_cost(3), co_metric.Dopt(), Y2X, constraints=constraints)
    )
    with pytest.raises(ValueError, match="no script"):
        save_design(tmp_path / "design.json", pd.DataFrame({"A": [0.0, 5.0, 10.0]}), params)
    assert not (tmp_path / "design.json").exists()


################################################
# Fixed-structure and split-plot designs


def test_fixed_structure_round_trip_with_block_effects_prior_and_groups(tmp_path):
    factors = [
        FsFactor("A", RandomEffect(np.repeat(np.arange(4), 3), ratio=[0.5, 2.0])),
        FsFactor("B", min=0, max=1),
        FsFactor("C", type="categorical", levels=["L1", "L2", "L3"]),
    ]
    block_effects = [RandomEffect(np.repeat(np.arange(2), 6), ratio=3.0)]
    Y2X = model2Y2X(partial_rsm_names({"A": "lin", "B": "quad", "C": "lin"}), factors)
    constraints = parse_constraints_script('(`B` > 0.8) & (`C` == "L3")', factors)
    fn = fs_default_fn(factors, fs_metric.Iopt(n=300, cov=fs_cov.cov_time_trend(2, 12)), Y2X, constraints=constraints)
    prior = pd.DataFrame({"A": [-1.0, -1.0, -1.0], "B": [0.0, 1.0, 0.5], "C": ["L1", "L2", "L3"]})
    grps = [None, np.array([1]), None]
    params = fs_create_parameters(factors, fn, 12, block_effects=block_effects, prior=prior, grps=grps)
    rng = np.random.default_rng(3)
    Y = pd.DataFrame(
        {
            "A": np.repeat([-1.0, 1.0, 0.0, 1.0], 3),
            "B": np.concatenate(([0.0, 1.0, 0.5], rng.choice([0.0, 0.5], 9))),
            "C": np.concatenate((["L1", "L2", "L3"], rng.choice(["L1", "L2"], 9))),
        }
    )

    _, Y2, params2 = _round_trip(tmp_path, Y, params)

    pd.testing.assert_frame_equal(Y2, Y)
    for field in (
        "nruns",
        "effect_levels",
        "grps",
        "ratios",
        "coords",
        "prior",
        "colstart",
        "Zs",
        "Vinv",
        "nprior",
        "block_effects",
        "extra_grps",
    ):
        _assert_equal(getattr(params, field), getattr(params2, field), field)
    value = _seeded(lambda: fs_evaluate_metrics(Y, params, [fs_metric.Iopt(n=300, cov=params.fn.metric.cov)]))
    assert _seeded(lambda: fs_evaluate_metrics(Y2, params2, [params2.fn.metric])) == value


def test_split_plot_round_trip_with_prior_plots_and_groups(tmp_path):
    etc, htc = Plot(level=0, size=4), Plot(level=1, size=6, ratio=[1.0, 5.0])
    factors = [
        FsFactor("A", htc, type="categorical", levels=["L1", "L2", "L3"]),
        FsFactor("B", etc),
        FsFactor("C", etc, min=10, max=20),
    ]
    Y2X = model2Y2X(partial_rsm_names({"A": "tfi", "B": "quad", "C": "lin"}), factors)
    W = np.arange(1.0, Y2X(np.zeros((1, 4))).shape[1] + 1)  # one weight per term of the model
    fn = sp_default_fn(factors, sp_metric.Aopt(W=W), Y2X)
    # A prior of 2 plots of 3 runs, which create_parameters spreads over the 6 plots of 4 runs
    prior = pd.DataFrame(
        {"A": ["L1"] * 3 + ["L2"] * 3, "B": [0.0, 1.0, -1.0, -1.0, 0.0, 1.0], "C": [10.0, 15.0, 20.0, 20.0, 15.0, 10.0]}
    )
    prior_plots = [Plot(level=0, size=3), Plot(level=1, size=2)]
    grps = [np.array([1]), np.array([], dtype=np.int64), np.array([0, 5])]
    params = sp_create_parameters(factors, fn, prior=(prior, prior_plots), grps=grps)
    rng = np.random.default_rng(4)
    Y = pd.DataFrame(
        {
            "A": np.repeat(["L1", "L2", "L3", "L3", "L2", "L1"], 4),
            "B": rng.choice([-1.0, 0.0, 1.0], 24),
            "C": rng.choice([10.0, 15.0, 20.0], 24),
        }
    )

    _, Y2, params2 = _round_trip(tmp_path, Y, params)

    pd.testing.assert_frame_equal(Y2, Y)
    for field in (
        "nruns",
        "effect_levels",
        "grps",
        "ratios",
        "coords",
        "prior",
        "Zs",
        "Vinv",
        "nprior",
        "plot_sizes",
        "c",
        "prior_plots",
        "extra_grps",
    ):
        _assert_equal(getattr(params, field), getattr(params2, field), field)
    np.testing.assert_array_equal(params2.fn.metric.W, W)
    value = fs_evaluate_metrics(Y, params, [sp_metric.Aopt(W=W)])
    assert fs_evaluate_metrics(Y2, params2, [params2.fn.metric]) == value


################################################
# Functions of the user (case 3)


def test_function_of_the_user_is_given_when_loading(tmp_path):
    Y, params = _cost_optimal_problem(cost=my_cost)
    path = tmp_path / "design.json"
    save_design(path, Y, params)
    assert "def my_cost(Y)" in json.loads(path.read_text())["fn"]["cost"]["source"]

    with pytest.raises(ValueError, match="does not contain: my_cost"):
        load_design(path)
    _, params2, _ = load_design(path, functions={"my_cost": my_cost})
    assert params2.fn.cost is my_cost


def test_pickled_function_needs_allow_pickle(tmp_path):
    pytest.importorskip("cloudpickle")

    # Defined here, so it is pickled by value: loading cannot import it from anywhere
    @cost_fn(denormalize=False, decoded=False, contains_params=False)
    def local_cost(Y):
        return [(np.full(len(Y), 3.0), 30, np.arange(len(Y)))]

    Y, params = _cost_optimal_problem(cost=local_cost)
    path = tmp_path / "design.json"
    save_design(path, Y, params, pickle_functions=True)

    with pytest.raises(ValueError, match="pickled functions: local_cost.*allow_pickle=True"):
        load_design(path)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, params2, _ = load_design(path, allow_pickle=True)
    Yenc = _encoded(Y, params)
    ((c, m, _),) = params2.fn.cost(Yenc, params2)
    assert m == 30 and np.all(c == 3.0)


def test_a_function_that_cannot_be_pickled_is_saved_by_name(tmp_path):
    pytest.importorskip("cloudpickle")
    samples = (i for i in range(3))

    # Holds a generator, which cannot be pickled
    @cost_fn(denormalize=False, decoded=False, contains_params=False)
    def generator_cost(Y):
        assert samples is not None
        return [(np.full(len(Y), 3.0), 30, np.arange(len(Y)))]

    Y, params = _cost_optimal_problem(cost=generator_cost)
    path = tmp_path / "design.json"
    with pytest.warns(UserWarning, match="generator_cost") as record:
        save_design(path, Y, params, pickle_functions=True)
    assert len(record) == 1

    _, params2, _ = load_design(path, functions={"generator_cost": generator_cost})
    assert params2.fn.cost is generator_cost


def _refuse_to_load():
    raise TypeError("this pickle does not load")


class _UnloadableCost:
    """A cost function that pickles but does not unpickle, as a class with its own ``__new__`` can."""

    __name__ = "unloadable_cost"

    def __call__(self, Y, params):
        return [(np.full(len(Y), 3.0), 30, np.arange(len(Y)))]

    def __reduce__(self):
        return _refuse_to_load, ()


def test_a_function_whose_pickle_does_not_load_is_saved_by_name(tmp_path):
    pytest.importorskip("cloudpickle")
    cost = _UnloadableCost()
    Y, params = _cost_optimal_problem(cost=cost)
    path = tmp_path / "design.json"
    with pytest.warns(UserWarning, match="unloadable_cost") as record:
        save_design(path, Y, params, pickle_functions=True)
    assert len(record) == 1

    _, params2, _ = load_design(path, functions={"unloadable_cost": cost})
    assert params2.fn.cost is cost


def test_a_file_names_only_what_pyoptex_saves(tmp_path):
    Y, params = _cost_optimal_problem()
    path = tmp_path / "design.json"
    save_design(path, Y, params)
    written = tmp_path / "written.json"

    for name, value in [
        ("cost", {"function": "os.system", "args": ["echo"]}),
        # save_design would write a file when called
        ("cost", {"function": "pyoptex.utils.io.save_design", "args": [str(written), None, None]}),
        # ConstraintsFunc would evaluate its text when called
        ("metric", {"class": "pyoptex.doe.constraints.ConstraintsFunc", "arguments": {"fn": "lambda Y: Y"}}),
    ]:
        _edit(path, lambda doc, name=name, value=value: doc["fn"].__setitem__(name, value))
        with pytest.raises(ValueError, match="which pyoptex does not save"):
            load_design(path)
    assert not written.exists()


def test_a_constraints_script_that_is_code_does_not_run(tmp_path, monkeypatch):
    Y, params = _cost_optimal_problem()
    path = tmp_path / "design.json"
    save_design(path, Y, params)
    monkeypatch.chdir(tmp_path)

    _edit(path, lambda doc: doc["fn"].__setitem__("constraints", "print('ran', file=open('proof','w'))"))
    with pytest.raises(ValueError):
        load_design(path)
    assert not (tmp_path / "proof").exists()


################################################
# Check values


def test_an_edited_file_gives_a_warning_that_names_the_value(tmp_path):
    Y, params = _cost_optimal_problem()
    path = tmp_path / "design.json"
    save_design(path, Y, params)

    _edit(path, lambda doc: doc["check"].__setitem__("metric", doc["check"]["metric"] * 1.01))
    with pytest.warns(
        UserWarning, match=r"check\.metric is.*The versions are the same, so the file was probably edited"
    ):
        load_design(path)

    # Saved with another numpy: the warning names the versions that differ
    _edit(path, lambda doc: doc["versions"].__setitem__("numpy", "1.0.0"))
    with pytest.warns(UserWarning, match=rf"Saved with other versions: numpy 1\.0\.0 then, {np.__version__} now\.$"):
        load_design(path)

    # A changed budget in the cost recipe changes the stored cost tuple
    save_design(path, Y, params)
    _edit(
        path,
        lambda doc: doc["fn"]["cost"]["kwargs"]["costs"]["tuple"][0]["args"][0]["kwargs"].__setitem__("max_runs", 11),
    )
    with pytest.warns(UserWarning, match=r"check\.costs\[0\]\.budget is 11, the file stores 10"):
        load_design(path)


def test_info_comes_back_as_given(tmp_path):
    Y, params = _cost_optimal_problem()
    path = tmp_path / "design.json"

    # Keys like the file's own are the user's: the version and the date are kept apart
    info = {"name": "screening", "pyoptex": "mine", "saved": [1, 2], "run": {"time": 812.4, "nsims": 7500}}
    save_design(path, Y, params, info=info)
    assert load_design(path)[2] == info

    save_design(path, Y, params)
    assert load_design(path)[2] == {}


def _differs(f, **change):
    """`f`, but called with some of its keyword arguments changed."""

    def g(*args, **kwargs):
        return f(*args, **{**kwargs, **change})

    return g


@pytest.mark.parametrize(
    "name, fake",
    [
        # The budget of the cost function
        ("pyoptex.doe.cost_optimal.cost._fixed_runs", _differs(co_cost._fixed_runs, max_runs=11)),
        # The covariate function of the criterion
        ("pyoptex.doe.cost_optimal.cov._time_trend", _differs(co_cov._time_trend, time=7)),
    ],
    ids=["cost", "covariate"],
)
def test_a_function_that_rebuilds_differently_is_not_saved(tmp_path, monkeypatch, name, fake):
    Y, params = _cost_optimal_problem()
    monkeypatch.setitem(io._FUNCTIONS, name, fake)
    path = tmp_path / "design.json"
    with pytest.raises(RuntimeError, match="evaluate differently: check"):
        save_design(path, Y, params)
    assert not path.exists()


################################################
# Every native function and criterion is saved as a recipe or as a criterion


def _public_functions(module, keep=lambda name: True):
    return {
        name
        for name, f in inspect.getmembers(module, inspect.isfunction)
        if f.__module__ == module.__name__ and not name.startswith("_") and keep(name)
    }


def _cost_optimal_inputs():
    Y, params = _cost_optimal_problem()
    return Y, params, _encoded(Y, params)


# How to call each factory of a native function; a new factory without an entry fails the test below
_CO_FACTORS = _cost_optimal_problem()[1].factors
_COST_RECIPES = {
    "fixed_runs_cost": lambda: co_cost.fixed_runs_cost(7),
    "max_changes_cost": lambda: co_cost.max_changes_cost("B", _CO_FACTORS, 3),
    "combine_costs": lambda: co_cost.combine_costs([co_cost.fixed_runs_cost(7), co_cost.fixed_runs_cost(9)]),
}
# Numba functions built inside the factory: saved as the user's functions are (case 3)
_COST_NOT_RECIPES = {
    "discount_cost",
    "additive_cost",
    "parallel_worker_cost",
    "single_worker_cost",
    "scaled_parallel_worker_cost",
    "scaled_single_worker_cost",
    "level_parallel_worker_cost",
    "level_single_worker_cost",
    "cost_fn",
}
_CO_COV = {
    "no_cov": lambda: co_cov.no_cov,
    "cov_time_trend": lambda: co_cov.cov_time_trend(time=2, cost_index=1),
    "cov_double_time_trend": lambda: co_cov.cov_double_time_trend(time_outer=2, time_inner=1, cost_index=0),
    "cov_block": lambda: co_cov.cov_block(cost=3, ratios=2.0, cost_index=0),
}
_FS_COV = {
    "no_cov": lambda: fs_cov.no_cov,
    "cov_time_trend": lambda: fs_cov.cov_time_trend(3, 12),
    "cov_double_time_trend": lambda: fs_cov.cov_double_time_trend(2, 3, 12),
}
_MIX_FACTORS = [
    Factor("M1", type="mixture", grouped=False),
    Factor("M2", type="mixture", grouped=False),
    Factor("P", min=0, max=1),
]
_Y2X = {
    "model2Y2X": lambda: model2Y2X(partial_rsm_names({"A": "quad", "B": "lin", "C": "lin"}), _CO_FACTORS),
    "mixtureY2X": lambda: mixtureY2X(_MIX_FACTORS, mixture_effects=(("M1", "M2"), "tfi"), process_effects={"P": "lin"}),
    "mixture_model2Y2X": lambda: model_module.mixture_model2Y2X(
        mixture_scheffe_model((("M1", "M2"), "lin"), {"P": "quad"}, "lin", mcomp="_mixture_comp_"), _MIX_FACTORS
    ),
    "identityY2X": lambda: model_module.identityY2X,
}


def _recode(f):
    """A function or criterion through the file, without functions of the user."""
    return io._decode(json.loads(json.dumps(io._encode(f))))


def test_every_factory_is_covered():
    assert _public_functions(co_cost) == set(_COST_RECIPES) | _COST_NOT_RECIPES
    assert _public_functions(co_cov) == set(_CO_COV)
    assert _public_functions(fs_cov) == set(_FS_COV)
    assert _public_functions(model_module, lambda name: "Y2X" in name) == set(_Y2X)


@pytest.mark.parametrize("name", sorted(_COST_RECIPES))
def test_native_cost_functions_are_recipes(name):
    _, params, Yenc = _cost_optimal_inputs()
    f = _COST_RECIPES[name]()
    g = _recode(f)
    assert g.__name__ == f.__name__
    for (c, m, i), (c2, m2, i2) in zip(f(Yenc, params), g(Yenc, params), strict=True):
        np.testing.assert_array_equal(c2, c)
        assert m2 == m
        np.testing.assert_array_equal(i2, i)


@pytest.mark.parametrize("name", sorted(_CO_COV))
def test_cost_optimal_covariates_are_recipes(name):
    Y, params, _ = _cost_optimal_inputs()
    params = params._replace(
        fn=params.fn._replace(cost=co_cost.combine_costs([co_cost.fixed_runs_cost(10), co_cost.fixed_runs_cost(8)]))
    )
    f = _CO_COV[name]()
    value = evaluate_metrics(Y, params, [co_metric.Dopt(cov=f)])
    assert evaluate_metrics(Y, params, [co_metric.Dopt(cov=_recode(f))]) == value


@pytest.mark.parametrize("name", sorted(_FS_COV))
def test_fixed_structure_covariates_are_recipes(name):
    factors = [FsFactor("A"), FsFactor("B")]
    Y2X = model2Y2X(partial_rsm_names({"A": "quad", "B": "lin"}), factors)
    params = fs_create_parameters(factors, fs_default_fn(factors, fs_metric.Dopt(), Y2X), 12)
    Y = pd.DataFrame({"A": np.tile([-1.0, 0.0, 1.0], 4), "B": np.repeat([-1.0, 1.0, 0.0, 1.0], 3)})
    f = _FS_COV[name]()
    value = fs_evaluate_metrics(Y, params, [fs_metric.Dopt(cov=f)])
    assert fs_evaluate_metrics(Y, params, [fs_metric.Dopt(cov=_recode(f))]) == value


@pytest.mark.parametrize("name", sorted(_Y2X))
def test_model_functions_are_recipes(name):
    f = _Y2X[name]()
    Y = np.random.default_rng(1).uniform(0, 0.5, size=(6, 6))[:, : (3 if "mixture" in name else 4)]
    np.testing.assert_array_equal(_recode(f)(Y), f(Y))


# Constructor arguments other than the defaults, so that the test sees them carried over
_CRITERION_ARGUMENTS = {
    "Aopt": {"W": np.array([1.0, 2.0, 3.0])},
    "Iopt": {"n": 123, "complete": False},
    "Coverage": {"n": 77, "p": 3},
    "Maximin": {"p": 7},
    "Aliasing": {"effects": np.array([0, 1]), "alias": np.array([2, 3]), "W": np.array([[1.0, 2.0], [3.0, 4.0]])},
}


def _criteria(module, base):
    return [
        c
        for _, c in inspect.getmembers(module, inspect.isclass)
        if c.__module__ == module.__name__ and issubclass(c, base) and c is not base
    ]


@pytest.mark.parametrize(
    "cls",
    _criteria(co_metric, co_metric.Metric)
    + _criteria(fs_metric, fs_metric.Metric)
    + _criteria(sp_metric, fs_metric.Metric),
    ids=lambda c: f"{c.__module__.split('.')[-2]}.{c.__name__}",
)
def test_every_criterion_is_saved_with_its_arguments(cls):
    obj = cls(**_CRITERION_ARGUMENTS.get(cls.__name__, {}))
    obj2 = _recode(obj)
    assert type(obj2) is cls
    for p in inspect.signature(cls).parameters:
        a, b = getattr(obj, p), getattr(obj2, p)
        if callable(a):
            assert b is a  # no_cov, the same function of the registry
        else:
            np.testing.assert_array_equal(b, a)
