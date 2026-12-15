#!/usr/bin/env python3

# Normal imports
import os
import tempfile

import pandas as pd

# Library imports
from pyoptex._seed import set_seed
from pyoptex.doe.constraints import parse_constraints_script
from pyoptex.doe.cost_optimal import Factor
from pyoptex.doe.cost_optimal.codex import create_cost_optimal_codex_design, create_parameters, default_fn
from pyoptex.doe.cost_optimal.cost import fixed_runs_cost
from pyoptex.doe.cost_optimal.cov import cov_time_trend
from pyoptex.doe.cost_optimal.evaluate import evaluate_metrics
from pyoptex.doe.cost_optimal.metric import Dopt, Iopt
from pyoptex.utils.io import load_design, save_design
from pyoptex.utils.model import model2Y2X, partial_rsm_names

# Set the seed
set_seed(42)

# Define the factors
factors = [
    Factor("A", type="continuous", min=0, max=10),
    Factor("B", type="categorical", levels=["x", "y", "z"], grouped=False),
    Factor("C", type="continuous", grouped=False),
]

# The problem: a model, a criterion with a time trend, a number of runs, constraints and a prior
Y2X = model2Y2X(partial_rsm_names({"A": "quad", "B": "lin", "C": "tfi"}), factors)
metric = Iopt(cov=cov_time_trend(time=4))
cost = fixed_runs_cost(16)
constraints = parse_constraints_script('(`A` > 5) & (`B` == "z")', factors)
prior = pd.DataFrame([[0, "x", -1], [10, "y", 1]], columns=["A", "B", "C"])

#######################################################################

# Create the design
nsims = 10
nreps = 1
params = create_parameters(factors, default_fn(nsims, factors, cost, metric, Y2X, constraints=constraints), prior=prior)
Y, state = create_cost_optimal_codex_design(params, nsims=nsims, nreps=nreps)

#######################################################################

# Save the design with the problem it was made for, and load it again (here in a temporary folder;
# give any path of your own instead)
with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "design.json")
    save_design(path, Y, params, info={"name": "save and load example", "nsims": nsims, "nreps": nreps})
    Y_loaded, params_loaded, info = load_design(path)

# The loaded design and parameters evaluate as the original ones
assert Y_loaded.equals(Y)
metrics = evaluate_metrics(Y_loaded, params_loaded, [Dopt(), Iopt()])

print(f"Loaded: {info['name']}")
print(Y_loaded)
print(f"Constraints: {params_loaded.fn.constraints.script}")
print(f"D-optimality of the loaded design: {metrics[0]:.3f}")
