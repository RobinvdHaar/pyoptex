#!/usr/bin/env python3

"""
Example: Box-Draper minimum-point design with D-efficiency evaluation.

Demonstrates a minimum-point second-order design for 3 continuous
factors: 10 runs, as many as the parameters of the full quadratic model,
and evaluates its D-efficiency under that model.
"""

try:
    from examples._log_checkpoint import log_checkpoint
except ImportError:
    log_checkpoint = lambda *args, **kwargs: None

from pyoptex.doe.classical import minimum_point
from pyoptex.doe.classical.evaluate import d_efficiency
from pyoptex.utils import Factor
from pyoptex.utils.model import model2Y2X, partial_rsm_names

factors = [
    Factor("Speed", min=100, max=500),
    Factor("Feed", min=0.05, max=0.25),
    Factor("Depth", min=0.5, max=2.0),
]

# Without center points there are no degrees of freedom for error or lack of fit
Y = minimum_point(factors)
print("=== Minimum-point design (3 factors) ===")
print(f"Runs: {len(Y)}")
print(Y.round(3))

model = partial_rsm_names({"Speed": "quad", "Feed": "quad", "Depth": "quad"})
Y2X = model2Y2X(model, factors)
d_eff = d_efficiency(Y, factors, Y2X)
print(f"D-efficiency: {d_eff:.2f}%")

log_checkpoint("minimum_point_shape", list(Y.shape))
log_checkpoint("minimum_point_d_efficiency", d_eff)
