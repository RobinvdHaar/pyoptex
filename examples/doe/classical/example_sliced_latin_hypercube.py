#!/usr/bin/env python3

"""
Example: Sliced Latin Hypercube (space-filling design with a categorical factor).

Demonstrates a sliced Latin hypercube for 2 continuous factors and 1
categorical factor with 3 levels, with 5 runs per level: 15 runs in total.
The whole design is a Latin hypercube with 15 levels in each continuous
factor, and the 5 runs of every level form a Latin hypercube with 5 levels.
"""

try:
    from examples._log_checkpoint import log_checkpoint
except ImportError:
    log_checkpoint = lambda *args, **kwargs: None

from pyoptex._seed import set_seed
from pyoptex.doe.classical import sliced_latin_hypercube
from pyoptex.utils import Factor

set_seed(42)

factors = [
    Factor("X1", min=0, max=10),
    Factor("X2", min=0, max=10),
    Factor("Material", type="categorical", levels=["A", "B", "C"]),
]

Y = sliced_latin_hypercube(factors, m=5, iterations=50)
print("=== Sliced Latin Hypercube (2 continuous factors, 1 categorical factor with 3 levels, 5 runs per level) ===")
print(f"Runs: {len(Y)}")
print(Y)

log_checkpoint("slhs_shape", list(Y.shape))
