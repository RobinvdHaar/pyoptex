#!/usr/bin/env python3

"""
Example: uniform mixture design.

Demonstrates a uniform mixture design for a 3-component blend with 11 runs,
spread evenly over the simplex instead of on a grid. As for all pyoptex
mixtures, only the first q - 1 components are factors; the last one is one
minus the sum of the others.
"""

try:
    from examples._log_checkpoint import log_checkpoint
except ImportError:
    log_checkpoint = lambda *args, **kwargs: None

from pyoptex._seed import set_seed
from pyoptex.doe.classical import uniform_mixture
from pyoptex.utils import Factor

set_seed(42)

# A 3-component blend: Polymer, Filler and (implied) Plasticizer
factors = [
    Factor("Polymer", type="mixture"),
    Factor("Filler", type="mixture"),
]

Y = uniform_mixture(factors, n=11)
Y["Plasticizer"] = 1 - Y.sum(axis=1)
print("=== Uniform mixture design (3 components, 11 runs) ===")
print(f"Runs: {len(Y)}")
print(Y.round(3))

log_checkpoint("uniform_mixture_shape", list(Y.shape))
