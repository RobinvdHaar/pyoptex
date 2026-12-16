"""
Classical designs: factorial, screening, response surface, Taguchi,
space-filling and mixture designs, and their evaluation.

Every function accepts the factors of any pyoptex module. The exported
``Factor`` is the generic :py:class:`pyoptex.utils.Factor`. To compare a
classical design with an optimal one, create the factors with the
optimizer's own class instead (e.g.
:py:class:`pyoptex.doe.fixed_structure.Factor`), since the optimizers only
accept their own factor class; the classical functions accept it as well.

For two-level factors with explicit levels, the levels are taken in the
order given: the first is coded -1 and the second +1. Listing a factor's
levels high-first (e.g. ``levels=[20, 10]``) therefore flips the sign of
its column. For a generator such as ``D = ABC``, count the factors listed
high-first among A, B, C and D: an odd count gives the other half of the
fraction (``D = -ABC`` in terms of the levels in increasing order), an
even count gives the same half. Either way the design has the same
resolution and aliasing. This applies to all two-level designs
(full and fractional factorials, Plackett-Burman and supersaturated
designs, split-plot designs, ...), and so also to their foldovers.
"""

from ...utils.factor import Factor
from . import evaluate
from .box_behnken import box_behnken
from .central_composite import add_axial_block, central_composite
from .definitive_screening import definitive_screening
from .doehlert import doehlert
from .factorial import full_factorial
from .foldover import foldover
from .fractional_factorial import fractional_factorial, min_aberration_generators
from .latin_hypercube import latin_hypercube, sliced_latin_hypercube
from .latin_square import latin_square
from .minimum_point import minimum_point
from .mixture import extreme_vertices, simplex_centroid, simplex_lattice, uniform_mixture
from .plackett_burman import plackett_burman
from .run_order import gray_code_order, level_changes
from .space_filling import halton, sobol, uniform
from .split_plot import (
    min_aberration_split_plot_generators,
    split_plot_central_composite,
    split_plot_fractional_factorial,
)
from .supersaturated import supersaturated
from .taguchi import choose_orthogonal_array, crossed_array, taguchi
from .utils import WHOLE_PLOT_COLUMN, randomize

__all__ = [
    "WHOLE_PLOT_COLUMN",
    "Factor",
    "add_axial_block",
    "box_behnken",
    "central_composite",
    "choose_orthogonal_array",
    "crossed_array",
    "definitive_screening",
    "doehlert",
    "evaluate",
    "extreme_vertices",
    "foldover",
    "fractional_factorial",
    "full_factorial",
    "gray_code_order",
    "halton",
    "latin_hypercube",
    "latin_square",
    "level_changes",
    "min_aberration_generators",
    "min_aberration_split_plot_generators",
    "minimum_point",
    "plackett_burman",
    "randomize",
    "simplex_centroid",
    "simplex_lattice",
    "sliced_latin_hypercube",
    "sobol",
    "split_plot_central_composite",
    "split_plot_fractional_factorial",
    "supersaturated",
    "taguchi",
    "uniform",
    "uniform_mixture",
]
