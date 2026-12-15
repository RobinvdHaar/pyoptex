"""
Module for Latin Hypercube Sampling design generation.
"""

import itertools
from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.stats import qmc

from ...utils.factor import Factor
from .utils import (
    _assert_no_mixture,
    _qmc_engine,
    _space_filling_dataframe,
    _validate_factors,
    _validate_space_filling_factors,
)


def _maximin_lhs(n, k, iterations):
    """Best of *iterations* random Latin hypercubes in [0, 1]^k under the maximin criterion."""
    best_design = None
    best_min_dist = -np.inf

    for _ in range(iterations):
        design = np.zeros((n, k), dtype=np.float64)
        for j in range(k):
            perm = np.random.permutation(n)
            low = perm / n
            high = (perm + 1) / n
            design[:, j] = np.random.uniform(low, high)

        min_dist = pdist(design, "sqeuclidean").min() if n > 1 else np.inf

        if min_dist > best_min_dist:
            best_min_dist = min_dist
            best_design = design

    return best_design


def latin_hypercube(factors: Sequence[Factor], n: int, iterations: int = 100, method: str = "maximin") -> pd.DataFrame:
    """
    Generate a Latin Hypercube design.

    Each factor's range is split into *n* strata with one run per
    stratum; explicit factor ``levels`` are not used.  The strata are
    combined according to *method*:

    * ``'maximin'`` -- draws *iterations* random Latin hypercubes and
      returns the one with the largest minimum inter-point Euclidean
      distance (maximin criterion).
    * ``'discrepancy'`` -- a single Latin hypercube optimized for low
      centered discrepancy by
      :py:class:`scipy.stats.qmc.LatinHypercube` with
      ``optimization='random-cd'``, which gives a more uniform spread
      than the random search.  *iterations* is not used.

    Both methods draw from numpy's global random generator, so
    :py:func:`set_seed <pyoptex._seed.set_seed>` makes them reproducible.

    Parameters
    ----------
    factors : list(Factor)
        Continuous factors.
    n : int
        Number of runs (samples).
    iterations : int
        Number of random LHS candidates to evaluate (``'maximin'`` only).
    method : str
        ``'maximin'`` (default) or ``'discrepancy'``.

    Returns
    -------
    Y : pd.DataFrame
        The Latin Hypercube design (denormalized).
    """
    _validate_space_filling_factors(factors, "Latin Hypercube sampling")
    k = len(factors)
    assert n >= 2, f"Latin Hypercube requires at least 2 runs (got {n})"
    assert iterations >= 1, f"iterations must be at least 1 (got {iterations})"

    if method == "maximin":
        unit = _maximin_lhs(n, k, iterations)
    elif method == "discrepancy":
        unit = _qmc_engine(qmc.LatinHypercube, k, optimization="random-cd").random(n)
    else:
        raise ValueError(f"Unknown method '{method}'. Use 'maximin' or 'discrepancy'.")

    return _space_filling_dataframe(unit, factors)


def _sliced_permutations(m, t, q):
    """
    The levels 1 to n = m * t of q factors in a sliced Latin hypercube (Qian, 2012, Section 2), as an n x q
    matrix with slice c in rows c * m to (c + 1) * m.
    """
    A = np.empty((m * t, q), dtype=np.int64)
    for j in range(q):
        # Sliced permutation matrix SPM(m, t): row i is a random permutation of the block {i t + 1, ..., (i + 1) t},
        # then each column is shuffled on its own
        H = np.stack([np.random.permutation(np.arange(i * t + 1, (i + 1) * t + 1)) for i in range(m)])
        for c in range(t):
            H[:, c] = np.random.permutation(H[:, c])
        # Slice c takes column c of H (eq. 3), and the slices are stacked
        A[:, j] = H.T.reshape(-1)
    return A


def sliced_latin_hypercube(factors: Sequence[Factor], m: int, iterations: int = 100) -> pd.DataFrame:
    """
    Generate a sliced Latin hypercube design for continuous and categorical factors.

    The categorical factors define the slices: every combination of their
    levels is one slice of *m* runs, so the design has ``n = m * t`` runs,
    with *t* the product of the numbers of levels of the categorical
    factors. The number of runs therefore grows quickly with the number of
    categorical factors and their levels. The continuous factors follow the
    construction of Qian (2012, Section 2), which has two properties
    (Proposition 1):

    * the whole design is a Latin hypercube: the range of every continuous
      factor is split into *n* intervals with one run in each;
    * every slice is a Latin hypercube itself: within a slice, the range of
      every continuous factor is split into *m* intervals with one run in
      each.

    Qian names qualitative factors as an application of sliced Latin
    hypercubes (Section 5); the construction is that of Section 2. The
    construction itself is random: pyoptex draws it *iterations* times and
    returns the design whose continuous factors have the largest minimum
    distance between runs, as the ``'maximin'`` method of
    :py:func:`latin_hypercube <pyoptex.doe.classical.latin_hypercube>` does.
    This selection is pyoptex's addition, not part of the paper.

    Explicit ``levels`` of the continuous factors are not used, as in
    :py:func:`latin_hypercube <pyoptex.doe.classical.latin_hypercube>`.
    The runs are ordered slice by slice, the slices in the order of the
    level combinations (the levels of the first categorical factor change
    slowest). All randomness comes from numpy's global random generator, so
    :py:func:`set_seed <pyoptex._seed.set_seed>` makes the design
    reproducible.

    Reference: Qian, P. Z. G. (2012). Sliced Latin hypercube designs.
    *Journal of the American Statistical Association* 107(497), 393-399.

    Parameters
    ----------
    factors : list(Factor)
        At least one continuous and at least one categorical factor, no
        mixture factors.
    m : int
        Number of runs per slice, i.e. per level combination of the
        categorical factors.
    iterations : int
        Number of random designs to choose the maximin design from.

    Returns
    -------
    Y : pd.DataFrame
        The sliced Latin hypercube design (denormalized), with the columns
        in the order of *factors*.
    """
    _validate_factors(factors)
    _assert_no_mixture(factors, "sliced Latin hypercube")
    categorical = [f for f in factors if f.is_categorical]
    continuous = [f for f in factors if f.is_continuous]
    assert len(categorical) > 0, (
        "A sliced Latin hypercube needs at least one categorical factor to define the slices; "
        "for continuous factors only, use latin_hypercube"
    )
    assert len(continuous) > 0, "A sliced Latin hypercube needs at least one continuous factor"
    assert m >= 1, f"A sliced Latin hypercube needs at least 1 run per slice (got m={m})"
    combinations = np.array(list(itertools.product(*(range(len(f.levels)) for f in categorical))))
    t = len(combinations)
    n = m * t
    assert n >= 2, f"A sliced Latin hypercube requires at least 2 runs (got {n})"
    assert iterations >= 1, f"iterations must be at least 1 (got {iterations})"

    best_design = None
    best_min_dist = -np.inf
    for _ in range(iterations):
        # D = (A - U) / n with U uniform on [0, 1) (eq. 4)
        design = (_sliced_permutations(m, t, len(continuous)) - np.random.random((n, len(continuous)))) / n
        min_dist = pdist(design, "sqeuclidean").min()
        if min_dist > best_min_dist:
            best_min_dist = min_dist
            best_design = design

    # Every run of a slice has the level combination of that slice
    Y = _space_filling_dataframe(best_design, continuous)
    for f, levels in zip(categorical, np.repeat(combinations, m, axis=0).T, strict=True):
        Y[str(f.name)] = f.denormalize(levels)
    return Y[[str(f.name) for f in factors]]
