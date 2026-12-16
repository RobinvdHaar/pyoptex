"""
Module for classical mixture design generation (simplex lattice and
simplex centroid designs, Scheffé 1958, 1963), with lower bounds through
L-pseudocomponents and optional augmentation with check blends, uniform
mixture designs (Wang and Fang, 1990; Fang et al., 2018), and extreme
vertices designs for components with lower and upper bounds (McLean and
Anderson, 1966) (Cornell, J. A. (2002), "Experiments with Mixtures",
3rd ed., Wiley).

Following the pyoptex convention for mixtures, a mixture of q components
is specified with q - 1 mixture factors; the last component is implied as
one minus the sum of the others and is not a column of the design.
"""

from collections.abc import Sequence
from itertools import combinations, combinations_with_replacement, product

import numpy as np
import pandas as pd
from scipy.stats import qmc

from ...utils.factor import Factor
from .utils import _qmc_engine, _to_dataframe, _validate_factors


def _pseudocomponent_bounds(factors, last_min, design_name):
    """
    Lower bounds L of all q components and the range R = 1 - sum(L) of the
    L-pseudocomponents, after checking that the constrained region is a simplex.
    """
    _validate_factors(factors)
    for f in factors:
        assert f.is_mixture, f"Factor {f.name} must be a mixture factor for a {design_name}"
    lower = np.array([min(f.levels) for f in factors] + [last_min], dtype=np.float64)
    assert np.all(lower >= 0), f"The lower bounds of the components must be non-negative (got {lower.tolist()})"
    R = 1 - lower.sum()
    assert R > 0, f"The lower bounds of the components must sum to less than 1 (they sum to {lower.sum():g})"

    for f, lo in zip(factors, lower, strict=False):
        implied_max = lo + R
        assert max(f.levels) >= implied_max - 1e-12, (
            f"Mixture factor {f.name} has maximum {max(f.levels):g}, below its implied maximum {implied_max:g} "
            f"(lower bound {lo:g} + 1 - sum of lower bounds {lower.sum():g}), so the region is not a simplex; "
            f"use extreme_vertices or an optimal mixture design"
        )
    return lower, R


def _augment(z, q):
    """Add the overall centroid (if absent) and the q axial check blends to a design in pseudocomponents."""
    centroid = np.full((1, q), 1 / q)
    rows = [z]
    if not np.any(np.all(np.isclose(z, centroid), axis=1)):
        rows.append(centroid)
    axial = np.full((q, q), 1 / (2 * q))
    np.fill_diagonal(axial, (q + 1) / (2 * q))
    rows.append(axial)
    return np.vstack(rows)


def _to_mixture_dataframe(z, factors, last_min, augment, design_name):
    """Transform a design in pseudocomponents z to proportions x = L + R z (q - 1 columns)."""
    lower, R = _pseudocomponent_bounds(factors, last_min, design_name)
    if augment:
        z = _augment(z, len(factors) + 1)
    design = lower + R * z
    return _to_dataframe(design[:, :-1], factors)


def simplex_lattice(factors: Sequence[Factor], m: int, last_min: float = 0.0, augment: bool = False) -> pd.DataFrame:
    """
    Generate a {q, m} simplex lattice design.

    Every blend whose component proportions are multiples of ``1 / m``
    (0, 1/m, ..., 1) and sum to 1: ``C(q + m - 1, m)`` runs for q
    components.  It supports a Scheffé polynomial of degree *m*.

    With lower bounds L_i on the components (the minimum of each
    factor's levels, and *last_min* for the implied last component), the
    design is built in L-pseudocomponents and transformed to
    ``x_i = L_i + (1 - sum(L)) z_i``, so that each component ranges from
    ``L_i`` to ``L_i + 1 - sum(L)``.  The region is then still a simplex,
    provided no factor has a maximum below that implied maximum; other
    constrained regions need an optimal design.

    Parameters
    ----------
    factors : list(Factor)
        The first q - 1 mixture components (``type='mixture'``).  The
        last component is implied as one minus the sum of the others and
        is not part of the design.
    m : int
        Lattice degree: the number of equal parts each proportion is
        divided into.
    last_min : float
        Lower bound of the implied last component (default 0).
    augment : bool
        Whether to add the overall centroid (if it is not already a run)
        and the q axial check blends, with one component at
        ``(q + 1) / (2q)`` and the others at ``1 / (2q)`` in
        pseudocomponents, to check the fit of the model inside the
        simplex (Cornell, 2002).  Default False.

    Returns
    -------
    Y : pd.DataFrame
        The simplex lattice design with q - 1 columns (denormalized).
    """
    assert m >= 1, f"m must be at least 1 (got {m})"
    q = len(factors) + 1

    parts = [tuple(np.bincount(c, minlength=q)) for c in combinations_with_replacement(range(q), m)]
    z = np.array(sorted(parts, reverse=True), dtype=np.float64) / m
    return _to_mixture_dataframe(z, factors, last_min, augment, "simplex lattice design")


def simplex_centroid(factors: Sequence[Factor], last_min: float = 0.0, augment: bool = False) -> pd.DataFrame:
    """
    Generate a simplex centroid design.

    Every equal-proportion blend of 1 to q components: the q pure
    components, the ``C(q, 2)`` binary 50/50 blends, and so on up to the
    overall centroid, ``2^q - 1`` runs in total.  It supports Scheffé's
    special polynomial with all products of distinct components (e.g.
    the special cubic model for q = 3), which has exactly ``2^q - 1``
    terms.

    With lower bounds L_i on the components (the minimum of each
    factor's levels, and *last_min* for the implied last component), the
    design is built in L-pseudocomponents and transformed to
    ``x_i = L_i + (1 - sum(L)) z_i``, so that each component ranges from
    ``L_i`` to ``L_i + 1 - sum(L)``.  The region is then still a simplex,
    provided no factor has a maximum below that implied maximum; other
    constrained regions need an optimal design.

    Parameters
    ----------
    factors : list(Factor)
        The first q - 1 mixture components (``type='mixture'``).  The
        last component is implied as one minus the sum of the others and
        is not part of the design.
    last_min : float
        Lower bound of the implied last component (default 0).
    augment : bool
        Whether to add the q axial check blends, with one component at
        ``(q + 1) / (2q)`` and the others at ``1 / (2q)`` in
        pseudocomponents, to check the fit of the model inside the
        simplex (Cornell, 2002), giving ``2^q - 1 + q`` runs.  Default
        False.

    Returns
    -------
    Y : pd.DataFrame
        The simplex centroid design with q - 1 columns (denormalized).
    """
    q = len(factors) + 1

    rows = []
    for size in range(1, q + 1):
        for subset in combinations(range(q), size):
            row = np.zeros(q, dtype=np.float64)
            row[list(subset)] = 1.0 / size
            rows.append(row)
    z = np.array(rows, dtype=np.float64)
    return _to_mixture_dataframe(z, factors, last_min, augment, "simplex centroid design")


def _cube_to_simplex(c):
    """
    Transform the points c of the unit cube [0, 1]^(s - 1) (an n x (s - 1) array) to the simplex of s
    components (an n x s array whose rows sum to 1), so that points spread over the cube are spread over the
    simplex.
    """
    # Eq. (2.17) of Wang and Fang (1990) = eq. (8.1.8) of Fang et al. (2018); for s = 3:
    # z1 = 1 - sqrt(c1), z2 = sqrt(c1) (1 - c2), z3 = sqrt(c1) c2 (eq. 8.2.7)
    n, d = c.shape
    s = d + 1
    roots = c ** (1.0 / (s - 1 - np.arange(d)))  # c_i^(1 / (s - i)) for i = 1, ..., s - 1
    prods = np.cumprod(np.column_stack([np.ones(n), roots]), axis=1)  # column j: prod_{i < j} c_i^(1 / (s - i))
    return np.column_stack([prods[:, :-1] * (1 - roots), prods[:, -1]])


def uniform_mixture(factors: Sequence[Factor], n: int, last_min: float = 0.0) -> pd.DataFrame:
    """
    Generate a uniform mixture design.

    *n* blends spread uniformly over the simplex, instead of on a grid
    as in a simplex lattice, for any number of runs.  A uniform design
    on the cube ``[0, 1]^(q - 1)``, with the runs at the centers of *n*
    strata in every dimension, is transformed to the simplex (Wang and
    Fang, 1990, eq. 2.17; Algorithm 8.2.1 of Fang et al., 2018).  The
    cube design comes from a heuristic search for a low centered L2
    discrepancy, as in
    :py:func:`uniform <pyoptex.doe.classical.uniform>`.  The
    transformation is indirect: a more uniform design on the cube does
    not always give a more uniform design on the simplex (Fang et al.,
    2018, Example 8.2.2).

    With lower bounds L_i on the components (the minimum of each
    factor's levels, and *last_min* for the implied last component), the
    design is built in L-pseudocomponents and transformed to
    ``x_i = L_i + (1 - sum(L)) z_i`` (Wang and Fang, 1990, Section 4),
    so that the region is still a simplex.  Upper bounds are not
    supported: the conditional method of Fang and Yang (2000) is only
    uniform when an upper bound applies to the last component alone.
    For constrained regions, use
    :py:func:`extreme_vertices <pyoptex.doe.classical.extreme_vertices>`
    or an optimal mixture design.

    The design is drawn from numpy's global random generator, so
    ``set_seed`` (``from pyoptex import set_seed``) makes it
    reproducible.

    References: Wang, Y. and Fang, K.-T. (1990). Number theoretic method
    in applied statistics. *Chinese Annals of Mathematics, Series B*
    11(1), 51-65.  Fang, K.-T., Liu, M.-Q., Qin, H. and Zhou, Y.-D.
    (2018). *Theory and Application of Uniform Experimental Designs*.
    Lecture Notes in Statistics 221, Springer.

    Parameters
    ----------
    factors : list(Factor)
        The first q - 1 mixture components (``type='mixture'``), at
        least 2.  The last component is implied as one minus the sum of
        the others and is not part of the design.
    n : int
        Number of runs, at least 2.
    last_min : float
        Lower bound of the implied last component (default 0).

    Returns
    -------
    Y : pd.DataFrame
        The uniform mixture design with q - 1 columns (denormalized).
    """
    q = len(factors) + 1
    assert q >= 3, f"A uniform mixture design needs at least 2 mixture factors (3 components) (got {len(factors)})"
    assert n >= 2, f"A uniform mixture design requires at least 2 runs (got {n})"

    # Steps 1-2 of Algorithm 8.2.1: a uniform design on the cube, at the stratum centers (u - 0.5) / n
    cube = _qmc_engine(qmc.LatinHypercube, q - 1, scramble=False, optimization="random-cd").random(n)
    # Step 3: the transformation to the simplex, in pseudocomponents
    return _to_mixture_dataframe(_cube_to_simplex(cube), factors, last_min, False, "uniform mixture design")


def _unique_rows(rows, tol=1e-9):
    """Rows without duplicates (within *tol*), in order of first occurrence."""
    unique = []
    for row in rows:
        if not any(np.allclose(row, u, atol=tol) for u in unique):
            unique.append(row)
    return unique


def extreme_vertices(
    factors: Sequence[Factor],
    last_min: float = 0.0,
    last_max: float = 1.0,
    face_centroids: Sequence[int] = (),
    overall_centroid: bool = True,
) -> pd.DataFrame:
    """
    Generate an extreme vertices design for a mixture with lower and upper
    bounds on the components.

    With bounds ``L_i <= x_i <= U_i`` the region is a polytope instead of
    a simplex.  The design of McLean and Anderson (1966) consists of its
    vertices, optionally with the centroids of its faces and the overall
    centroid (Cornell, 2002):

    1. The bounds are tightened to the implied bounds
       ``L_i' = max(L_i, 1 - sum_{j != i} U_j)`` and
       ``U_i' = min(U_i, 1 - sum_{j != i} L_j)``.
    2. For every component i and every assignment of the other q - 1
       components to their lower or upper bound, ``x_i = 1 - sum of the
       others`` gives a vertex when ``L_i' <= x_i <= U_i'``.
    3. A face of dimension d has q - 1 - d active bounds, each on a
       different component; its centroid is the mean of its vertices.

    Parameters
    ----------
    factors : list(Factor)
        The first q - 1 mixture components (``type='mixture'``), with
        bounds from the minimum and maximum of their levels.  The last
        component is implied as one minus the sum of the others and is
        not part of the design.
    last_min : float
        Lower bound of the implied last component (default 0).
    last_max : float
        Upper bound of the implied last component (default 1).
    face_centroids : tuple(int)
        Dimensions of the faces whose centroids are added (1 for the
        edges, 2 for the two-dimensional faces, ...), up to q - 2.
    overall_centroid : bool
        Whether to add the overall centroid, the mean of all vertices
        (default True).

    Returns
    -------
    Y : pd.DataFrame
        The design with q - 1 columns (denormalized): the vertices, then
        the face centroids by dimension, then the overall centroid.
    """
    _validate_factors(factors)
    for f in factors:
        assert f.is_mixture, f"Factor {f.name} must be a mixture factor for an extreme vertices design"
    q = len(factors) + 1
    lower = np.array([min(f.levels) for f in factors] + [last_min], dtype=np.float64)
    upper = np.array([max(f.levels) for f in factors] + [last_max], dtype=np.float64)
    assert np.all(lower <= upper), "Every lower bound must be at most the upper bound"
    assert lower.sum() <= 1 + 1e-12 and upper.sum() >= 1 - 1e-12, (
        f"The bounds are infeasible: the lower bounds sum to {lower.sum():g} and the upper bounds to "
        f"{upper.sum():g}, but the components must sum to 1"
    )

    # 1. Implied (tightened) bounds
    lo = np.maximum(lower, 1 - (upper.sum() - upper))
    hi = np.minimum(upper, 1 - (lower.sum() - lower))

    # 2. Vertices
    vertices = []
    for i in range(q):
        others = [j for j in range(q) if j != i]
        for choice in product((0, 1), repeat=q - 1):
            x = np.empty(q)
            x[others] = [hi[j] if c else lo[j] for j, c in zip(others, choice, strict=True)]
            x[i] = 1 - x[others].sum()
            if lo[i] - 1e-9 <= x[i] <= hi[i] + 1e-9:
                vertices.append(x)
    V = np.array(_unique_rows(vertices))

    # 3. Face centroids
    rows = list(V)
    for d in face_centroids:
        assert 1 <= d <= q - 2, f"Face dimensions must be between 1 and q - 2 = {q - 2} (got {d})"
        faces: list[np.ndarray] = []
        for comps in combinations(range(q), q - 1 - d):
            for choice in product((0, 1), repeat=q - 1 - d):
                on_face = np.ones(len(V), dtype=bool)
                for j, c in zip(comps, choice, strict=True):
                    on_face &= np.isclose(V[:, j], hi[j] if c else lo[j], atol=1e-9)
                members = np.flatnonzero(on_face)
                if (
                    len(members) > d
                    and np.linalg.matrix_rank(V[members] - V[members[0]], tol=1e-9) == d
                    and frozenset(members) not in {frozenset(f) for f in faces}
                ):
                    faces.append(members)
        rows += [V[members].mean(axis=0) for members in faces]

    if overall_centroid:
        rows.append(V.mean(axis=0))
    return _to_dataframe(np.array(rows)[:, :-1], factors)
