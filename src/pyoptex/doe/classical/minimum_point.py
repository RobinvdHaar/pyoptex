"""
Module for minimum-point second-order design generation.

Designs from Box, M. J. and Draper, N. R. (1974), "On minimum-point
second-order designs", Technometrics 16(4), pp. 613-616.
"""

from collections.abc import Sequence
from itertools import combinations

import numpy as np
import pandas as pd

from ...utils.factor import Factor
from .utils import _assert_no_mixture, _to_dataframe, _validate_factors

# Coded levels (mu, lambda) of Table 3 of Box & Draper (1974), keyed by the number of factors
_MU_LAMBDA = {
    2: (0.3944, -0.1315),
    3: (-0.2912, 0.1925),
    4: (-0.6502, 0.4114),
    5: (-0.8108, 0.5355),
    6: (-0.8854, 0.6183),
    7: (-0.9242, 0.6772),
    8: (-0.9464, 0.7208),
    9: (-0.9602, 0.7544),
    10: (-0.9693, 0.7808),
    11: (-0.9757, 0.8022),
    12: (-0.9802, 0.8198),
    13: (-0.9836, 0.8346),
    14: (-0.9862, 0.8471),
    15: (-0.9882, 0.8579),
}


def minimum_point(factors: Sequence[Factor], n_center: int = 0) -> pd.DataFrame:
    """
    Generate a Box-Draper minimum-point second-order design.

    The design has ``(k + 1)(k + 2) / 2`` runs for ``k`` factors, the
    number of parameters of the full second-order model, so without
    center points it leaves no degrees of freedom for error or lack of
    fit.  Box & Draper (1974) call it a nucleus to which center points
    can be added.  In coded units the runs are (Table 1 of the paper):

    * all factors at -1;
    * ``k`` runs with one factor at +1 and the others at -1;
    * ``k(k - 1) / 2`` runs with two factors at lambda and the others
      at -1;
    * ``k`` runs with one factor at mu and the others at +1;

    followed by *n_center* center points, with mu and lambda from Table 3
    of the paper.  Each factor's coded -1 and +1 are mapped to its
    ``min`` and ``max``; explicit factor ``levels`` are not used.

    For 2 and 3 factors the design is D-optimal among the minimum-point
    designs (Box & Draper, 1971).  For 4 factors Dubova & Fedorov (1972)
    give a better design, which is not implemented, and Kiefer showed
    that the design cannot be the best for 7 or more factors.  The design
    is not symmetric: reversing or permuting the axes gives equivalent
    designs.

    Parameters
    ----------
    factors : list(Factor)
        Continuous factors (2 to 15).
    n_center : int
        Number of center points added to the nucleus (default 0).

    Returns
    -------
    Y : pd.DataFrame
        The minimum-point design (denormalized).
    """
    _validate_factors(factors)
    k = len(factors)
    assert k in _MU_LAMBDA, f"Minimum-point designs are tabulated for 2 to 15 factors (got {k})"
    assert n_center >= 0, f"n_center must be non-negative (got {n_center})"

    _assert_no_mixture(factors, "minimum-point design")
    for f in factors:
        assert f.is_continuous, f"Factor {f.name} must be continuous for a minimum-point design"

    mu, lam = _MU_LAMBDA[k]
    one_at = np.eye(k, dtype=bool)
    pairs = np.full((k * (k - 1) // 2, k), -1.0, dtype=np.float64)
    for row, (i, j) in enumerate(combinations(range(k), 2)):
        pairs[row, [i, j]] = lam

    design = np.vstack(
        [
            -np.ones((1, k), dtype=np.float64),
            np.where(one_at, 1.0, -1.0),
            pairs,
            np.where(one_at, mu, 1.0),
            np.zeros((n_center, k), dtype=np.float64),
        ]
    )
    return _to_dataframe(design, factors)
