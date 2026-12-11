import numpy as np
import pytest

from pyoptex.doe.classical import Factor, minimum_point
from pyoptex.utils.model import model2Y2X, partial_rsm_names


def _quadratic_X(Y, factors):
    """Full quadratic model matrix of a design whose factors keep the default range -1 to 1 (coded units)."""
    Y2X = model2Y2X(partial_rsm_names({str(f.name): "quad" for f in factors}), factors)
    return Y2X(Y.to_numpy())


class TestMinimumPoint:
    @pytest.mark.parametrize("k", range(2, 16))
    def test_saturates_full_quadratic_model(self, k):
        """As many runs as full quadratic parameters, and the square model matrix is non-singular."""
        factors = [Factor(f"X{i}") for i in range(k)]
        p = (k + 1) * (k + 2) // 2
        assert len(minimum_point(factors, n_center=3)) == p + 3
        X = _quadratic_X(minimum_point(factors), factors)
        assert X.shape == (p, p)
        assert np.linalg.matrix_rank(X) == p

    @pytest.mark.parametrize("k, expected", [(2, 0.574e-2), (3, 0.185e-3), (4, 0.389e-6), (5, 0.339e-10)])
    def test_determinant_matches_table_4(self, k, expected):
        """|X'X| / n^p of the Box & Draper (1974) column of Table 4."""
        factors = [Factor(f"X{i}") for i in range(k)]
        X = _quadratic_X(minimum_point(factors), factors)
        n, p = X.shape
        np.testing.assert_allclose(np.linalg.det(X.T @ X) / n**p, expected, rtol=1e-2)

    @pytest.mark.parametrize(
        "factors, match",
        [
            ([Factor("A")], "2 to 15 factors"),
            ([Factor(f"X{i}") for i in range(16)], "2 to 15 factors"),
            ([Factor("A"), Factor("B", type="categorical", levels=["X", "Y"])], "must be continuous"),
        ],
        ids=["one factor", "16 factors", "categorical"],
    )
    def test_invalid_factors_raise(self, factors, match):
        with pytest.raises(AssertionError, match=match):
            minimum_point(factors)
