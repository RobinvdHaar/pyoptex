import numpy as np
import pandas as pd
import pytest
from scipy.stats import qmc

from pyoptex._seed import set_seed
from pyoptex.doe.classical import Factor, latin_hypercube, sliced_latin_hypercube


class TestLatinHypercube:
    def test_basic(self):
        set_seed(42)
        factors = [Factor("A"), Factor("B"), Factor("C")]
        Y = latin_hypercube(factors, n=10)
        assert isinstance(Y, pd.DataFrame)
        assert len(Y) == 10
        assert list(Y.columns) == ["A", "B", "C"]

    def test_values_in_range(self):
        set_seed(42)
        factors = [Factor("A", min=5, max=15), Factor("B", min=0, max=100)]
        Y = latin_hypercube(factors, n=20)
        assert Y["A"].min() >= 5.0
        assert Y["A"].max() <= 15.0
        assert Y["B"].min() >= 0.0
        assert Y["B"].max() <= 100.0

    def test_stratification(self):
        """Each stratum must contain exactly one sample per factor."""
        set_seed(42)
        n = 10
        factors = [Factor("A"), Factor("B")]
        Y = latin_hypercube(factors, n=n, iterations=1)
        for col in ["A", "B"]:
            vals = Y[col].values
            normalized = (vals - (-1)) / 2  # map [-1,1] to [0,1]
            strata = np.floor(normalized * n).astype(int)
            strata = np.clip(strata, 0, n - 1)
            assert len(np.unique(strata)) == n, "Not all strata are covered"

    def test_deterministic_with_seed(self):
        factors = [Factor("A"), Factor("B")]
        set_seed(42)
        Y1 = latin_hypercube(factors, n=10, iterations=5)
        set_seed(42)
        Y2 = latin_hypercube(factors, n=10, iterations=5)
        pd.testing.assert_frame_equal(Y1, Y2)

    def test_categorical_raises(self):
        factors = [Factor("A", type="categorical", levels=["X", "Y"])]
        with pytest.raises(AssertionError, match="must be continuous"):
            latin_hypercube(factors, n=5)

    @pytest.mark.parametrize("method", ["maximin", "discrepancy"])
    def test_stratification_both_methods(self, method):
        set_seed(42)
        n = 12
        Y = latin_hypercube([Factor("A", min=0, max=1), Factor("B", min=0, max=1)], n=n, method=method)
        for col in ["A", "B"]:
            strata = np.clip(np.floor(Y[col].values * n).astype(int), 0, n - 1)
            assert len(np.unique(strata)) == n, "Not all strata are covered"

    def test_discrepancy_method_deterministic_with_seed(self):
        factors = [Factor("A"), Factor("B")]
        set_seed(42)
        Y1 = latin_hypercube(factors, n=10, method="discrepancy")
        set_seed(42)
        Y2 = latin_hypercube(factors, n=10, method="discrepancy")
        pd.testing.assert_frame_equal(Y1, Y2)

    def test_discrepancy_method_lower_discrepancy(self):
        """The optimized method spreads points more uniformly than the maximin random search."""
        factors = [Factor("A", min=0, max=1), Factor("B", min=0, max=1), Factor("C", min=0, max=1)]
        set_seed(42)
        maximin = latin_hypercube(factors, n=30, method="maximin").to_numpy()
        set_seed(42)
        optimized = latin_hypercube(factors, n=30, method="discrepancy").to_numpy()
        assert qmc.discrepancy(optimized) < qmc.discrepancy(maximin)

    def test_unknown_method_raises(self):
        with pytest.raises(ValueError, match="Unknown method"):
            latin_hypercube([Factor("A")], n=5, method="bogus")

    def test_invalid_iterations_raises(self):
        factors = [Factor("A"), Factor("B")]
        with pytest.raises(AssertionError, match="iterations must be at least 1"):
            latin_hypercube(factors, n=5, iterations=0)


def _intervals(values, f, k):
    """The interval, 0 to k - 1, of each value when the range of f is split into k intervals of equal width."""
    u = (np.asarray(values, dtype=float) - f.min) / (f.max - f.min)
    return np.clip(np.ceil(u * k).astype(int) - 1, 0, k - 1)


class TestSlicedLatinHypercube:
    @pytest.mark.parametrize(
        "m, levels, n_continuous",
        [(3, [2], 2), (4, [3], 3), (2, [2, 3], 2), (5, [3, 2], 3), (1, [2, 2], 3)],
    )
    def test_whole_design_and_slices_are_latin_hypercubes(self, m, levels, n_continuous):
        """
        In every continuous factor, the whole design has one run in each of its n intervals and every slice one
        run in each of its m intervals; every level combination of the categorical factors has m runs.
        """
        set_seed(42)
        continuous = [Factor(f"X{j}", min=-5 * j, max=10 + j) for j in range(n_continuous)]
        categorical = [
            Factor(f"C{i}", type="categorical", levels=[f"L{k}" for k in range(nlevels)])
            for i, nlevels in enumerate(levels)
        ]
        factors = [continuous[0], *categorical, *continuous[1:]]
        n = m * int(np.prod(levels))
        Y = sliced_latin_hypercube(factors, m=m, iterations=5)

        assert list(Y.columns) == [str(f.name) for f in factors]
        assert len(Y) == n
        for f in continuous:
            np.testing.assert_array_equal(np.sort(_intervals(Y[f.name], f, n)), np.arange(n))

        slices = Y.groupby([str(f.name) for f in categorical])
        assert len(slices) == np.prod(levels)
        for _, run in slices:
            assert len(run) == m
            for f in continuous:
                np.testing.assert_array_equal(np.sort(_intervals(run[f.name], f, m)), np.arange(m))

    @pytest.mark.parametrize(
        "factors, message",
        [
            ([Factor("A"), Factor("B")], "for continuous factors only, use latin_hypercube"),
            ([Factor("C", type="categorical", levels=["a", "b"])], "at least one continuous factor"),
            (
                [Factor("A", type="mixture"), Factor("C", type="categorical", levels=["a", "b"])],
                "Mixture factor A cannot be used in a sliced Latin hypercube",
            ),
        ],
    )
    def test_invalid_factors_raise(self, factors, message):
        with pytest.raises(AssertionError, match=message):
            sliced_latin_hypercube(factors, m=3)
