"""Tests for correlation & diversification analytics."""

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.analysis.correlation import (
    diversification_ratio,
    pairwise_correlation_summary,
)
from standard_quant_tools.error import ValidationError


class TestDiversificationRatio:
    def test_perfectly_correlated_assets_yield_ratio_one(self):
        """Identical return streams -> zero diversification benefit -> DR == 1.0."""
        np.random.seed(0)
        n = 200
        base = np.random.normal(0, 0.01, n)
        dates = pd.date_range("2022-01-01", periods=n, freq="B")
        returns_df = pd.DataFrame({"A": base, "B": base, "C": base}, index=dates)
        dr = diversification_ratio(returns_df)
        assert dr == pytest.approx(1.0, abs=1e-8)

    def test_uncorrelated_equal_vol_assets_hand_computed(self):
        """
        n uncorrelated, equal-volatility assets, equal-weighted: DR = sqrt(n)
        exactly (weighted_avg_vol = sigma; portfolio_vol = sigma/sqrt(n)).
        """
        rng = np.random.default_rng(1)
        n_assets = 4
        n_obs = 5000  # large sample so realized correlation/vol ~ population values
        dates = pd.date_range("2015-01-01", periods=n_obs, freq="B")
        data = {f"T{i}": rng.normal(0, 0.02, n_obs) for i in range(n_assets)}
        returns_df = pd.DataFrame(data, index=dates)
        dr = diversification_ratio(returns_df)
        assert dr == pytest.approx(np.sqrt(n_assets), rel=0.05)

    def test_equal_weight_default_matches_explicit_equal_weights(self):
        rng = np.random.default_rng(2)
        n = 300
        dates = pd.date_range("2021-01-01", periods=n, freq="B")
        returns_df = pd.DataFrame(
            {"A": rng.normal(0, 0.01, n), "B": rng.normal(0, 0.015, n)}, index=dates
        )
        default_dr = diversification_ratio(returns_df)
        explicit_dr = diversification_ratio(returns_df, weights=[0.5, 0.5])
        assert default_dr == pytest.approx(explicit_dr)

    def test_single_asset_raises(self):
        dates = pd.date_range("2021-01-01", periods=50, freq="B")
        returns_df = pd.DataFrame({"A": np.random.normal(0, 0.01, 50)}, index=dates)
        with pytest.raises(ValidationError, match="at least 2 assets"):
            diversification_ratio(returns_df)

    def test_mismatched_weights_length_raises(self):
        dates = pd.date_range("2021-01-01", periods=50, freq="B")
        returns_df = pd.DataFrame(
            {"A": np.random.normal(0, 0.01, 50), "B": np.random.normal(0, 0.01, 50)},
            index=dates,
        )
        with pytest.raises(ValidationError, match="length"):
            diversification_ratio(returns_df, weights=[0.3, 0.3, 0.4])

    def test_weights_not_summing_to_one_raises(self):
        dates = pd.date_range("2021-01-01", periods=50, freq="B")
        returns_df = pd.DataFrame(
            {"A": np.random.normal(0, 0.01, 50), "B": np.random.normal(0, 0.01, 50)},
            index=dates,
        )
        with pytest.raises(ValidationError, match="sum to 1.0"):
            diversification_ratio(returns_df, weights=[0.5, 0.6])


class TestPairwiseCorrelationSummary:
    def test_identical_pair_has_correlation_one(self):
        np.random.seed(3)
        n = 100
        base = np.random.normal(0, 0.01, n)
        independent = np.random.normal(0, 0.01, n)
        dates = pd.date_range("2022-01-01", periods=n, freq="B")
        returns_df = pd.DataFrame({"A": base, "B": base, "C": independent}, index=dates)
        summary = pairwise_correlation_summary(returns_df)
        assert summary["highest_correlated_pair"]["correlation"] == pytest.approx(
            1.0, abs=1e-8
        )
        assert {
            summary["highest_correlated_pair"]["a"],
            summary["highest_correlated_pair"]["b"],
        } == {"A", "B"}

    def test_correlation_matrix_is_symmetric_with_unit_diagonal(self):
        rng = np.random.default_rng(4)
        n = 100
        dates = pd.date_range("2022-01-01", periods=n, freq="B")
        returns_df = pd.DataFrame(
            {
                "A": rng.normal(0, 0.01, n),
                "B": rng.normal(0, 0.01, n),
                "C": rng.normal(0, 0.01, n),
            },
            index=dates,
        )
        summary = pairwise_correlation_summary(returns_df)
        corr = summary["correlation_matrix"]
        np.testing.assert_allclose(np.diag(corr.to_numpy()), 1.0, atol=1e-10)
        np.testing.assert_allclose(corr.to_numpy(), corr.to_numpy().T, atol=1e-10)

    def test_avg_pairwise_correlation_matches_manual_mean(self):
        rng = np.random.default_rng(5)
        n = 150
        dates = pd.date_range("2022-01-01", periods=n, freq="B")
        returns_df = pd.DataFrame(
            {
                "A": rng.normal(0, 0.01, n),
                "B": rng.normal(0, 0.01, n),
                "C": rng.normal(0, 0.01, n),
            },
            index=dates,
        )
        summary = pairwise_correlation_summary(returns_df)
        corr = summary["correlation_matrix"]
        n_assets = 3
        manual = np.mean(
            [corr.iloc[i, j] for i in range(n_assets) for j in range(i + 1, n_assets)]
        )
        assert summary["avg_pairwise_correlation"] == pytest.approx(manual)

    def test_highest_and_lowest_pairs_are_distinct_when_three_assets(self):
        np.random.seed(6)
        n = 200
        base = np.random.normal(0, 0.01, n)
        dates = pd.date_range("2022-01-01", periods=n, freq="B")
        returns_df = pd.DataFrame({"A": base, "B": base, "C": -base}, index=dates)
        summary = pairwise_correlation_summary(returns_df)
        assert summary["highest_correlated_pair"]["correlation"] == pytest.approx(
            1.0, abs=1e-8
        )
        assert summary["lowest_correlated_pair"]["correlation"] == pytest.approx(
            -1.0, abs=1e-8
        )

    def test_single_asset_raises(self):
        dates = pd.date_range("2021-01-01", periods=50, freq="B")
        returns_df = pd.DataFrame({"A": np.random.normal(0, 0.01, 50)}, index=dates)
        with pytest.raises(ValidationError, match="at least 2 assets"):
            pairwise_correlation_summary(returns_df)


class TestCorrelationMatrixIsPandasBitForBit:
    """`correlation_matrix` and the summary built on it compute the matrix
    with the native kernel where it reproduces the installed pandas; either
    way the bits are `DataFrame.corr()`'s, missing values included."""

    @staticmethod
    def _panel(n_assets: int, n_bars: int, seed: int) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        values = rng.standard_normal((n_bars, n_assets)) * 0.01
        values += rng.standard_normal((n_bars, 1)) * 0.005
        frame = pd.DataFrame(
            values,
            columns=[f"T{i}" for i in range(n_assets)],
            index=pd.bdate_range("2015-01-01", periods=n_bars),
        )
        # Late listings, a gap, and a column that never moves.
        frame.iloc[: n_bars // 5, :3] = np.nan
        frame.iloc[40:47, 5] = np.nan
        frame["FLAT"] = 0.01
        return frame

    @pytest.mark.parametrize("n_assets,n_bars,seed", [(6, 60, 0), (40, 504, 1)])
    def test_correlation_matrix(self, n_assets, n_bars, seed):
        from standard_quant_tools.portfolio.portfolio import correlation_matrix

        frame = self._panel(n_assets, n_bars, seed)
        expected = frame.corr()
        actual = correlation_matrix(frame)
        pd.testing.assert_index_equal(actual.index, expected.index)
        pd.testing.assert_index_equal(actual.columns, expected.columns)
        assert np.array_equal(actual.to_numpy(), expected.to_numpy(), equal_nan=True)

    def test_summary_reads_the_same_matrix(self):
        frame = self._panel(25, 300, 2).drop(columns="FLAT")
        summary = pairwise_correlation_summary(frame)
        assert np.array_equal(
            summary["correlation_matrix"].to_numpy(),
            frame.corr().to_numpy(),
            equal_nan=True,
        )

    def test_undefined_pairs_do_not_hide_the_defined_extremes(self):
        x = np.arange(10, dtype=float)
        frame = pd.DataFrame({"flat": 0.0, "a": x, "b": -x, "c": -x, "d": x})
        result = pairwise_correlation_summary(frame)
        assert np.isnan(result["avg_pairwise_correlation"])
        assert result["highest_correlated_pair"] == dict(a="a", b="d", correlation=1.0)
        assert result["lowest_correlated_pair"] == dict(a="a", b="b", correlation=-1.0)

    def test_all_pairs_undefined_preserves_the_first_pair_and_null_value(self):
        frame = pd.DataFrame(np.zeros((10, 3)), columns=["x", "y", "z"])
        result = pairwise_correlation_summary(frame)
        for key in ("highest_correlated_pair", "lowest_correlated_pair"):
            pair = result[key]
            assert (pair["a"], pair["b"]) == ("x", "y")
            assert np.isnan(pair["correlation"])

    @pytest.mark.parametrize("width", [2, 3, 23, 331])
    def test_pair_positions_and_mean_match_the_upper_triangle(self, width):
        frame = pd.DataFrame(np.random.default_rng(width).normal(size=(49, width)))
        result = pairwise_correlation_summary(frame)
        rows, cols = np.triu_indices(width, k=1)
        values = result["correlation_matrix"].to_numpy()[rows, cols]
        assert result["avg_pairwise_correlation"] == values.mean()
        for key, pos in [
            ("highest_correlated_pair", values.argmax()),
            ("lowest_correlated_pair", values.argmin()),
        ]:
            assert result[key] == dict(
                a=rows[pos], b=cols[pos], correlation=values[pos]
            )
