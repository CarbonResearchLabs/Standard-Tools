"""
Where an entity sits in its universe's correlation graph.

WHAT THESE PIN.

  1. MST degree measures LOCAL topology and is not recoverable from PC1.
     A star universe -- one hub, spokes independent of each other -- has a
     hub of degree n-1 and spokes of degree 1, which is the structure the
     feature exists to report.
  2. The edge weight is a DISTANCE, sqrt(2(1-rho)), not a correlation. A
     tree built on a non-metric weight spans nothing in particular.
  3. Mean correlation excludes the diagonal. Including the self-correlation
     of 1 drags every entity's value toward it and compresses the spread
     the feature exists to show.
  4. Both are point-in-time: a value at bar t is estimated from bars at or
     before t, never carried backward from a later refit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.error import ValidationError
from standard_quant_tools.modeling.features.network import (
    MIN_WINDOW,
    _avg_correlation,
    _avg_correlation_at,
    _mst_degree,
    _mst_degree_at,
    _pairwise_correlation,
    _prim_degrees,
)


def _star_universe(n_spokes=4, n=400, seed=0) -> pd.DataFrame:
    """A hub every spoke correlates with, and spokes that do not correlate
    with each other except through the hub."""
    rng = np.random.default_rng(seed)
    hub = rng.normal(0, 1, n)
    columns = {"HUB": hub}
    for i in range(n_spokes):
        columns[f"S{i}"] = 0.9 * hub + 0.44 * rng.normal(0, 1, n)
    dates = pd.date_range("2022-01-01", periods=n, freq="B")
    return pd.DataFrame(columns, index=dates)


class TestMSTDegreeFindsTopology:
    def test_a_star_universe_has_one_hub(self) -> None:
        """
        The structure the feature exists to report. Every spoke's nearest
        neighbour is the hub, so the tree is a star and the hub's degree is
        the number of spokes.
        """
        panel = _star_universe(n_spokes=4)
        degrees = _mst_degree_at(panel)
        assert degrees["HUB"] == 4.0
        assert all(degrees[f"S{i}"] == 1.0 for i in range(4))

    def test_a_chain_universe_has_no_hub(self) -> None:
        """
        Each name correlates with its neighbours and not across the chain,
        so the tree is a path: interior degree 2, ends degree 1, and NO
        entity stands out. A star and a chain can share a PC1.
        """
        rng = np.random.default_rng(1)
        n = 600
        base = rng.normal(0, 1, (n, 6))
        columns = {}
        previous = base[:, 0]
        for i in range(6):
            # Each link is mostly its predecessor plus fresh noise, so
            # correlation decays with distance along the chain.
            previous = 0.85 * previous + 0.53 * base[:, i]
            columns[f"N{i}"] = previous.copy()
        panel = pd.DataFrame(
            columns, index=pd.date_range("2022-01-01", periods=n, freq="B")
        )
        degrees = _mst_degree_at(panel)
        assert degrees.max() <= 2.0
        # A tree over k nodes has k-1 edges, so the degrees sum to 2(k-1).
        assert degrees.sum() == 2.0 * (len(degrees) - 1)

    def test_every_tree_has_exactly_k_minus_one_edges(self) -> None:
        panel = _star_universe(n_spokes=6)
        assert _mst_degree_at(panel).sum() == 2.0 * 6

    def test_an_unestimable_pair_does_not_pull_the_tree(self) -> None:
        """
        A NaN correlation becomes the MAXIMUM distance, not zero. Zero would
        read as perfect correlation and route the tree through a pair that
        was never measured.
        """
        panel = _star_universe(n_spokes=3)
        panel["DEAD"] = np.nan
        degrees = _mst_degree_at(panel)
        # The all-NaN column is dropped before the matrix is built, so it
        # is absent rather than a spurious hub.
        assert "DEAD" not in degrees.index
        assert degrees["HUB"] == 3.0


class TestAverageCorrelation:
    @pytest.mark.filterwarnings("error:Mean of empty slice:RuntimeWarning")
    def test_no_usable_peer_leaves_a_quiet_nan(self) -> None:
        x = np.arange(2 * MIN_WINDOW, dtype=float)
        panel = pd.DataFrame({"A": x, "B": -x, "FLAT": 1.0})
        values = _avg_correlation_at(panel)
        assert np.isnan(values["FLAT"])
        assert values["A"] == values["B"] == pytest.approx(-1.0)

    def test_the_diagonal_is_excluded(self) -> None:
        """
        Including the self-correlation of 1.0 pulls every entity toward it.
        Two independent series have a mean correlation near ZERO, not near
        0.5, which is what the diagonal would produce for a pair.
        """
        rng = np.random.default_rng(2)
        panel = pd.DataFrame(
            {"A": rng.normal(0, 1, 500), "B": rng.normal(0, 1, 500)},
            index=pd.date_range("2022-01-01", periods=500, freq="B"),
        )
        values = _avg_correlation_at(panel)
        assert abs(values["A"]) < 0.15
        assert abs(values["B"]) < 0.15

    def test_a_correlated_pair_scores_high_and_a_loner_scores_low(self) -> None:
        rng = np.random.default_rng(3)
        shared = rng.normal(0, 1, 500)
        panel = pd.DataFrame(
            {
                "A": shared + 0.1 * rng.normal(0, 1, 500),
                "B": shared + 0.1 * rng.normal(0, 1, 500),
                "LONER": rng.normal(0, 1, 500),
            },
            index=pd.date_range("2022-01-01", periods=500, freq="B"),
        )
        values = _avg_correlation_at(panel)
        assert values["A"] > 0.4 and values["B"] > 0.4
        assert values["LONER"] < 0.2

    def test_it_is_scale_free_unlike_a_pc1_loading(self) -> None:
        """
        The reason this is not the same feature as factors.pca_loading:
        multiplying one series by 100 changes its variance contribution
        entirely and its mean correlation not at all.
        """
        rng = np.random.default_rng(4)
        shared = rng.normal(0, 1, 500)
        index = pd.date_range("2022-01-01", periods=500, freq="B")
        base = pd.DataFrame(
            {
                "A": shared + 0.3 * rng.normal(0, 1, 500),
                "B": shared + 0.3 * rng.normal(0, 1, 500),
                "C": shared + 0.3 * rng.normal(0, 1, 500),
            },
            index=index,
        )
        loud = base.copy()
        loud["A"] = loud["A"] * 100.0
        assert _avg_correlation_at(base)["A"] == pytest.approx(
            _avg_correlation_at(loud)["A"], abs=1e-9
        )


class TestTheRollingRefit:
    def test_a_value_uses_only_bars_at_or_before_it(self) -> None:
        """
        Point-in-time: truncating the panel after bar t must not change the
        value reported AT bar t. A refit that wrote forward would fail this.
        """
        panel = _star_universe(n_spokes=3, n=400)
        full = _mst_degree(panel, None, window=126, refit_every=21)
        cut = 200
        truncated = _mst_degree(panel.iloc[: cut + 1], None, window=126, refit_every=21)
        assert np.allclose(
            full["HUB"].to_numpy()[: cut + 1],
            truncated["HUB"].to_numpy(),
            equal_nan=True,
        )

    def test_the_warmup_is_the_window_plus_the_wait_for_the_grid(self) -> None:
        """Nothing before a full window; the first value at the first
        grid bar after it, which is at most refit_every - 1 bars later;
        everything from there on."""
        panel = _star_universe(n_spokes=3, n=300)
        out = _avg_correlation(panel, None, window=126, refit_every=21)
        assert out["HUB"].iloc[:125].isna().all()
        first = int(out.index.get_loc(out["HUB"].first_valid_index()))
        assert 125 <= first < 125 + 21
        assert out["HUB"].iloc[first:].notna().all()

    def test_values_are_held_between_refits_not_interpolated(self) -> None:
        panel = _star_universe(n_spokes=3, n=300)
        out = _avg_correlation(panel, None, window=126, refit_every=21)
        first = int(out.index.get_loc(out["HUB"].first_valid_index()))
        held = out["HUB"].iloc[first : first + 21]
        assert held.nunique() == 1, "a held value must not drift between refits"

    def test_the_output_covers_every_entity_and_bar(self) -> None:
        panel = _star_universe(n_spokes=3, n=300)
        out = _mst_degree(panel, None, window=126, refit_every=21)
        assert list(out.columns) == list(panel.columns)
        assert len(out) == len(panel)


class TestTheWindowIsChecked:
    def test_a_window_too_short_to_estimate_is_refused(self) -> None:
        panel = _star_universe(n_spokes=3, n=100)
        with pytest.raises(ValidationError, match="sampling noise"):
            _avg_correlation(panel, None, window=MIN_WINDOW - 1, refit_every=5)

    def test_a_zero_refit_step_is_refused_not_a_range_error(self) -> None:
        panel = _star_universe(n_spokes=3, n=100)
        with pytest.raises(ValidationError, match="refit_every"):
            _mst_degree(panel, None, window=50, refit_every=0)


class TestRegisteredAndUsable:
    def test_both_are_in_the_catalog_as_universe_scope(self) -> None:
        from standard_quant_tools.modeling.features.base import FeatureScope
        from standard_quant_tools.modeling.features.registry import get_feature

        for feature_id in ("network.avg_correlation", "network.mst_degree"):
            definition = get_feature(feature_id)
            assert definition.scope is FeatureScope.UNIVERSE
            assert definition.lookback == 126

    def test_a_model_can_be_built_on_them(self, patched_multi_factory) -> None:
        from standard_quant_tools.modeling.agent import (
            BuildModelDatasetInput,
            build_model_dataset,
        )
        from standard_quant_tools.modeling.specs import (
            DatasetSpec,
            FeatureSpec,
            TargetSpec,
        )

        result = build_model_dataset(
            BuildModelDatasetInput(
                spec=DatasetSpec(
                    universe=["AAA", "BBB", "CCC"],
                    start="2022-01-01",
                    end="2023-12-31",
                    features=[
                        FeatureSpec(
                            id="network.avg_correlation",
                            params={"window": 60, "refit_every": 21},
                        ),
                        FeatureSpec(
                            id="network.mst_degree",
                            params={"window": 60, "refit_every": 21},
                        ),
                    ],
                    target=TargetSpec(horizon=5),
                    benchmark="SPY",
                )
            )
        )
        assert result.rows > 0
        assert result.feature_ids == [
            "network.avg_correlation",
            "network.mst_degree",
        ]


class TestAZeroDistanceEdgeIsStillAnEdge:
    """
    THE DEFECT THIS EXISTS TO CATCH. `scipy.sparse.csgraph`'s dense MST
    reads a stored 0 as "no edge", and a perfectly correlated pair has
    Mantegna distance sqrt(2(1-1)) = 0 -- so the edge the construction most
    wants was the one silently dropped. Reachable through a dual listing, a
    symbol repeated in a universe, or stale repeated prices.
    """

    def test_two_identical_series_are_joined_not_orphaned(self) -> None:
        rng = np.random.default_rng(40)
        base = rng.normal(0, 1, 300)
        index = pd.date_range("2022-01-03", periods=300, freq="B")
        degrees = _mst_degree_at(
            pd.DataFrame({"A": base, "B": base.copy()}, index=index)
        )
        # A two-node spanning tree has exactly one edge; {0, 0} is not a
        # tree, and it is what the scipy version returned.
        assert degrees.to_dict() == {"A": 1.0, "B": 1.0}

    def test_a_duplicate_inside_a_universe_keeps_the_tree_spanning(self) -> None:
        rng = np.random.default_rng(41)
        index = pd.date_range("2022-01-03", periods=300, freq="B")
        columns = {f"E{i}": rng.normal(0, 1, 300) for i in range(6)}
        columns["E1"] = columns["E0"].copy()
        degrees = _mst_degree_at(pd.DataFrame(columns, index=index))
        assert degrees.sum() == 2.0 * (len(degrees) - 1), "must span 6 nodes"
        # The duplicate attaches to its twin at distance zero rather than
        # being routed around.
        assert degrees["E1"] >= 1.0
        assert (degrees > 0).all(), "no entity is left out of the tree"

    def test_prim_matches_a_hand_computed_tree(self) -> None:
        """A path graph, where the spanning tree is the graph itself."""
        distance = np.array(
            [
                [0.0, 1.0, 9.0, 9.0],
                [1.0, 0.0, 2.0, 9.0],
                [9.0, 2.0, 0.0, 3.0],
                [9.0, 9.0, 3.0, 0.0],
            ]
        )
        assert _prim_degrees(distance).tolist() == [1.0, 2.0, 2.0, 1.0]

    def test_a_zero_weight_edge_is_chosen_over_a_positive_one(self) -> None:
        distance = np.array(
            [
                [0.0, 0.0, 5.0],
                [0.0, 0.0, 5.0],
                [5.0, 5.0, 0.0],
            ]
        )
        # Nodes 0 and 1 are at distance 0, so that edge must be in the tree.
        assert _prim_degrees(distance).sum() == 4.0


def _same_bits(a: np.ndarray, b: np.ndarray) -> bool:
    """Equal bit for bit, any NaN matching any NaN."""
    same = (a.view(np.int64) == b.view(np.int64)) | (np.isnan(a) & np.isnan(b))
    return a.shape == b.shape and bool(same.all())


class TestTheCorrelationIsPandas:
    """
    `DataFrame.corr(min_periods=...)` walks column pairs in a Python-level
    loop. The native kernel runs the same per-pair Welford arithmetic, so
    the window's correlation is pandas' own, bit for bit and NaN pattern
    included -- on returns, on gapped and warming-up panels, and on panels
    of price levels whose mean dwarfs their spread.
    """

    @staticmethod
    def _panel(kind):
        rng = np.random.default_rng(90)
        base = rng.normal(0, 0.01, (300, 30))
        columns = [f"c{i}" for i in range(30)]
        if kind == "nan":
            base[rng.random(base.shape) < 0.2] = np.nan
        elif kind == "warmup":
            for j in range(30):
                base[: j * 9, j] = np.nan
        elif kind == "constant":
            base[:, 3] = 7.0
        elif kind == "scales":
            base = base * np.logspace(-6, 6, 30)
        elif kind == "levels":
            base = base + 1e8
        elif kind == "tiny":
            base = base * 1e-9 + 5.0
        return pd.DataFrame(base, columns=columns).dropna(axis=1, how="all")

    KINDS = ["returns", "nan", "warmup", "constant", "scales", "levels", "tiny"]

    @pytest.mark.parametrize("kind", KINDS)
    def test_it_is_pandas_bit_for_bit(self, kind) -> None:
        frame = self._panel(kind)
        reference = frame.corr(min_periods=MIN_WINDOW).to_numpy()
        assert _same_bits(_pairwise_correlation(frame, MIN_WINDOW), reference)

    @pytest.mark.parametrize("kind", ["nan", "warmup", "levels"])
    def test_without_the_native_kernel_pandas_computes_it(
        self, kind, monkeypatch
    ) -> None:
        from standard_quant_tools.portfolio import construction

        frame = self._panel(kind)
        native = _pairwise_correlation(frame, MIN_WINDOW)
        monkeypatch.setattr(construction, "HAS_CPP", False)
        assert _same_bits(_pairwise_correlation(frame, MIN_WINDOW), native)

    def test_the_features_do_not_depend_on_the_kernel(self, monkeypatch) -> None:
        from standard_quant_tools.portfolio import construction

        rng = np.random.default_rng(4)
        panel = pd.DataFrame(
            rng.normal(0, 0.01, (300, 12)), columns=[f"c{i}" for i in range(12)]
        )
        panel.iloc[:150, 3] = np.nan
        panel[panel.abs() > 0.022] = np.nan
        context = None
        native = (
            _avg_correlation(panel, context, window=60, refit_every=10),
            _mst_degree(panel, context, window=60, refit_every=10),
        )
        monkeypatch.setattr(construction, "HAS_CPP", False)
        fallback = (
            _avg_correlation(panel, context, window=60, refit_every=10),
            _mst_degree(panel, context, window=60, refit_every=10),
        )
        for a, b in zip(native, fallback):
            pd.testing.assert_frame_equal(a, b)


def _reference_prim_degrees(distance: np.ndarray) -> np.ndarray:
    """Prim with numpy array operations per step: the tree the compiled
    loop must reproduce, ties included."""
    n = distance.shape[0]
    degrees = np.zeros(n, dtype="float64")
    if n < 2:
        return degrees
    in_tree = np.zeros(n, dtype=bool)
    best = np.full(n, np.inf)
    parent = np.full(n, -1, dtype=np.int64)
    best[0] = 0.0
    for _ in range(n):
        candidate = np.where(in_tree, np.inf, best)
        node = int(np.argmin(candidate))
        if not np.isfinite(candidate[node]):
            break
        in_tree[node] = True
        if parent[node] >= 0:
            degrees[node] += 1.0
            degrees[parent[node]] += 1.0
        weights = distance[node]
        closer = (~in_tree) & (weights < best)
        best[closer] = weights[closer]
        parent[closer] = node
    return degrees


class TestThePrimLoop:
    @pytest.mark.parametrize("seed", range(6))
    @pytest.mark.parametrize("n", [1, 2, 3, 17, 120])
    def test_it_builds_the_reference_tree(self, seed, n) -> None:
        rng = np.random.default_rng(seed)
        rho = np.clip(np.atleast_2d(np.corrcoef(rng.normal(size=(n, n + 8)))), -1, 1)
        if seed % 2:
            # Coarse distances, so many edges tie and the tie rule decides.
            rho = np.round(rho, 1)
        distance = np.sqrt(np.clip(2.0 * (1.0 - rho), 0.0, None))
        np.fill_diagonal(distance, 0.0)
        assert np.array_equal(
            _prim_degrees(distance), _reference_prim_degrees(distance)
        )

    def test_a_disconnected_component_stops_it_as_before(self) -> None:
        distance = np.array(
            [
                [0.0, 1.0, np.inf, np.inf],
                [1.0, 0.0, np.inf, np.inf],
                [np.inf, np.inf, 0.0, 2.0],
                [np.inf, np.inf, 2.0, 0.0],
            ]
        )
        expected = _reference_prim_degrees(distance)
        assert expected.tolist() == [1.0, 1.0, 0.0, 0.0]
        assert np.array_equal(_prim_degrees(distance), expected)
