"""
Shortcuts that skip work must give the bits the full path gives.

A covariance window with no missing value skips `dropna`; the rebalance
optimizer writes each KKT system in place; HRP reads its columns and
cluster blocks straight from the array. Each is compared here with the
path it replaces, on the inputs where the two could part: missing values
of every kind, other dtypes, repeated or non-string names, signed zeros,
infinities, and every working-row and cap combination of the solver.
"""

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.error import ValidationError
from standard_quant_tools.portfolio import construction, covariance
from standard_quant_tools.portfolio import rebalance_optimizer as ro


def _frames():
    rng = np.random.default_rng(7)
    base = pd.DataFrame(rng.normal(0, 0.01, (60, 6)), columns=list("abcdef"))
    out = {
        "dense": base,
        "fortran": pd.DataFrame(np.asfortranarray(base), columns=list("abcdef")),
    }
    gaps = base.copy()
    gaps.iloc[3, 2] = np.nan
    out["gaps"] = gaps
    empty_column = base.copy()
    empty_column["c"] = np.nan
    out["all_missing_column"] = empty_column
    signed = base.copy()
    signed.iloc[::2, 0] = -0.0
    out["signed_zero"] = signed
    out["ties"] = base.round(3)
    out["one_row"] = base.iloc[:1]
    out["empty"] = base.iloc[:0]
    out["no_columns"] = base.iloc[:, :0]
    out["one_column"] = base.iloc[:, :1]
    out["int"] = pd.DataFrame(rng.integers(-5, 5, (40, 4)), columns=list("wxyz"))
    out["object"] = base.astype(object)
    with_none = base.astype(object)
    with_none.iloc[2, 1] = None
    out["object_none"] = with_none
    out["nullable"] = base.astype("Float64")
    with_na = base.astype("Float64")
    with_na.iloc[4, 3] = pd.NA
    out["nullable_na"] = with_na
    mixed = base.copy()
    mixed["i"] = np.arange(60)
    out["mixed_int"] = mixed
    repeated = base.copy()
    repeated.columns = ["a", "b", "a", "d", "e", "f"]
    out["repeated_names"] = repeated
    numbered = base.copy()
    numbered.columns = list(range(6))
    out["int_names"] = numbered
    infinite = base.copy()
    infinite.iloc[5, 0] = np.inf
    out["inf"] = infinite
    return out


def _outcome(fn):
    try:
        return "ok", fn()
    except (ValidationError, KeyError, ValueError, TypeError) as exc:
        return "raise", type(exc).__name__, str(exc)


def _same(a, b):
    if isinstance(a, dict):
        assert isinstance(b, dict) and list(a) == list(b)
        for key in a:
            _same(a[key], b[key])
    elif isinstance(a, np.ndarray):
        assert a.dtype == b.dtype and a.shape == b.shape and a.strides == b.strides
        assert a.tobytes() == b.tobytes()
    elif isinstance(a, float):
        assert np.float64(a).tobytes() == np.float64(b).tobytes()
    elif isinstance(a, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b)
        for x, y in zip(a, b):
            _same(x, y)
    else:
        assert a == b


class TestDenseCovarianceSkipsNothing:
    @pytest.mark.parametrize("name", sorted(_frames()))
    @pytest.mark.parametrize("method", covariance.METHODS)
    def test_estimate_matches_the_dropna_path(self, monkeypatch, name, method):
        frame = _frames()[name]
        calls = [
            lambda: covariance.estimate_covariance(frame, method=method, halflife=20),
            lambda: covariance._covariance_for_assets(
                frame,
                [str(c) for c in frame.columns],
                method=method,
                periods_per_year=1,
            ),
            lambda: covariance._covariance_for_assets(
                frame, list(frame.columns), method=method, periods_per_year=12
            ),
        ]
        fast = [_outcome(call) for call in calls]
        monkeypatch.setattr(covariance, "_dense_values", lambda returns: None)
        slow = [_outcome(call) for call in calls]
        _same(fast, slow)

    @pytest.mark.parametrize("name", ["object_none", "nullable_na", "gaps", "empty"])
    def test_missing_values_of_any_kind_take_the_dropna_path(self, name):
        assert covariance._dense_values(_frames()[name]) is None

    @pytest.mark.parametrize("name", ["dense", "fortran", "int", "mixed_int", "inf"])
    def test_complete_frames_are_read_as_given(self, name):
        frame = _frames()[name]
        values = covariance._dense_values(frame)
        expected = frame.to_numpy(dtype=float)
        assert values.strides == expected.strides
        assert values.tobytes() == expected.tobytes()

    def test_uniqueness_of_plain_names_is_the_index_answer(self):
        for names in (["a", "b"], ["a", "a"], [], ["x", "y", "x"]):
            assert (
                covariance._named_once(names, pd.Index(names))
                == pd.Index(names).is_unique
            )
        assert covariance._named_once([1, 1], pd.Index([1, 1])) is False


def _reference_face_kkt(prob, H, c, kappa, x, face):
    """The KKT solve as it was written before it was built in place."""
    P = prob.pieces
    held = face.held
    F = np.flatnonzero(~held)
    k = F.size
    piece = np.minimum(face.pos[F], 2)
    x_h = x.copy()
    x_h[F] = 0.0
    bound = np.flatnonzero(face.row_lo | face.row_hi)
    coef = [sign[F, piece] for sign in prob.cap_sign]
    parts_C = [prob.A_eq[:, F]]
    parts_r = [prob.b_eq - prob.A_eq @ x_h]
    if bound.size:
        G_b = prob.G[bound]
        parts_C.append(G_b[:, F])
        target = np.where(face.row_lo[bound], prob.g_lo[bound], prob.g_hi[bound])
        parts_r.append(target - G_b @ x_h)
    on = np.flatnonzero(face.cap_on)
    for j in on:
        cap = prob.absolute[j]
        held_part = float(np.sum(np.abs(x - cap.centre)[held]))
        parts_C.append(coef[j].reshape(1, -1))
        parts_r.append(
            np.array([cap.limit - held_part + float(coef[j] @ cap.centre[F])])
        )
    C = np.vstack(parts_C)
    r = np.concatenate(parts_r)
    m_w = C.shape[0]
    if k == 0:
        if m_w:
            raise np.linalg.LinAlgError("a working row with no free weight")
        return np.zeros(0)
    q = c[F] + kappa[F] * P.trade_sign[F, piece] + H[F] @ x_h
    K = np.zeros((k + m_w, k + m_w))
    K[:k, :k] = H[np.ix_(F, F)]
    K[:k, k:] = C.T
    K[k:, :k] = C
    sol = np.linalg.solve(K, np.concatenate([-q, r]))
    if not np.all(np.isfinite(sol)):
        raise np.linalg.LinAlgError("a KKT solution that is not finite")
    return sol


class TestKKTSystemIsTheSameSystem:
    @pytest.mark.parametrize("seed", range(12))
    def test_every_face_of_a_solve(self, monkeypatch, seed):
        rng = np.random.default_rng(seed)
        n = int(rng.choice([3, 8, 25]))
        a = rng.normal(size=(n + 10, n))
        cov = a.T @ a / (n + 10) * 1e-4 + np.eye(n) * 1e-6
        names = [f"x{i}" for i in range(n)]
        kw = dict(
            expected_returns=rng.normal(0, 0.001, n),
            current_weights=rng.dirichlet(np.ones(n)),
            risk_aversion=10.0,
            lower_bounds=-0.3,
            upper_bounds=0.6,
            linear_cost=0.001,
            max_turnover=1.2,
            max_gross=1.5,
            groups={"g": names[: n // 2 + 1]},
            group_max={"g": 0.75},
            factor_loadings={
                a: {"f": float(v)} for a, v in zip(names, rng.normal(size=n))
            },
            exposure_min={"f": -0.6},
            exposure_max={"f": 0.6},
        )
        if seed % 2:
            kw["max_volatility"] = float(np.sqrt(np.mean(np.diag(cov))) * 0.7)
        seen = []
        original = ro._face_kkt

        def recorded(prob, H, c, kappa, x, face):
            try:
                expected = _reference_face_kkt(prob, H, c, kappa, x, face)
            except np.linalg.LinAlgError:
                expected = "singular"
            try:
                out = original(prob, H, c, kappa, x, face)
            except np.linalg.LinAlgError:
                seen.append(("singular", expected))
                raise
            if out.F.size:
                on = face.cap_on.nonzero()[0]
                got = np.concatenate([out.z, out.lam_eq, out.lam_in, out.cap_mult[on]])
                seen.append(
                    (got.tobytes(), getattr(expected, "tobytes", lambda: expected)())
                )
            return out

        monkeypatch.setattr(ro, "_face_kkt", recorded)
        ro.optimize_rebalance(pd.DataFrame(cov, index=names, columns=names), **kw)
        assert seen
        for got, expected in seen:
            assert got == expected


class TestHierarchicalRiskParityReadsTheSameNumbers:
    def test_cluster_block_is_the_ix_block(self):
        rng = np.random.default_rng(2)
        for order in ("C", "F"):
            cov = np.asarray(
                np.cov(rng.normal(size=(80, 30)), rowvar=False), order=order
            )
            for index in ([3, 1, 7, 2], [5], list(range(30)), [29, 0]):
                sub = cov[np.ix_(index, index)]
                inverse = 1.0 / np.diag(sub)
                weights = inverse / inverse.sum()
                expected = float(weights @ sub @ weights)
                got = construction._cluster_variance(cov, index)
                assert np.float64(got).tobytes() == np.float64(expected).tobytes()

    @pytest.mark.parametrize("scale", [1e-170, 1e-150, 1e-145, 1.0, 1e145, 1e160])
    def test_flat_columns_are_found_as_before(self, monkeypatch, scale):
        rng = np.random.default_rng(4)
        frame = pd.DataFrame(rng.normal(0, 0.01, (300, 5)), columns=list("abcde"))
        frame["a"] = scale * rng.normal(size=300)
        frame["e"] = 0.004

        def refusal():
            try:
                construction.hierarchical_risk_parity(frame)
            except ValidationError as exc:
                return str(exc)
            return None

        fast = refusal()

        def by_column(values, std=None):
            # The test as it read each column before: by name, with the
            # standard deviation always computed.
            array = np.asarray(values, dtype=np.float64).ravel()
            if array.size < 2:
                return True
            std = float(np.nanstd(array, ddof=1)) if std is None else std
            if not np.isfinite(std) or std <= 0:
                return True
            scale_ = float(np.nanmax(np.abs(array)))
            return scale_ > 0 and float(np.ptp(array)) <= scale_ * 1e-12

        monkeypatch.setattr(construction, "has_no_dispersion", by_column)
        assert fast is not None and fast == refusal()
