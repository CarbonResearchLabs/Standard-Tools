"""
A weighted composite of several factor scores, and the per-name breakdown of
what each factor contributed to it on one date.

WHY STANDARDIZE FIRST. A weight means "this much of the ranking" only when
the factors are on one scale. A raw book-to-price of 0.6 and a raw 12-month
return of 40% are not, and a composite of them would be sorted by whichever
has the wider spread that day. So each panel is standardized PER DATE before
weighting -- `zscore` ((x - mean) / std, ddof=1; NaN with fewer than two
names or no dispersion) or `rank` ((rank - 1) / (n - 1) - 0.5, ties
averaged) -- or, with `none`, taken as already comparable.

    weights        w_i / sum_j |w_j|, so sum |w| = 1 after normalising
    require_all    C = sum_i w_i x_i            (NaN if any x_i is missing)
    renormalize    C = s sum_{i present} w_i x_i,  s = 1 / sum_{i present} |w_i|
    contribution   c_i = w_i x_i  (require_all)   or   s w_i x_i  (renormalize)

A composite is BUILT as the sum of its contributions, in the weights' order,
so the breakdown adds up to the composite exactly, not approximately. Under
`renormalize` a name scored on some factors is put on the same footing as a
fully scored one (its present weights rescaled to sum |w| = 1); a missing
factor's contribution is None, never 0 -- a zero would claim the name was
average on a factor nobody measured.

A NEGATIVE WEIGHT USES A FACTOR INVERTED, which is legitimate (low
volatility, say, from a volatility panel) and easily a sign error, so it is
warned about.

DOUBLE COUNTING. Two factors that rank names alike are one bet weighted
twice. The mean per-date Spearman correlation of every pair is reported,
and a pair whose correlation, signed by the product of their weights' signs,
exceeds 0.7 is warned about: that is the share of the composite that two
weights spend on one view.

Refused, naming the argument: weights whose keys are not exactly the panels'
keys (the missing and the extra are named), all-zero or non-finite weights,
an unknown `standardize` or `missing`, panels that are not wide frames on an
ascending DatetimeIndex, an `explain_date` the panels do not hold, and a
`top_n` below 1.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd

from standard_quant_tools.equity.normalize import (
    _check_panel,
    _rank_rows,
    _row_corr,
    _row_ranks,
    _row_varies,
    _zscore_rows,
)
from standard_quant_tools.error import ValidationError

_cpp_core: Any = None
HAS_CPP = False
try:
    from standard_quant_tools import (
        _sqt_core as _cpp_core,  # type: ignore[attr-defined]
    )

    HAS_CPP = hasattr(_cpp_core, "cross_sectional_correlation")
except ImportError:
    pass

__all__ = ["combine_scores"]

_CORRELATION_WARNING = 0.7


def _spearman_mean(
    a: np.ndarray, b: np.ndarray, *, ranked: bool = False
) -> Optional[float]:
    """Mean over dates of the Spearman correlation of two rows, over the
    names present in both; a date with fewer than 3 such names, or with
    either side constant across them, has no correlation and is skipped."""
    both = ~np.isnan(a) & ~np.isnan(b)
    if HAS_CPP:
        n_dates, n_names = a.shape
        codes = np.repeat(np.arange(n_dates, dtype=np.int64), n_names)
        corr = _cpp_core.cross_sectional_correlation(
            np.ascontiguousarray(a).ravel(),
            np.ascontiguousarray(b).ravel(),
            codes,
            n_dates,
            not ranked,
        )
        # The kernel reports a date with a constant side as 0.0, or as a
        # rounding residue of order 1e-16 when the mean rank is not exact
        # in binary, so a constant side is found from the values instead.
        keep = (
            (both.sum(axis=1) >= 3)
            & _row_varies(np.where(both, a, np.nan))
            & _row_varies(np.where(both, b, np.nan))
        )
    else:
        if not ranked:
            a = _row_ranks(np.where(both, a, np.nan))
            b = _row_ranks(np.where(both, b, np.nan))
        corr = _row_corr(a, b)
        keep = (both.sum(axis=1) >= 3) & np.isfinite(corr)
    return float(np.mean(corr[keep])) if keep.any() else None


def _shared_ranks(raw: Dict[str, np.ndarray]) -> Dict[str, Tuple[int, np.ndarray]]:
    """Rank once for factors with identical name coverage on common dates.

    A date missing all names cannot contribute to a pair, so full-width
    panels may have different warm-up periods. Ragged panels must match
    cell for cell. Other pairs still drop missing observations before ranking.
    """
    if len(raw) < 3:
        return {}
    groups: Dict[bytes, List[str]] = {}
    for name, values in raw.items():
        valid = ~np.isnan(values)
        dense_dates = np.array_equal(valid.any(axis=1), valid.all(axis=1))
        key = b"" if dense_dates else np.packbits(valid).tobytes()
        groups.setdefault(key, []).append(name)
    ranks = {}
    for group, names in enumerate(groups.values()):
        if len(names) >= 3:
            for name in names:
                ranks[name] = (group, _row_ranks(raw[name]))
    return ranks


def combine_scores(
    panels: Dict[str, pd.DataFrame],
    weights: Dict[str, float],
    standardize: Literal["zscore", "rank", "none"] = "zscore",
    missing: Literal["require_all", "renormalize"] = "require_all",
    explain_date: Optional[str] = None,
    top_n: int = 20,
) -> Dict[str, Any]:
    """
    Weighted composite of `panels` ({factor: wide frame}) under `weights`
    ({factor: weight}, the same keys).

    The panels are aligned on the union of their dates and tickers; a cell
    a panel does not hold is missing for that factor. `explain_date`
    defaults to the last date with any composite.

    Returns `{"composite", "weights", "breakdown", "factor_correlations",
    "warnings"}`. `breakdown` is `{"date", "rows"}`, rows the `top_n` names
    by composite (descending, ties by ticker) with `ticker`, `composite`,
    `rank` (1 = best) and `contributions` ({factor: value or None}), whose
    non-None values sum to `composite`.
    """
    if not isinstance(panels, dict) or not panels:
        raise ValidationError(
            "panels must be a non-empty dict of factor name -> wide DataFrame."
        )
    if not isinstance(weights, dict):
        raise ValidationError(
            f"weights is a {type(weights).__name__}; pass a dict of factor -> weight."
        )
    missing_keys = [k for k in panels if k not in weights]
    extra_keys = [k for k in weights if k not in panels]
    if missing_keys or extra_keys:
        raise ValidationError(
            "weights' keys must be exactly the panels' keys: "
            f"no weight for {missing_keys}, weight with no panel for "
            f"{extra_keys}."
        )
    if standardize not in ("zscore", "rank", "none"):
        raise ValidationError(
            f"standardize={standardize!r} is not one of 'zscore', 'rank', 'none'."
        )
    if missing not in ("require_all", "renormalize"):
        raise ValidationError(
            f"missing={missing!r} is not one of 'require_all', 'renormalize'."
        )
    if isinstance(top_n, bool) or not isinstance(top_n, (int, np.integer)) or top_n < 1:
        raise ValidationError(f"top_n={top_n!r} is not a whole number of at least 1.")

    factors = list(panels.keys())
    raw_w: Dict[str, float] = {}
    for f in factors:
        try:
            w = float(weights[f])
        except (TypeError, ValueError) as exc:
            raise ValidationError(
                f"weights[{f!r}]={weights[f]!r} is not a number."
            ) from exc
        if not math.isfinite(w):
            raise ValidationError(f"weights[{f!r}]={weights[f]!r} is not finite.")
        raw_w[f] = w
    total = sum(abs(w) for w in raw_w.values())
    if total == 0.0:
        raise ValidationError(
            f"weights={weights!r} are all zero; a composite needs at least one "
            "non-zero weight."
        )
    if math.isfinite(total):
        w_norm = {f: raw_w[f] / total for f in factors}
    else:
        # Finite weights can overflow when added. Divide out their common
        # magnitude first, keeping the usual arithmetic for ordinary weights.
        largest = max(abs(w) for w in raw_w.values())
        scaled = {f: w / largest for f, w in raw_w.items()}
        mass = sum(abs(w) for w in scaled.values())
        w_norm = {f: w / mass for f, w in scaled.items()}

    checked = {f: _check_panel(panels[f], f"panels[{f!r}]") for f in factors}
    index = checked[factors[0]].index
    columns = checked[factors[0]].columns
    for f in factors[1:]:
        index = index.union(checked[f].index)
        columns = columns.union(checked[f].columns, sort=False)
    index = index.sort_values()

    warnings: List[str] = []
    negative = [f for f in factors if raw_w[f] < 0]
    if negative:
        warnings.append(
            f"Factor(s) {negative} have a negative weight, so a HIGHER score on "
            "them LOWERS the composite (the factor is used inverted). Intended "
            "for, e.g., low volatility from a volatility panel; otherwise a "
            "sign error."
        )
    zero = [f for f in factors if raw_w[f] == 0]
    if zero:
        warnings.append(
            f"Factor(s) {zero} have weight 0 and contribute nothing, but under "
            "require_all a name missing them is still NaN."
        )

    standardized: Dict[str, np.ndarray] = {}
    raw_values: Dict[str, np.ndarray] = {}
    for f in factors:
        v = checked[f].reindex(index=index, columns=columns).to_numpy(dtype=np.float64)
        raw_values[f] = v
        if standardize == "zscore":
            standardized[f] = _zscore_rows(v, 2)
        elif standardize == "rank":
            standardized[f] = _rank_rows(v)
        else:
            standardized[f] = v

    shape = (len(index), len(columns))
    present = {f: ~np.isnan(standardized[f]) for f in factors}
    n_present = np.zeros(shape, dtype=np.int64)
    for f in factors:
        n_present += present[f]

    local_divisor = None
    if missing == "require_all":
        scale = np.where(n_present == len(factors), 1.0, np.nan)
    else:
        present_abs = np.zeros(shape)
        for f in factors:
            present_abs += np.where(present[f], abs(w_norm[f]), 0.0)
        # When the dominant factors are missing, even the reciprocal of the
        # available mass may overflow. A weight can also have underflowed to
        # zero globally. Recover those cells from the original weights, using
        # the largest available magnitude in each as the common divisor.
        tiny = np.finfo(float).tiny
        if any(raw_w[f] and abs(w_norm[f]) < tiny for f in factors):
            small = present_abs < tiny
            if small.any():
                local_divisor = np.zeros(shape)
                for f in factors:
                    np.maximum(
                        local_divisor,
                        abs(raw_w[f]),
                        out=local_divisor,
                        where=small & present[f],
                    )
                small = local_divisor > 0.0
                present_abs[small] = 0.0
                for f in factors:
                    active = small & present[f]
                    with np.errstate(under="ignore"):
                        present_abs[active] += abs(raw_w[f]) / local_divisor[active]
        with np.errstate(divide="ignore", invalid="ignore"):
            scale = np.where(present_abs > 0, 1.0 / present_abs, np.nan)
        # A name present only on zero-weight factors has nothing to scale.

    composite = np.zeros(shape)
    for f in factors:
        c = scale * w_norm[f]
        if local_divisor is not None:
            active = (local_divisor > 0.0) & present[f]
            with np.errstate(under="ignore"):
                c[active] = scale[active] * (raw_w[f] / local_divisor[active])
        c *= standardized[f]
        composite += np.where(present[f], c, 0.0)
    composite[np.isnan(scale)] = np.nan

    composite_frame = pd.DataFrame(composite, index=index, columns=columns)

    # ---- explain date ---------------------------------------------------
    has_any = ~np.isnan(composite).all(axis=1)
    if explain_date is None:
        if has_any.any():
            row = int(np.flatnonzero(has_any)[-1])
        else:
            row = None
            warnings.append(
                "No date has a composite for any name, so there is no breakdown. "
                "Check that the panels overlap and, under require_all, that "
                "some name has every factor."
            )
    else:
        try:
            when = pd.Timestamp(explain_date)
        except (TypeError, ValueError) as exc:
            raise ValidationError(
                f"explain_date={explain_date!r} is not a date."
            ) from exc
        if when not in index:
            raise ValidationError(
                f"explain_date={explain_date!r} is not a date in the panels "
                f"({index[0].date()} to {index[-1].date()}). Pass one of their "
                "index dates."
            )
        row = int(index.get_loc(when))

    rows: List[Dict[str, Any]] = []
    date_str: Optional[str] = None
    if row is not None:
        date_str = str(index[row].date())
        comp_row = composite[row]
        # NaN compares neither above nor below a score. Remove it before
        # sorting so it cannot separate two names that should swap places.
        order = sorted(
            np.flatnonzero(~np.isnan(comp_row)),
            key=lambda j: (-comp_row[j], str(columns[j])),
        )
        for rank, j in enumerate(order[:top_n], start=1):
            divisor = float(local_divisor[row, j]) if local_divisor is not None else 0.0
            rows.append(
                {
                    "ticker": str(columns[j]),
                    "composite": float(comp_row[j]),
                    "rank": rank,
                    "contributions": {
                        f: (
                            float(
                                scale[row, j]
                                * (raw_w[f] / divisor if divisor else w_norm[f])
                                * standardized[f][row, j]
                            )
                            if present[f][row, j]
                            else None
                        )
                        for f in factors
                    },
                }
            )
        scored_any = n_present[row] > 0
        if missing == "renormalize":
            partial = int(
                (
                    scored_any & (n_present[row] < len(factors)) & ~np.isnan(comp_row)
                ).sum()
            )
            if partial:
                warnings.append(
                    f"On {date_str}, {partial} name(s) were scored on only some "
                    "factors and their present weights were rescaled to sum "
                    "|w| = 1 (renormalize). Their composite rests on fewer "
                    "measurements than a fully scored name's."
                )
        else:
            dropped = int((scored_any & (n_present[row] < len(factors))).sum())
            if dropped:
                warnings.append(
                    f"On {date_str}, {dropped} name(s) had some factors but not "
                    "all and have no composite (require_all). missing="
                    "'renormalize' scores them on the factors they have."
                )

    # ---- factor correlations ---------------------------------------------
    del standardized, present
    ranks = _shared_ranks(raw_values)
    correlations: Dict[str, Optional[float]] = {}
    for a_i, a in enumerate(factors):
        for b in factors[a_i + 1 :]:
            if a in ranks and b in ranks and ranks[a][0] == ranks[b][0]:
                rho = _spearman_mean(ranks[a][1], ranks[b][1], ranked=True)
            else:
                rho = _spearman_mean(raw_values[a], raw_values[b])
            correlations[f"{a}|{b}"] = rho
            if rho is None:
                continue
            signed = rho * np.sign(w_norm[a]) * np.sign(w_norm[b])
            if signed > _CORRELATION_WARNING:
                warnings.append(
                    f"Factors {a!r} and {b!r} have mean per-date Spearman "
                    f"correlation {rho:.2f}, and with their weights' signs they "
                    f"push the composite the same way ({signed:.2f} > "
                    f"{_CORRELATION_WARNING}). Much of their combined weight "
                    f"({abs(w_norm[a]) + abs(w_norm[b]):.2f}) is one view "
                    "counted twice."
                )

    return {
        "composite": composite_frame,
        "weights": w_norm,
        "breakdown": {"date": date_str, "rows": rows},
        "factor_correlations": correlations,
        "warnings": warnings,
    }
