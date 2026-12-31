"""Same-date graph propagation for arbitrary panel estimators."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from standard_quant_tools.error import ValidationError
from standard_quant_tools.modeling.estimators.bounds import (
    EstimatorParamSchema,
    ParamBound,
)

from .base import FoldContext, Preprocessor, PreprocessorDefinition
from .registry import register_preprocessor

_MAX_NAMES = 4096
_BLOCK = 128


def _neighbours(z: np.ndarray, k: int, temperature: float):
    """Nearest rows by squared distance. Input is sorted by entity for ties."""
    n = len(z)
    for start in range(0, n, _BLOCK):
        stop = min(n, start + _BLOCK)
        distances = cdist(z[start:stop], z, metric="sqeuclidean")
        distances[np.arange(stop - start), np.arange(start, stop)] = np.inf
        neighbours = np.argsort(distances, axis=1, kind="stable")[:, :k]
        selected = np.take_along_axis(distances, neighbours, axis=1)
        # Subtracting the nearest distance keeps one unit weight even if
        # entities are far apart compared to the requested bandwidth.
        weights = np.exp((selected[:, :1] - selected) / (temperature * z.shape[1]))
        weights /= weights.sum(axis=1, keepdims=True)
        yield slice(start, stop), neighbours, weights


class GraphAggregate(Preprocessor):
    """Append a weighted mean of peer signals or their difference to each row.

    The similarity coordinates are standardized within each historical
    cross-section. The graph is rebuilt on each application, so a future
    change to the universe cannot change existing edges. Each signal can
    be learned alongside its propagated value by an ordinary estimator.
    """

    id = "graph_aggregate"
    stateless = True
    column_wise = False

    def fit(self, X: pd.DataFrame, ctx: FoldContext) -> dict[str, Any]:
        return {}

    def transform(
        self, X: pd.DataFrame, state: dict[str, Any], ctx: FoldContext
    ) -> pd.DataFrame:
        if (
            ctx.dates is None
            or ctx.entities is None
            or len(ctx.dates) != len(X)
            or len(ctx.entities) != len(X)
        ):
            raise ValidationError(
                "graph_aggregate needs a date and entity for each row."
            )
        similarity = list(self.params.get("on") or X.columns.tolist())
        signals = list(self.params.get("signals") or X.columns.tolist())
        for names in (similarity, signals):
            if (
                not names
                or len(set(names)) != len(names)
                or len(names) > 64
                or any(c not in X.columns for c in names)
            ):
                raise ValidationError(
                    "graph_aggregate needs 1 to 64 distinct, available columns in each of on and signals."
                )
        if not X.columns.is_unique:
            raise ValidationError("graph_aggregate requires unique input column names.")
        output = self.params.get("output", "mean")
        columns = [f"{name}__peer_{output}" for name in signals]
        if set(X.columns).intersection(columns):
            raise ValidationError(
                "graph_aggregate output would overwrite an existing column."
            )
        coords = X[similarity].to_numpy(dtype=float)
        values = X[signals].to_numpy(dtype=float)
        if not (np.isfinite(coords).all() and np.isfinite(values).all()):
            raise ValidationError(
                "graph_aggregate needs finite inputs. Impute missing values first."
            )
        if pd.isna(ctx.dates).any() or pd.isna(ctx.entities).any():
            raise ValidationError("Missing graph_aggregate date or entity.")
        dates = np.asarray(ctx.dates)
        entities = np.asarray(ctx.entities, dtype=str)
        order = np.lexsort((entities, dates))
        sorted_dates = dates[order]
        offsets = np.flatnonzero(sorted_dates[1:] != sorted_dates[:-1]) + 1
        result = np.zeros_like(values)
        for rows in np.split(order, offsets):
            n = len(rows)
            if n > _MAX_NAMES:
                raise ValidationError(
                    f"graph_aggregate supports at most {_MAX_NAMES} entities per date."
                )
            if n <= 1:
                # No peers. The zero contribution cannot copy the singleton's signal.
                continue
            if (entities[rows[1:]] == entities[rows[:-1]]).any():
                raise ValidationError(
                    "graph_aggregate received duplicate entities at one date."
                )
            today = coords[rows]
            scale = today.std(axis=0)
            z = (today - today.mean(axis=0)) / np.where(scale > 0, scale, 1.0)
            if not np.isfinite(z).all():
                raise ValidationError(
                    "graph_aggregate similarity coordinates exceeded the numeric range."
                )
            k = min(n - 1, self.params.get("neighbors", 5))
            for sl, neighbours, weights in _neighbours(
                z, k, self.params.get("temperature", 1.0)
            ):
                messages = np.einsum("ij,ijk->ik", weights, values[rows[neighbours]])
                result[rows[sl]] = (
                    messages if output == "mean" else values[rows[sl]] - messages
                )
        return pd.concat(
            [X, pd.DataFrame(result, index=X.index, columns=columns)], axis=1
        )


register_preprocessor(
    PreprocessorDefinition(
        id=GraphAggregate.id,
        description="Rebuild a nearest-neighbor graph by decision date, excluding self. Append weighted peer means or own-minus-peer differences. All columns by default. Singletons get a zero contribution.",
        cls=GraphAggregate,
        schema=EstimatorParamSchema(
            bounds={
                "on": ParamBound("names", note="Columns defining similarity"),
                "signals": ParamBound("names", note="Columns propagated to peers"),
                "neighbors": ParamBound("int", 1, 64),
                "temperature": ParamBound("float", 0.001, 1000.0),
                "output": ParamBound("str", choices=("mean", "difference")),
            }
        ),
        default_params={
            "on": [],
            "signals": [],
            "neighbors": 5,
            "temperature": 1.0,
            "output": "mean",
        },
    )
)
