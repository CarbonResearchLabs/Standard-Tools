"""Classification estimator allowlist — from scikit-learn>=1.3.0.

`solver` is exposed alongside `penalty` and the pair is validated together
(see bounds.LOGISTIC_SCHEMA). Previously `penalty` was exposed on its own,
so `penalty="l1"` reached LogisticRegression's default lbfgs solver — which
does not support it — and failed deep inside sklearn instead of at this
boundary with a message naming the compatible solvers."""

from inspect import signature
from typing import Any

from sklearn.linear_model import LogisticRegression

from .bounds import LOGISTIC_SCHEMA
from .registry import EstimatorCost, register_estimator

# Probe the installed constructor once. The wire format of saved specs
# continues to use C and penalty on every supported scikit-learn version.
_ARGUMENTS = signature(LogisticRegression).parameters
_USES_RATIO = (
    "penalty" not in _ARGUMENTS or _ARGUMENTS["penalty"].default == "deprecated"
)


def build_logistic(
    params: dict[str, Any], jobs: int | None = None
) -> LogisticRegression:
    """Translate regularization only at the scikit-learn boundary."""
    kwargs = dict(params)
    if _USES_RATIO:
        # Since 1.8 the ratio selects L1, L2 or elastic net. Keep an
        # explicit elastic-net ratio. The unpenalized fit uses zero
        # regularization regardless of any C in the stored spec.
        if "penalty" in kwargs:
            penalty = kwargs.pop("penalty")
            if penalty is None:
                kwargs["C"] = float("inf")
                kwargs["l1_ratio"] = 0.0
            elif penalty in ("l1", "l2"):
                kwargs["l1_ratio"] = float(penalty == "l1")
            elif penalty != "elasticnet" or "l1_ratio" not in kwargs:
                raise ValueError(
                    "Invalid logistic penalty or missing elastic-net ratio"
                )
    else:
        if kwargs.get("penalty", "l2") is None:
            kwargs.pop("C", None)
            kwargs.pop("l1_ratio", None)
        # Older releases parallelized one-vs-rest fits. Liblinear always
        # ignored this argument, even on those releases.
        if jobs and "n_jobs" in _ARGUMENTS and kwargs.get("solver") != "liblinear":
            kwargs.setdefault("n_jobs", jobs)

    # The public estimator uses inverse strength. The spline head
    # supplies direct strength, so avoid a reciprocal round trip.
    if "alpha" in _ARGUMENTS and "C" in kwargs:
        kwargs["alpha"] = 1.0 / kwargs.pop("C")
    elif "alpha" not in _ARGUMENTS and "alpha" in kwargs:
        kwargs["C"] = 1.0 / kwargs.pop("alpha")
    return LogisticRegression(**kwargs)


# One default fit on a 15,030-row, 8-feature window, 16 logical cores:
# 0.0065 s. See EstimatorCost.
register_estimator(
    "classification",
    "logistic",
    LogisticRegression,
    LOGISTIC_SCHEMA,
    cost=EstimatorCost("low", "one"),
)
