"""Importing this package registers every allowlisted estimator into
ESTIMATOR_REGISTRY as a side effect."""

from . import (  # noqa: F401  (registration side effect)
    boosting,
    classification,
    hazard,
    neural,
    objectives,
    online,
    regression,
    splines,
    stacking,
    survival,
    temporal,
    trees,
)
from .registry import (
    ESTIMATOR_REGISTRY,
    get_estimator_class,
    register_estimator,
    validate_params,
)

# The joint learners import the estimator registry above.
# isort: split
from .. import advanced_models as _advanced_models  # noqa: F401

__all__ = [
    "ESTIMATOR_REGISTRY",
    "get_estimator_class",
    "register_estimator",
    "validate_params",
]
