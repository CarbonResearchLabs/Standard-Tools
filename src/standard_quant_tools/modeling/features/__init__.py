"""Importing this package registers every built-in feature into
FEATURE_REGISTRY as a side effect — the same registration-on-import
pattern the individual technical.py/market.py/risk.py/statistical.py/
factors.py/network.py modules rely on."""

from . import (  # noqa: F401  (registration side effect)
    conditional,
    factors,
    fundamental,
    liquidity,
    market,
    network,
    peers,
    releases,
    risk,
    statistical,
    technical,
    variation,
    volume,
)
from .base import FeatureContext, FeatureDefinition, FeatureScope, TemporalSupport
from .registry import FEATURE_REGISTRY, get_feature, list_features, register_feature

# Capture the shipped implementations after their registration and before
# callers can replace them. An extension may reuse a built-in name without
# promising identical output or being safe to evaluate only once.
_BUILTINS = {name: (feature, feature.fn) for name, feature in FEATURE_REGISTRY.items()}


def _is_builtin_feature(feature: FeatureDefinition) -> bool:
    original = _BUILTINS.get(feature.id)
    return original is not None and original[0] is feature and original[1] is feature.fn


__all__ = [
    "FEATURE_REGISTRY",
    "FeatureContext",
    "FeatureDefinition",
    "FeatureScope",
    "TemporalSupport",
    "get_feature",
    "list_features",
    "register_feature",
]
