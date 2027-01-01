"""Compatibility imports for the shared dataset readers."""

from ..dataset.records import (
    is_external,
    read_dataset_meta,
    recorded_features,
    verified_dataset_spec,
)

__all__ = [
    "is_external",
    "read_dataset_meta",
    "recorded_features",
    "verified_dataset_spec",
]
