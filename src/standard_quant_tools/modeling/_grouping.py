"""Stable, positional row groups for already factorized model panels."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np


def grouped_order(codes: np.ndarray) -> tuple[np.ndarray | None, np.ndarray]:
    """Return permutation and group boundaries. None means already grouped.

    Equal codes retain their input order. With first-seen factorization
    the groups themselves retain the order of their first observations.
    """
    order = None
    if np.any(codes[1:] < codes[:-1]):
        order = np.argsort(codes, kind="stable")
        codes = codes[order]
    breaks = np.flatnonzero(codes[1:] != codes[:-1]) + 1
    return order, np.r_[0, breaks, codes.size]


def grouped_rows(codes: np.ndarray) -> Iterator[np.ndarray]:
    """Yield row indices without rescanning the entire panel per group."""
    if not codes.size:
        return
    order, bounds = grouped_order(codes)
    if order is None:
        order = np.arange(codes.size)
    for start, stop in zip(bounds[:-1], bounds[1:]):
        yield order[start:stop]
