"""Optional Numba acceleration for numerical kernels.

Both decorator forms keep an executable Python implementation. Allow
cache-less JIT when a frozen or read-only install has no cache locator.
Never retry a kernel after it has started executing.
"""

from __future__ import annotations

try:
    from numba import config as _config
    from numba import njit as _njit
except ImportError:
    _njit = None
    HAS_NUMBA = False
else:
    HAS_NUMBA = not _config.DISABLE_JIT


def njit(func=None, *, cache=True):
    """Use the disk cache across processes when Numba supports the source."""

    def decorate(fn):
        if not HAS_NUMBA:
            return fn
        try:
            return _njit(cache=cache)(fn)
        except RuntimeError as exc:
            if not cache or "no locator available" not in str(exc):
                raise
            return _njit(cache=False)(fn)

    return decorate if func is None else decorate(func)
