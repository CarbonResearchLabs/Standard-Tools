"""Process-local CPU availability for automatic worker budgets."""

from __future__ import annotations

import os
import sys


def _affinity_count() -> int | None:
    """Read current CPU eligibility. A zero mask supplies no usable count."""
    if sys.platform != "win32":
        affinity = getattr(os, "sched_getaffinity", None)
        return len(affinity(0)) if affinity is not None else None

    # Windows Python versions without process_cpu_count expose only the
    # system total. Both affinity masks are pointer-sized, even on Win64
    # where unsigned long still holds only 32 bits.
    import ctypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.argtypes = []
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    get_mask = kernel.GetProcessAffinityMask
    mask_pointer = ctypes.POINTER(ctypes.c_size_t)
    get_mask.argtypes = [ctypes.c_void_p, mask_pointer, mask_pointer]
    get_mask.restype = ctypes.c_int
    process_mask = ctypes.c_size_t()
    system_mask = ctypes.c_size_t()
    if get_mask(
        kernel.GetCurrentProcess(),
        ctypes.byref(process_mask),
        ctypes.byref(system_mask),
    ):
        return process_mask.value.bit_count() or None
    return None


def available_cpus() -> int:
    """Read the current limit each time. Callers can change affinity between runs."""
    process_count = getattr(os, "process_cpu_count", None)
    try:
        count = process_count() if process_count is not None else None
    except (OSError, NotImplementedError):
        count = None
    try:
        allowed = _affinity_count()
    except (AttributeError, ImportError, OSError, NotImplementedError):
        allowed = None
    if allowed:
        # Respect a smaller interpreter override as well as the OS limit.
        return min(allowed, count) if count and count > 0 else allowed
    if not count or count < 1:
        try:
            count = os.cpu_count()
        except (OSError, NotImplementedError):
            count = None
    return max(1, count or 1)
