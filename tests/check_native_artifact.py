"""CI preflight for the exact native binary selected by this interpreter."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import sysconfig
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "src" / "standard_quant_tools"


def check_artifact(package, binary, location, build, expected_type, digest):
    """Fail explicitly so running Python with optimizations cannot hide an error."""
    if location not in ("source", "wheel"):
        raise ValueError(f"Unknown artifact location {location}")
    expected = (
        SOURCE
        if location == "source"
        else Path(sysconfig.get_path("platlib")) / "standard_quant_tools"
    ).resolve()
    for path in (package, binary):
        if Path(path).resolve().parent != expected:
            raise RuntimeError(
                f"Expected {location} artifact in {expected}, loaded {path}"
            )
    if build.get("build_type") != expected_type:
        raise RuntimeError(f"Expected {expected_type} build of {binary}, found {build}")
    if location == "source" and sys.platform in ("linux", "win32"):
        if not build.get("openmp") or not build.get("openmp_runtime"):
            raise RuntimeError(f"Expected OpenMP on {sys.platform}, found {build}")
    if not digest or build.get("source_digest") != digest:
        raise RuntimeError(f"{binary} was not built from this checkout")


def check_sanitizers(binary, required):
    # Preloading the runtime also works with an uninstrumented extension.
    # Inspect the module's own dynamic dependencies, independent of preload.
    env = dict(os.environ, LC_ALL="C")
    env.pop("LD_PRELOAD", None)
    linked = subprocess.check_output(
        ["readelf", "-d", str(binary)],
        text=True,
        env=env,
    )
    for library in required:
        candidates = (f"[lib{library}.so",)
        if library == "tsan":
            candidates += ("[libclang_rt.tsan-x86_64.so]",)
        if not any(
            "NEEDED" in row and any(name in row for name in candidates)
            for row in linked.splitlines()
        ):
            raise RuntimeError(f"{binary} does not link lib{library}")


def verify(location, expected_type, sanitizers=()):
    import standard_quant_tools as sqt
    from standard_quant_tools import _sqt_core
    from standard_quant_tools._native_build import source_digest
    from standard_quant_tools.agent.runtimes._shared import HAS_CPP

    status = sqt.native_build_status()
    if not status.used or not HAS_CPP:
        raise RuntimeError(f"Native dispatch unavailable ({status.verdict})")
    digest, count = source_digest(str(SOURCE / "_cpp"))
    if not count:
        raise RuntimeError("No native sources found in this checkout")
    binary = _sqt_core.__file__
    build = _sqt_core.__build_info__
    check_artifact(sqt.__file__, binary, location, build, expected_type, digest)
    if sanitizers:
        check_sanitizers(binary, sanitizers)
    print(binary, dict(build))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("location", choices=("wheel", "source"))
    parser.add_argument("build", choices=("Debug", "Release"))
    parser.add_argument("--sanitizers", nargs="+", choices=("asan", "ubsan", "tsan"))
    args = parser.parse_args()
    verify(args.location, args.build, args.sanitizers)
