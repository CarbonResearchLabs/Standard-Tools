"""Exercise the public API and CLI using only the installed distribution."""

import argparse
import subprocess
import sys
import sysconfig
from importlib.metadata import distribution
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("portable", "native"))
    args = parser.parse_args()

    import pandas as pd

    import standard_quant_tools as sqt
    from standard_quant_tools.agent.runtimes import all_runtimes
    from standard_quant_tools.indicators import sma

    package = distribution("standard-quant-tools")
    if sqt.__version__ != package.version:
        raise RuntimeError("Version differs from installed metadata")
    if (
        Path(sqt.__file__).resolve()
        != Path(package.locate_file("standard_quant_tools/__init__.py")).resolve()
    ):
        raise RuntimeError("Imported a different copy of the package")
    close = pd.Series([100.0, 102.0, 101.0, 105.0, 106.0])
    pd.testing.assert_series_equal(
        sma(close, period=3), close.rolling(3).mean(), check_names=False
    )
    runtimes = all_runtimes()
    tools = [name for runtime in runtimes.values() for name in runtime.dispatch_table]
    if not tools or len(set(tools)) != len(tools):
        raise RuntimeError("Missing or duplicated tool registrations")
    status = sqt.native_build_status()
    if status.used != (args.backend == "native"):
        raise RuntimeError(f"Unexpected native dispatch: {status}")
    if status.used:
        from standard_quant_tools import _sqt_core

        facts = _sqt_core.__build_info__
        if facts["build_type"] != "Release" or status.verdict != "match":
            raise RuntimeError(f"Unexpected build: {facts}")
        if sys.platform == "win32" and float(facts["openmp"]) < 5.1:
            raise RuntimeError("Windows wheels require LLVM OpenMP 5.1 or newer")
        print(facts)
    cli = Path(sysconfig.get_path("scripts")) / (
        "sqt.exe" if sys.platform == "win32" else "sqt"
    )
    subprocess.run([str(cli), "--help"], check=True, stdout=subprocess.DEVNULL)
    print(package.version, status, len(runtimes), "runtimes,", len(tools), "tools")


if __name__ == "__main__":
    main()
