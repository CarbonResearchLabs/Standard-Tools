"""Release the shared LLVM runtime after the last in-place ABI switches away."""

import runpy
import sys
from pathlib import Path


def prune(extension: Path) -> None:
    runtime = extension.with_name("libomp.dll")
    if not runtime.is_file() or runtime.is_symlink():
        return
    # Read import tables without loading foreign Python ABIs. This file
    # runs at build time, before the package can be imported.
    native = Path(__file__).resolve().parents[2] / "_native_build.py"
    imports = runpy.run_path(str(native))["pe_imports"]
    for binary in extension.parent.glob("_sqt_core*.pyd"):
        try:
            if runtime.name in imports(str(binary)):
                return
        except (OSError, ValueError):
            # An unreadable sibling could still need the runtime.
            return
    runtime.unlink(missing_ok=True)


if __name__ == "__main__":
    prune(Path(sys.argv[1]))
