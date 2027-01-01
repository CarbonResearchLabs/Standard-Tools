"""Stage a separate C++ function profiling build. Never edit production sources.

Requires tree-sitter and tree-sitter-cpp for the staging command only.
See tests/bench/README.md for configure, build, replay and collection.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = Path("src/standard_quant_tools")
SUFFIXES = {".cpp", ".hpp", ".cc", ".h", ".inl", ".c", ".cxx"}


def parse_file(parser, relative, source, rows):
    """Mask only known annotation macros, keeping byte offsets intact."""
    code = source
    if relative != "include/sqt/platform.hpp":
        code = re.sub(
            rb"\bSQT_(?:RESTRICT|NOINLINE|FORCEINLINE|INLINE_ALWAYS|SCALAR_LOOP)\b",
            lambda m: b" " * len(m[0]),
            code,
        )
    if relative == "src/options.cpp":
        # The parser sees empty branches after the annotation is masked.
        code = re.sub(
            rb"(?m)^#(?:define|if|else|elif|endif)[^\n]*",
            lambda m: b" " * len(m[0]),
            code,
        )
    # tree-sitter-cpp expects a name for an enum with a fixed base.
    code = code.replace(b"enum : int {", b"enum X     {")
    tree = parser.parse(code)
    if tree.root_node.has_error:
        raise ValueError(f"Unexpected syntax in {relative}. Review annotation macros.")
    edits = []

    def visit(node):
        if node.type == "function_definition":
            declarator = node.child_by_field_name("declarator")
            body = node.child_by_field_name("body")
            name = declarator.text.decode().split("(")[0].split("::")[-1].strip()
            row = {
                "file": relative,
                "line": node.start_point.row + 1,
                "name": name.lstrip("*& "),
                "kind": "body",
            }
            if not body or body.type != "compound_statement":
                row["kind"] = "deleted" if b"delete" in node.text else "defaulted"
            elif re.search(
                rb"\bconstexpr\b", source[node.start_byte : body.start_byte]
            ):
                row["kind"] = "constexpr"
            else:
                edits.append((body.start_byte + 1, len(rows)))
            rows.append(row)
        for child in node.named_children:
            visit(child)

    visit(tree.root_node)
    for offset, index in reversed(edits):
        marker = f" ::sqt_profile::Frame sqt_timer_{index}({index}); ".encode()
        source = source[:offset] + marker + source[offset:]
    if edits:
        # Keep fp_contract.hpp first in translation units.
        include = b'#include "sqt/profile_detail.hpp"\n'
        first = re.search(rb'(?m)^#include "sqt/fp_contract.hpp".*\n', source)
        at = first.end() if first else 0
        source = source[:at] + include + source[at:]
    return source


def stage(folder):
    import tree_sitter_cpp
    from tree_sitter import Language, Parser

    parser = Parser(Language(tree_sitter_cpp.language()))
    folder.mkdir(parents=True, exist_ok=False)
    for name in ("CMakeLists.txt", "CMakePresets.json", "pyproject.toml"):
        shutil.copyfile(ROOT / name, folder / name)
    for name in (PACKAGE, Path("tests/cpp")):
        shutil.copytree(
            ROOT / name,
            folder / name,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyd", "*.so", "*.dll"),
        )
    tree = folder / PACKAGE / "_cpp"
    rows = []
    for file in sorted(tree.rglob("*")):
        if file.suffix in SUFFIXES:
            result = parse_file(
                parser, file.relative_to(tree).as_posix(), file.read_bytes(), rows
            )
            file.write_bytes(result)
    header = Path(__file__).with_name("native_profile.hpp").read_bytes()
    (tree / "include/sqt/profile_detail.hpp").write_bytes(
        header.replace(b"SQT_PROFILE_COUNT", str(len(rows)).encode())
    )
    (folder / "inventory.json").write_text(json.dumps(rows), encoding="utf8")
    (folder / "counts").mkdir()
    print(
        len(rows),
        "definitions,",
        sum(r["kind"] == "body" for r in rows),
        "instrumented bodies",
    )


def collect(folder):
    rows = json.loads((folder / "inventory.json").read_text(encoding="utf8"))
    for row in rows:
        row.update(calls=0, inclusive_ns=0, local_ns=0)
    for path in sorted((folder / "counts").glob("*.csv")):
        with path.open(encoding="ascii", newline="") as stream:
            for values in csv.reader(stream):
                index, calls, total, local = map(int, values)
                if not (0 <= index < len(rows) and calls > 0 and 0 <= local <= total):
                    raise ValueError(f"Invalid counters in {path}")
                row = rows[index]
                if row["kind"] != "body":
                    raise ValueError("Counters do not match inventory")
                row["calls"] += calls
                row["inclusive_ns"] += total
                row["local_ns"] += local
    timed = sum(bool(row["calls"]) for row in rows)
    if not timed:
        raise ValueError("No timings. Set SQT_PROFILE_DIR before running the tests.")
    (folder / "profile.json").write_text(json.dumps(rows), encoding="utf8")
    print(timed, "timed definitions")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=["stage", "collect"])
    cli.add_argument("directory", type=Path)
    opts = cli.parse_args()
    (stage if opts.command == "stage" else collect)(opts.directory)
