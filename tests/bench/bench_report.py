"""Build public CSV tables from successful benchmark reports.

Run as python -m tests.bench.bench_report. Paths in the output are
package-relative. Never copy vendor data, run directories or diagnostics.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import median

from .bench_functions import inventory
from .bench_native_entries import check_parity


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def quantile(hist, percent):
    """Nearest rank on the lower edges of non-empty timing buckets."""
    rank = (sum(hist.values()) * percent + 99) // 100
    for lower, count in sorted(hist.items()):
        rank -= count
        if rank <= 0:
            return lower / 1000
    return None


def _key(row):
    return row["file"], row["name"], row["digest"]


def location(row):
    return {key: row[key] for key in ("file", "line", "name")}


def python_table(defs, profiles, jit):
    """Drop superseded implementations while allowing line-number drift."""
    counts = Counter(map(_key, defs))

    def ident(row):
        key = _key(row)
        return (*key, row["line"] if counts[key] > 1 else None)

    live = {ident(row): row for row in defs}
    totals = {k: Counter() for k in live}
    bins = {k: Counter() for k in live}
    seen = set()
    for report in profiles:
        if report["format"] != 1 or report["pytest_exit"] or report["unmatched_exits"]:
            raise ValueError("Unsuccessful or incomplete Python profile")
        for row in report["rows"]:
            k = ident(row)
            if k not in live:
                continue
            seen.add(k)
            if not (
                0 <= row["local_ns"] <= row["inclusive_ns"]
                and row["segments"] == sum(n for _, n in row["bins"])
            ):
                raise ValueError(f"Invalid timings for {k}")
            for field in (
                "starts",
                "segments",
                "exceptions",
                "inclusive_ns",
                "local_ns",
            ):
                totals[k][field] += row[field]
            bins[k].update(dict(row["bins"]))
    if len(seen) != len(live):
        raise ValueError(
            "Missing current Python definitions. Reprofile the changed code."
        )
    compiled = {(r["file"], r["name"]) for r in jit}
    for k, r in live.items():
        sums = totals[k]
        hist = bins[k]
        status = (
            "timed"
            if sums["segments"]
            else (
                "jit"
                if (r["file"], r["name"]) in compiled
                else "stub" if r["stub"] else "unsampled"
            )
        )
        yield {
            **location(r),
            "status": status,
            "starts": sums["starts"],
            "segments": sums["segments"],
            "unwinds": sums["exceptions"],
            "inclusive_ms": sums["inclusive_ns"] / 1e6 if hist else None,
            "local_ms": sums["local_ns"] / 1e6 if hist else None,
            "median_segment_us": quantile(hist, 50),
            "p95_segment_us": quantile(hist, 95),
        }


def cpp_table(rows):
    for r in rows:
        n = r["calls"]
        if n < 0 or not 0 <= r["local_ns"] <= r["inclusive_ns"]:
            raise ValueError("Invalid native counters")
        yield {
            **location(r),
            "status": (
                "timed" if n else "unsampled" if r["kind"] == "body" else r["kind"]
            ),
            "calls": n,
            "inclusive_ms": r["inclusive_ns"] / 1e6 if n else None,
            "local_ms": r["local_ns"] / 1e6 if n else None,
            "mean_inclusive_ns": round(r["inclusive_ns"] / n, 3) if n else None,
            "mean_local_ns": round(r["local_ns"] / n, 3) if n else None,
        }


def tool_table(report):
    meta = report["metadata"]
    if meta.get("smoke"):
        raise ValueError("A smoke run cannot provide benchmark timings")
    seen = set()
    for row in report["rows"]:
        key = row["runtime"], row["tool"]
        if (
            key in seen
            or row["status"] not in ("ok", "expected_refusal")
            or len(row["samples_ms"]) != meta["trials"]
            or not row["samples_ms"]
        ):
            raise ValueError(f"Missing, duplicated or unsuccessful timings for {key}")
        seen.add(key)
        yield {
            **{k: row[k] for k in ("runtime", "tool", "status", "refusal_type")},
            "trials": meta["trials"],
            **{
                k: round(row[k], 6) for k in ("min_ms", "median_ms", "mad_ms", "max_ms")
            },
        }


def ratio(a, b):
    return round(a / b, 4) if b else None


def jit_table(report):
    for row in report["rows"]:
        if any(
            len(row[mode + "_samples_ns"]) != report["rounds"]
            for mode in ("compiled", "python")
        ):
            raise ValueError(f"Incomplete JIT samples for {row['name']}")
        if not row["parity"] or not row["checked"]:
            raise ValueError(f"Unverified JIT output for {row['name']}")
        yield {
            **location(row),
            "length": row["size"],
            "rounds": report["rounds"],
            "python_us": row["python_ns"] / 1000,
            "compiled_us": row["compiled_ns"] / 1000,
            "speedup": ratio(row["python_ns"], row["compiled_ns"]),
            "checked": "|".join(row["checked"]),
        }


def stats(values, label):
    center = median(values)
    return {
        label + "_median_us": center / 1000,
        label + "_mad_us": median(abs(x - center) for x in values) / 1000,
    }


def native_tables(one, four):
    check_parity(four, one)
    entries = []
    cases = []
    for name, entry in one["entries"].items():
        other = four["entries"][name]

        def summary(a, b):
            if len(a) != one["rounds"] or len(b) != four["rounds"]:
                raise ValueError(f"Incomplete native samples for {name}")
            return {
                **stats(a, "one"),
                **stats(b, "four"),
                "speedup": ratio(median(a), median(b)),
            }

        entries.append(
            {
                "entry": name,
                "cases": len(entry["cases"]),
                **summary(entry["round_ns"], other["round_ns"]),
            }
        )
        for a, b in zip(entry["cases"], other["cases"]):
            shapes = [
                str(v["dtype"]) + ":" + "x".join(map(str, v["shape"]))
                for v in [*a["args"], *a["kwargs"].values()]
                if isinstance(v, dict) and "shape" in v
            ]
            cases.append(
                {
                    "entry": name,
                    "case": a["id"],
                    "arrays": " | ".join(shapes),
                    **summary(a["runs_ns"], b["runs_ns"]),
                }
            )
    return entries, cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tools", "jit", "cpp", "one", "four", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--profiles", nargs="+", type=Path, required=True)
    args = parser.parse_args()
    if len({p.resolve() for p in args.profiles}) != len(args.profiles):
        parser.error("Duplicate profile path")
    one, four = read(args.one), read(args.four)
    if (
        one["environment"]["SQT_NUM_THREADS"],
        four["environment"]["SQT_NUM_THREADS"],
    ) != ("1", "4"):
        parser.error("Expected SQT_NUM_THREADS=1 and 4 respectively")
    entries, cases = native_tables(one, four)
    jit = list(jit_table(read(args.jit)))
    tables = {
        "python": list(
            python_table(list(inventory().values()), map(read, args.profiles), jit)
        ),
        "cpp": list(cpp_table(read(args.cpp))),
        "tools": list(tool_table(read(args.tools))),
        "jit": jit,
        "bindings": entries,
        "native": cases,
    }
    # Single-tool runs are useful during development. Publishing the full
    # report requires a row for every entry in the current registries.
    from standard_quant_tools.agent.runtimes import all_runtimes

    from .bench_jit import inventory as jit_inventory

    expected = {
        (name, t)
        for name, runtime in all_runtimes().items()
        for t in runtime.dispatch_table
    }
    if expected != {(r["runtime"], r["tool"]) for r in tables["tools"]}:
        parser.error("Tool timings differ from the registered surface")
    if Counter((r["file"], r["name"]) for r in jit) != Counter(
        (d["file"], d["name"]) for _, d in jit_inventory()
    ):
        parser.error("JIT timings differ from the source inventory")
    if not all(tables.values()):
        parser.error("Empty benchmark table")
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        with (args.out / (name + ".csv")).open(
            "w", encoding="utf-8", newline=""
        ) as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(rows[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)
        print(name, len(rows), dict(Counter(r.get("status", "timed") for r in rows)))


if __name__ == "__main__":
    main()
