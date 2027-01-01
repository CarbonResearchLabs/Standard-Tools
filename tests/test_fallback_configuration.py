"""Check native dispatch and the Python fallback in fresh interpreters.

Modules choose their backends at import time. Each probe must honor the
switch and remain importable if the extension is unavailable. This also
exercises code that a native-only function trace can miss.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import textwrap
from functools import lru_cache
from pathlib import Path

import pytest


@lru_cache(maxsize=1)
def native_probes() -> dict[str, str]:
    """Map each native probe to its imported extension alias.

    Scan the checkout even in wheel tests. The child processes import
    exactly those modules from the package under test. Parse only source
    files that mention a probe or the extension.
    """
    root = Path(__file__).resolve().parents[1] / "src" / "standard_quant_tools"
    probes = {}
    for path in sorted(root.rglob("*.py")):
        source = path.read_text(encoding="utf-8-sig")
        if "HAS_CPP" not in source and "_sqt_core" not in source:
            continue
        tree = ast.parse(source, filename=str(path))
        # Ignore function-local diagnostic imports and flags on other objects.
        pending = list(tree.body)
        aliases = set()
        sets_flag = False
        while pending:
            node = pending.pop()
            if isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
            ):
                continue
            if (
                isinstance(node, ast.Name)
                and isinstance(node.ctx, ast.Store)
                and node.id == "HAS_CPP"
            ):
                sets_flag = True
            if isinstance(node, (ast.ImportFrom, ast.Import)):
                for alias in node.names:
                    if alias.name.split(".")[-1] == "_sqt_core":
                        aliases.add(alias.asname or alias.name.split(".")[0])
            pending.extend(ast.iter_child_nodes(node))
        if not aliases and not sets_flag:
            continue
        assert sets_flag and len(aliases) == 1, f"Check native dispatch in {path}"
        parts = path.relative_to(root).with_suffix("").parts
        if parts[-1] == "__init__":
            parts = parts[:-1]
        probes[".".join(parts)] = aliases.pop()
    return probes


def _run(script: str, disable: bool) -> str:
    """Run a snippet in a fresh interpreter, with the switch on or off."""
    env = dict(os.environ)
    env["SQT_RUNS_DIR"] = env.get("SQT_RUNS_DIR", "")
    if disable:
        env["SQT_DISABLE_NATIVE"] = "1"
    else:
        env.pop("SQT_DISABLE_NATIVE", None)
    completed = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    assert completed.returncode == 0, completed.stderr[-2000:]
    return completed.stdout.strip()


_FLAGS = """
    import importlib
    mods = {mods!r}
    on = []
    for name, alias in mods.items():
        module = importlib.import_module("standard_quant_tools." + name)
        flag = module.HAS_CPP
        handle = getattr(module, alias)
        assert flag is (handle is not None), (name, alias, flag)
        if flag:
            on.append(name)
    import json
    print(json.dumps({{"total": len(mods), "still_native": on}}))
"""


class TestTheSwitchReachesEveryModule:
    def test_all_of_them_fall_back_together(self):
        """The environment switch must reach every module-level probe."""
        import json

        got = json.loads(_run(_FLAGS.format(mods=native_probes()), disable=True))
        assert got["total"] == len(native_probes())
        assert not got[
            "still_native"
        ], f"these ignored the switch: {got['still_native']}"

    def test_the_default_is_still_native(self):
        """The switch must be opt-in. If this ever reports the fallback by
        default, every published performance number is wrong."""
        import json

        pytest.importorskip("standard_quant_tools._sqt_core")
        got = json.loads(_run(_FLAGS.format(mods=native_probes()), disable=False))
        assert set(got["still_native"]) == set(native_probes())

    def test_probe_discovery_includes_distinct_handle_names(self):
        """Keep independent checks for narrow, broad and renamed probes."""
        probes = native_probes()
        assert probes["analysis.hurst"] == "_cpp"
        assert probes["agent.runtimes._shared"] == "_cpp_core"
        assert probes["modeling.validation.weights"] == "_cpp_core"


class TestTheFallbackActuallyComputes:
    """Flipping a flag is not the same as the other path working."""

    def test_a_backtest_runs_and_agrees_with_the_native_one(self):
        script = """
            import numpy as np, pandas as pd, json
            from standard_quant_tools.backtest.engine import run_strategy, HAS_CPP
            n = 400
            idx = pd.bdate_range("2022-01-03", periods=n)
            close = 100*np.exp(np.cumsum(np.random.default_rng(0).normal(0,0.01,n)))
            df = pd.DataFrame({"Open":close,"High":close*1.01,"Low":close*0.99,
                               "Close":close,"Volume":1e6}, index=idx)
            sig = pd.Series((np.arange(n) % 7 < 3).astype(float), index=idx)
            out = run_strategy(df, sig)
            print(json.dumps({"has_cpp": HAS_CPP,
                              "sharpe": round(float(out["sharpe_ratio"]), 9),
                              "total": round(float(out["total_return"]), 9)}))
        """
        import json

        fallback = json.loads(_run(script, disable=True))
        native = json.loads(_run(script, disable=False))
        assert fallback["has_cpp"] is False
        assert native["has_cpp"] is True
        assert fallback["sharpe"] == pytest.approx(native["sharpe"], rel=1e-9)
        assert fallback["total"] == pytest.approx(native["total"], rel=1e-9)

    def test_the_uniqueness_weights_agree(self):
        """The kernel whose row-count guard was removed. Both paths must
        still produce the same weights at a size that used to be gated."""
        script = """
            import numpy as np, pandas as pd, json
            from standard_quant_tools.modeling.validation import weights as w
            days = pd.date_range("2015-01-01", periods=60, freq="B")
            dates = np.repeat(days.to_numpy("datetime64[ns]"), 20)
            ents = np.tile(np.array([f"T{i:02d}" for i in range(20)], dtype=object), 60)
            out = w.label_uniqueness_weights(dates, dates + np.timedelta64(5,"D"), ents)
            print(json.dumps({"has_cpp": w.HAS_CPP,
                              "checksum": round(float(out.sum()), 9),
                              "n": int(out.size)}))
        """
        import json

        fallback = json.loads(_run(script, disable=True))
        native = json.loads(_run(script, disable=False))
        assert fallback["has_cpp"] is False and native["has_cpp"] is True
        assert fallback["n"] == native["n"]
        assert fallback["checksum"] == pytest.approx(native["checksum"], rel=1e-9)

    def test_an_option_chain_solves_the_same_on_both_paths(self):
        """The chain kernels are held to the scalar option functions result
        for result; the switch must reach them and the fallback must give
        the same volatilities and iteration counts."""
        script = """
            import json, numpy as np
            from standard_quant_tools.analysis import options_batch as ob
            k = np.linspace(80.0, 120.0, 41)
            fair = ob.black_scholes_greeks_batch(100.0, k, 0.5, 0.3, 0.02)["price"]
            out = ob.implied_volatility_batch(fair, 100.0, k, 0.5, 0.02)
            print(json.dumps({"path": out["path"],
                              "vols": out["implied_volatility"].tolist(),
                              "iterations": out["iterations"].tolist()}))
        """
        import json

        fallback = json.loads(_run(script, disable=True))
        native = json.loads(_run(script, disable=False))
        assert fallback["path"] == "python"
        try:
            from standard_quant_tools import _sqt_core  # noqa: F401
        except ImportError:
            pass
        else:
            assert native["path"] == "C++"
        assert fallback["iterations"] == native["iterations"]
        assert fallback["vols"] == pytest.approx(native["vols"], rel=1e-12)

    def test_the_cusum_null_is_the_same_bits_on_both_paths(self):
        """The CUSUM scan of the AR(1) null is held to the numpy loop bit
        for bit, so the two paths are compared on the bytes of the peaks,
        not to a tolerance. See the CHANGELOG entry of 2026-10-01."""
        script = """
            import hashlib, json
            from standard_quant_tools.analysis import liquidity_events as le
            peaks = le._ar1_null_peaks(0.45, 400, 120, 0.5, 200, 0)
            print(json.dumps({"has_cpp": le.HAS_CPP,
                              "sha256": hashlib.sha256(peaks.tobytes()).hexdigest()}))
        """
        import json

        fallback = json.loads(_run(script, disable=True))
        native = json.loads(_run(script, disable=False))
        assert fallback["has_cpp"] is False
        assert fallback["sha256"] == native["sha256"]

    def test_hierarchical_risk_parity_is_the_same_bits_on_both_paths(self):
        """HRP's correlation matrix comes from a kernel holding pandas'
        `frame.corr()` arithmetic, and the single-linkage tree breaks ties
        on its last bits, so the two paths are compared on the bytes of the
        correlation and the weights. See the CHANGELOG entry of 2026-10-02."""
        script = """
            import hashlib, json
            import numpy as np, pandas as pd
            from standard_quant_tools.portfolio import construction as c
            rng = np.random.default_rng(11)
            frame = pd.DataFrame(rng.normal(0, 0.01, (500, 40)),
                                 columns=[f"A{i:02d}" for i in range(40)])
            corr = c._correlation_matrix(frame)
            out = c.hierarchical_risk_parity(frame)
            weights = np.array([out["weights"][k] for k in sorted(out["weights"])])
            print(json.dumps({"has_cpp": c.HAS_CPP,
                              "corr": hashlib.sha256(corr.tobytes()).hexdigest(),
                              "pandas": hashlib.sha256(
                                  frame.corr().to_numpy().tobytes()).hexdigest(),
                              "weights": hashlib.sha256(weights.tobytes()).hexdigest(),
                              "order": out["cluster_order"]}))
        """
        import json

        fallback = json.loads(_run(script, disable=True))
        native = json.loads(_run(script, disable=False))
        assert fallback["has_cpp"] is False
        assert native["corr"] == native["pandas"]
        assert fallback["corr"] == native["corr"]
        assert fallback["weights"] == native["weights"]
        assert fallback["order"] == native["order"]


class TestTheSwitchIsReadableFromCode:
    def test_the_helper_reports_it(self):
        """
        Asked in BOTH directions from a fresh interpreter, which is the rule
        this module's docstring states and which this test was the one place
        to break.

        It read the ambient environment and asserted `native_disabled() is
        False` whatever configuration was actually being exercised. So a
        whole-suite run under `SQT_DISABLE_NATIVE=1` -- the one
        configuration this file exists to make runnable -- failed here and
        nowhere else, reporting a defect in the switch when the switch was
        working exactly as designed. A test that cannot survive its own
        subject matter is worse than no test: it costs a real failure the
        attention it needs.
        """
        script = """
            import standard_quant_tools as sqt
            print(sqt.native_disabled(), sqt.DISABLE_NATIVE_ENV)
        """
        assert _run(script, disable=False) == "False SQT_DISABLE_NATIVE"
        assert _run(script, disable=True) == "True SQT_DISABLE_NATIVE"

    def test_only_explicit_truthy_values_count(self):
        """An empty or unset variable must not disable anything, or a stray
        export in a shell profile silently halves the package's speed."""
        script = """
            import standard_quant_tools as sqt
            print(sqt.native_disabled())
        """
        env_cases = {"": "False", "0": "False", "no": "False", "1": "True"}
        for value, expected in env_cases.items():
            env = dict(os.environ)
            env["SQT_DISABLE_NATIVE"] = value
            done = subprocess.run(
                [sys.executable, "-c", textwrap.dedent(script)],
                capture_output=True,
                text=True,
                env=env,
                timeout=120,
            )
            assert done.returncode == 0, done.stderr[-1500:]
            assert done.stdout.strip() == expected, f"{value!r} -> {done.stdout!r}"


def test_modeling_and_signals_work_without_numba_or_native():
    # Exercise both bare and configured decorators in a fresh interpreter.
    assert (
        _run(
            """
        import sys
        sys.modules["numba"] = None
        import numpy as np
        from standard_quant_tools._jit import HAS_NUMBA
        from standard_quant_tools.analysis.hmm import fit_gaussian_hmm
        from standard_quant_tools.backtest.strategies import _donchian_positions
        from standard_quant_tools.modeling.features.network import _prim_degrees
        assert not HAS_NUMBA
        x = np.random.default_rng(73).normal(size=200)
        fit = fit_gaussian_hmm(x, max_iter=3)
        np.testing.assert_allclose(fit["transition"].sum(axis=1), 1)
        np.testing.assert_array_equal(
            _prim_degrees(np.array([[0., 0.], [0., 0.]])), [1., 1.])
        np.testing.assert_array_equal(
            _donchian_positions(np.array([1., 2., 3.]), np.full(3, 2.), np.ones(3)),
            [0., 1., 1.])
        print('ok')
        """,
            disable=True,
        )
        == "ok"
    )


def test_only_missing_cache_locator_retries_without_disk_cache(monkeypatch):
    from standard_quant_tools import _jit

    calls = []

    def compiler(*, cache):
        calls.append(cache)
        if cache:
            raise RuntimeError("no locator available for file")
        return lambda fn: fn

    monkeypatch.setattr(_jit, "HAS_NUMBA", True)
    monkeypatch.setattr(_jit, "_njit", compiler)
    assert _jit.njit(lambda x: x + 1)(1) == 2
    assert calls == [True, False]

    def broken(*, cache):
        raise RuntimeError("broken compiler")

    monkeypatch.setattr(_jit, "_njit", broken)
    with pytest.raises(RuntimeError, match="broken compiler"):
        _jit.njit(lambda x: x)
