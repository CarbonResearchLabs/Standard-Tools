"""
The audited output's three hashes, its JSON-safe copy and the null scan of a
result model take shortcuts for plain floats. The audit trail must not
change: every hash, every sanitized payload and every scanned path must be
what the walks without the shortcuts give, on payloads of every shape.
"""

import datetime as dt
import json
import math
import numbers
from pathlib import Path

import numpy as np
import pytest

from standard_quant_tools._jsonsafe import sanitize_for_json
from standard_quant_tools.agent.runtimes import _json_safe
from standard_quant_tools.audit import dispatch as audit_dispatch
from standard_quant_tools.audit.hashing import hash_payload, round_floats
from standard_quant_tools.audit.replay import _VOLATILE_ID_RE, normalize_identifiers

# ── the walks as they were, element by element ──────────────────────────────


def _sanitize_reference(obj):
    if isinstance(obj, dict):
        return {k: _sanitize_reference(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_sanitize_reference(v) for v in obj]
    if hasattr(obj, "tolist") and callable(obj.tolist):
        return _sanitize_reference(obj.tolist())
    if isinstance(obj, numbers.Real) and not isinstance(obj, bool):
        return obj if math.isfinite(float(obj)) else None
    return obj


def _round_reference(obj, digits=12):
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            return obj
        if obj == 0.0:
            return 0.0
        return float(format(obj, f".{digits - 1}e"))
    if isinstance(obj, dict):
        return {key: _round_reference(value, digits) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round_reference(value, digits) for value in obj]
    tolist = getattr(obj, "tolist", None)
    if callable(tolist):
        return _round_reference(tolist(), digits)
    return obj


def _normalize_reference(obj):
    if isinstance(obj, str):
        return _VOLATILE_ID_RE.sub("<run_id>", obj)
    if isinstance(obj, dict):
        return {k: _normalize_reference(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_normalize_reference(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_normalize_reference(v) for v in obj)
    return obj


def _hashes_reference(output):
    return (
        hash_payload(output),
        hash_payload(_normalize_reference(output)),
        hash_payload(_round_reference(_normalize_reference(output))),
    )


def _scan_reference(value, path, out):
    kind = _json_safe._kind(value)
    if kind is not None:
        out[path] = kind
    elif isinstance(value, _json_safe.BaseModel):
        return
    elif isinstance(value, dict):
        for key, item in value.items():
            _scan_reference(item, path + (_json_safe._Key(key),), out)
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _scan_reference(item, path + (index,), out)
    elif hasattr(value, "tolist") and not isinstance(value, (str, bytes)):
        try:
            _scan_reference(value.tolist(), path, out)
        except Exception:  # noqa: BLE001
            return


# ── payloads ────────────────────────────────────────────────────────────────


def _payloads():
    rng = np.random.default_rng(5)
    curve = rng.normal(0, 1, 500).tolist()
    curve[7] = float("nan")
    curve[9] = float("inf")
    curve[11] = -0.0
    curve[13] = 0.0
    curve[15] = 1e-300
    curve[17] = -1.7976931348623157e308
    matrix = {
        f"A{i}": {f"A{j}": float(v) for j, v in enumerate(row)}
        for i, row in enumerate(rng.normal(0, 1e-4, (20, 20)))
    }
    matrix["A3"]["A4"] = float("-inf")
    return {
        "covariance": {"assets": list(matrix), "matrix": matrix, "n": 20},
        "curve": {"equity_curve": curve, "sharpe": 1.25, "sortino": float("nan")},
        "rows": [list(r) for r in rng.normal(size=(30, 4)).tolist()],
        "tuples": {"pair": (1.5, float("nan")), "mixed": (1, 2.0, "x")},
        "ids": {
            "dataset_id": "ds_0123456789ab",
            "path": "runs/mdl_abcdef012345/model.pkl",
            "values": [0.5, 0.25],
            "nested": [{"id": "mdl_abcdef012345", "x": 1.0}],
        },
        "id in a key": {"ds_0123456789ab": [1.0, 2.0]},
        "numpy": {
            "array": np.array([1.0, np.nan, 3.0]),
            "scalar": np.float64(2.5),
            "f32": np.float32(np.nan),
            "ints": np.arange(3),
            "matrix": np.eye(2),
        },
        "subclasses": {"flt": np.float64(1.0), "bool": True, "items": [np.float64(1)]},
        "edges": {
            "empty_list": [],
            "empty_dict": {},
            "big_int": 10**30,
            "none": None,
            "bools": [True, False],
            "ints": [1, 2, 3],
            "mixed": [1.0, 2, None, "a", 3.5],
            "float_then_int": [1.0, 2.0, 3],
            "set": {1.5, 2.5},
            "date": dt.date(2024, 1, 2),
            "path": Path("a/b"),
            "bytes": b"\x00\x01",
        },
        "nan only": [float("nan"), float("nan")],
        "deep": {"a": {"b": {"c": [{"d": [0.1, 0.2, float("nan")]}]}}},
    }


@pytest.mark.parametrize("name", sorted(_payloads()))
def test_three_hashes_equal_the_element_walks(name):
    output = _payloads()[name]
    assert audit_dispatch._output_hashes(output) == _hashes_reference(output)


def test_no_output_has_no_hashes():
    assert audit_dispatch._output_hashes(None) == (None, None, None)


@pytest.mark.parametrize("name", sorted(_payloads()))
def test_round_and_normalize_equal_the_element_walks(name):
    output = _payloads()[name]
    assert json.dumps(round_floats(output), default=str) == json.dumps(
        _round_reference(output), default=str
    )
    assert json.dumps(normalize_identifiers(output), default=str) == json.dumps(
        _normalize_reference(output), default=str
    )
    assert json.dumps(round_floats(output, 4), default=str) == json.dumps(
        _round_reference(output, 4), default=str
    )


@pytest.mark.parametrize("name", sorted(_payloads()))
def test_sanitized_output_equals_the_element_walk(name):
    output = _payloads()[name]
    got, want = sanitize_for_json(output), _sanitize_reference(output)
    assert json.dumps(got, sort_keys=True, default=str) == json.dumps(
        want, sort_keys=True, default=str
    )
    assert hash_payload(got) == hash_payload(want)


def test_sanitized_floats_are_copies_not_the_input():
    values = [1.0, float("nan")]
    out = sanitize_for_json(values)
    assert out == [1.0, None] and out is not values
    row = {"a": 1.0}
    assert sanitize_for_json(row) is not row


def test_large_json_integers_round_trip_without_float_conversion():
    import json

    # The old numeric walk overflowed on integers beyond the float range.
    # Preserve exact integers in the audit output, as in the public dispatcher.
    integer = 10**400
    with pytest.raises(OverflowError):
        _sanitize_reference(integer)
    payload = {"values": [integer, -integer]}
    assert (
        json.loads(json.dumps(sanitize_for_json(payload), allow_nan=False)) == payload
    )


@pytest.mark.parametrize("name", sorted(_payloads()))
def test_null_scan_equals_the_element_walk(name):
    output = _payloads()[name]
    got, want = {}, {}
    _json_safe._scan(output, ("root",), got)
    _scan_reference(output, ("root",), want)
    assert list(got.items()) == list(want.items())
    assert [tuple(type(p) for p in path) for path in got] == [
        tuple(type(p) for p in path) for path in want
    ]
