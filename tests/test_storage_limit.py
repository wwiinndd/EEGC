"""Storage limit: disk-derived recommended cap + robust numeric validation (R38/t17).

Root cause of the reported ">2 crashes" class of bug: the settings path accepted
``Infinity`` / ``NaN`` / huge numbers, persisted them, and later
``int(limit_gb * GB)`` raised ``OverflowError``/``ValueError`` outside the
``AsaError`` handlers (e.g. in the build/preprocess gate).  ``StorageManager`` now
validates/coerces limits, never crashes on bad config, and reports disk facts.
"""
from __future__ import annotations

import math
import sys
import tempfile
from collections import namedtuple
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from asa.core.errors import AsaError  # noqa: E402
from asa.core.storage import (  # noqa: E402
    FALLBACK_LIMIT_GB, GB, RECOMMENDED_FRACTION, StorageManager,
)

DiskUsage = namedtuple("DiskUsage", "total used free")


def _fake_disk(total_gb: float = 100.0, free_gb: float = 50.0):
    def _fn(_path):
        return DiskUsage(int(total_gb * GB), int((total_gb - free_gb) * GB),
                         int(free_gb * GB))
    return _fn


def _expect(code: str, fn, reason: str | None = None):
    try:
        fn()
    except AsaError as exc:
        assert exc.code == code, (exc.code, exc.message)
        if reason is not None:
            assert exc.detail.get("reason") == reason, exc.detail
        return exc
    raise AssertionError(f"expected {code}")


def test_default_limit_is_90pct_of_disk_free():
    with tempfile.TemporaryDirectory() as tmp:
        sm = StorageManager(Path(tmp) / "data", disk_usage_fn=_fake_disk(100, 50))
        assert RECOMMENDED_FRACTION == 0.90
        assert sm.disk["available"] is True
        assert abs(sm.recommended_limit_gb - 45.0) < 1e-9
        assert abs(sm.limit_gb - 45.0) < 1e-9
        assert sm.limit_source == "recommended_default"
        report = sm.usage()
        for key in ("disk_total_gb", "disk_free_gb", "recommended_limit_gb"):
            assert key in report, key
        assert report["disk_total_gb"] == 100.0
        assert report["disk_free_gb"] == 50.0
        assert report["recommended_limit_gb"] == 45.0
        assert report["recommended_fraction"] == 0.9
        assert report["limit_bytes"] == int(45.0 * GB)
        assert report["used_bytes"] == 0 and not report["over_limit"]
        # usage/report keep the existing classification + ledger fields
        assert set(report["categories"]) == {"runs", "assets", "cache", "knowledge",
                                             "history", "imports", "exports"}
        assert "ledger_lines" in sm.report()
        print("default recommended limit ok:", report["recommended_limit_gb"], "GB")


def test_two_three_ten_are_accepted():
    with tempfile.TemporaryDirectory() as tmp:
        sm = StorageManager(Path(tmp) / "data", disk_usage_fn=_fake_disk(100, 50))
        for value in (2, 3, 10, 2.5, "3", "10.5"):
            report = sm.set_limit_gb(value)
            assert float(value) == report["limit_gb"], (value, report["limit_gb"])
            assert report["limit_source"] == "explicit"
            assert report["limit_warning"] is None
        # a fresh manager with an explicit 2/3/10 keeps the value (≤ recommendation)
        for value in (2, 3, 10):
            other = StorageManager(Path(tmp) / "data", value, disk_usage_fn=_fake_disk(100, 50))
            assert other.limit_gb == value and other.limit_source == "explicit"
        print("finite limits 2/3/10 ok")


def test_over_recommended_and_invalid_inputs_are_structured_errors():
    with tempfile.TemporaryDirectory() as tmp:
        sm = StorageManager(Path(tmp) / "data", disk_usage_fn=_fake_disk(100, 50))
        over = _expect("F-001", lambda: sm.set_limit_gb(46), reason="EXCEEDS_MAX")
        assert over.detail["recommended_limit_gb"] == 45.0
        assert over.detail["disk_free_gb"] == 50.0
        assert "maximum" in over.message
        # huge finite / infinity / NaN / non-numeric / zero / negative / bool
        cases = [
            (1e308, "LIMIT_TOO_LARGE"),
            (8_000_000_001.0, "LIMIT_TOO_LARGE"),
            (float("inf"), "NON_FINITE_LIMIT"),
            (float("-inf"), "NON_FINITE_LIMIT"),
            (float("nan"), "NON_FINITE_LIMIT"),
            ("abc", "INVALID_LIMIT"),
            ("", "INVALID_LIMIT"),
            ("2GB", "INVALID_LIMIT"),
            (None, "INVALID_LIMIT"),
            (0, "NON_POSITIVE_LIMIT"),
            (-3, "NON_POSITIVE_LIMIT"),
            (True, "INVALID_LIMIT"),
            (10 ** 400, "LIMIT_TOO_LARGE"),
            (-(10 ** 400), "NON_POSITIVE_LIMIT"),
        ]
        for value, reason in cases:
            _expect("F-001", lambda v=value: sm.set_limit_gb(v), reason=reason)
        # the manager keeps working after rejected inputs
        assert sm.usage()["limit_gb"] == 45.0
        # explicit override is possible but flagged
        report = sm.set_limit_gb(60, allow_over_recommended=True)
        assert report["limit_gb"] == 60 and report["limit_source"] == "explicit_over_max"
        # need_bytes validation cannot overflow either
        sm.set_limit_gb(45)
        for bad in (float("inf"), float("nan"), -1, "x"):
            _expect("F-001", lambda b=bad: sm.ensure_capacity(need_bytes=b))
        # huge finite integers must become F-080, never OverflowError in formatting
        for huge in (10 ** 100, 10 ** 400):
            _expect("F-080", lambda h=huge: sm.ensure_capacity(need_bytes=h))
        print("over-recommended / invalid inputs ok")


def test_bad_config_never_crashes_construction_or_report():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "data"
        # over-recommended config is clamped, with a warning, not an exception
        sm = StorageManager(root, 999, disk_usage_fn=_fake_disk(100, 50))
        assert sm.limit_gb == 45.0 and sm.limit_source == "clamped_to_max"
        assert sm.limit_warning and "maximum" in sm.limit_warning
        assert not sm.usage()["over_recommended"]
        assert sm.config_limit_gb == 999 and sm.usage()["config_limit_gb"] == 999
        # invalid configs fall back to the recommended value (no crash)
        for bad in ("abc", None, float("inf"), float("nan"), 0, -1, 1e308, True,
                    10 ** 400, -(10 ** 400)):
            sm = StorageManager(root, bad, disk_usage_fn=_fake_disk(100, 50))
            assert sm.limit_gb == 45.0, (bad, sm.limit_gb)
            assert sm.limit_source in ("recommended_default", "fallback_invalid")
            if bad is not None:
                assert sm.limit_warning
            report = sm.report()  # must not raise
            assert report["disk_free_gb"] == 50.0
            assert math.isfinite(report["limit_gb"])
        # disk stats unavailable -> documented fallback, keys are None
        def _broken(_path):
            raise OSError("no statvfs")
        sm = StorageManager(root, disk_usage_fn=_broken)
        assert sm.limit_gb == FALLBACK_LIMIT_GB
        assert sm.limit_source == "fallback_disk_unknown"
        report = sm.usage()
        assert report["disk_available"] is False
        assert report["disk_total_gb"] is None and report["disk_free_gb"] is None
        assert report["recommended_limit_gb"] == FALLBACK_LIMIT_GB
        assert report["limit_warning"]
        # direct attribute assignment remains strict (no silent inf/NaN)
        for bad in (float("inf"), float("nan"), -1, "x"):
            _expect("F-001", lambda b=bad: setattr(sm, "limit_gb", b))
        print("bad config fallback/clamp ok")


def test_service_integration_does_not_crash():
    """The existing AppService passes an explicit limit; core must stay robust."""
    from asa.ui.service import AppService
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "data"
        root.mkdir()
        svc = AppService(Path(tmp) / "config.json")
        svc.save_settings({"data_root": str(root), "api_key": "x"})
        rep = svc.storage_report()
        assert rep["ok"] is True, rep
        for key in ("disk_total_gb", "disk_free_gb", "recommended_limit_gb",
                    "limit_gb", "used_bytes", "categories"):
            assert key in rep, key
        recommended = rep["recommended_limit_gb"]
        # ordinary values keep working and persist
        for value in (2, 3, 10):
            if recommended is not None and value > recommended:
                continue
            res = svc.set_storage_limit({"storage_limit_gb": value})
            assert res["ok"] and res["limit_gb"] == value, (value, res)
        # huge / non-numeric / non-finite must return a dict, never raise
        for bad in (1e308, 10 ** 400, "abc", float("inf"), float("nan"), -2):
            res = svc.set_storage_limit({"storage_limit_gb": bad})
            assert isinstance(res, dict) and "ok" in res, (bad, res)
            if res["ok"]:
                # report rounds recommended to 3 decimals; allow that rounding
                assert res["limit_gb"] <= recommended + 0.01, (bad, res["limit_gb"])
                assert res.get("limit_warning"), (bad, res)
        # reset the persisted value to a sane one
        svc.set_storage_limit({"storage_limit_gb": min(2, recommended)})
        assert svc.storage_report()["ok"] is True
        print("AppService storage limit integration ok")


def main():
    test_default_limit_is_90pct_of_disk_free()
    test_two_three_ten_are_accepted()
    test_over_recommended_and_invalid_inputs_are_structured_errors()
    test_bad_config_never_crashes_construction_or_report()
    test_service_integration_does_not_crash()
    print("ALL OK")


if __name__ == "__main__":
    raise SystemExit(main())
