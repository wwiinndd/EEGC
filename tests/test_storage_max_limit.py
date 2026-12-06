"""Dynamic maximum storage limit + clamp/adopt semantics (R38/t20).

``max_limit_gb`` is re-derived from the data-root filesystem's free space
(×90%) on every construction/report/ensure call.  A configured limit above the
current maximum is clamped for enforcement **without silently rewriting the
config**; ``adopt_max`` returns the value a settings UI may persist.  Used space
above the maximum blocks generation with ``F-080`` (``reason=USED_EXCEEDS_MAX``).
"""
from __future__ import annotations

import sys
import tempfile
from collections import namedtuple
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from asa.core.errors import AsaError  # noqa: E402
from asa.core.storage import FALLBACK_LIMIT_GB, GB, StorageManager  # noqa: E402

Disk = namedtuple("Disk", "total used free")


class MutableDisk:
    """Disk usage fixture whose free bytes can change between calls."""

    def __init__(self, total_gb: float = 100.0, free_gb: float = 50.0):
        self.total = int(total_gb * GB)
        self.free = int(free_gb * GB)

    def __call__(self, _path):
        return Disk(self.total, self.total - self.free, self.free)

    def set_free_gb(self, free_gb: float) -> None:
        self.free = int(free_gb * GB)


def _expect(code: str, fn, reason: str | None = None):
    try:
        fn()
    except AsaError as exc:
        assert exc.code == code, (exc.code, exc.message)
        if reason is not None:
            assert exc.detail.get("reason") == reason, exc.detail
        return exc
    raise AssertionError(f"expected {code}")


def test_max_is_dynamic_on_usage_and_ensure():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "data"
        disk = MutableDisk(100, 50)
        sm = StorageManager(root, disk_usage_fn=disk)
        assert sm.max_limit_gb == 45.0 and sm.limit_gb == 45.0
        assert sm.limit_source == "recommended_default"

        # free space shrinks: the max (and the default effective limit) follows
        disk.set_free_gb(10)
        report = sm.usage()
        assert report["max_limit_gb"] == 9.0, report["max_limit_gb"]
        assert report["limit_gb"] == 9.0
        assert report["disk_free_gb"] == 10.0
        assert report["over_max"] is False

        # ... and grows again
        disk.set_free_gb(100)
        assert sm.ensure_capacity()["max_limit_gb"] == 90.0
        disk.set_free_gb(50)
        assert sm.usage()["max_limit_gb"] == 45.0

        # an explicit config below the max is honoured and tracks the max clamp
        disk.set_free_gb(50)
        sm2 = StorageManager(root, 40, disk_usage_fn=disk)
        assert sm2.limit_gb == 40 and sm2.limit_source == "explicit"
        disk.set_free_gb(20)
        report = sm2.usage()
        assert report["max_limit_gb"] == 18.0
        assert report["config_limit_gb"] == 40
        assert report["limit_gb"] == 18.0
        assert report["limit_source"] == "clamped_to_max"
        assert report["limit_warning"] and "maximum" in report["limit_warning"]
        assert report["adopt_available"] is True and report["over_max"] is True
        # config space recovers: the original config becomes effective again
        disk.set_free_gb(100)
        report = sm2.usage()
        assert report["max_limit_gb"] == 90.0
        assert report["limit_gb"] == 40.0
        assert report["limit_warning"] is None
        assert report["adopt_available"] is False
        print("dynamic max on usage/ensure ok")


def test_config_over_max_clamped_adopt_max():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "data"
        disk = MutableDisk(100, 50)
        config = {"storage_limit_gb": 60}

        def save(value):
            config["storage_limit_gb"] = value

        sm = StorageManager(root, config["storage_limit_gb"], disk_usage_fn=disk)
        assert sm.max_limit_gb == 45.0
        assert sm.config_limit_gb == 60 and sm.limit_gb == 45.0
        assert sm.limit_source == "clamped_to_max"
        assert sm.limit_warning and "adopt_max" in sm.limit_warning
        report = sm.usage()
        assert report["config_limit_gb"] == 60 and report["max_limit_gb"] == 45.0
        assert report["effective_limit_gb"] == 45.0
        assert report["over_max"] is True and report["adopt_available"] is True
        # no silent config write by the core
        assert config["storage_limit_gb"] == 60

        adopted = sm.adopt_max(save=save)
        assert adopted["ok"] is True and adopted["adopted"] is True and adopted["saved"] is True
        assert adopted["storage_limit_gb"] == 45.0
        assert adopted["previous_config_limit_gb"] == 60
        assert config["storage_limit_gb"] == 45.0  # explicit save callback only
        assert sm.config_limit_gb == 45.0 and sm.limit_gb == 45.0
        assert sm.limit_source == "adopted_max" and sm.limit_warning is None
        assert sm.usage()["over_max"] is False

        # adopt without a callback returns the value but writes nothing
        disk.set_free_gb(10)
        sm3 = StorageManager(root, 60, disk_usage_fn=disk)
        result = sm3.adopt_max()
        assert result["storage_limit_gb"] == 9.0 and result["saved"] is False
        assert sm3.config_limit_gb == 9.0

        # another clamped manager stays clamped until adopt is called
        sm4 = StorageManager(root, 60, disk_usage_fn=disk)
        assert sm4.limit_gb == 9.0 and sm4.config_limit_gb == 60
        assert sm4.usage()["limit_source"] == "clamped_to_max"
        print("config clamp / adopt_max ok")


def test_set_limit_above_dynamic_max_is_f001():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "data"
        disk = MutableDisk(100, 50)
        sm = StorageManager(root, disk_usage_fn=disk)
        assert sm.set_limit_gb(45)["limit_gb"] == 45
        over = _expect("F-001", lambda: sm.set_limit_gb(46), reason="EXCEEDS_MAX")
        assert over.detail["max_limit_gb"] == 45.0
        assert over.detail["disk_free_gb"] == 50.0
        assert "maximum" in over.message
        # invalid / huge / non-finite keep returning structured errors
        for value, reason in ((float("inf"), "NON_FINITE_LIMIT"),
                              (float("nan"), "NON_FINITE_LIMIT"),
                              ("abc", "INVALID_LIMIT"),
                              (0, "NON_POSITIVE_LIMIT"),
                              (1e308, "LIMIT_TOO_LARGE"),
                              (10 ** 400, "LIMIT_TOO_LARGE")):
            _expect("F-001", lambda v=value: sm.set_limit_gb(v), reason=reason)
        assert sm.usage()["limit_gb"] == 45.0
        # shrinking disk makes a previously valid config exceed the new max
        disk.set_free_gb(10)
        _expect("F-001", lambda: sm.set_limit_gb(20), reason="EXCEEDS_MAX")
        assert sm.set_limit_gb(9)["limit_gb"] == 9.0
        # explicit override still possible for advanced callers, with warning
        report = sm.set_limit_gb(12, allow_over_max=True)
        assert report["limit_gb"] == 12 and report["limit_source"] == "explicit_over_max"
        assert report["limit_warning"]
        print("set_limit above dynamic max ok")


def test_used_above_max_blocks_with_f080():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "data"
        sm = StorageManager(root, disk_usage_fn=lambda _p: Disk(1000, 900, 100))
        # max = 90 bytes; cache is 200 bytes -> used > max
        (root / "cache").mkdir(parents=True)
        (root / "cache" / "big.bin").write_bytes(b"x" * 200)
        report = sm.usage()
        assert abs(sm.max_limit_gb - 90 / GB) < 1e-15
        assert report["max_limit_bytes"] == 90
        assert report["used_bytes"] == 200
        assert report["over_max"] is False  # config itself is not above max
        exc = _expect("F-080", sm.ensure_capacity, reason="USED_EXCEEDS_MAX")
        assert exc.detail["used_bytes"] == 200
        assert exc.detail["reason"] == "USED_EXCEEDS_MAX"
        # projection over the effective limit is also F-080 (never OverflowError)
        sm2 = StorageManager(root, disk_usage_fn=lambda _p: Disk(1000 * GB, 0, 1000 * GB))
        exc = _expect("F-080", lambda: sm2.ensure_capacity(need_bytes=10 ** 400),
                      reason="PROJECTED_EXCEEDS_MAX")
        assert exc.code == "F-080"
        print("used above max F-080 ok")


def test_disk_unavailable_fallback_and_warning():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "data"

        def broken(_p):
            raise OSError("statvfs unavailable")

        sm = StorageManager(root, disk_usage_fn=broken)
        assert sm.max_limit_gb == FALLBACK_LIMIT_GB
        assert sm.limit_gb == FALLBACK_LIMIT_GB
        assert sm.limit_source == "fallback_disk_unknown"
        report = sm.usage()
        assert report["disk_available"] is False
        assert report["disk_total_gb"] is None and report["disk_free_gb"] is None
        assert report["max_limit_gb"] == FALLBACK_LIMIT_GB
        assert report["limit_warning"] and "fallback" in report["limit_warning"]
        # explicit config below the fallback max is honoured; above it is F-001
        sm2 = StorageManager(root, 2, disk_usage_fn=broken)
        assert sm2.limit_gb == 2.0 and sm2.limit_source == "fallback_disk_unknown"
        _expect("F-001", lambda: sm2.set_limit_gb(6), reason="EXCEEDS_MAX")
        assert sm2.set_limit_gb(3)["limit_gb"] == 3.0
        print("disk unavailable fallback ok")


def test_report_keeps_usage_categories_and_ledger():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "data"
        sm = StorageManager(root, disk_usage_fn=MutableDisk(100, 50))
        sm.register(root / "runs", category="runs", flow_id="F") if (root / "runs").exists() else None
        report = sm.report()
        for key in ("max_limit_gb", "recommended_limit_gb", "disk_total_gb",
                    "disk_free_gb", "effective_limit_gb", "config_limit_gb",
                    "limit_source", "limit_warning", "used_bytes", "categories",
                    "ledger_lines", "over_limit", "over_max", "adopt_available"):
            assert key in report, key
        assert report["recommended_limit_gb"] == report["max_limit_gb"] or \
            abs(report["recommended_limit_gb"] - round(report["max_limit_gb"], 3)) < 1e-9
        assert set(report["categories"]) == {"runs", "assets", "cache", "knowledge",
                                             "history", "imports", "exports"}
        print("report fields/classification ok")


def main():
    test_max_is_dynamic_on_usage_and_ensure()
    test_config_over_max_clamped_adopt_max()
    test_set_limit_above_dynamic_max_is_f001()
    test_used_above_max_blocks_with_f080()
    test_disk_unavailable_fallback_and_warning()
    test_report_keeps_usage_categories_and_ledger()
    print("ALL OK")


if __name__ == "__main__":
    raise SystemExit(main())
