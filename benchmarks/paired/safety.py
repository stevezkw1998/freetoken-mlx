"""Run one child at a time, only on a dedicated Apple Silicon test host."""

from __future__ import annotations

import contextlib
import fcntl
import math
import os
import platform
import subprocess
import sys
import tempfile
import time
from importlib import metadata
from pathlib import Path
from unittest.mock import patch

from paired_protocol import GIB, require

# isort: split
import guard
import monitor

NORMAL_COUNT = 7
COOLDOWN_S = 45
TIMEOUT_S = {
    "pilot": 300,
    "replay": 600,
    "apple": 600,
    "apple-long": 3600,
    "quality": 3600,
    "silicon": 1300,
    "silicon-panel": 1300,
}
MAC_PACKAGES = {"pyobjc-framework-Cocoa": "13.1", "mlx-metal": "0.32.5"}


def host(spec):
    require(
        sys.platform == "darwin" and platform.machine() == "arm64",
        "real runs require an independent Apple Silicon Mac",
    )
    require(
        sys.version_info[:2] == (3, 12)
        and int(platform.mac_ver()[0].split(".")[0]) >= 15,
        "use the benchmark environment on macOS 15+ with Python 3.12",
    )

    def read(key):
        return subprocess.check_output(
            ["sysctl", "-n", key], text=True, timeout=3
        ).strip()

    chip, size = read("machdep.cpu.brand_string"), int(read("hw.memsize"))
    require(
        chip.startswith("Apple M") and size == spec["ram_gib"] * GIB,
        "host does not match requested memory tier",
    )
    require(
        all(metadata.version(k) == v for k, v in MAC_PACKAGES.items()),
        "Metal or thermal monitor dependency drift",
    )
    require(
        spec["baseline"] != "streamlx" or hasattr(os, "preadv"), "preadv unavailable"
    )
    return {
        "chip": chip,
        "memory_bytes": size,
        "macos": platform.mac_ver()[0],
        "build": read("kern.osversion"),
        "python": platform.python_version(),
        "arch": "arm64",
        "metal_packages": MAC_PACKAGES,
    }


@contextlib.contextmanager
def exclusive():
    lock = Path(tempfile.gettempdir()) / f"ft-paired-{os.getuid()}.lock"
    fd = os.open(lock, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def sample():
    try:
        import psutil
        from Foundation import NSProcessInfo

        info = NSProcessInfo.processInfo()
        vm = psutil.virtual_memory()
        power = subprocess.check_output(["pmset", "-g", "batt"], timeout=1, text=True)
        return dict(
            guard.snapshot(),
            ac_power="'AC Power'" in power,
            available_bytes=int(vm.available),
            used_bytes=int(vm.used),
            thermal=int(info.thermalState()),
            low_power=bool(info.isLowPowerModeEnabled()),
        )
    except Exception:  # noqa: BLE001 - any sensor error blocks admission
        return {}


def unsafe(reading, spec, initial_swap, launching=False):
    s = reading
    for k in (
        "available_bytes",
        "used_bytes",
        "pressure",
        "free_pct",
        "thermal",
        "swap_used_mib",
    ):
        if type(s.get(k)) not in (float, int) or not math.isfinite(s[k]) or s[k] < 0:
            return "missing_reading"
    if not (
        s["used_bytes"] > 0
        and 0 <= s["free_pct"] <= 100
        and s["available_bytes"] <= spec["ram_gib"] * GIB
    ):
        return "invalid_reading"
    if s["pressure"] != 1:
        return "pressure"
    if s["thermal"] != 0:
        return "thermal"
    if s.get("low_power") is not False or s.get("ac_power") is not True:
        return "power_mode"
    if s["free_pct"] <= 30 or (launching and s["free_pct"] < 55):
        return "free_memory"
    floor = spec["headroom_gib"] + (spec["mlx_limit_gib"] if launching else 0)
    if s["available_bytes"] < floor * GIB:
        return "insufficient_available_memory"
    if initial_swap is not None and s["swap_used_mib"] - initial_swap >= (
        64 if launching else 256
    ):
        return "swap_growth"
    return None


def admission(spec, initial_swap):
    rows = []
    for i in range(NORMAL_COUNT):
        if i:
            time.sleep(1)
        state = sample()
        rows.append(state)
        reason = unsafe(state, spec, initial_swap, launching=True)
        if reason:
            return rows, reason
    return rows, None


def supervise(command, spec, initial_swap):
    rows, rejected = admission(spec, initial_swap)
    record = {"admission": rows, "reason": rejected, "trial": None}
    if rejected:
        return record

    samples = []
    failures = []

    def checked():
        reading = sample()
        reason = unsafe(reading, spec, initial_swap, launching=not samples)
        samples.append(reading)
        if reason:
            failures.append(reason)
            # Ask the existing child-only monitor to stop immediately. Keep
            # the actual measurement and reason separately, never spoof pressure.
            return {"pressure": None, "free_pct": None, "swap_used_mib": None}
        return reading

    with patch.object(monitor, "snapshot", checked):
        trial = monitor.run_guarded(command, timeout_s=TIMEOUT_S[spec["phase"]])
    record["trial"] = trial
    record["probes"] = samples
    if failures:
        reason = failures[0]
    elif trial["stop_reason"]:
        reason = trial["stop_reason"]
    elif trial["oom_evidence"]:
        reason = "oom_evidence"
    elif trial["returncode"]:
        reason = "worker_failed"
    elif not trial["peak_footprint_bytes"] or not trial["sampled_peak_rss_bytes"]:
        reason = "missing_process_reading"
    else:
        reason = None
    record["reason"] = reason
    return record
