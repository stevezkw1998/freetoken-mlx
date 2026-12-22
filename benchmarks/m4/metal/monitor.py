"""Fail-closed macOS subprocess monitor for physical memory pressure.

The child is the only process this module ever terminates.  Child output is
never returned verbatim: only ``M4EVENT {json-object}`` lines are accepted.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import json
import os
import subprocess
import sys
import tempfile
import time
from typing import Any

try:  # The caller normally puts benchmarks/m4 on sys.path.
    from guard import _OOM_PHRASES, snapshot
except ImportError:  # pragma: no cover - useful when imported as a package
    from ..guard import _OOM_PHRASES, snapshot


_RUSAGE_INFO_V4 = 4
_SAMPLE_INTERVAL_S = 0.25
_PHYS_OFFSET = 16 + 7 * 8
_LIFETIME_OFFSET = 16 + 28 * 8


class _RusageV4(ctypes.Structure):
    # Keep the complete prefix through the lifetime maximum explicit.  The
    # fields are uint64_t in Apple's sys/resource.h, hence values are bytes.
    _fields_ = [("ri_uuid", ctypes.c_ubyte * 16)] + [
        (name, ctypes.c_uint64)
        for name in (
            "ri_user_time", "ri_system_time", "ri_pkg_idle_wkups",
            "ri_interrupt_wkups", "ri_pageins", "ri_wired_size",
            "ri_resident_size", "ri_phys_footprint", "ri_proc_start_abstime",
            "ri_proc_exit_abstime", "ri_child_user_time", "ri_child_system_time",
            "ri_child_pkg_idle_wkups", "ri_child_interrupt_wkups",
            "ri_child_pageins", "ri_child_elapsed_abstime", "ri_diskio_bytesread",
            "ri_diskio_byteswritten", "ri_cpu_time_qos_default",
            "ri_cpu_time_qos_maintenance", "ri_cpu_time_qos_background",
            "ri_cpu_time_qos_utility", "ri_cpu_time_qos_legacy",
            "ri_cpu_time_qos_user_initiated", "ri_cpu_time_qos_user_interactive",
            "ri_billed_system_time", "ri_serviced_system_time", "ri_logical_writes",
            "ri_lifetime_max_phys_footprint",
            "ri_instructions", "ri_cycles", "ri_billed_energy", "ri_serviced_energy",
            "ri_interval_max_phys_footprint", "ri_runnable_time",
        )
    ]


def _proc_rusage(pid: int) -> tuple[int, int, int, int] | None:
    """Return (footprint, lifetime max, disk bytes read, resident RSS), or None."""
    if sys.platform != "darwin" or ctypes.sizeof(_RusageV4) != 296:
        return None
    library = ctypes.util.find_library("proc") or "/usr/lib/libproc.dylib"
    try:
        lib = ctypes.CDLL(library)
        fn = lib.proc_pid_rusage
        fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        fn.restype = ctypes.c_int
        info = _RusageV4()
        if fn(int(pid), _RUSAGE_INFO_V4, ctypes.byref(info)) != 0:
            return None
        return (int(info.ri_phys_footprint), int(info.ri_lifetime_max_phys_footprint),
                int(info.ri_diskio_bytesread), int(info.ri_resident_size))
    except (AttributeError, OSError, TypeError, ValueError):
        return None


def physical(pid: int | None = None) -> dict[str, int] | None:
    """Return physical/lifetime footprint and disk-read counters for this worker."""
    sample = _proc_rusage(os.getpid() if pid is None else pid)
    return ({"phys_footprint_bytes": sample[0],
             "lifetime_peak_footprint_bytes": sample[1],
             "diskio_bytesread": sample[2]} if sample is not None else None)


def _event_lines(data: bytes, stream: str) -> tuple[list[dict[str, Any]], str | None]:
    events: list[dict[str, Any]] = []
    oom: str | None = None
    for raw in data.splitlines():
        line = raw.decode("utf-8", "replace")
        low = line.lower()
        if oom is None:
            oom = next((phrase for phrase in _OOM_PHRASES if phrase in low), None)
        if not line.startswith("M4EVENT "):
            continue
        try:
            item = json.loads(line[8:])
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(item, dict):
            item = dict(item)
            item.setdefault("stream", stream)
            events.append(item)
    return events, oom


def _result(before: dict[str, Any], after: dict[str, Any], *, events: list[dict[str, Any]],
            stop_reason: str | None, returncode: int | None, min_free_pct: int | None,
            max_pressure: int | None, max_growth: float, elapsed_s: float,
            peak_footprint: int | None, sampled_peak: int | None,
            oom_evidence: str | None, sampling: dict[str, Any]) -> dict[str, Any]:
    return {"before": before, "after": after, "events": events,
            "returncode": returncode, "stop_reason": stop_reason,
            "max_pressure": max_pressure, "min_free_pct": min_free_pct,
            "max_swap_growth_mib": round(max_growth, 3), "elapsed_s": elapsed_s,
            "peak_footprint_bytes": peak_footprint,
            "sampled_peak_rss_bytes": sampled_peak, "oom_evidence": oom_evidence,
            "sampling": sampling}


def run_guarded(command: list[str], timeout_s: float) -> dict[str, Any]:
    started = time.monotonic()
    before = snapshot()
    sampling = {"method": "proc_pid_rusage_v4", "units": "bytes",
                "interval_s": _SAMPLE_INTERVAL_S,
                "validated_offsets": {"phys_footprint": _PHYS_OFFSET,
                                      "lifetime_max_phys_footprint": _LIFETIME_OFFSET},
                "supported": sys.platform == "darwin"}
    events: list[dict[str, Any]] = []
    initial_ok = (before["pressure"] == 1 and before["free_pct"] is not None and
                  before["free_pct"] >= 50 and before["swap_used_mib"] is not None)
    if not initial_ok:
        reason = "missing_reading" if any(before[k] is None for k in ("pressure", "free_pct", "swap_used_mib")) else "preflight_pressure"
        return _result(before, before, events=events, stop_reason=reason, returncode=None,
                       min_free_pct=before["free_pct"], max_pressure=before["pressure"],
                       max_growth=0.0, elapsed_s=time.monotonic() - started,
                       peak_footprint=None, sampled_peak=None, oom_evidence=None,
                       sampling=sampling)

    try:
        out_file = tempfile.TemporaryFile()
        err_file = tempfile.TemporaryFile()
        proc = subprocess.Popen(command, stdout=out_file, stderr=err_file)
    except (OSError, ValueError):
        after = snapshot()
        return _result(before, after, events=events, stop_reason="launch_failed", returncode=None,
                       min_free_pct=before["free_pct"], max_pressure=before["pressure"],
                       max_growth=0.0, elapsed_s=time.monotonic() - started,
                       peak_footprint=None, sampled_peak=None, oom_evidence=None,
                       sampling=sampling)

    min_free = before["free_pct"]
    max_pressure = before["pressure"]
    max_growth = 0.0
    peak_footprint: int | None = None
    sampled_peak: int | None = None
    stop_reason: str | None = None
    out, err = b"", b""
    try:
        while proc.poll() is None:
            now = time.monotonic()
            if now - started >= max(0.0, float(timeout_s)):
                stop_reason = "timeout"
            current = snapshot()
            if any(current[k] is None for k in ("pressure", "free_pct", "swap_used_mib")):
                stop_reason = stop_reason or "missing_reading"
            else:
                min_free = min(min_free, current["free_pct"])
                max_pressure = max(max_pressure, current["pressure"])
                max_growth = max(max_growth, current["swap_used_mib"] - before["swap_used_mib"])
                if current["pressure"] >= 4:
                    stop_reason = stop_reason or "pressure"
                elif current["free_pct"] <= 25:
                    stop_reason = stop_reason or "free_memory"
                elif max_growth >= 512:
                    stop_reason = stop_reason or "swap_growth"
            sample = _proc_rusage(proc.pid)
            if sample is not None:
                peak_footprint = max(peak_footprint or 0, sample[1], sample[0])
                sampled_peak = max(sampled_peak or 0, sample[3])
            if stop_reason:
                proc.terminate()
                break
            time.sleep(_SAMPLE_INTERVAL_S)
        if proc.poll() is None:
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)
                stop_reason = stop_reason or "kill_timeout"
        out_file.seek(0)
        err_file.seek(0)
        out, err = out_file.read(), err_file.read()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        out_file.close()
        err_file.close()
    child_events, oom = _event_lines(out, "stdout")
    stderr_events, stderr_oom = _event_lines(err, "stderr")
    events.extend(child_events)
    events.extend(stderr_events)
    after = snapshot()
    return _result(before, after, events=events, stop_reason=stop_reason,
                   returncode=proc.returncode, min_free_pct=min_free,
                   max_pressure=max_pressure, max_growth=max_growth,
                   elapsed_s=time.monotonic() - started, peak_footprint=peak_footprint,
                   sampled_peak=sampled_peak, oom_evidence=oom or stderr_oom,
                   sampling=sampling)
