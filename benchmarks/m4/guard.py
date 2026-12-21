"""Small, conservative subprocess guard for macOS memory pressure.

The module intentionally exposes no child stderr.  Child stdout is accepted only
when it is already a JSON object, and is returned as structured events.
"""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
import time
from typing import Any


_OOM_PHRASES = (
    "mtlcommandbuffererroroutofmemory",
    "kiogpucommandbuffercallbackerroroutofmemory",
    "metal out of memory",
    "[metal] insufficient memory",
    "mps backend out of memory",
)


def _run(*args: str) -> str | None:
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL, timeout=1.0).strip()
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None


def _free_pct() -> int | None:
    out = _run("memory_pressure", "-Q")
    if not out:
        return None
    # Current macOS emits "System-wide memory free percentage: NN%".
    m = re.search(r"free\s+percentage\s*:\s*(\d+)\s*%", out, re.I)
    if not m:
        m = re.search(r"(\d+)\s*%", out)
    return int(m.group(1)) if m else None


def _pressure() -> int | None:
    out = _run("sysctl", "-n", "kern.memorystatus_vm_pressure_level")
    try:
        return int(out) if out is not None else None
    except ValueError:
        return None


def _swap_used_mib() -> float | None:
    out = _run("sysctl", "-n", "vm.swapusage")
    if not out:
        return None
    m = re.search(r"used\s*=\s*([0-9.]+)\s*([KMGT]?)", out, re.I)
    if not m:
        return None
    value, unit = float(m.group(1)), m.group(2).upper()
    return value * {"": 1.0 / (1024 * 1024), "K": 1.0 / 1024, "M": 1.0,
                    "G": 1024.0, "T": 1024.0 * 1024.0}[unit]


def snapshot() -> dict[str, Any]:
    """Return the three macOS memory readings (None means unavailable)."""
    return {"free_pct": _free_pct(), "pressure": _pressure(),
            "swap_used_mib": _swap_used_mib()}


def _rss_bytes(pid: int) -> int | None:
    # ps RSS is KiB on macOS; this subprocess is not the guarded child.
    out = _run("ps", "-o", "rss=", "-p", str(pid))
    try:
        return int(out) * 1024 if out else None
    except ValueError:
        return None


def _safe_event(line: str) -> dict[str, Any] | None:
    try:
        obj = json.loads(line)
    except (json.JSONDecodeError, TypeError):
        return None
    return obj if isinstance(obj, dict) else None


def run_guarded(command: list[str], timeout_s: float) -> dict[str, Any]:
    """Run one child, stopping it on pressure, swap growth, missing readings, or timeout."""
    started = time.monotonic()
    before = snapshot()
    events: list[dict[str, Any]] = []
    stop_reason: str | None = None
    returncode: int | None = None
    peak_rss: int | None = None
    stderr_data = b""
    proc: subprocess.Popen[bytes] | None = None
    critical = (before["free_pct"] is None or before["pressure"] is None or
                before["swap_used_mib"] is None or before["pressure"] >= 4 or before["free_pct"] <= 20)
    if critical:
        reason = "missing_reading" if None in before.values() else "preflight_pressure"
        return {"before": before, "after": before, "min_free_pct": before["free_pct"],
                "max_pressure": before["pressure"], "max_swap_growth_mib": 0.0,
                "elapsed_s": time.monotonic() - started, "stop_reason": reason,
                "returncode": None, "signal": None, "events": [], "oom_evidence": None,
                "sampled_peak_rss_bytes": None}
    out_file = err_file = None
    try:
        out_file = tempfile.TemporaryFile()
        err_file = tempfile.TemporaryFile()
        proc = subprocess.Popen(command, stdout=out_file, stderr=err_file)
    except (OSError, ValueError):
        return {"before": before, "after": snapshot(), "min_free_pct": before["free_pct"],
                "max_pressure": before["pressure"], "max_swap_growth_mib": 0.0,
                "elapsed_s": time.monotonic() - started, "stop_reason": "launch_failed",
                "returncode": None, "signal": None, "events": [], "oom_evidence": None,
                "sampled_peak_rss_bytes": None}

    min_free = before["free_pct"]
    max_pressure = before["pressure"]
    max_growth = 0.0
    try:
        while proc.poll() is None:
            now = time.monotonic()
            if now - started >= max(0.0, float(timeout_s)):
                stop_reason = "timeout"
            current = snapshot()
            if current["free_pct"] is None or current["pressure"] is None or current["swap_used_mib"] is None:
                stop_reason = stop_reason or "missing_reading"
            else:
                min_free = current["free_pct"] if min_free is None else min(min_free, current["free_pct"])
                max_pressure = current["pressure"] if max_pressure is None else max(max_pressure, current["pressure"])
                max_growth = max(max_growth, current["swap_used_mib"] - before["swap_used_mib"])
                if current["pressure"] >= 4:
                    stop_reason = stop_reason or "pressure"
                elif current["free_pct"] <= 20:
                    stop_reason = stop_reason or "free_memory"
                elif max_growth >= 768:
                    stop_reason = stop_reason or "swap_growth"
            peak_rss = max(filter(None, (peak_rss, _rss_bytes(proc.pid))), default=peak_rss)
            if stop_reason:
                proc.terminate()
                break
            time.sleep(0.45)
        if proc.poll() is None:
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)
        returncode = proc.returncode
        out_file.seek(0)
        for line in out_file:
            event = _safe_event(line.decode("utf-8", "replace").strip())
            if event is not None:
                events.append(event)
        err_file.seek(0)
        stderr_data = err_file.read() or b""
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)
        if out_file is not None:
            out_file.close()
        if err_file is not None:
            err_file.close()
    after = snapshot()
    evidence = None
    low = stderr_data.decode("utf-8", "replace").lower()
    for phrase in _OOM_PHRASES:
        if phrase in low:
            evidence = phrase
            break
    return {"before": before, "after": after, "min_free_pct": min_free,
            "max_pressure": max_pressure, "max_swap_growth_mib": round(max_growth, 3),
            "elapsed_s": time.monotonic() - started, "stop_reason": stop_reason,
            "returncode": returncode, "signal": -returncode if returncode is not None and returncode < 0 else None,
            "events": events, "oom_evidence": evidence,
            "sampled_peak_rss_bytes": peak_rss}
