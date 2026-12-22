import ctypes
from unittest.mock import patch

import pytest

from compare import classify, schedule
from component import install_metal
import monitor


def test_order_and_counts():
    from collections import Counter
    for phase, n in (("replay", 2), ("greedy", 1)):
        plan = schedule(phase)
        expected = {(key, b): n for key in ("en", "zh", "code") for b in ("ft", "metal")}
        assert Counter((key, b) for _, key, b in plan) == expected
    assert [b for _, k, b in schedule("replay") if k == "en"] == ["ft", "metal", "metal", "ft"]


def test_layout_before_materialization():
    from types import SimpleNamespace
    calls = []
    model = SimpleNamespace(parameters=lambda: calls.append("params"))
    def load(path, lazy):
        assert lazy
        return model, None

    def offload(model, stacks, budget):
        calls.append("detached")
        return SimpleNamespace(_cache_bytes=budget)

    mx = SimpleNamespace(eval=lambda _: calls.append("evaluated"))
    stacks = {i: SimpleNamespace(num_experts=60, expert_bytes=1_622_016) for i in range(72)}
    install_metal(mx, ".", 267632640, load, (offload, lambda *_: stacks))
    assert calls == ["detached", "params", "evaluated"]
    with pytest.raises(ValueError):
        install_metal(mx, ".", 256 << 20, load, (offload, lambda *_: stacks))


def test_pressure_and_measurement_contract():
    assert ctypes.sizeof(monitor._RusageV4) == 296
    assert monitor._RusageV4.ri_lifetime_max_phys_footprint.offset == 240
    assert monitor._RusageV4.ri_phys_footprint.offset == 72
    events, _ = monitor._event_lines(b'private\nM4EVENT {"event":"start"}\n', "stdout")
    assert events == [dict(event="start", stream="stdout")]
    with patch.object(monitor, "snapshot", return_value=dict(pressure=2, free_pct=60, swap_used_mib=0)):
        assert monitor.run_guarded([], 1)["stop_reason"] == "preflight_pressure"
    assert classify({"returncode": -15, "stop_reason": "pressure"}) == "pressure"


def test_retry_refusal_only(tmp_path):
    import json
    from compare import next_attempt
    name = "07-ft-en"
    assert next_attempt(tmp_path, name) == name
    path = tmp_path / (name + ".json")
    path.write_text(json.dumps(dict(status="preflight_pressure", trial=dict(returncode=None))))
    assert next_attempt(tmp_path, name) == name + ".retry1"
    path.write_text(json.dumps(dict(status="ok")))
    assert next_attempt(tmp_path, name) is None
    path.write_text(json.dumps(dict(status="swap_growth", trial=dict(returncode=-15))))
    with pytest.raises(ValueError):
        next_attempt(tmp_path, name)
