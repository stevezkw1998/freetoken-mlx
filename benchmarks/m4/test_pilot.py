"""Small, CPU-only safety and accounting checks for the benchmark."""

import sys
from unittest.mock import patch

from guard import run_guarded
from run import preflight


def reading(pct=42, level=2, swap=0):
    return dict(free_pct=pct, pressure=level, swap_used_mib=swap)


def test_resident_and_offload_budgets():
    ram = 16 << 30
    bf = dict(dense_bytes=3717402624, checkpoint_bytes=28632144944)
    q4 = dict(dense_bytes=1493175296, checkpoint_bytes=8501948780)
    assert preflight(reading(100, 1), bf, "stock", ram)["reason"] == "insufficient_budget"
    assert preflight(reading(), bf, "offload", ram)["reason"] is None
    assert preflight(reading(35), bf, "offload", ram)["reason"] == "insufficient_budget"
    assert preflight(reading(), q4, "offload", ram)["reason"] is None
    for mode in ("stock", "resident"):
        assert preflight(reading(42, 1), q4, mode, ram)["reason"] == "insufficient_budget"
        assert preflight(reading(75, 1), q4, mode, ram)["reason"] is None
    assert preflight(reading(70, 4), bf, "offload", ram)["reason"] == "pressure"
    assert preflight(reading(swap=None), bf, "offload", ram)["reason"] == "missing_reading"


def test_child_guard():
    command = [sys.executable, "-c", "import time; time.sleep(8)"]
    for state, reason in [(reading(18), "free_memory"), (reading(level=4), "pressure"),
                          (reading(swap=800), "swap_growth"), (reading(swap=None), "missing_reading")]:
        with patch("guard.snapshot", side_effect=[reading(), state, reading()]), \
             patch("guard._rss_bytes", return_value=None):
            trial = run_guarded(command, 5)
        assert trial["stop_reason"] == reason
        assert trial["returncode"] < 0
    with patch("guard.snapshot", return_value=reading()), patch("guard._rss_bytes", return_value=None):
        assert run_guarded(command, 0)["stop_reason"] == "timeout"
        trial = run_guarded([sys.executable, "-c",
                             """import sys
print('{"event":"start"}')
print('{"event":"loaded"}')
print("private stderr [METAL] Insufficient Memory", file=sys.stderr)
sys.exit(1)"""], 5)
        assert trial["events"] == [{"event": "start"}, {"event": "loaded"}]
        assert trial["oom_evidence"] == "[metal] insufficient memory"
        assert "private" not in str(trial)


def test_fixed_length_includes_eos():
    from types import SimpleNamespace
    import worker

    def generate_step(prompt, model, **options):
        assert prompt == [7, 8] and options == dict(
            max_tokens=32, prefill_step_size=2048, max_kv_size=512,
        )
        for token in range(32):
            yield token, None

    def encode(text, *, add_special_tokens):
        assert not add_special_tokens
        return [7, 8]

    mx = SimpleNamespace(array=list, eval=lambda _: None, synchronize=lambda: None,
                         random=SimpleNamespace(seed=lambda _: None), get_peak_memory=lambda: 100)
    tokenizer = SimpleNamespace(encode=encode, eos_token_ids={2})
    events = {}
    with patch.dict(sys.modules, {"mlx_lm.generate": SimpleNamespace(generate_step=generate_step)}), \
         patch.object(worker, "emit", lambda name, **kw: events.update({name: kw})), \
         patch.object(worker, "perf_counter_ns", side_effect=range(0, 33000, 1000)):
        worker.decode(mx, None, tokenizer, "hello")
    assert events["done"]["token_ids"] == list(range(32))
    assert events["first"]["ttft_s"] == 1e-6
    assert events["done"]["steady_tps"] == 1e6


def test_series_requires_recovery():
    from series import ready

    normal = [reading(50, 1)] * 7
    assert ready(normal, 45)
    assert not ready(normal[:-1], 45)
    assert not ready(normal, 60)
    for bad in (reading(50, 2), reading(50, 1, 65), reading(50, 1, None), reading(40, 1)):
        assert not ready(normal[:-1] + [bad], 45)


def test_trace_replay_and_tampering():
    import json
    from copy import deepcopy
    import pytest
    from audit import check
    from protocol import HERE

    pilot = json.loads((HERE / "raw/02-q4-offload-en.json").read_bytes())
    assert check(pilot)
    for key, value in (("steady_tps", 0), ("generated_tokens", 1),
                       ("cache", {"capacity": 54, "loads": 1})):
        altered = deepcopy(pilot)
        altered["trial"]["events"][-1][key] = value
        with pytest.raises(AssertionError):
            check(altered)
    stopped = json.loads((HERE / "raw/01-q4-offload-en.json").read_bytes())
    assert check(stopped) is None
    stopped["status"] = "ok"
    with pytest.raises(AssertionError):
        check(stopped)


def test_archived_admission_logs():
    import json
    from protocol import HERE
    from series import ready

    models = json.loads((HERE / "inputs.json").read_bytes())["snapshots"]
    for path in HERE.rglob("*.jsonl"):
        samples = {}
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if "budget_checks_only" in row:
                for label, value in row["budget_checks_only"].items():
                    group, mode = label.split("-")
                    check = preflight(row["readings"], models[group]["model"], mode, row["memory_bytes"])
                    assert check == dict(value, readings=row["readings"])
                continue
            state = row["check"]["readings"]
            check = preflight(state, models[row["group"]]["model"], row["mode"], 16 << 30)
            assert check == row["check"]
            window = samples.setdefault(row["prompt"], [])
            window.append(state)
            assert row["eligible"] == (not check["reason"] and ready(window, row["floor_pct"]))
