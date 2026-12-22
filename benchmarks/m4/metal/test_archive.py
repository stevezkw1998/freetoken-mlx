"""Regression checks for the frozen replay archive, without loading MLX."""

import json

from verify import HERE, verify


REPLAY = HERE / "results/replay"


def _done(row):
    return next(event for event in row["trial"]["events"] if event["event"] == "done")


def test_frozen_replay_archive():
    summary = verify(REPLAY, allow_incomplete=True)
    assert len(summary) == 18
    assert sum(row["status"] == "ok" for row in summary) == 10
    assert sum(row["status"] != "ok" for row in summary) == 8

    successful = {
        (row["repeat"], row["prompt"], row["backend"]): json.loads(
            (REPLAY / row["file"]).read_bytes()
        )
        for row in summary
        if row["status"] == "ok"
    }
    matched = {
        (repeat, prompt)
        for repeat, prompt, _ in successful
        if (repeat, prompt, "ft") in successful and (repeat, prompt, "metal") in successful
    }
    assert matched == {(0, "en"), (1, "en"), (0, "zh"), (1, "zh"), (0, "code")}

    positions = 0
    for repeat, prompt in matched:
        ft = _done(successful[repeat, prompt, "ft"])
        metal = _done(successful[repeat, prompt, "metal"])
        assert ft["top1_ids"] == metal["top1_ids"]
        positions += len(ft["top1_ids"])
        assert max(abs(a - b) for a, b in zip(ft["chosen_logprobs"], metal["chosen_logprobs"])) == 0.015625
        assert ft["cache"]["hits"] == metal["cache"]["hits"] == 0
        assert ft["mlx_peak_bytes"] < metal["mlx_peak_bytes"]
        assert ft["process_after_decode"]["lifetime_peak_footprint_bytes"] < metal[
            "process_after_decode"
        ]["lifetime_peak_footprint_bytes"]
    assert positions == 160

    for backend in ("ft", "metal"):
        done = _done(successful[0, "code", backend])
        assert [i + 1 for i, (actual, top1) in enumerate(zip(done["token_ids"], done["top1_ids"])) if actual != top1] == [26]
