"""Check trial validation with the archived matched pilot, without loading MLX."""

import json
import shutil

import pytest

from verify import HERE, check_manifest, check_row, verify

PILOT = HERE / "results/bounded-pilot"


def read(name):
    return json.loads((PILOT / name).read_bytes())


@pytest.mark.parametrize("name", ["00-ft-en.json", "01-metal-en.json"])
def test_paired_pilot(name):
    manifest = read("manifest.json")
    check_manifest(manifest)
    assert check_row(read(name), manifest)["decode_tps"] > 0


@pytest.mark.parametrize("key", ["ttft_s", "decode_tps", "mlx_peak_bytes", "token_ids_sha256"])
def test_corrupt_summary(key):
    row = read("00-ft-en.json")
    row["trial"]["events"][-1][key] = 0
    with pytest.raises(AssertionError):
        check_row(row, read("manifest.json"))


def test_unequal_retained_bytes():
    row = read("01-metal-en.json")
    row["trial"]["events"][-1]["cache"]["retained_bytes"] = 256 << 20
    with pytest.raises(AssertionError):
        check_row(row, read("manifest.json"))


def test_greedy_is_not_inferred_from_forced_ids():
    row, manifest = read("01-metal-en.json"), read("manifest.json")
    done = row["trial"]["events"][-1]
    done["top1_ids"][3] += 1
    assert check_row(row, manifest)
    manifest["mode"] = row["trial"]["events"][0]["mode"] = "greedy"
    with pytest.raises(AssertionError):
        check_row(row, manifest)


def test_partial_schedule_requires_explicit_opt_in():
    with pytest.raises(AssertionError, match="incomplete schedule"):
        verify(HERE / "results/pilot")
    assert len(verify(HERE / "results/pilot", allow_incomplete=True)) == 1


def test_pressure_bound_is_required_for_success():
    row, manifest = read("00-ft-en.json"), read("manifest.json")
    row["trial"]["min_free_pct"] = 25
    with pytest.raises(AssertionError):
        check_row(row, manifest)


def test_retry_after_launched_failure_is_rejected(tmp_path):
    source = HERE / "results/replay"
    shutil.copy(source / "manifest.json", tmp_path / "manifest.json")
    row = json.loads((source / "00-ft-en.json").read_bytes())
    row["status"] = "failed"
    row["trial"]["returncode"] = 1
    (tmp_path / "00-ft-en.json").write_text(json.dumps(row))
    retry = dict(row, resumed_commit=row["trial"].get("resumed_commit", ""), driver_sha256="bad")
    (tmp_path / "00-ft-en.retry1.json").write_text(json.dumps(retry))
    with pytest.raises(AssertionError):
        verify(tmp_path, allow_incomplete=True)


@pytest.mark.parametrize("series", ["pilot2", "pilot3"])
def test_archived_guard_stop_is_accepted(series):
    folder = HERE / "results" / series
    manifest = json.loads((folder / "manifest.json").read_bytes())
    row = json.loads(next(folder.glob("[0-9][0-9]-*.json")).read_bytes())
    check_row(row, manifest)


def test_partial_greedy_requires_complete_parity():
    folder = HERE / "results" / "greedy"
    assert len(verify(folder, allow_incomplete=True)) == 1
    with pytest.raises(AssertionError, match="incomplete schedule"):
        verify(folder, allow_incomplete=True, require_greedy_parity=True)
