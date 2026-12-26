"""Pair by workload and round. Never impute a missing arm or pool cache states."""

from __future__ import annotations

from collections import defaultdict
from statistics import fmean, median

from paired_protocol import require, schedule
from review import inspect


def differences(a, b):
    gap = [abs(x - y) for x, y in zip(a, b, strict=True)]
    return {"n": len(gap), "mean_absolute": fmean(gap), "maximum_absolute": max(gap)}


def mismatches(a, b):
    indices = [i + 1 for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
    return {
        "n": len(a),
        "disagreements": len(indices),
        "first_one_based": indices[0] if indices else None,
    }


def diagnostic(key, a, b):
    if key == "wiki":
        flips = [
            {
                "window": i // 32 + 1,
                "position": i % 32 + 1,
                "ft_margin": a["top_two_margins"][i],
                "baseline_margin": b["top_two_margins"][i],
            }
            for i in range(512)
            if a["top1_ids"][i] != b["top1_ids"][i]
        ]
        window_gaps = [
            fmean(b["target_logprobs"][i : i + 32])
            - fmean(a["target_logprobs"][i : i + 32])
            for i in range(0, 512, 32)
        ]
        return {
            "target_logprobs": differences(a["target_logprobs"], b["target_logprobs"]),
            "changed_positions": flips,
            "paired_window_nll_deltas": window_gaps,
            "top1": mismatches(a["top1_ids"], b["top1_ids"]),
            "ft_nll": a["nll"],
            "baseline_nll": b["nll"],
            "ft_ppl": a["ppl"],
            "baseline_ppl": b["ppl"],
            "delta_nll": a["nll"] - b["nll"],
            "ppl_ratio": a["ppl"] / b["ppl"],
        }

    def choices(r):
        return [v for item in r["rows"] for v in item["log_likelihoods"]]

    return dict(
        log_likelihoods=differences(choices(a), choices(b)),
        ft_accuracy=a["acc"],
        baseline_accuracy=b["acc"],
        ft_normalized=a["acc_norm"],
        baseline_normalized=b["acc_norm"],
        **{
            key: mismatches([r[key] for r in a["rows"]], [r[key] for r in b["rows"]])
            for key in ("prediction", "normalized")
        },
    )


def compare(stage, job, arms):
    key = job["key"]
    a, b = arms["ft"], arms[stage["baseline"]]
    details, valid = [], True
    for left, right in zip(a, b, strict=True):
        require(left["input_sha256"] == right["input_sha256"], "unpaired inputs")
        if stage["phase"] == "quality":
            details.append(diagnostic(key, left, right))
        elif stage["phase"].startswith("silicon"):
            same = all(
                left[x] == right[x] == a[0][x] == b[0][x]
                for x in (
                    "output_sha256",
                    "content_sha256",
                    "completion_tokens",
                    "finish_reason",
                )
            )
            details.append(
                {
                    "exact_output": same,
                    "ft_tokens": left["completion_tokens"],
                    "baseline_tokens": right["completion_tokens"],
                }
            )
            valid &= same
        else:
            diff = mismatches(left["token_ids"], right["token_ids"])
            valid &= (
                diff["disagreements"] == 0 and left["token_ids"] == a[0]["token_ids"]
            )
            detail = {"output": diff}
            if stage["phase"] in ("pilot", "replay"):
                detail["top1"] = mismatches(left["top1_ids"], right["top1_ids"])
                detail["chosen_logprobs"] = differences(
                    left["chosen_logprobs"], right["chosen_logprobs"]
                )
            details.append(detail)
    return {
        "phase": stage["phase"],
        "round": job["round"],
        "key": key,
        "same_history": valid,
        "samples": details,
    }


def metrics(record, row, initial_swap):
    trial = record["trial"]
    events, probes = trial["events"], record["probes"]
    end = events[-1]["process"]
    c = row["counters"]
    return dict(
        ttft_s=row["ttft_s"],
        decode_tps=row["decode_tps"],
        request_disk_read_bytes=c["disk_read_bytes"],
        request_mlx_peak_bytes=c["mlx_peak_bytes"],
        process_load_s=events[1]["load_ns"] / 1e9,
        process_footprint_peak_bytes=max(
            trial["peak_footprint_bytes"], end["lifetime_peak_footprint_bytes"]
        ),
        process_rss_peak_bytes=end["lifetime_peak_rss_bytes"],
        process_mlx_peak_bytes=max(
            [events[1]["peak_mlx_bytes"]]
            + [r["counters"]["mlx_peak_bytes"] for r in events[-1]["samples"]]
        ),
        process_disk_read_bytes=end["diskio_bytesread"]
        - events[0]["process"]["diskio_bytesread"],
        system_used_high_bytes=max(p["used_bytes"] for p in probes),
        system_available_low_bytes=min(p["available_bytes"] for p in probes),
        system_swap_growth_mib=max(
            0.0, max(p["swap_used_mib"] - initial_swap for p in probes)
        ),
        pages_resident_before=record["pages_before"]["fraction"],
        **{
            k: row[k]
            for k in ("upstream_generation_tps", "upstream_prompt_tps")
            if k in row
        },
    )


def aggregate(pairs):
    """Matched medians and full ranges. No speedup inference from tiny samples."""
    result = {}
    for key in pairs[0][0]:
        a = [left[key] for left, right in pairs]
        b = [right[key] for left, right in pairs]
        ratios = [x / y for x, y in zip(a, b, strict=True)] if min(b) > 0 else []
        result[key] = {
            "ft_median": median(a),
            "baseline_median": median(b),
            "ft_range": [min(a), max(a)],
            "baseline_range": [min(b), max(b)],
            "paired_ft_over_baseline": median(ratios) if ratios else None,
            "paired_ratios": ratios or None,
            "paired_deltas": [x - y for x, y in zip(a, b)],
        }
    return {"n": len(pairs), "metrics": result}


def review(spec, records, initial_swap, data=None):
    order = schedule(spec)
    require(len(records) <= len(order), "unexpected extra attempt")
    checks, table = [], defaultdict(list)
    prior = {}
    counts = defaultdict(int)
    fail = None
    for i, record in enumerate(records):
        stage, job = order[i]
        require(
            record["job"] == job and record["phase"] == stage["phase"],
            "unexpected attempt",
        )
        if record["reason"]:
            require(i == len(records) - 1, "continued after guard refusal")
            fail = record["reason"]
            break
        samples = inspect(record, stage, job, initial_swap, data)
        counts[stage["phase"]] += 1
        if i % 2 == 0:
            arms, trials = {}, {}
        arms[job["arm"]] = samples
        trials[job["arm"]] = record
        if i % 2 == 0:
            continue
        check = compare(stage, job, arms)
        if stage["phase"] != "quality":
            # Catch two arms drifting together between rounds, including EOS.
            key = stage["phase"], job["key"]
            sample = arms["ft"][0]
            identity = (
                (
                    sample["output_sha256"],
                    sample["content_sha256"],
                    sample["completion_tokens"],
                    sample["finish_reason"],
                )
                if stage["phase"].startswith("silicon")
                else sample["token_ids"]
            )
            stable = prior.setdefault(key, identity) == identity
            check["stable_across_rounds"] = stable
        else:
            stable = True
        checks.append(check)
        if not check["same_history"] or not stable:
            require(i == len(records) - 1, "continued after token divergence")
            fail = "output_divergence"
            break
        if stage["phase"] not in ("replay", "apple", "apple-long", "silicon-panel"):
            continue
        for j in range(2):
            state = "fresh_process" if j == 0 else "repeat_new_kv"
            table[(job["key"], state)].append(
                tuple(
                    metrics(trials[arm], arms[arm][j], initial_swap)
                    for arm in ("ft", spec["baseline"])
                )
            )
    done = not fail and len(records) == len(order)
    paired = {}
    if done:
        for (key, state), pairs in table.items():
            require(len(pairs) == spec["trials_per_key"], "incomplete matched pairs")
            paired.setdefault(key, {})[state] = aggregate(pairs)
    return {
        "status": fail or ("complete" if done else "incomplete"),
        "complete": done,
        "workers_expected": len(order),
        "attempted": len(records),
        "successful_by_phase": dict(counts),
        "not_attempted": len(order) - len(records),
        "checks": checks,
        "summaries": paired,
    }
