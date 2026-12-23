#!/usr/bin/env python3
"""Recompute the timing table from the three-trial summaries."""

import hashlib
import json
import random
from math import floor, isclose, isfinite
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]


def require(check, context):
    if not check:
        raise ValueError(f"Inconsistent measurements for {context}")


def check_intervals(group):
    """Recompute the paired stratified bootstrap from the three-trial prompt summaries."""
    labels = group["strata"]
    groups = [[i for i, label in enumerate(labels) if label == name] for name in sorted(set(labels))]
    before, after = group["original"], group["tuned"]

    def summarize(build, chosen):
        totals = build["prompt_totals"]
        first = median(build["prompt_medians_ms"][i] for i in chosen)
        elapsed = sum(totals["decode_ns"][i] for i in chosen)
        intervals = sum(totals["intervals"][i] for i in chosen)
        return first, intervals / elapsed, elapsed + sum(totals["first_ns"][i] for i in chosen)

    def effects(chosen):
        a, b, c = summarize(before, chosen)
        x, y, z = summarize(after, chosen)
        return a / x, y / b, c / z

    rng = random.Random(20261222)
    draws = []
    for _ in range(20_000):
        sample = [i for indices in groups for i in rng.choices(indices, k=len(indices))]
        draws.append(effects(sample))
    metrics = ("ttft_factor", "decode_factor", "elapsed_factor")
    for key, point, column in zip(metrics, effects(range(len(labels))), zip(*draws), strict=True):
        ordered = sorted(column)
        got = point, ordered[500], ordered[19_499]
        expected = group["paired_95_percent"][key]
        require(all(isclose(a, b) for a, b in zip(got, expected, strict=True)), key)
    return len(draws)


def calculate(data):
    out = {}
    require(
        (data["concurrency"], data["kv_tokens"], data["mtp_drafts"], data["prompt_cache_hits"])
        == (1, 65536, 3, 0),
        "serving settings",
    )
    for length, count in (("short", 48), ("8k", 12), ("65k", 1)):
        group = data["timing"][length]
        rows = out[length] = {}
        for name in ("original", "tuned"):
            runs = group[name]["trials"]
            first = group[name]["prompt_medians_ms"]
            require(len(runs) == 3 and len(first) == count, length)
            require(all(isfinite(v) and v > 0 for v in first), length)
            for r in runs:
                require(r["intervals"] > 0 and r["decode_ns"] > 0, length)
                if length == "short":
                    require(r["intervals"] == 48 * 63, "short output length")
                if length == "65k":
                    require(r["matched"] == r["expected"] == 9, "retrieval")
            intervals = sum(r["intervals"] for r in runs)
            nanos = sum(r["decode_ns"] for r in runs)
            if length != "65k":
                totals = group[name]["prompt_totals"]
                require(len(group["strata"]) == count, "strata")
                for field in ("first_ns", "decode_ns", "intervals"):
                    values = totals[field]
                    require(len(values) == count and all(isinstance(v, int) and v > 0 for v in values), field)
                require(sum(totals["decode_ns"]) == nanos, "pooled time")
                require(sum(totals["intervals"]) == intervals, "pooled intervals")
            seconds = nanos / 1e9
            rows[name] = {
                "tps": intervals / seconds,
                "first_ms": median(first),
                "fastest_trial": max(1e9 * r["intervals"] / r["decode_ns"] for r in runs),
            }
        before, after = rows["original"], rows["tuned"]
        rows["ttft_factor"] = before["first_ms"] / after["first_ms"]
        rows["decode_factor"] = after["tps"] / before["tps"]
        if length != "65k":
            for metric in ("ttft_factor", "decode_factor"):
                point, low, high = group["paired_95_percent"][metric]
                require(low <= point <= high and isclose(point, rows[metric]), metric)
    short = data["timing"]["short"]["tuned"]["trials"]
    rounds = sum(r["rounds"] for r in short)
    per_round = sum(r["intervals"] for r in short) / rounds
    observed_ms = sum(r["decode_ns"] for r in short) / (1e6 * rounds)
    require(len(data["reference"]) == 2, "rank count")
    read_ms = max(x["read_only_ms"] for x in data["reference"])
    nominal = (
        per_round
        * data["specified_bandwidth_GBs_per_rank"]
        * 1e9
        / max(rank["modeled_bytes"] for rank in data["reference"])
    )
    out["reference"] = {
        "nominal_tps": nominal,
        "nominal_fraction": out["short"]["tuned"]["tps"] / nominal,
        "intervals_per_round": per_round,
        "observed_ms": observed_ms,
        "read_ms": read_ms,
        "conditional_tps": 1000 * per_round / read_ms,
        "read_fraction": read_ms / observed_ms,
    }
    qa = data["quality"]
    require(isclose(qa["tuned"]["f1"] - qa["original"]["f1"], qa["paired_delta_f1_95_percent"][0]), "F1")
    return out


def main():
    data = json.loads((ROOT / "measurements/benchmark.json").read_bytes())
    for rel, sha in (
        ("quant/checkpoint.json", data["checkpoint_sha256"]),
        ("measurements/gpu-tests.txt", data["gpu_tests"]["tests_sha256"]),
    ):
        require(hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == sha, rel)
    pins = json.loads((ROOT / "sources.json").read_bytes())
    require(pins["trees"]["tuned"][1] == data["gpu_tests"]["source"], "recipe revision")
    rows = calculate(data)
    print("prompt  first token (ms)       pooled decode (tok/s)   speedup (first, decode)")
    for key in ("short", "8k", "65k"):
        row = rows[key]
        a, b = row["original"], row["tuned"]
        print(
            f"{key:6} {a['first_ms']:10.3f} {b['first_ms']:10.3f}    {a['tps']:8.2f}  {b['tps']:8.2f}"
            f"          {row['ttft_factor']:.2f}x    {row['decode_factor']:.2f}x"
        )
    print("Best full trials in tok/s (original, tuned), rounded down")
    for key in ("short", "8k", "65k"):
        best = [floor(rows[key][variant]["fastest_trial"] * 100) / 100 for variant in ("original", "tuned")]
        print(f"{key:6} {best[0]:.2f}  {best[1]:.2f}")
    for label in ("short", "8k"):
        n = check_intervals(data["timing"][label])
        print(f"Verified {label} paired 95% intervals with {n:,} bootstrap draws.")
    ref = rows["reference"]
    print(
        f"Short decode rounds took {ref['observed_ms']:.3f} ms at {ref['intervals_per_round']:.3f} intervals/round."
    )
    print(
        f"Read-only replay took {ref['read_ms']:.3f} ms. At fixed yield that implies "
        f"{ref['conditional_tps']:.2f} tok/s. Observed {ref['read_fraction']:.1%} of that reference."
    )
    print(
        f"At nameplate bandwidth and fixed traffic, {ref['nominal_tps']:.2f} tok/s. "
        f"Observed {ref['nominal_fraction']:.1%} of that estimate."
    )
    qa = data["quality"]
    delta, low, high = qa["paired_delta_f1_95_percent"]
    print(
        f"MultiFieldQA F1 moved from {qa['original']['f1']:.2f} to {qa['tuned']['f1']:.2f} "
        f"({delta:+.2f} points, 95% interval [{low:+.2f}, {high:+.2f}])."
    )


if __name__ == "__main__":
    main()
