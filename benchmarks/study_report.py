"""Pool matched mixed-shape trials; compute lifecycle and service-time payback separately."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean, median

from benchmarks.report import aggregate, dist, read_json, read_lines, validate_manifest

ARMS = ("eager", "full", "dynamic", "hotshape")
SHAPES = {(512, 512): 30, (768, 512): 10}
RUNTIME_MATCH = (
    "model_id",
    "model_revision",
    "dtype",
    "device",
    "warmup_batch_size",
    "warmup_width",
    "warmup_height",
    "max_oom_retries",
    "max_worker_restarts",
)
IGNORED_SETTINGS = {
    "label",
    "seed",
    "compile",
    "compiled_only",
    "compiled_policy",
    "compile_strategy",
    "isolate_compile_cache",
}


def load_trial(root: Path, block: int, arm: str) -> tuple:
    path = root / f"block-{block}" / arm
    plan = read_json(path / "experiment.json")
    if len(plan["plan"]) != 1 or plan["backend"] != "cuda" or not plan["gpu"]:
        raise ValueError(f"{path}: expected one real CUDA trial")
    (cfg,) = plan["plan"]
    trial = path / cfg["name"]
    r = read_json(trial / "run.json")
    rows = sorted(read_lines(trial / "requests.jsonl"), key=lambda x: x["sample"])
    validate_manifest(plan, cfg, r, rows)
    if r["status"] != "completed" or r["steady_seconds"] <= 0:
        raise ValueError(f"{path}: trial was not completed")
    if cfg["policy"] != "sequential" or cfg["compile"] != (arm != "eager"):
        raise ValueError(f"{path}: wrong inference or dispatch policy")
    if (
        len(rows) != 40
        or Counter((x["requested_width"], x["requested_height"]) for x in rows) != SHAPES
    ):
        raise ValueError(f"{path}: wrong request mix")
    info = r["cold"]["service_info"]
    if arm != "eager" and info.get("compile_strategy") != arm:
        raise ValueError(f"{path}: wrong compile strategy")
    if plan["settings"]["seed"] != 431700 + block:
        raise ValueError(f"{path}: incorrect seed")
    if len(r["cold"].get("precondition_requests", [])) != 12:
        raise ValueError(f"{path}: incorrect preconditioning")
    return plan, (cfg, r, rows, read_lines(trial / "gpu.jsonl"))


def provenance(plan: dict, trial: tuple) -> dict:
    info = trial[1]["cold"]["service_info"]
    return {
        "software": plan["software"],
        "gpu": {k: v for k, v in plan["gpu"].items() if k != "uuid"},
        "code": plan["source_sha256"],
        "settings": {k: v for k, v in plan["settings"].items() if k not in IGNORED_SETTINGS},
        "runtime": {k: info[k] for k in RUNTIME_MATCH},
    }


def busy_per_image(runs: list[tuple]) -> float | None:
    rows = [x for _, _, raw, _ in runs for x in raw]
    if not rows or any(
        not x["success"] or x.get("batch_size") != 1 or x.get("inference_ms") is None for x in rows
    ):
        return None
    return mean(x["inference_ms"] for x in rows) / 1000


def cold_seconds(run: tuple) -> float:
    cold = run[1]["cold"]
    return cold["ready_observed_seconds"] + cold["precondition_seconds"]


def payback(overhead_s: float, saved_s: float | None) -> int | None:
    """Equal-rate payback in successful requests; None if no marginal saving is measured."""
    if saved_s is None or saved_s <= 1e-9:
        return None
    return max(0, math.ceil(overhead_s / saved_s))


def paired_quality(reference: list[tuple], current: list[tuple]) -> dict:
    pairs, identical = Counter(), Counter()
    for (_, _, a, _), (_, _, b, _) in zip(reference, current, strict=True):
        for x, y in zip(a, b, strict=True):
            if not (x["success"] and y["success"]):
                continue
            shape = f"{x['requested_width']}x{x['requested_height']}"
            pairs[shape] += 1
            identical[shape] += x["pixel_sha256"] == y["pixel_sha256"]
    return {
        "paired_valid": sum(pairs.values()),
        "pixel_identical": sum(identical.values()),
        "by_shape": {s: {"paired_valid": pairs[s], "pixel_identical": identical[s]} for s in pairs},
    }


def collect(root: Path) -> dict:
    with (root / "study.tsv").open() as f:
        log = list(csv.DictReader(f, delimiter="\t"))
    states = {(int(r["block"]), r["arm"]): r["status"] for r in log}
    if len(states) != len(log) or set(states) - {(b, a) for b in range(4) for a in ARMS}:
        raise ValueError("Unexpected or duplicate trial records")
    refs, missing, valid = {}, [], {}
    base = None
    for block in range(4):
        for arm in ARMS:
            status = states.get((block, arm), "not recorded")
            if status != "complete":
                missing.append({"arm": arm, "block": block, "status": status})
                continue
            plan, trial = load_trial(root, block, arm)
            p = provenance(plan, trial)
            if base is None:
                base = p
            if base != p:
                raise ValueError(f"Configuration differs: {block} {arm}")
            trace = plan["workloads"]
            if block in refs and refs[block] != trace:
                raise ValueError(f"Unpaired trace: {block} {arm}")
            refs[block] = trace
            valid[block, arm] = trial
    matched = [b for b in range(4) if all((b, a) in valid for a in ARMS)]
    if not matched or base is None:
        return {
            "schema": 1,
            "provenance": base,
            "matched_blocks": matched,
            "missing": missing,
            "completed_trials": len(valid),
            "arms": {},
        }
    rate = base["settings"]["usd_per_hour"]
    if not rate or rate <= 0:
        raise ValueError("Need documented positive rate")
    refs = [valid[b, "eager"] for b in matched]
    ref_agg = aggregate(refs, {})
    ref_busy = busy_per_image(refs)
    result = {}
    for arm in ARMS:
        trials = [valid[b, arm] for b in matched]
        a = aggregate(trials, {})
        n = a["successful"]
        a["estimated_steady_usd_per_success"] = (
            rate * a["steady_seconds"] / (3600 * n) if n else None
        )
        a["steady_gpu_memory_peak_mib"] = a["estimated_sampled_gpu_mem_peak_mib"]
        a["all_phase_gpu_memory_peak_mib"] = max(
            (
                g["memory_used_mib"]
                for _, _, _, gpu in trials
                for g in gpu
                if g.get("memory_used_mib") is not None
            ),
            default=None,
        )
        a["matched_output"] = paired_quality(refs, trials)
        a["combined_cold_seconds"] = dist([cold_seconds(r) for r in trials])
        a["paired_compilation_first_run_minus_eager_warmup_seconds"] = (
            dist(
                [
                    run[1]["cold"]["service_info"]["compile_first_run_seconds"]
                    - ref[1]["cold"]["service_info"]["warmup_seconds"]
                    for run, ref in zip(trials, refs, strict=True)
                ]
            )
            if arm != "eager"
            else None
        )
        cold_overhead = median(
            [cold_seconds(run) - cold_seconds(ref) for run, ref in zip(trials, refs, strict=True)]
        )
        saving_at_load = (
            (ref_agg["steady_seconds"] / ref_agg["successful"] - a["steady_seconds"] / n)
            if n and ref_agg["successful"]
            else None
        )
        busy = busy_per_image(trials)
        saving_busy = ref_busy - busy if ref_busy is not None and busy is not None else None
        a["break_even"] = {
            "paired_median_added_cold_seconds": cold_overhead,
            "busy_server_inference_seconds_per_success": busy,
            "measured_trace_steady_seconds_saved_per_success": saving_at_load,
            "measured_trace_requests": payback(cold_overhead, saving_at_load)
            if arm != "eager"
            else None,
            "projected_saturated_seconds_saved_per_success": saving_busy,
            "projected_saturated_requests": payback(cold_overhead, saving_busy)
            if arm != "eager"
            else None,
        }
        a["per_block"] = []
        for b, trial, ref in zip(matched, trials, refs, strict=True):
            _, r, rows, _ = trial
            cold, ref_cold = r["cold"], ref[1]["cold"]
            bef, after = cold["service_info"], cold.get("service_info_after_workload", {})
            a["per_block"].append(
                {
                    "block": b,
                    "workload_sha256": trial[0]["workload_sha256"],
                    "steady_seconds": r["steady_seconds"],
                    "allocated_seconds": r["allocated_seconds"],
                    "ready_seconds": cold["ready_observed_seconds"],
                    "precondition_seconds": cold["precondition_seconds"],
                    "compile_first_execution_seconds": bef.get("compile_first_run_seconds"),
                    "cold_overhead_vs_eager_seconds": cold_seconds(trial) - cold_seconds(ref),
                    "precondition_successes": sum(
                        x["success"] for x in cold["precondition_requests"]
                    ),
                    "precondition_retries": sum(
                        x.get("retries") or 0 for x in cold["precondition_requests"]
                    ),
                    "eager_precondition_successes": sum(
                        x["success"] for x in ref_cold["precondition_requests"]
                    ),
                    "latency_ms": dist([x["latency_ms"] for x in rows if x["success"]]),
                    "valid": r["successful_images"],
                    "graphs_after_warmup": bef.get("compile_graphs_after_warmup"),
                    "graphs_after_workload": after.get("compile_graphs_current"),
                    "restarts": after.get("restart_count"),
                    "route_counts": dict(
                        Counter(x.get("compile_route", "unreported") for x in rows)
                    ),
                    "sampled_steady_gpu_peak_mib": max(
                        (
                            g["memory_used_mib"]
                            for g in trial[3]
                            if g.get("phase") == "steady" and g.get("memory_used_mib") is not None
                        ),
                        default=None,
                    ),
                }
            )
        result[arm] = a
    return {
        "schema": 1,
        "provenance": base,
        "matched_blocks": matched,
        "missing": missing,
        "completed_trials": len(valid),
        "arms": result,
        "scope": "Same-GPU, strict fully matched blocks, successful HTTP latency (nearest rank).",
        "cost_basis": "Steady is offered window plus drain; inclusive is local worker spawn to "
        "shutdown, excluding provider boot/download/between-trial idle. "
        "Per-strategy values are estimates, not billed amounts.",
        "break_even_basis": "Equal rate; median paired cold-to-ready + precondition difference "
        "over observed seconds saved per valid image. Sustained single-image "
        "server execution is a separate saturation projection, not a load test.",
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    args.out.write_text(json.dumps(collect(args.study), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
