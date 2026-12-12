"""Validate and summarize an experiment directory produced by benchmarks.run."""

from __future__ import annotations

import argparse
import html
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from PIL import Image, ImageChops, ImageStat

from benchmarks.workloads import describe, prompt_sha256, workload_sha256

SCHEMA = 1


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def percentile(data: list[float], p: float) -> float | None:
    """Nearest-rank order statistic; no interpolated/fabricated samples."""
    if not data:
        return None
    return sorted(data)[max(0, math.ceil(p * len(data)) - 1)]


def dist(values: list[float]) -> dict:
    return {
        "n": len(values),
        "p50": percentile(values, 0.5),
        "p95": percentile(values, 0.95),
        "p99": percentile(values, 0.99),
    }


def div(n: float, d: float) -> float | None:
    return n / d if d > 0 else None


def numeric(d: dict, key: str) -> float | None:
    x = d.get(key)
    return (
        x if isinstance(x, (float, int)) and not isinstance(x, bool) and math.isfinite(x) else None
    )


def numbers(rows: list[dict], key: str) -> list[float]:
    return [n for row in rows if (n := numeric(row, key)) is not None]


def validate_manifest(plan: dict, config: dict, result: dict, rows: list[dict]) -> None:
    for name in ("name", "block", "rate", "policy", "compile", "repetition", "workload_sha256"):
        if config.get(name) != result.get(name):
            raise ValueError(f"run identity mismatch: {config['name']} {name}")
    workload = plan["workloads"][config["block"]]
    digest = workload_sha256(workload)
    if not (
        digest == config["workload_sha256"]
        and len(workload)
        == result["offered_requests_planned"]
        == result["settled_requests"]
        == len(rows)
    ):
        raise ValueError(f"mismatched workload/replay count: {config['name']}")
    if sorted((x["sample"], x["seed"], x["target_s"]) for x in rows) != [
        (x["sample"], x["seed"], x["at_seconds"]) for x in workload
    ]:
        raise ValueError("Requests do not match the frozen workload.")
    if "traces" in plan:
        expected = describe(workload, plan["trace_config"]["kind"], plan["settings"]["seconds"])
        declared = plan["traces"][config["block"]]
        if (
            expected != declared
            or config.get("trace_id") != expected["trace_id"]
            or result.get("trace_id") != expected["trace_id"]
        ):
            raise ValueError(f"Trace metadata mismatch: {config['name']}")
        by_sample = {row["sample"]: row for row in rows}
        seen = set()
        for job in workload:
            row = by_sample[job["sample"]]
            want = (job["width"], job["height"], job["steps"], prompt_sha256(job["prompt"]))
            observed = tuple(
                row.get(k)
                for k in ("requested_width", "requested_height", "requested_steps", "prompt_sha256")
            )
            if observed != want:
                raise ValueError(f"Transport request does not match trace in {config['name']}")
            dimensions = row.get("image_width"), row.get("image_height")
            if row["success"] and dimensions != want[:2]:
                raise ValueError(f"Successful PNG size does not match trace in {config['name']}")
            if expected["kind"] == "bursty":
                repeated = job["prompt"] in seen
                if (
                    job.get("prompt_seen_earlier_in_trace") is not repeated
                    or row.get("prompt_seen_earlier_in_trace") is not repeated
                    or row.get("burst") != job["burst"]
                ):
                    raise ValueError(f"Prompt trace markers do not match in {config['name']}")
                seen.add(job["prompt"])
    if any(
        row["success"] is True and (not row.get("pixel_sha256") or row.get("status") != 200)
        for row in rows
    ) or result["successful_images"] != sum(r["success"] is True for r in rows):
        raise ValueError("Successful image hash/status/count mismatch.")
    info = result["cold"]["service_info"]
    if (
        info.get("backend") != plan["backend"]
        or info.get("policy") != config["policy"]
        or info.get("compile") is not config["compile"]
    ):
        raise ValueError("Backend configuration mismatch.")
    requested_strategy = plan["settings"].get("compile_strategy")
    observed_strategy = info.get("compile_strategy")
    if config["compile"] and requested_strategy and observed_strategy is not None:
        if observed_strategy != requested_strategy:
            raise ValueError(f"Runtime compile strategy mismatch: {config['name']}")
    if plan["backend"] == "cuda" and (
        not info.get("actually_loaded_model")
        or not info.get("model_revision")
        or not info.get("model_id")
    ):
        raise ValueError("Missing actual CUDA model provenance.")
    for key in ("max_batch", "batch_window_ms", "queue_capacity", "request_timeout_seconds"):
        setting = "timeout" if key == "request_timeout_seconds" else key
        observed = info.get(key)
        expected = plan["settings"].get(setting)
        if observed != expected and not (
            key == "max_batch" and observed == 1 and config["policy"] == "sequential"
        ):
            raise ValueError(f"Incompatible runtime config for {key}: {observed} != {expected}")


def image_diff(out: Path, base: tuple, current: tuple) -> list[dict]:
    bcfg, _, brows, _ = base
    ccfg, _, crows, _ = current
    baseline = {p["sample"]: p for p in brows if p["success"]}
    outrows = []
    for row in crows:
        b = baseline.get(row["sample"])
        if not row["success"] or not b:
            continue
        item = {
            "block": ccfg["block"],
            "variant": ccfg["name"],
            "baseline": bcfg["name"],
            "sample": row["sample"],
            "same_pixels": row["pixel_sha256"] == b["pixel_sha256"],
        }
        if row.get("image_file") and b.get("image_file"):
            # Paths are generated by benchmark.run, but don't trust a modified manifest.
            filename = f"{row['sample']:05d}.png"
            orig = Path(bcfg["name"]) / "images" / filename
            new = Path(ccfg["name"]) / "images" / filename
            if (out / orig).is_file() and (out / new).is_file():
                with Image.open(out / orig) as x, Image.open(out / new) as y:
                    diff = ImageChops.difference(x.convert("RGB"), y.convert("RGB"))
                    item["rgb_mean_abs_delta_0_255"] = mean(ImageStat.Stat(diff).mean)
                    item["baseline_image"] = str(orig)
                    item["variant_image"] = str(new)
        outrows.append(item)
    return outrows


def outcome_breakdown(entries: list[dict], key) -> dict:
    cohorts = defaultdict(list)
    for entry in entries:
        if (tag := key(entry)) is not None:
            cohorts[tag].append(entry)
    result = {}
    for tag, subset in sorted(cohorts.items()):
        successful = [entry for entry in subset if entry["success"]]
        result[tag] = {
            "attempted": len(subset),
            "successful": len(successful),
            "failure_fraction": 1 - len(successful) / len(subset),
            "failures": dict(
                Counter(entry.get("failure", "unknown") for entry in subset if not entry["success"])
            ),
            "successful_latency_ms": dist(numbers(successful, "latency_ms")),
            "reported_response_compile_routes": dict(
                Counter(entry["compile_route"] for entry in subset if entry.get("compile_route"))
            ),
        }
    return result


def shape_key(entry: dict) -> str | None:
    w, h = entry.get("requested_width"), entry.get("requested_height")
    return f"{w}x{h}" if w is not None and h is not None else None


def prompt_repetition_key(entry: dict) -> str | None:
    v = entry.get("prompt_seen_earlier_in_trace")
    return ("repeated_in_offered_trace" if v else "new_in_offered_trace") if v is not None else None


def aggregate(runs: list[tuple], bills: dict[str, float]) -> dict[str, Any]:
    entries = [entry for _, _, records, _ in runs for entry in records]
    info = [result["cold"]["service_info"] for _, result, _, _ in runs]
    final_info = [result["cold"].get("service_info_after_workload", {}) for _, result, _, _ in runs]
    actual_cuda = all(
        record.get("actually_loaded_model") and record.get("backend") == "cuda" for record in info
    )
    success = [entry for entry in entries if entry["success"]]
    gpu = [p for _, _, _, points in runs for p in points if p.get("phase") == "steady"]
    steady_seconds = sum(r["steady_seconds"] for _, r, _, _ in runs)
    allocated_seconds = sum(r["allocated_seconds"] for _, r, _, _ in runs)
    gpu_peak = numbers(gpu, "memory_used_mib")
    gpu_util = numbers(gpu, "gpu_util_percent")
    torch_peak = numbers(final_info, "peak_torch_allocated_mib")
    estimates = [r["estimated_usd"] for _, r, _, _ in runs]
    charge = sum(estimates) if estimates and all(v is not None for v in estimates) else None
    billed = (
        sum(bills[c["name"]] for c, _, _, _ in runs)
        if all(c["name"] in bills for c, _, _, _ in runs)
        else None
    )
    n = len(success)
    retries = numbers(entries, "retries")
    return {
        "repeats": len(runs),
        "attempted": len(entries),
        "successful": n,
        "images_per_second_steady": div(n, steady_seconds),
        "successful_images_per_gpu_hour_steady": div(n * 3600, steady_seconds)
        if actual_cuda
        else None,
        "successful_images_per_gpu_hour_allocated": div(n * 3600, allocated_seconds)
        if actual_cuda
        else None,
        "steady_seconds": steady_seconds,
        "allocated_seconds": allocated_seconds,
        "success_latency_ms": dist(numbers(success, "latency_ms")),
        "all_request_latency_ms": dist(numbers(entries, "latency_ms")),
        "arrival_to_finish_ms": dist(numbers(success, "arrival_to_finish_ms")),
        "launch_lag_ms": dist(numbers(entries, "schedule_lag_ms")),
        "server_queue_ms": dist(numbers(success, "queue_ms")),
        "server_inference_ms": dist(numbers(success, "inference_ms")),
        "dispatch_batch_size": dist(numbers(success, "batch_size")),
        "failure_rate": div(len(entries) - n, len(entries)),
        "failures": dict(Counter(x.get("failure", "unknown") for x in entries if not x["success"])),
        "by_requested_shape": outcome_breakdown(entries, shape_key),
        "by_offered_prompt_repetition": outcome_breakdown(entries, prompt_repetition_key),
        "reported_retry_attempts": int(sum(retries)) if retries else None,
        "requests_reporting_retry_count": len(retries),
        "with_reported_retry_inference_ms": dist(
            [
                x["inference_ms"]
                for x in success
                if x.get("retries") and numeric(x, "inference_ms") is not None
            ]
        ),
        "gpu_util_sample_mean_percent": mean(gpu_util) if gpu_util else None,
        "gpu_util_samples": len(gpu_util),
        "gpu_zero_util_sample_fraction": div(gpu_util.count(0), len(gpu_util)),
        "process_peak_torch_allocated_mib_including_warmup": max(torch_peak)
        if torch_peak
        else None,
        "estimated_sampled_gpu_mem_peak_mib": max(gpu_peak) if gpu_peak else None,
        "steady_gpu_samples_with_memory": len(gpu_peak),
        "cold_to_ready_seconds": dist(
            numbers([r["cold"] for _, r, _, _ in runs], "ready_observed_seconds")
        ),
        "model_load_seconds": dist(numbers(info, "load_seconds")),
        "warmup_seconds": dist(numbers(info, "warmup_seconds")),
        "compile_setup_seconds": dist(numbers(info, "compile_setup_seconds")),
        "compile_first_execution_seconds": dist(numbers(info, "compile_first_run_seconds")),
        "observed_compile_routing": [
            {
                "run": cfg["name"],
                "compile_strategy": after.get("compile_strategy", before.get("compile_strategy")),
                "compile_hot_shape": after.get(
                    "compile_hot_shape", before.get("compile_hot_shape")
                ),
                "compile_route_batches": after.get("compile_route_batches"),
                "compiler_cache": result.get("compiler_cache"),
            }
            for (cfg, result, _, _), before, after in zip(runs, info, final_info, strict=True)
            if cfg["compile"] or "compile_strategy" in before or "compile_route_batches" in after
        ],
        "reported_response_compile_routes": dict(
            Counter(entry["compile_route"] for entry in entries if entry.get("compile_route"))
        ),
        "estimated_allocated_usd": charge,
        "estimated_usd_per_success": div(charge, n) if charge is not None else None,
        "estimated_usd_per_thousand_successes": div(charge * 1000, n)
        if charge is not None
        else None,
        "actual_billed_usd": billed,
        "actual_billed_usd_per_success": div(billed, n) if billed is not None else None,
        "actual_billed_usd_per_thousand_successes": div(billed * 1000, n)
        if billed is not None
        else None,
    }


def assembled(out: Path, billed: dict | None = None) -> dict:
    plan = read_json(out / "experiment.json")
    if plan.get("schema") != SCHEMA:
        raise ValueError("Unsupported version.")
    listed = {v["name"] for v in plan["plan"]}
    bills = {}
    if billed:
        if plan["backend"] != "cuda" or billed.get("currency") != "USD" or not billed.get("basis"):
            raise ValueError(
                "Supply USD billed charges with independent attribution basis for CUDA only."
            )
        bills = billed["charges"]
        if not set(bills).issubset(listed) or any(
            numeric(bills, k) is None or bills[k] < 0 for k in bills
        ):
            raise ValueError("Billed charges must be finite and nonnegative for known case names.")
    groups: dict[tuple, list] = defaultdict(list)
    by_block = {}
    missing = []
    model = None
    for c in plan["plan"]:
        # Allowed names are those generated by the deterministic matrix planner.
        run_dir = out / c["name"]
        if run_dir.parent != out or Path(c["name"]).name != c["name"]:
            raise ValueError("Unexpected run path.")
        if not (run_dir / "run.json").is_file():
            missing.append({"run": c["name"], "reason": "not recorded"})
            continue
        result = read_json(run_dir / "run.json")
        if result.get("status") != "completed":
            missing.append({"run": c["name"], "reason": "invalid run; inspect run.json"})
            continue
        observed = read_lines(run_dir / "requests.jsonl")
        validate_manifest(plan, c, result, observed)
        info = result["cold"]["service_info"]
        this_model = tuple(info.get(k) for k in ("model_id", "model_revision", "dtype", "device"))
        if model is None:
            model = this_model
        if this_model != model:
            raise ValueError("Cannot pool incompatible model/device/precision runs.")
        gpu = read_lines(run_dir / "gpu.jsonl") if (run_dir / "gpu.jsonl").is_file() else []
        entry = (c, result, observed, gpu)
        groups[(c["rate"], c["policy"], c["compile"])].append(entry)
        by_block[(c["block"], c["policy"], c["compile"])] = entry
    pooled = [
        {"rate": k[0], "policy": k[1], "compile": k[2], **aggregate(v, bills)}
        for k, v in sorted(groups.items())
    ]
    limits = (plan["settings"].get("p95_limit_ms"), plan["settings"].get("max_failure_fraction"))
    for entry in pooled:
        p95 = entry["success_latency_ms"]["p95"]
        failure = entry["failure_rate"]
        entry["within_experiment_slo"] = (
            p95 is not None and p95 <= limits[0] and failure is not None and failure <= limits[1]
            if all(value is not None for value in limits) and plan["backend"] == "cuda"
            else None
        )
    matched = []
    quality = []
    for key, variants in sorted(groups.items()):
        if key[1] == "sequential" and not key[2]:
            continue
        comparison_policies = ["sequential"]
        if key[1] == "adaptive" or key[2] and key[1] == "fixed":
            comparison_policies.append("fixed")
        if key[2] and key[1] not in comparison_policies:
            comparison_policies.append(key[1])
        for baseline_policy in comparison_policies:
            pairs = [
                (by_block[(x[0]["block"], baseline_policy, False)], x)
                for x in variants
                if (x[0]["block"], baseline_policy, False) in by_block
            ]
            if not pairs:
                continue
            comparison = {
                "rate": key[0],
                "policy": key[1],
                "compile": key[2],
                "baseline_policy": baseline_policy,
                "baseline_compile": False,
                "pairs": [],
            }
            for baseline, variant in pairs:
                b, v = aggregate([baseline], bills), aggregate([variant], bills)
                bps, vps = b["images_per_second_steady"], v["images_per_second_steady"]
                comparison["pairs"].append(
                    {
                        "block": baseline[0]["block"],
                        "baseline_images_per_second": bps,
                        "variant_images_per_second": vps,
                        "relative_throughput_percent": (vps / bps - 1) * 100
                        if bps and vps is not None
                        else None,
                        "p95_success_latency_ms_baseline": b["success_latency_ms"]["p95"],
                        "p95_success_latency_ms_variant": v["success_latency_ms"]["p95"],
                        "baseline_failure_rate": b["failure_rate"],
                        "variant_failure_rate": v["failure_rate"],
                        "baseline_estimated_usd_per_thousand": b[
                            "estimated_usd_per_thousand_successes"
                        ],
                        "variant_estimated_usd_per_thousand": v[
                            "estimated_usd_per_thousand_successes"
                        ],
                    }
                )
                quality.extend(image_diff(out, baseline, variant))
            matched.append(comparison)
    return {
        "schema": SCHEMA,
        "backend": plan["backend"],
        "conditions": plan["settings"],
        "traces": plan.get("traces", {}),
        "trace_config": plan.get("trace_config"),
        "treatment": plan.get("treatment"),
        "model": model,
        "hardware": plan["gpu"],
        "software": plan["software"],
        "source_sha256": plan["source_sha256"],
        "comparisons": matched,
        "pooled": pooled,
        "failed_or_unrecorded_runs": missing,
        "quality_pairs": quality,
        "billed_cost_basis": billed.get("basis") if billed else None,
    }


def show(x: float | None, digits: int = 2) -> str:
    return "—" if x is None else f"{x:.{digits}f}"


def label(row: dict) -> str:
    return row["policy"] + (" + compile" if row["compile"] else "")


def markdown(report: dict) -> str:
    mode = "CUDA" if report["backend"] == "cuda" else "CPU stub; not a FLUX benchmark"
    lines = [
        f"# Benchmark summary: {mode}",
        "",
        "Variants are pooled only within the same offered rate. The JSON report includes each matched block.",
        "",
        "| Offered req/s | Variant | Runs | OK / total | OK img/s | p50 ms | p95 ms | p99 ms | Mean sampled GPU % | Peak sampled GPU MiB | Est. USD/1000 OK | Billed USD/1000 OK | Meets test limits |",
        "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for x in report["pooled"]:
        latency = x["success_latency_ms"]
        line = [
            x["rate"],
            label(x),
            x["repeats"],
            f"{x['successful']}/{x['attempted']}",
            show(x["images_per_second_steady"], 4),
            show(latency["p50"]),
            show(latency["p95"]),
            show(latency["p99"]),
            show(x["gpu_util_sample_mean_percent"]),
            show(x["estimated_sampled_gpu_mem_peak_mib"], 0),
            show(x["estimated_usd_per_thousand_successes"], 4),
            show(x["actual_billed_usd_per_thousand_successes"], 4),
            {None: "—", True: "yes", False: "no"}[x["within_experiment_slo"]],
        ]
        lines.append("| " + " | ".join(map(str, line)) + " |")
    if (report.get("trace_config") or {}).get("kind") == "bursty":
        traces = report["traces"]
        fractions = sorted({f"{row['exact_text_repeat_fraction']:.0%}" for row in traces.values()})
        lines += [
            "",
            f"**Workload:** synthetic burst trace; offered exact-text repeat fraction "
            f"{', '.join(fractions)} across blocks. This is not measured cache hit rate.",
            "See summary.json for per-trace IDs, shape mix, and outcomes by shape and repetition.",
        ]
    if (treatment := report.get("treatment")) and (
        treatment.get("label")
        or treatment.get("requested_prompt_cache_entries") is not None
        or treatment.get("requested_compile_strategy")
    ):
        # JSON contains full treatment text; avoid inserting Markdown from arbitrary labels.
        entries = treatment["requested_prompt_cache_entries"]
        lines += [
            "",
            "A treatment label is recorded in summary.json. "
            f"Requested cache entries: {entries if entries is not None else 'not set'}. "
            "A requested setting alone does not prove activation.",
        ]
        if treatment.get("requested_compile_strategy"):
            lines += [
                f"Requested compile strategy: {treatment['requested_compile_strategy']}.",
                "See observed_compile_routing in JSON for reported strategy, batch counts and "
                "local cache isolation. Route counts are not compiled-kernel or graph counts.",
            ]
    if report["backend"] == "cuda":
        lim = report["conditions"]
        lines += [
            "",
            "Acceptance limits recorded before running: "
            f"p95 ≤ {show(lim.get('p95_limit_ms'))} ms; "
            f"failure fraction ≤ {show(lim.get('max_failure_fraction'))}. "
            "These are test criteria, not a production SLA.",
        ]
    if report["failed_or_unrecorded_runs"]:
        lines += [
            "",
            f"**Incomplete matrix:** {len(report['failed_or_unrecorded_runs'])} planned runs "
            "failed or were not recorded. Inspect the JSON before drawing conclusions.",
        ]
    if any(r["repeats"] < 3 or r["successful"] < 100 for r in report["pooled"]):
        lines += [
            "",
            "**Small sample:** fewer than three repeats or 100 successful requests "
            "in at least one cell. Treat p99 as exploratory.",
        ]
    lines += [
        "",
        "Percentiles use nearest rank and refer to successful client HTTP requests. "
        "All-status latency, queue time, inference time, retry counts and failures are in JSON.",
        "The client validates every PNG. Matched hashes/deltas are diagnostic only; review retained "
        "matched images for prompt fidelity and artifacts. Pixel changes do not establish a quality loss.",
        "Host launch lag and queue admission failures can distort throughput. Review raw JSONL.",
        "Device samples are not allocator peaks, can miss transients, and may include external allocations.",
        "Estimated cost covers the measured worker lifetime at the quoted GPU rate. "
        "Billed cost is only shown if an independently attributed invoice amount was supplied. "
        "Cold startup, extra warm-up and shutdown are excluded from steady throughput but counted in the estimate.",
        "",
        "The first compiled execution includes execution itself. A clean process is not a clean compiler "
        "disk cache; note reuse vs a new cache before calling a compilation result cold.",
        "",
    ]
    return "\n".join(lines)


def svg(report: dict) -> str:
    rows = report["pooled"]
    h = 100 + 44 * len(rows)
    esc = html.escape
    caption = "CUDA experiment" if report["backend"] == "cuda" else "CPU stub smoke only"
    chunks = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="950" height="{h}" viewBox="0 0 950 {h}">',
        f'<rect width="950" height="{h}" fill="#101827"/>',
        '<g fill="#dbe5f3" font-family="monospace">',
        f'<text x="26" y="32" font-size="17">FLUX Efficiency Lab · {esc(caption)}</text>',
        '<text x="26" y="59" font-size="12">Offered req/s · variant</text>',
        '<text x="310" y="59" font-size="12">Success images/s</text>',
        '<text x="635" y="59" font-size="12">Success P95 (ms)</text>',
    ]
    cols = [
        (310, [r["images_per_second_steady"] for r in rows], "#57cfae"),
        (635, [r["success_latency_ms"]["p95"] for r in rows], "#f4ad70"),
    ]
    scales = [max([v for v in values if v is not None] + [1e-9]) for _, values, _ in cols]
    for i, r in enumerate(rows):
        y = 82 + i * 44
        chunks.append(
            f'<text x="26" y="{y + 13}" font-size="12">{r["rate"]:g} · {esc(label(r))}</text>'
        )
        for (x, values, col), scale in zip(cols, scales):
            value = values[i]
            if value is not None:
                chunks.append(
                    f'<rect x="{x}" y="{y}" width="{190 * value / scale:.2f}" height="18" fill="{col}"/>'
                )
            chunks.append(
                f'<text x="{x + 199}" y="{y + 13}" font-size="12">{show(value, 3)}</text>'
            )
    chunks += ["</g>", "</svg>"]
    return "\n".join(chunks)


def cross_experiment(control: Path, treatment: Path, treatment_report: dict) -> dict:
    """Only pair runs that intentionally differed in label/cache setting, not trace."""
    if control == treatment:
        raise ValueError("Use two independent result directories.")
    c, t = (read_json(path / "experiment.json") for path in (control, treatment))
    for k in (
        "schema",
        "backend",
        "gpu",
        "software",
        "source_sha256",
        "trace_config",
        "traces",
        "plan",
    ):
        if c.get(k) != t.get(k):
            raise ValueError(f"Unmatched experiment {k}. Refusing cross-treatment comparison.")
    allowed = {"prompt_cache_entries", "label", "compile_strategy"}
    cstrategy, tstrategy = (experiment["settings"].get("compile_strategy") for experiment in (c, t))
    strategy_ab = cstrategy != tstrategy
    if strategy_ab and (
        {cstrategy, tstrategy} not in ({"full", "dynamic"}, {"full", "hotshape"})
        or any(not row["compile"] for row in t["plan"])
        or c["settings"].get("prompt_cache_entries") != t["settings"].get("prompt_cache_entries")
    ):
        raise ValueError(
            "Strategy A/B requires explicit full versus dynamic or hotshape, compiled-only cases, "
            "and the same prompt-cache setting."
        )
    csettings, tsettings = (
        {key: value for key, value in experiment["settings"].items() if key not in allowed}
        for experiment in (c, t)
    )
    if csettings != tsettings:
        raise ValueError("Experiment settings differ beyond the allowed treatment controls.")
    creport = assembled(control)
    if creport["model"] != treatment_report["model"]:
        raise ValueError("Loaded model, revision, precision, or device differ.")
    if creport["failed_or_unrecorded_runs"] or treatment_report["failed_or_unrecorded_runs"]:
        raise ValueError("An experiment is incomplete. Inspect its own report first.")
    pairs = []
    for case in t["plan"]:
        reports = []
        records = []
        for directory in (control, treatment):
            folder = directory / case["name"]
            summary = read_json(folder / "run.json")
            rows = read_lines(folder / "requests.jsonl")
            samples = read_lines(folder / "gpu.jsonl") if (folder / "gpu.jsonl").is_file() else []
            reports.append(aggregate([(case, summary, rows, samples)], {}))
            records.append({row["sample"]: row["pixel_sha256"] for row in rows if row["success"]})
        cstats, tstats = reports
        union_success = records[0].keys() & records[1].keys()
        equal_pixels = sum(records[0][i] == records[1][i] for i in union_success)
        baseline = cstats["images_per_second_steady"]
        candidate = tstats["images_per_second_steady"]
        pairs.append(
            {
                "case": case,
                "control": cstats,
                "treatment": tstats,
                "relative_steady_throughput_percent": (
                    (candidate / baseline - 1) * 100 if baseline and candidate is not None else None
                ),
                "paired_valid_images": len(union_success),
                "paired_identical_pixel_hashes": equal_pixels,
            }
        )
    return {
        "schema": SCHEMA,
        "backend": t["backend"],
        "control_treatment": c.get("treatment"),
        "candidate_treatment": t.get("treatment"),
        "source_sha256": t["source_sha256"],
        "compile_strategy_treatment": strategy_ab,
        "both_compile_strategies_observed": (
            all(
                pair[arm]["observed_compile_routing"][0]["compile_strategy"] == expected
                for pair in pairs
                for arm, expected in (("control", cstrategy), ("treatment", tstrategy))
            )
            if strategy_ab and pairs
            else None
        ),
        "pairs": pairs,
        "limitations": (
            "Matched traces, settings, host metadata and code hash; execution order, clocks, "
            "and cache state can still bias comparisons. A requested setting is not proof of "
            "activation. Pixel hashes are diagnostics, not prompt-fidelity scores."
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument(
        "--compare-to",
        type=Path,
        help="old/control result directory from the same host, source and frozen trace settings",
    )
    ap.add_argument(
        "--billed-charges", type=Path, help="Optional reviewed cost attribution JSON in USD"
    )
    args = ap.parse_args()
    out = args.output.resolve()
    bill = read_json(args.billed_charges) if args.billed_charges else None
    report = assembled(out, bill)
    (out / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (out / "summary.md").write_text(markdown(report), encoding="utf-8")
    (out / "comparison.svg").write_text(svg(report), encoding="utf-8")
    print(f"Wrote summary.json, summary.md and comparison.svg to {out}")
    if args.compare_to is not None:
        pair = cross_experiment(args.compare_to.resolve(), out, report)
        (out / "treatment-comparison.json").write_text(
            json.dumps(pair, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        print(f"Wrote {len(pair['pairs'])} matched treatment pair(s) to treatment-comparison.json")


if __name__ == "__main__":
    main()
