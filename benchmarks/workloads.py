"""Synthetic workload construction; traffic is not fitted to production data."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter
from collections.abc import Sequence
from typing import Any

PROMPTS = (
    "A yellow tugboat passing a lighthouse at dawn, documentary photograph",
    "A red bicycle next to a blue door in a quiet street, natural light",
    "Two ceramic cups on a wooden table, studio photograph, soft side light",
    "A mountain range reflected in an alpine lake, clouds, panoramic landscape",
    "An astronaut reading a map in a fern greenhouse, detailed illustration",
    "A folded paper crane beside three smooth pebbles, minimal still life",
)
BURSTY_VERSION = "synthetic-bursty-v1"
DEFAULT_TRACE_SHAPES = ((512, 512), (768, 512))


def workload_sha256(jobs: Sequence[dict[str, Any]]) -> str:
    # Preserve schema-1 hashing so existing, pinned evidence stays readable.
    return hashlib.sha256(json.dumps(jobs, sort_keys=True).encode()).hexdigest()


def prompt_sha256(prompt: str) -> str:
    return hashlib.sha256(prompt.encode()).hexdigest()


def legacy_uniform(
    seed: int, rate: float, seconds: float, width: int, height: int, steps: int
) -> list[dict[str, Any]]:
    """Original uniform arrivals and six-prompt round robin, deliberately unchanged."""
    rng = random.Random(seed)
    return [
        {
            "sample": i,
            "at_seconds": i / rate,
            "prompt": PROMPTS[i % len(PROMPTS)],
            "seed": rng.randrange(0, 2**31),
            "width": width,
            "height": height,
            "steps": steps,
        }
        for i in range(math.ceil(rate * seconds))
    ]


def offered_count(rate: float, seconds: float) -> int:
    return math.ceil(rate * seconds)


def repeat_count(n: int, repeat_percent: int) -> int:
    if repeat_percent not in (0, 25, 75):
        raise ValueError("synthetic trace repeat percent must be 0, 25, or 75")
    repeats, remainder = divmod(n * repeat_percent, 100)
    if remainder:
        raise ValueError(
            "25% and 75% require an offered count divisible by 4 (ceil(rate × seconds))"
        )
    if n < 1 or repeats >= n:
        raise ValueError("synthetic trace must include at least one unique prompt")
    return repeats


def hot_shape_count(n: int, n_shapes: int, percent: int) -> int:
    if n_shapes != 2 or percent != 75:
        raise ValueError("75% hot-shape weighting requires exactly two trace shapes")
    count, remainder = divmod(n * percent, 100)
    if remainder:
        raise ValueError("75% hot-shape weighting requires ceil(rate × seconds) divisible by 4")
    return count


def bursty(
    seed: int,
    rate: float,
    seconds: float,
    shapes: Sequence[tuple[int, int]],
    steps: int,
    burst_size: int,
    repeat_percent: int,
    repeat_pool: int,
    hot_shape_percent: int | None = None,
) -> list[dict[str, Any]]:
    """Exact-count bursts, with independent seeded arrival, shape and prompt streams.

    Intra-burst gaps are uniform 0.05–0.20 relative units; inter-burst gaps are
    shifted exponential with mean three units. Normalize all gaps by the
    observation horizon so the count (rather than an estimated rate) is fixed.
    A positive terminal gap preserves an idle tail. This is not Poisson traffic.
    """
    n = offered_count(rate, seconds)
    nrepeat = repeat_count(n, repeat_percent)
    if not shapes or len(set(shapes)) != len(shapes):
        raise ValueError("provide a nonempty list of distinct shapes")
    if burst_size < 2 or repeat_pool < 1:
        raise ValueError("burst size must be ≥2; repeat pool must be ≥1")
    arrival_rng = random.Random(seed ^ 0x477D38)
    shape_rng = random.Random(seed ^ 0x94BB11)
    prompt_rng = random.Random(seed ^ 0x2158F0)
    image_rng = random.Random(seed ^ 0x78D113)
    gaps = [
        1 + arrival_rng.expovariate(0.5)
        if (i + 1) % burst_size == 0 or i == n - 1
        else arrival_rng.uniform(0.05, 0.20)
        for i in range(n)
    ]
    scale = seconds / math.fsum(gaps)
    repeats_at = set(prompt_rng.sample(range(1, n), nrepeat))
    if hot_shape_percent is None:
        image_shapes = [shapes[i % len(shapes)] for i in range(n)]
    else:
        nhot = hot_shape_count(n, len(shapes), hot_shape_percent)
        image_shapes = [shapes[0]] * nhot + [shapes[1]] * (n - nhot)
    shape_rng.shuffle(image_shapes)
    history: list[str] = []
    jobs: list[dict[str, Any]] = []
    t = 0.0
    for i, (width, height) in enumerate(image_shapes):
        repeated = i in repeats_at
        if repeated:
            # Sample a recent distinct prompt, not an unbounded popularity pool.
            prompt = history[prompt_rng.randrange(max(0, len(history) - repeat_pool), len(history))]
        else:
            prompt = f"Study {i + 1:06d}. {PROMPTS[i % len(PROMPTS)]}."
            history.append(prompt)
        jobs.append(
            {
                "sample": i,
                "at_seconds": t * scale,
                "prompt": prompt,
                "seed": image_rng.randrange(0, 2**31),
                "width": width,
                "height": height,
                "steps": steps,
                "burst": i // burst_size,
                "prompt_seen_earlier_in_trace": repeated,
            }
        )
        t += gaps[i]
    return jobs


def describe(jobs: list[dict[str, Any]], trace: str, seconds: float) -> dict[str, Any]:
    # Textual matches refer to offered order, never measured cache hits or completion order.
    distinct = len({job["prompt"] for job in jobs})
    repeated = len(jobs) - distinct
    shapes = Counter(f"{job['width']}x{job['height']}" for job in jobs)
    revision = BURSTY_VERSION if trace == "bursty" else "uniform-v1"
    return {
        "trace_id": f"{revision}:{workload_sha256(jobs)}",
        "kind": trace,
        "generator": revision,
        "planned_requests": len(jobs),
        "mean_offered_requests_per_second": len(jobs) / seconds,
        "unique_text_prompts": distinct,
        "exact_text_repeat_count": repeated,
        "exact_text_repeat_fraction": repeated / len(jobs),
        "offered_shape_counts": dict(sorted(shapes.items())),
        "burst_count": len({job["burst"] for job in jobs}) if trace == "bursty" else None,
    }
