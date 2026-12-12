"""Export public, sanitized evidence without compiler caches or bulk image files."""

from __future__ import annotations

import argparse
import json
import re
import tarfile
from pathlib import Path
from statistics import mean

from PIL import Image, ImageChops, ImageDraw, ImageOps, ImageStat

from benchmarks.study_report import ARMS

RAW = {
    "experiment.json",
    "run.json",
    "requests.jsonl",
    "gpu.jsonl",
    "service.log",
    "server-metrics.prom",
    "summary.json",
    "summary.md",
    "comparison.svg",
    "study.tsv",
}
SECRET = re.compile(
    r"(?i)(?:\b(?:hf_[A-Za-z0-9]{25,}|gh[pousr]_[A-Za-z0-9]{25,}|github_pat_[A-Za-z0-9_]{25,}|"
    r"sk-(?:proj-)?[A-Za-z0-9_-]{25,}|rpa_[A-Za-z0-9_-]{20,}|AKIA[A-Z0-9]{16})\b|"
    r"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----|Authorization:\s*Bearer\s+[A-Za-z0-9_.-]{12,})"
)
GPU_UUID = re.compile(r"GPU-(?:[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})", re.I)
HOST = re.compile(r"\b(?:(?!127\.0\.0\.1\b)(?:\d{1,3}\.){3}\d{1,3})\b")


def case_images(root: Path, block: int, arm: str) -> Path | None:
    paths = list((root / f"block-{block}" / arm).glob("r*-sequential*/images"))
    if len(paths) > 1:
        raise ValueError("More than one trial directory")
    return paths[0] if paths else None


def qa(root: Path, out: Path) -> None:
    diffs, sheets = [], []
    for block in range(4):
        paths = {arm: case_images(root, block, arm) for arm in ARMS}
        for sample in range(6):
            images = {}
            for arm, path in paths.items():
                if path is not None and (src := path / f"{sample:05d}.png").is_file():
                    with Image.open(src) as source:
                        images[arm] = source.convert("RGB")
            if "eager" not in images:
                continue
            control = images["eager"]
            for arm in ARMS[1:]:
                if arm not in images:
                    continue
                d = ImageChops.difference(control, images[arm])
                diffs.append(
                    {
                        "block": block,
                        "sample": sample,
                        "arm": arm,
                        "shape": list(control.size),
                        "rgb_mae_0_255": mean(ImageStat.Stat(d).mean),
                        "rmse_0_255": mean(ImageStat.Stat(d).rms),
                    }
                )
            # Exactly one of each size on the sheet, per block. Selection is by sample order.
            if len(images) == len(ARMS) and not any(
                b == block and s == control.size for b, s, _, _ in sheets
            ):
                sheets.append((block, control.size, sample, images))
    (out / "retained-image-comparisons.json").write_text(json.dumps(diffs, indent=2) + "\n")
    if not sheets:
        return
    tile_x, tile_y, left, row_h = 154, 120, 114, 130
    grid = Image.new("RGB", (left + tile_x * len(ARMS), 32 + row_h * len(sheets)), "#f1f2f6")
    draw = ImageDraw.Draw(grid)
    for x, title in enumerate(("Eager", "Always static", "Always dynamic", "Hot-shape only")):
        draw.text((left + x * tile_x + 7, 12), title, fill="#18212a")
    for y, (block, shape, sample, items) in enumerate(sheets):
        top = 32 + y * row_h
        draw.text(
            (7, top + 20), f"Block {block} / #{sample}\n{shape[0]} x {shape[1]}", fill="#18212a"
        )
        for x, arm in enumerate(ARMS):
            thumb = ImageOps.contain(items[arm], (tile_x - 12, tile_y))
            grid.paste(thumb, (left + x * tile_x + (tile_x - thumb.width) // 2, top))
    grid.save(out / "paired-contact-sheet.jpg", quality=76, optimize=True)


def clean(data: str, private_ids: tuple[str, ...]) -> str:
    if SECRET.search(data):
        raise ValueError("Credential-shaped material: stop and inspect locally")
    for v in private_ids:
        if v:
            data = data.replace(v, "[redacted]")
    return HOST.sub("[redacted-ip]", GPU_UUID.sub("[redacted-gpu]", data))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("stage", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("--driver-log", type=Path)
    p.add_argument("--redact-id", action="append", default=[])
    args = p.parse_args()
    args.stage.mkdir(parents=True)
    for source in sorted(args.study.rglob("*")):
        if source.name not in RAW or not source.is_file():
            continue
        dest = args.stage / source.relative_to(args.study)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(clean(source.read_text(), tuple(args.redact_id)))
    if args.driver_log:
        (args.stage / "driver.log").write_text(
            clean(args.driver_log.read_text(), tuple(args.redact_id))
        )
    qa(args.study, args.stage)
    with tarfile.open(args.archive, "w:xz", preset=6) as f:
        f.add(args.stage, arcname="targeted-evidence")


if __name__ == "__main__":
    main()
