#!/usr/bin/env python3
"""Inspect live training progress and ScreenSpot-Pro (Overall / Text / Icon) accuracy."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def show_run(run_dir: Path) -> None:
    metrics_file = run_dir / "metrics.jsonl"
    if not metrics_file.is_file():
        print(f"[{run_dir}] No metrics.jsonl found yet.")
        return
    cfg = json.loads((run_dir / "run_config.json").read_text()) if (run_dir / "run_config.json").is_file() else {}
    total = cfg.get("full_epoch_optimizer_steps", 15390)

    rows = []
    for line in metrics_file.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass

    tr = [r for r in rows if "train/loss" in r]
    ev = [r for r in rows if "screenspot_pro/click_accuracy" in r]

    print(f"\n=== {run_dir.name} (stage={cfg.get('stage', '?')}) ===")
    if tr:
        last = tr[-1]
        win = tr[-100:]
        mean100 = sum(x["train/loss"] for x in win) / len(win)
        s = last["step"]
        print(
            f"  Train : step {s}/{total} ({100.0 * s / total:.1f}%) | "
            f"last_loss={last['train/loss']:.4f} | mean100_loss={mean100:.4f} | "
            f"lr={last['train/learning_rate']:.2e}"
        )
    for e in ev:
        s = e["step"]
        hits = e["screenspot_pro/hits"]
        ov = e["screenspot_pro/click_accuracy"] * 100
        tx = e.get("screenspot_pro/text_click_accuracy", 0.0) * 100
        ic = e.get("screenspot_pro/icon_click_accuracy", 0.0) * 100
        print(f"  Eval {s:>5}: Overall={ov:5.2f}% ({hits}/1581) | Text={tx:5.2f}% | Icon={ic:5.2f}%")
    if (run_dir / "best/best_score.json").is_file():
        b = json.loads((run_dir / "best/best_score.json").read_text())
        print(f"  Best  : step {b['step']} ({b['click_accuracy']*100:.2f}%)")


if __name__ == "__main__":
    paths = [Path(p) for p in sys.argv[1:]]
    if not paths:
        print("Usage: python3 scripts/check_progress.py <warmup_output_dir> [full_output_dir ...]")
        sys.exit(1)
    for p in paths:
        show_run(p)
