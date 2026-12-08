#!/usr/bin/env python3
"""Render a live-updating PNG training dashboard for Qwen3-VL-8B GUI Grounding."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np


def ema(values: list[float], alpha: float = 0.25) -> list[float]:
    if not values:
        return []
    out = [values[0]]
    for v in values[1:]:
        out.append(alpha * v + (1.0 - alpha) * out[-1])
    return out


def load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def query_gpu_stats() -> tuple[int, float, float]:
    """Return (active_gpus, avg_gfx_pct, peak_vram_gb)."""
    try:
        res = subprocess.run(
            ["amd-smi", "metric", "-u", "-m"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode != 0:
            return 0, 0.0, 0.0
        gfx_vals, vram_vals = [], []
        for line in res.stdout.splitlines():
            s = line.strip()
            if s.startswith("GFX_ACTIVITY:"):
                val = s.split(":", 1)[1].strip().replace("%", "").strip()
                if val.replace(".", "", 1).isdigit():
                    gfx_vals.append(float(val))
            elif s.startswith("USED_VRAM:"):
                val = s.split(":", 1)[1].strip().split()[0]
                if val.replace(".", "", 1).isdigit():
                    vram_vals.append(float(val) / 1024.0)
        if not gfx_vals and not vram_vals:
            return 0, 0.0, 0.0
        n = max(len(gfx_vals), len(vram_vals))
        avg_gfx = sum(gfx_vals) / len(gfx_vals) if gfx_vals else 0.0
        peak_vram = max(vram_vals) if vram_vals else 0.0
        return n, avg_gfx, peak_vram
    except Exception:
        return 0, 0.0, 0.0


def count_train_procs() -> int:
    try:
        res = subprocess.run(
            ["ps", "-u", os.environ.get("USER", "aiscuser"), "-o", "comm=,args="],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return sum(
            1
            for line in res.stdout.splitlines()
            if (line.startswith("python") or line.startswith("torchrun"))
            and "train_highres_ddp16.py" in line
        )
    except Exception:
        return 0


def render_once(run_dir: Path, out_png: Path, baseline_metrics: Path | None) -> None:
    cfg = {}
    cfg_path = run_dir / "run_config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            cfg = {}

    rows = load_jsonl(run_dir / "metrics.jsonl")
    train_rows = [r for r in rows if "train/loss" in r]
    eval_rows = [r for r in rows if "screenspot_pro/click_accuracy" in r]

    # Attach Step-0 baseline eval if the current run skipped Step-0 eval
    if baseline_metrics and not any(r.get("step") == 0 for r in eval_rows):
        base_evals = [
            r for r in load_jsonl(baseline_metrics) if "screenspot_pro/click_accuracy" in r and r.get("step") == 0
        ]
        if base_evals:
            eval_rows = [base_evals[-1]] + eval_rows

    eval_rows.sort(key=lambda r: r.get("step", 0))
    train_rows.sort(key=lambda r: r.get("step", 0))

    total_steps = int(cfg.get("full_epoch_optimizer_steps", 15390))
    cur_step = int(train_rows[-1]["step"]) if train_rows else 0
    pct = 100.0 * cur_step / max(total_steps, 1)

    nprocs = count_train_procs()
    status_text = f"RUNNING ({nprocs} ranks)" if nprocs > 0 else ("COMPLETE" if (run_dir / "COMPLETE").is_file() else "STOPPED")
    status_color = "#22c55e" if nprocs > 0 else ("#38bdf8" if (run_dir / "COMPLETE").is_file() else "#f97316")

    ngpus, avg_gfx, peak_vram = query_gpu_stats()

    # Figure styling (dark theme, clean typography)
    bg = "#0f172a"
    card = "#1e293b"
    fg = "#f8fafc"
    muted = "#94a3b8"
    grid_c = "#334155"

    plt.rcParams.update(
        {
            "figure.facecolor": bg,
            "axes.facecolor": card,
            "axes.edgecolor": grid_c,
            "axes.labelcolor": fg,
            "text.color": fg,
            "xtick.color": muted,
            "ytick.color": muted,
            "grid.color": grid_c,
            "grid.alpha": 0.45,
            "font.family": "DejaVu Sans",
        }
    )

    fig = plt.figure(figsize=(18, 10.5), dpi=150)
    gs = gridspec.GridSpec(3, 3, height_ratios=[0.52, 1.35, 1.35], hspace=0.38, wspace=0.38, left=0.055, right=0.97, top=0.925, bottom=0.07)

    # Header bar
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    fig.suptitle(
        f"Qwen3-VL-8B Full Training Dashboard  |  {run_dir.name}",
        fontsize=13.5,
        fontweight="bold",
        color=fg,
        x=0.055,
        y=0.972,
        ha="left",
    )
    fig.text(0.97, 0.972, f"Updated: {now_str}", fontsize=9.5, color=muted, ha="right")

    # KPI Banner (Row 0 spanning all 3 cols)
    ax_kpi = fig.add_subplot(gs[0, :])
    ax_kpi.axis("off")

    latest_loss = train_rows[-1]["train/loss"] if train_rows else float("nan")
    ema_loss_vals = ema([r["train/loss"] for r in train_rows]) if train_rows else []
    latest_ema = ema_loss_vals[-1] if ema_loss_vals else float("nan")
    latest_ptr = train_rows[-1]["train/pointer_kl"] if train_rows else float("nan")
    latest_lm = train_rows[-1]["train/lm_ce"] if train_rows else float("nan")
    latest_lr = train_rows[-1]["train/learning_rate"] if train_rows else 0.0
    latest_gn = train_rows[-1]["train/grad_norm"] if train_rows else float("nan")

    best_eval = max(eval_rows, key=lambda r: r["screenspot_pro/click_accuracy"]) if eval_rows else None
    val_str = (
        f"{best_eval['screenspot_pro/click_accuracy']*100:.2f}%  (step {best_eval['step']})"
        if best_eval
        else "Pending (step 2000)"
    )
    val_sub = (
        f"Text {best_eval.get('screenspot_pro/text_click_accuracy', 0)*100:.1f}% | Icon {best_eval.get('screenspot_pro/icon_click_accuracy', 0)*100:.1f}%"
        if best_eval
        else "ScreenSpot-Pro (1,581)"
    )

    kpis = [
        ("STATUS", status_text, f"Effective Batch {cfg.get('effective_batch', 32)} | {cfg.get('epochs', 3)} Ep", status_color),
        ("PROGRESS", f"{cur_step:,} / {total_steps:,}", f"{pct:.2f}% complete  (next eval @ {((cur_step // 2000) + 1) * 2000:,})", "#38bdf8"),
        ("TRAIN LOSS", f"{latest_loss:.3f}" if train_rows else "N/A", f"EMA: {latest_ema:.3f}  |  KL {latest_ptr:.3f} / LM {latest_lm:.3f}" if train_rows else "-", "#f472b6"),
        ("VAL ACC (SS-PRO)", val_str, val_sub, "#fbbf24"),
        ("LR / GRAD NORM", f"{latest_lr:.2e}", f"Grad Norm: {latest_gn:.1f}" if train_rows else "-", "#a78bfa"),
        ("CLUSTER (8x MI300X)", f"GFX {avg_gfx:.0f}%", f"Peak VRAM: {peak_vram:.1f} / 192 GB ({ngpus} GPUs)", "#34d399"),
    ]

    n_cards = len(kpis)
    gap = 0.012
    width = (1.0 - gap * (n_cards - 1)) / n_cards
    for idx, (title, main_val, sub_val, accent) in enumerate(kpis):
        x0 = idx * (width + gap)
        rect = plt.Rectangle((x0, 0.05), width, 0.90, facecolor=card, edgecolor=grid_c, linewidth=1.2, transform=ax_kpi.transAxes, clip_on=False)
        ax_kpi.add_patch(rect)
        bar = plt.Rectangle((x0, 0.87), width, 0.08, facecolor=accent, edgecolor="none", transform=ax_kpi.transAxes, clip_on=False)
        ax_kpi.add_patch(bar)
        ax_kpi.text(x0 + 0.012, 0.72, title, fontsize=8.5, fontweight="bold", color=muted, transform=ax_kpi.transAxes)
        ax_kpi.text(x0 + 0.012, 0.39, main_val, fontsize=12.5, fontweight="bold", color=fg, transform=ax_kpi.transAxes)
        ax_kpi.text(x0 + 0.012, 0.14, sub_val, fontsize=8.0, color=muted, transform=ax_kpi.transAxes)

    steps = [r["step"] for r in train_rows]

    # Panel 1: Total Loss
    ax1 = fig.add_subplot(gs[1, 0:2])
    ax1.set_title("Total Training Loss (Raw + EMA)", fontsize=11.5, fontweight="bold", loc="left", pad=8)
    if train_rows:
        losses = [r["train/loss"] for r in train_rows]
        ax1.plot(steps, losses, color="#38bdf8", alpha=0.45, linewidth=1.3, marker="o" if len(steps) <= 40 else None, markersize=3.5, label="Raw Loss")
        ax1.plot(steps, ema_loss_vals, color="#f472b6", linewidth=2.4, label="EMA (0.25)")
        ax1.annotate(f"{losses[-1]:.3f}", xy=(steps[-1], losses[-1]), xytext=(6, 4), textcoords="offset points", color="#38bdf8", fontsize=9, fontweight="bold")
        ax1.legend(loc="upper right", frameon=True, facecolor=bg, edgecolor=grid_c, fontsize=9)
    else:
        ax1.text(0.5, 0.5, "Waiting for first training step...", ha="center", va="center", color=muted, transform=ax1.transAxes)
    ax1.set_xlabel("Optimizer Step")
    ax1.set_ylabel("Loss")
    ax1.grid(True)

    # Panel 2: Loss Breakdown (Pointer KL & LM CE)
    ax2 = fig.add_subplot(gs[1, 2])
    ax2.set_title("Loss Breakdown: Pointer KL vs LM CE", fontsize=11.5, fontweight="bold", loc="left", pad=8)
    if train_rows:
        ptr = [r["train/pointer_kl"] for r in train_rows]
        lm = [r["train/lm_ce"] for r in train_rows]
        ax2.plot(steps, ptr, color="#34d399", linewidth=2.0, marker="o" if len(steps) <= 40 else None, markersize=3.2, label=f"Pointer KL ({ptr[-1]:.3f})")
        ax2.plot(steps, lm, color="#fb923c", linewidth=2.0, marker="s" if len(steps) <= 40 else None, markersize=3.0, label=f"LM CE ({lm[-1]:.3f})")
        ax2.legend(loc="upper right", frameon=True, facecolor=bg, edgecolor=grid_c, fontsize=9)
    else:
        ax2.text(0.5, 0.5, "No loss breakdown yet", ha="center", va="center", color=muted, transform=ax2.transAxes)
    ax2.set_xlabel("Optimizer Step")
    ax2.set_ylabel("Loss")
    ax2.grid(True)

    # Panel 3: ScreenSpot-Pro Val Accuracy
    ax3 = fig.add_subplot(gs[2, 0])
    ax3.set_title("ScreenSpot-Pro Val Acc (%)", fontsize=11.5, fontweight="bold", loc="left", pad=8)
    if eval_rows:
        esteps = [r["step"] for r in eval_rows]
        overall = [r["screenspot_pro/click_accuracy"] * 100.0 for r in eval_rows]
        text_acc = [r.get("screenspot_pro/text_click_accuracy", float("nan")) * 100.0 for r in eval_rows]
        icon_acc = [r.get("screenspot_pro/icon_click_accuracy", float("nan")) * 100.0 for r in eval_rows]
        ax3.plot(esteps, overall, color="#fbbf24", linewidth=2.4, marker="o", markersize=6.5, label=f"Overall ({overall[-1]:.2f}%)")
        ax3.plot(esteps, text_acc, color="#38bdf8", linewidth=1.8, marker="^", markersize=5.5, linestyle="--", label=f"Text ({text_acc[-1]:.2f}%)")
        ax3.plot(esteps, icon_acc, color="#f472b6", linewidth=1.8, marker="s", markersize=5.0, linestyle="--", label=f"Icon ({icon_acc[-1]:.2f}%)")
        ax3.axhline(overall[0], color="#fbbf24", alpha=0.3, linestyle=":", linewidth=1.2)
        for sx, sy in zip(esteps, overall):
            ax3.annotate(f"{sy:.2f}%", xy=(sx, sy), xytext=(0, 8), textcoords="offset points", ha="center", color="#fbbf24", fontsize=9, fontweight="bold")
        if len(esteps) == 1:
            ax3.set_xlim(-200, 2200)
            ax3.text(1100, overall[0] - 8, "Next eval @ step 2,000", ha="center", color=muted, fontsize=8.5, style="italic")
        ax3.set_ylim(20, 85)
        ax3.legend(loc="lower right", frameon=True, facecolor=bg, edgecolor=grid_c, fontsize=8.5)
    else:
        ax3.text(0.5, 0.5, "Waiting for ScreenSpot-Pro eval...", ha="center", va="center", color=muted, transform=ax3.transAxes)
    ax3.set_xlabel("Optimizer Step")
    ax3.set_ylabel("Click Accuracy (%)")
    ax3.grid(True)

    # Panel 4: LR & Grad Norm
    ax4 = fig.add_subplot(gs[2, 1])
    ax4.set_title("Learning Rate & Grad Norm", fontsize=11.5, fontweight="bold", loc="left", pad=8)
    if train_rows:
        gns = [r["train/grad_norm"] for r in train_rows]
        lrs = [r["train/learning_rate"] * 1e6 for r in train_rows]
        l1 = ax4.plot(steps, gns, color="#f87171", linewidth=1.9, marker="o" if len(steps) <= 40 else None, markersize=3.0, label=f"Grad Norm ({gns[-1]:.1f})")
        ax4.set_ylabel("Grad Norm", color="#f87171")
        ax4.tick_params(axis="y", labelcolor="#f87171")
        ax4_r = ax4.twinx()
        ax4_r.spines["right"].set_color(grid_c)
        ax4_r.spines["top"].set_color(grid_c)
        l2 = ax4_r.plot(steps, lrs, color="#a78bfa", linewidth=2.0, linestyle="--", label=f"Backbone LR ({lrs[-1]:.3f}e-6)")
        ax4_r.set_ylabel("LR (x 1e-6)", color="#a78bfa")
        ax4_r.tick_params(axis="y", labelcolor="#a78bfa")
        lines = l1 + l2
        ax4.legend(lines, [l.get_label() for l in lines], loc="upper right", frameon=True, facecolor=bg, edgecolor=grid_c, fontsize=8.5)
    else:
        ax4.text(0.5, 0.5, "No optimizer updates yet", ha="center", va="center", color=muted, transform=ax4.transAxes)
    ax4.set_xlabel("Optimizer Step")
    ax4.grid(True)

    # Panel 5: Latest ScreenSpot-Pro Group Breakdown
    ax5 = fig.add_subplot(gs[2, 2])
    if eval_rows:
        latest_ev = eval_rows[-1]
        ax5.set_title(f"ScreenSpot-Pro by Domain (step {latest_ev['step']})", fontsize=11.5, fontweight="bold", loc="left", pad=8)
        groups = ["Office", "Dev", "OS", "Scientific", "Creative", "CAD"]
        vals = [latest_ev.get(f"screenspot_pro/group/{g}/click_accuracy", 0.0) * 100.0 for g in groups]
        y_pos = np.arange(len(groups))
        colors = ["#38bdf8", "#34d399", "#a78bfa", "#fbbf24", "#f472b6", "#fb923c"]
        bars = ax5.barh(y_pos, vals, color=colors, height=0.58, alpha=0.9)
        ax5.set_yticks(y_pos)
        ax5.set_yticklabels(groups, fontsize=9.5, color=fg)
        ax5.invert_yaxis()
        ax5.set_xlim(0, 100)
        ax5.set_xlabel("Click Accuracy (%)")
        for bar, v in zip(bars, vals):
            ax5.text(v + 1.5, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", color=fg, fontsize=9, fontweight="bold")
        ax5.grid(True, axis="x")
    else:
        ax5.set_title("ScreenSpot-Pro by Domain", fontsize=11.5, fontweight="bold", loc="left", pad=8)
        ax5.text(0.5, 0.5, "No eval results yet", ha="center", va="center", color=muted, transform=ax5.transAxes)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    tmp_png = out_png.with_suffix(".tmp.png")
    fig.savefig(tmp_png, dpi=150, facecolor=bg)
    plt.close(fig)
    os.replace(tmp_png, out_png)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--out-png", required=True, type=Path)
    parser.add_argument("--baseline-metrics", type=Path, default=None)
    parser.add_argument("--watch", type=int, default=0, help="Refresh interval in seconds (0 = render once)")
    args = parser.parse_args()

    while True:
        try:
            render_once(args.run_dir, args.out_png, args.baseline_metrics)
        except Exception as exc:
            print(f"[dashboard] render error: {exc}", flush=True)
        if args.watch <= 0:
            break
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
