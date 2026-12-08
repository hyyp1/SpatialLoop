#!/usr/bin/env python3
"""Portable High-Resolution Desktop Grounding SQLite + ZIP Archive Builder.

Produces the exact deterministic training dataset (`164,154` conversations, `1,994,688` box actions)
from the 3 pinned HuggingFace datasets under `--data-highres-root`:
  - `<data-highres-root>/groundcua_train/train-*.parquet`       -> 87,027 convs (1,176,340 actions)
  - `<data-highres-root>/groundgui_rl/data/train-*.parquet`     -> 25,200 convs (   25,200 actions, 2x upsampled)
  - `<data-highres-root>/molmopoint_guisyn/{desktop,web,mobile}`-> 51,927 convs (  793,148 actions)
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import random
import sqlite3
import time
import zipfile
from pathlib import Path
from PIL import Image
import pyarrow.parquet as pq

MAX_ACTIONS = 16


def clamp_box(x1: float, y1: float, x2: float, y2: float, w: int, h: int) -> list[float] | None:
    nx1 = max(0.0, min(1.0, x1 / w))
    ny1 = max(0.0, min(1.0, y1 / h))
    nx2 = max(0.0, min(1.0, x2 / w))
    ny2 = max(0.0, min(1.0, y2 / h))
    if nx2 <= nx1:
        nx2 = min(1.0, nx1 + max(2.0 / w, 1e-4))
        nx1 = max(0.0, nx2 - max(2.0 / w, 1e-4))
    if ny2 <= ny1:
        ny2 = min(1.0, ny1 + max(2.0 / h, 1e-4))
        ny1 = max(0.0, ny2 - max(2.0 / h, 1e-4))
    if nx2 <= nx1 or ny2 <= ny1:
        return None
    return [round(nx1, 6), round(ny1, 6), round(nx2, 6), round(ny2, 6)]


def make_conv(pairs: list[tuple[str, list[float]]]) -> tuple[list[dict], int, int]:
    conv = []
    for inst, box in pairs:
        clean_inst = inst.replace("<image>", "").strip()
        if not clean_inst:
            continue
        cx = round((box[0] + box[2]) * 0.5, 4)
        cy = round((box[1] + box[3]) * 0.5, 4)
        human_val = ("<image> " + clean_inst) if len(conv) == 0 else clean_inst
        conv.append({"from": "human", "value": human_val})
        conv.append(
            {
                "from": "gpt",
                "value": f"pyautogui.click(x={cx}, y={cy})",
                "bbox_gt": box,
                "recipient": "os",
                "end_turn": True,
            }
        )
    actions = len(conv) // 2
    approx_len = sum(len(t["value"]) // 4 for t in conv) + 1024
    return conv, actions, approx_len


def get_png_size(raw_bytes: bytes) -> tuple[int, int]:
    with Image.open(io.BytesIO(raw_bytes)) as im:
        return im.size


def main() -> None:
    parser = argparse.ArgumentParser(description="Build deterministic High-Res SQLite + Stored Image ZIPs.")
    parser.add_argument(
        "--data-highres-root",
        required=True,
        type=Path,
        help="Directory containing groundcua_train/, groundgui_rl/, and molmopoint_guisyn/",
    )
    parser.add_argument("--out-raw", type=Path, default=None, help="Output ZIP directory (default: <root>/packed_raw)")
    parser.add_argument("--out-sqlite", type=Path, default=None, help="Output SQLite directory (default: <root>/sqlite)")
    args = parser.parse_args()

    root = args.data_highres_root.resolve()
    out_raw = (args.out_raw or (root / "packed_raw")).resolve()
    out_sqlite = (args.out_sqlite or (root / "sqlite")).resolve()

    gc_files = sorted(glob.glob(str(root / "groundcua_train/train-*.parquet")))
    grl_files = sorted(glob.glob(str(root / "groundgui_rl/data/train-*.parquet")))
    assert gc_files, f"No parquet files found under {root / 'groundcua_train'}"
    assert grl_files, f"No parquet files found under {root / 'groundgui_rl/data'}"

    t0 = time.time()
    out_raw.mkdir(parents=True, exist_ok=True)
    out_sqlite.mkdir(parents=True, exist_ok=True)
    db_path = out_sqlite / "train.sqlite"
    db_path.unlink(missing_ok=True)

    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=OFF")
    conn.execute("PRAGMA synchronous=OFF")
    conn.execute(
        "CREATE TABLE samples ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "domain TEXT NOT NULL, "
        "member TEXT NOT NULL, "
        "conversation TEXT NOT NULL, "
        "actions INTEGER NOT NULL, "
        "length INTEGER NOT NULL)"
    )

    rng = random.Random(42)
    domain_counts: dict[str, int] = {}
    action_totals: dict[str, int] = {}
    total_samples = 0

    def insert_rows(rows: list[tuple]) -> None:
        nonlocal total_samples
        if rows:
            conn.executemany(
                "INSERT INTO samples (domain, member, conversation, actions, length) VALUES (?, ?, ?, ?, ?)",
                rows,
            )
            conn.commit()
            total_samples += len(rows)

    print("[1/3] Packing GroundCUA-train ...", flush=True)
    gc_zip_path = out_raw / "GroundCUA_images.zip"
    gc_rows = []
    gc_acts = 0
    seen_members: set[str] = set()
    with zipfile.ZipFile(gc_zip_path, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for pf_path in gc_files:
            pf = pq.ParquetFile(pf_path)
            for rg in range(pf.num_row_groups):
                d = pf.read_row_group(rg).to_pydict()
                for i in range(len(d["image_id"])):
                    raw = d["image"][i]
                    if isinstance(raw, dict):
                        raw = raw["bytes"]
                    try:
                        w, h = get_png_size(raw)
                    except Exception:
                        continue
                    if w < 64 or h < 64:
                        continue
                    member = f"{d['software'][i]}/{d['image_id'][i]}"
                    if member not in seen_members:
                        zf.writestr(member, raw)
                        seen_members.add(member)
                    insts = d["instructions"][i] or []
                    boxes = d["bboxes"][i] or []
                    itypes = d["inst_type"][i] or []
                    valid_pairs = []
                    for inst, box, it in zip(insts, boxes, itypes):
                        if not inst or not box or len(box) != 4:
                            continue
                        nb = clamp_box(float(box[0]), float(box[1]), float(box[2]), float(box[3]), w, h)
                        if nb is not None:
                            prio = 0 if ("func" in str(it) or "desc" in str(it)) else 1
                            valid_pairs.append((prio, inst, nb))
                    if not valid_pairs:
                        continue
                    rng.shuffle(valid_pairs)
                    valid_pairs.sort(key=lambda x: x[0])
                    ordered = [(inst, nb) for _, inst, nb in valid_pairs[: 2 * MAX_ACTIONS]]
                    for start in range(0, len(ordered), MAX_ACTIONS):
                        chunk = ordered[start : start + MAX_ACTIONS]
                        conv, acts, alen = make_conv(chunk)
                        if acts > 0:
                            gc_rows.append(("groundcua", member, json.dumps(conv, ensure_ascii=False), acts, alen))
                            gc_acts += acts
    insert_rows(gc_rows)
    domain_counts["groundcua"] = len(gc_rows)
    action_totals["groundcua"] = gc_acts
    print(f"  groundcua: {len(gc_rows)} convs, {gc_acts} box actions ({time.time()-t0:.1f}s)", flush=True)

    print("[2/3] Packing GroundGUI_RL ...", flush=True)
    grl_zip_path = out_raw / "GroundGUIRL_images.zip"
    grl_rows = []
    grl_acts = 0
    seen_grl: set[str] = set()
    with zipfile.ZipFile(grl_zip_path, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for pf_path in grl_files:
            pf = pq.ParquetFile(pf_path)
            for rg in range(pf.num_row_groups):
                d = pf.read_row_group(rg).to_pydict()
                for i in range(len(d["sample_id"])):
                    raw = d["images"][i][0]["bytes"]
                    try:
                        w, h = get_png_size(raw)
                    except Exception:
                        continue
                    sid = str(d["sample_id"][i])
                    member = f"{sid}.png"
                    if member not in seen_grl:
                        zf.writestr(member, raw)
                        seen_grl.add(member)
                    coord = d["solution"][i]["arguments"]["coordinate"]
                    nb = clamp_box(float(coord[0]), float(coord[1]), float(coord[2]), float(coord[3]), w, h)
                    if nb is None:
                        continue
                    msgs = d["messages"][i]
                    user_txt = next((m["content"] for m in msgs if m["role"] == "user"), "")
                    conv, acts, alen = make_conv([(user_txt, nb)])
                    if acts > 0:
                        rec = ("groundgui_rl", member, json.dumps(conv, ensure_ascii=False), acts, alen)
                        grl_rows.append(rec)
                        grl_rows.append(rec)
                        grl_acts += 2 * acts
    insert_rows(grl_rows)
    domain_counts["groundgui_rl"] = len(grl_rows)
    action_totals["groundgui_rl"] = grl_acts
    print(f"  groundgui_rl: {len(grl_rows)} convs, {grl_acts} box actions ({time.time()-t0:.1f}s)", flush=True)

    print("[3/3] Packing MolmoPoint-GUISyn (desktop + web + mobile) ...", flush=True)
    mp_zip_path = out_raw / "MolmoPoint_images.zip"
    mp_rows = []
    mp_acts = 0
    seen_mp: set[str] = set()
    with zipfile.ZipFile(mp_zip_path, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for split_name, max_convs in [("desktop", 2), ("web", 1), ("mobile", 1)]:
            split_files = sorted(glob.glob(str(root / f"molmopoint_guisyn/{split_name}/train-*.parquet")))
            assert split_files, f"No parquet files found under {root / 'molmopoint_guisyn' / split_name}"
            for pf_path in split_files:
                pf = pq.ParquetFile(pf_path)
                for rg in range(pf.num_row_groups):
                    d = pf.read_row_group(rg).to_pydict()
                    for i in range(len(d["id"])):
                        raw = d["image"][i]["bytes"]
                        try:
                            w, h = get_png_size(raw)
                        except Exception:
                            continue
                        member = f"{split_name}/{d['id'][i]}.png"
                        if member not in seen_mp:
                            zf.writestr(member, raw)
                            seen_mp.add(member)
                        anns = d["annotation"][i] or []
                        pairs = []
                        for a in anns:
                            xc, yc = float(a.get("x_center", 0)), float(a.get("y_center", 0))
                            bw, bh = float(a.get("width", 0)), float(a.get("height", 0))
                            if bw <= 0 or bh <= 0:
                                continue
                            nb = clamp_box(xc - bw * 0.5, yc - bh * 0.5, xc + bw * 0.5, yc + bh * 0.5, w, h)
                            if nb is None:
                                continue
                            intents = a.get("intent") or []
                            inst = rng.choice(intents) if intents else str(a.get("name") or "")
                            if inst.strip():
                                small_prio = 0 if (bw < 48 and bh < 48) else 1
                                pairs.append((small_prio, inst, nb))
                        if not pairs:
                            continue
                        rng.shuffle(pairs)
                        pairs.sort(key=lambda x: x[0])
                        ordered = [(inst, nb) for _, inst, nb in pairs[: max_convs * MAX_ACTIONS]]
                        for start in range(0, len(ordered), MAX_ACTIONS):
                            chunk = ordered[start : start + MAX_ACTIONS]
                            conv, acts, alen = make_conv(chunk)
                            if acts > 0:
                                mp_rows.append(("molmopoint", member, json.dumps(conv, ensure_ascii=False), acts, alen))
                                mp_acts += acts
    insert_rows(mp_rows)
    domain_counts["molmopoint"] = len(mp_rows)
    action_totals["molmopoint"] = mp_acts
    print(f"  molmopoint: {len(mp_rows)} convs, {mp_acts} box actions ({time.time()-t0:.1f}s)", flush=True)

    conn.close()
    metadata = {
        "images": total_samples,
        "source_root": str(out_raw),
        "domain_counts": domain_counts,
        "action_totals": action_totals,
        "total_box_actions": sum(action_totals.values()),
        "skipped": 0,
    }
    assert total_samples == 164154, f"Expected 164154 samples, got {total_samples}"
    assert metadata["total_box_actions"] == 1994688, f"Expected 1994688 box actions, got {metadata['total_box_actions']}"

    (out_sqlite / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    (out_sqlite / "COMPLETE").write_text("ok\n", encoding="utf-8")
    print(f"=== ALL DONE in {time.time()-t0:.1f}s! metadata={json.dumps(metadata)} ===", flush=True)


if __name__ == "__main__":
    main()
