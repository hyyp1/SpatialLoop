#!/usr/bin/env python3
"""Download pinned HuggingFace training & evaluation datasets and prepare ScreenSpot-Pro sentinels.

Datasets & exact pinned revisions used in the Loop-2 14x14 High-Res experiment:
  1. likaixin/GroundCUA-train     @ ec731b2225ec08db63aabb18a95137f4046a67b4
  2. PrentisAI/GroundGUI_RL       @ 6ecc90819dca07dc92d69d6ec8df4a951c9715d2
  3. allenai/MolmoPoint-GUISyn    @ 24bb3e990bb1e48796d80ade9dbc858dda695e75
  4. likaixin/ScreenSpot-Pro      @ 210e78d3844251110bff86c95835ebd37a6930fa
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from huggingface_hub import snapshot_download

TRAIN_DATASETS = [
    dict(
        repo_id="likaixin/GroundCUA-train",
        revision="ec731b2225ec08db63aabb18a95137f4046a67b4",
        subdir="data_highres/groundcua_train",
        allow_patterns=["train-*.parquet", "README.md", ".gitattributes"],
    ),
    dict(
        repo_id="PrentisAI/GroundGUI_RL",
        revision="6ecc90819dca07dc92d69d6ec8df4a951c9715d2",
        subdir="data_highres/groundgui_rl",
        allow_patterns=["data/train-*.parquet", "README.md", "LICENSE", "SHA256SUMS", ".gitattributes"],
    ),
    dict(
        repo_id="allenai/MolmoPoint-GUISyn",
        revision="24bb3e990bb1e48796d80ade9dbc858dda695e75",
        subdir="data_highres/molmopoint_guisyn",
        allow_patterns=[
            "desktop/train-*.parquet",
            "web/train-*.parquet",
            "mobile/train-*.parquet",
            "README.md",
            ".gitattributes",
        ],
    ),
]

SSPRO_REPO = "likaixin/ScreenSpot-Pro"
SSPRO_REVISION = "210e78d3844251110bff86c95835ebd37a6930fa"
EXPECTED_SSPRO_ALL_JSON_SHA256 = "7980c4ed7f662b9bee19b3f16e47966bcbe83fbc9962a6001f3034e85a726153"


def prepare_screenspot_pro(sspro_dir: Path, max_workers: int) -> None:
    print(f"[ScreenSpot-Pro] Downloading {SSPRO_REPO} @ {SSPRO_REVISION} -> {sspro_dir} ...", flush=True)
    snapshot_download(
        repo_id=SSPRO_REPO,
        repo_type="dataset",
        revision=SSPRO_REVISION,
        local_dir=str(sspro_dir),
        max_workers=max_workers,
    )
    ann_dir = sspro_dir / "annotations"
    merged = []
    for path in sorted(ann_dir.glob("*.json")):
        if path.name == "all.json":
            continue
        merged.extend(json.loads(path.read_text(encoding="utf-8-sig")))
    assert len(merged) == 1581, f"Expected 1581 ScreenSpot-Pro annotations, got {len(merged)}"
    assert len({r["id"] for r in merged}) == 1581, "Duplicate ScreenSpot-Pro sample IDs detected"

    missing_images = [r["img_filename"] for r in merged if not (sspro_dir / "images" / r["img_filename"]).is_file()]
    assert not missing_images, f"Missing {len(missing_images)} ScreenSpot-Pro images, e.g. {missing_images[:3]}"

    all_bytes = json.dumps(merged, indent=2, ensure_ascii=False).encode("utf-8")
    digest = hashlib.sha256(all_bytes).hexdigest()
    assert digest == EXPECTED_SSPRO_ALL_JSON_SHA256, (
        f"annotations/all.json SHA-256 mismatch: {digest} != {EXPECTED_SSPRO_ALL_JSON_SHA256}"
    )
    (ann_dir / "all.json").write_bytes(all_bytes)
    (sspro_dir / "REVISION").write_text(SSPRO_REVISION + "\n", encoding="utf-8")
    (sspro_dir / "READY").write_text("ok\n", encoding="utf-8")
    print(f"[ScreenSpot-Pro] Verified 1,581 rows & images! all.json sha256={digest}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download pinned GUI-Grounding training & evaluation datasets.")
    parser.add_argument("--data-root", required=True, type=Path, help="Target root directory (e.g. /data/gui_grounding)")
    parser.add_argument("--only", choices=["all", "train", "eval"], default="all")
    parser.add_argument("--max-workers", type=int, default=8)
    args = parser.parse_args()

    data_root = args.data_root.resolve()
    if args.only in ("all", "train"):
        for spec in TRAIN_DATASETS:
            target = data_root / spec["subdir"]
            print(f"[Train Data] Downloading {spec['repo_id']} @ {spec['revision']} -> {target} ...", flush=True)
            snapshot_download(
                repo_id=spec["repo_id"],
                repo_type="dataset",
                revision=spec["revision"],
                local_dir=str(target),
                allow_patterns=spec["allow_patterns"],
                max_workers=args.max_workers,
            )

    if args.only in ("all", "eval"):
        prepare_screenspot_pro(data_root / "data" / "screenspot_pro", max_workers=args.max_workers)

    print("[DONE] Dataset preparation complete.", flush=True)


if __name__ == "__main__":
    main()
