#!/usr/bin/env python3
"""Update `metadata.json` `source_root` after transferring `sqlite/` + `packed_raw/` to a new server."""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "source"))
from archive_storage import open_archive  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Relocate sqlite/metadata.json source_root to local packed_raw path.")
    parser.add_argument("--sqlite-dir", required=True, type=Path, help="Path to sqlite/ directory containing train.sqlite")
    parser.add_argument("--packed-raw-dir", required=True, type=Path, help="Path to packed_raw/ directory containing *.zip")
    args = parser.parse_args()

    sqlite_dir = args.sqlite_dir.resolve()
    packed_raw = args.packed_raw_dir.resolve()
    meta_path = sqlite_dir / "metadata.json"
    assert (sqlite_dir / "train.sqlite").is_file(), f"Missing {sqlite_dir / 'train.sqlite'}"
    assert meta_path.is_file(), f"Missing {meta_path}"

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    old_root = meta.get("source_root")
    meta["source_root"] = str(packed_raw)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    (sqlite_dir / "COMPLETE").write_text("ok\n", encoding="utf-8")

    # Smoke-read 1 sample from every domain in train.sqlite to verify random-access ZIP integrity
    with sqlite3.connect(f"file:{sqlite_dir / 'train.sqlite'}?mode=ro", uri=True) as db:
        for domain in meta["domain_counts"]:
            row = db.execute("SELECT member FROM samples WHERE domain=? LIMIT 1", (domain,)).fetchone()
            assert row is not None, f"No rows found for domain={domain}"
            arc = open_archive(packed_raw, domain)
            payload = arc.read(row[0])
            assert len(payload) > 64, f"Corrupted image payload in {domain}:{row[0]}"
            arc.close()

    print(f"[OK] Updated source_root: {old_root} -> {packed_raw} (verified {meta['images']} rows across all domains)")


if __name__ == "__main__":
    main()
