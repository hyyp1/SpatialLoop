"""Build train.sqlite, metadata.json, and COMPLETE from cckevinn/GUI-Actor-Data."""
import argparse
import json
import sqlite3
from pathlib import Path

from archive_storage import ARCHIVES, open_archive


DOMAIN_JSONS = [
    ("guiact", "guiact_bbox.json"),
    ("guienv", "guienv_bbox.json"),
    ("wave_ui", "wave_ui_bbox.json"),
    ("androidcontrol", "androidcontrol_bbox.json"),
    ("amex", "amex_bbox.json"),
    ("uground", "uground_bbox.json"),
]


def build_member_lookup(archive):
    names = archive.namelist()
    exact = set(names)
    by_basename = {}
    for name in names:
        if not name.endswith("/"):
            by_basename.setdefault(name.rsplit("/", 1)[-1], name)
    return exact, by_basename


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", required=True, help="Directory with *_bbox.json and image archives")
    parser.add_argument("--out-dir", required=True, help="Output directory for train.sqlite and metadata.json")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = out_dir / "train.sqlite"
    if db_path.exists():
        db_path.unlink()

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

    total = 0
    domain_counts = {}
    skipped = 0

    for domain, json_name in DOMAIN_JSONS:
        json_path = raw_dir / json_name
        if not json_path.exists():
            raise FileNotFoundError(f"Missing {json_path}")
        print(f"Indexing {domain} from {json_name}...", flush=True)
        archive = open_archive(raw_dir, domain)
        exact, by_basename = build_member_lookup(archive)
        archive.close()

        with json_path.open("r", encoding="utf-8") as f:
            rows = json.load(f)

        batch = []
        count = 0
        for item in rows:
            img = item["image"]
            if img in exact:
                member = img
            else:
                base = img.rsplit("/", 1)[-1]
                member = by_basename.get(base)
            if member is None:
                skipped += 1
                continue
            conv = item["conversations"]
            actions = sum(1 for t in conv if t.get("from") == "gpt")
            if actions == 0:
                skipped += 1
                continue
            approx_len = sum(len(t.get("value", "")) // 4 for t in conv) + 512
            batch.append((domain, member, json.dumps(conv, ensure_ascii=False), actions, approx_len))
            count += 1
            if len(batch) >= 10000:
                conn.executemany(
                    "INSERT INTO samples (domain, member, conversation, actions, length) VALUES (?, ?, ?, ?, ?)",
                    batch,
                )
                batch.clear()
        if batch:
            conn.executemany(
                "INSERT INTO samples (domain, member, conversation, actions, length) VALUES (?, ?, ?, ?, ?)",
                batch,
            )
        conn.commit()
        domain_counts[domain] = count
        total += count
        print(f"  {domain}: {count} rows (skipped={skipped})", flush=True)

    conn.close()
    metadata = {
        "images": total,
        "source_root": str(raw_dir),
        "domain_counts": domain_counts,
        "skipped": skipped,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    (out_dir / "COMPLETE").write_text("ok\n")
    print(f"Done: total={total}, skipped={skipped}, out_dir={out_dir}", flush=True)


if __name__ == "__main__":
    main()
