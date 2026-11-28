#!/usr/bin/env python3
"""Validate final predictions and write the Contest JSONL.

Checks: every expected photo_id exactly once, no processing errors, boxes is a list,
coordinates inside [0, 1], file size < 5 MiB. Extra fields (score, label, time) are stripped.

    python scripts/make_submission.py --pred predictions/exam/final_full.jsonl \
        --expected-ids data/images/exam --out predictions/exam/submission.jsonl
--expected-ids: a folder of <photo_id>.<ext> images, or a .txt/.csv/.jsonl/.tsv with a photo_id column.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detect_common import list_images, read_jsonl  # noqa: E402


BOX_COORDINATES = ("left", "top", "width", "height")


def load_expected(src: str) -> list[int]:
    p = Path(src)
    if p.is_dir():
        return sorted(list_images(p))
    if p.suffix == ".jsonl":
        return [int(r["photo_id"]) for r in read_jsonl(p)]
    if p.suffix in {".csv", ".tsv"}:
        with open(p, encoding="utf-8") as f:
            rows = list(csv.DictReader(f, delimiter="\t" if p.suffix == ".tsv" else ","))
        key = next(k for k in rows[0] if k.split(":")[-1] == "photo_id")
        return [int(r[key]) for r in rows]
    return [int(x) for x in p.read_text(encoding="utf-8").split() if x.strip().isdigit()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--expected-ids", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    expected = load_expected(args.expected_ids)
    rows = read_jsonl(args.pred)
    expected_ids = set(expected)
    if not expected or len(expected_ids) != len(expected):
        ap.error("expected photo IDs must be non-empty and unique")

    problems = []
    seen = {}
    for r in rows:
        pid = int(r["photo_id"])
        if pid in seen:
            problems.append(f"duplicate photo_id {pid}")
        seen[pid] = r
    missing = [p for p in expected if p not in seen]
    extra = [p for p in seen if p not in expected_ids]
    if missing:
        problems.append(f"{len(missing)} expected photo_ids missing, e.g. {missing[:5]}")
    if extra:
        problems.append(f"{len(extra)} unexpected photo_ids, e.g. {extra[:5]}")
    errs = [p for p, r in seen.items() if r.get("error") is not None]
    if errs:
        problems.append(f"{len(errs)} photos with processing errors, e.g. {errs[:5]} - fix and re-run before submitting")

    out_rows = []
    for pid in expected:
        r = seen.get(pid)
        if r is None:
            continue
        if not isinstance(r.get("boxes"), list):
            problems.append(f"photo {pid}: boxes must be a list")
            continue
        boxes = []
        for b in r["boxes"]:
            if not isinstance(b, dict) or not all(
                type(b.get(key)) in (int, float) and 0 <= b[key] <= 1 for key in BOX_COORDINATES
            ):
                problems.append(f"photo {pid}: box must have four numeric coordinates in [0,1]")
                continue
            box = {key: round(float(b[key]), 6) for key in BOX_COORDINATES}
            if (
                box["width"] <= 0
                or box["height"] <= 0
                or box["left"] + box["width"] > 1.0 + 1e-6
                or box["top"] + box["height"] > 1.0 + 1e-6
            ):
                problems.append(f"photo {pid}: box has invalid bounds: {box}")
                continue
            boxes.append(box)
        out_rows.append({"photo_id": pid, "boxes": boxes, "error": None})

    payload = "".join(json.dumps(row) + "\n" for row in out_rows).encode("utf-8")
    size = len(payload)
    if size >= 5 * 1024 * 1024:
        problems.append(f"file is {size} bytes >= 5 MiB")
    if problems:
        print("NOT READY:\n  " + "\n  ".join(problems), file=sys.stderr)
        sys.exit(1)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(payload)
    n_boxes = sum(len(r["boxes"]) for r in out_rows)
    n_empty = sum(not r["boxes"] for r in out_rows)
    print(f"{out}: {len(out_rows)} photos (expected {len(expected)}), {n_boxes} boxes, {n_empty} empty, {size} bytes")
    print("OK: ready to upload")


if __name__ == "__main__":
    main()
