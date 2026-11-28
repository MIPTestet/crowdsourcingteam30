#!/usr/bin/env python3
"""RAW predictions -> final predictions: score threshold, optional class-agnostic NMS, max boxes.

Parameters come from the "postprocess" block of a config and can be overridden on the CLI:
    python scripts/postprocess.py --raw predictions/main_400/raw/gdino_tiny.jsonl \
        --config configs/gdino_tiny.json --out predictions/main_400/gdino_tiny.jsonl
    python scripts/postprocess.py --raw ... --score-threshold 0.25 --nms-iou 0.5 --out ...

Errors are kept as errors (never turned into an empty list).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detect_common import postprocess_boxes, read_jsonl, write_jsonl  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--score-threshold", type=float, default=None)
    ap.add_argument("--nms-iou", type=float, default=None)
    ap.add_argument("--max-boxes", type=int, default=None)
    ap.add_argument("--min-area", type=float, default=None)
    ap.add_argument("--keep-labels", nargs="*", default=None)
    ap.add_argument("--expand", type=float, default=None, help="grow boxes by this fraction per side")
    ap.add_argument("--drop-group-boxes", type=float, default=None, help="drop boxes containing >=2 others (coverage threshold)")
    args = ap.parse_args()

    params = {}
    if args.config:
        params.update(json.loads(Path(args.config).read_text(encoding="utf-8")).get("postprocess", {}))
    for k in ("score_threshold", "nms_iou", "max_boxes", "min_area", "keep_labels", "expand", "drop_group_boxes"):
        v = getattr(args, k)
        if v is not None:
            params[k] = v

    rows = []
    for r in read_jsonl(args.raw):
        r = dict(r)
        if r.get("error") is None:
            r["boxes"] = postprocess_boxes(r["boxes"], **params)
        else:
            r["boxes"] = []
        r.pop("raw_text", None)
        rows.append(r)
    write_jsonl(args.out, rows)

    meta_raw = Path(args.raw + ".meta.json")
    meta = {"raw": args.raw, "postprocess": params}
    if meta_raw.exists():
        meta["raw_meta"] = json.loads(meta_raw.read_text(encoding="utf-8"))
    Path(args.out + ".meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    n_boxes = sum(len(r["boxes"]) for r in rows)
    print(f"{args.out}: photos={len(rows)} boxes={n_boxes} errors={sum(r.get('error') is not None for r in rows)} params={params}")


if __name__ == "__main__":
    main()
