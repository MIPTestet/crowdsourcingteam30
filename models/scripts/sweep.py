#!/usr/bin/env python3
"""One-factor experiment helper: F1 of one RAW run under different score thresholds / NMS settings.

    python scripts/sweep.py --raw predictions/main_400/raw/gdino_tiny.jsonl \
        --gt results/bbox/annotations_400.jsonl --manifest data/manifests/main_400.csv \
        --thresholds 0.2 0.25 0.3 0.35 0.4 0.45 0.5 --nms none 0.5 --out results/models/sweep_gdino_tiny
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detect_common import load_groups, postprocess_boxes, read_jsonl  # noqa: E402
from evaluate import evaluate, load_gt  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--thresholds", nargs="+", type=float, required=True)
    ap.add_argument("--nms", nargs="+", default=["none"], help="'none' or IoU values")
    ap.add_argument("--keep-labels", nargs="*", default=None, help="drop boxes whose label is a distractor class")
    ap.add_argument("--expand", nargs="+", type=float, default=[0.0], help="box growth fractions to try")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    gt, _ = load_gt(args.gt)
    groups = load_groups(args.manifest)
    raw = read_jsonl(args.raw)
    rows = []
    for exp, nms in [(e, n) for e in args.expand for n in args.nms]:
        nms_iou = None if nms == "none" else float(nms)
        for thr in args.thresholds:
            preds = {}
            for r in raw:
                r2 = dict(r)
                r2["boxes"] = postprocess_boxes(r["boxes"], score_threshold=thr, nms_iou=nms_iou, keep_labels=args.keep_labels, expand=exp or None) if r.get("error") is None else []
                preds[int(r["photo_id"])] = r2
            res, _ = evaluate(gt, preds, groups)
            a = res["ALL"]
            rows.append({"score_threshold": thr, "nms_iou": nms_iou, "expand": exp, **{k: a[k] for k in ("F1@0.5", "precision", "recall", "F1@0.75", "TP", "FP", "FN", "FP_on_neg", "neg_photos_with_FP")},
                         "by_group_F1": {g: round(v["F1@0.5"], 3) for g, v in res.items() if g != "ALL" and v["gt_boxes"]},
                         "by_group_FP_neg": {g: v["FP"] for g, v in res.items() if g != "ALL" and not v["gt_boxes"]}})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps({"raw": args.raw, "gt": args.gt, "rows": rows}, indent=2), encoding="utf-8")
    L = [f"# Sweep: `{Path(args.raw).stem}`\n", "| thr | NMS | expand | F1@0.5 | P | R | F1@0.75 | TP | FP | FN | FP on empty (boxes/photos) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    best = max(rows, key=lambda r: r["F1@0.5"])
    for r in rows:
        mark = " ⬅ best" if r is best else ""
        L.append(f"| {r['score_threshold']} | {r['nms_iou'] or '—'} | {r['expand']} | **{r['F1@0.5']:.3f}**{mark} | {r['precision']:.3f} | {r['recall']:.3f} | {r['F1@0.75']:.3f} | {r['TP']} | {r['FP']} | {r['FN']} | {r['FP_on_neg']}/{r['neg_photos_with_FP']} |")
    report = out.with_suffix(".md")
    report.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"{report}: {len(rows)} variants evaluated")


if __name__ == "__main__":
    main()
