#!/usr/bin/env python3
"""Object-level F1@IoU evaluation, exactly as described in the assignment.

Per image: maximum number of (gt, pred) pairs with IoU >= threshold, each box in at most one
pair (maximum bipartite matching via scipy.linear_sum_assignment, not greedy).
TP/FP/FN are summed over the whole set, then F1 = 2TP / (2TP + FP + FN).

A processing error (or a photo missing from the prediction file) counts as "no boxes" for
TP/FP/FN and is reported separately in the `errors` column - it is never silently hidden.
Photos whose ground truth is not final (status=load_error / requires_annotation) are excluded
and listed in the report.

Usage:
    python scripts/evaluate.py --gt results/bbox/annotations_400.jsonl \
        --manifest data/manifests/main_400.csv \
        --pred predictions/main_400/*.jsonl --out results/models/leaderboard
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detect_common import iou_matrix, load_groups, read_jsonl, to_xyxy, write_jsonl  # noqa: E402


def match_count(gt: np.ndarray, pr: np.ndarray, thr: float) -> int:
    if len(gt) == 0 or len(pr) == 0:
        return 0
    ok = (iou_matrix(gt, pr) >= thr).astype(np.float64)
    r, c = linear_sum_assignment(-ok)
    return int(ok[r, c].sum())


def load_gt(path: str) -> tuple[dict[int, list[dict]], list[int]]:
    gt, excluded = {}, []
    for r in read_jsonl(path):
        pid = int(r["photo_id"])
        if r.get("status") == "load_error" or r.get("requires_annotation"):
            excluded.append(pid)
            continue
        gt[pid] = [{k: b[k] for k in ("left", "top", "width", "height")} for b in r.get("boxes", [])]
    return gt, excluded


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 1.0
    return p, r, f


def evaluate(gt: dict, preds: dict, groups: dict) -> tuple[dict, list[dict]]:
    agg = defaultdict(lambda: defaultdict(float))
    per_photo = []
    for pid, g in gt.items():
        rec = preds.get(pid)
        err = "missing" if rec is None else rec.get("error")
        p = [] if (rec is None or err is not None) else rec["boxes"]
        gx, px = to_xyxy(g), to_xyxy(p)
        tp5, tp75 = match_count(gx, px, 0.5), match_count(gx, px, 0.75)
        row = {
            "photo_id": pid, "group": groups.get(pid, "?"), "n_gt": len(g), "n_pred": len(p),
            "tp": tp5, "fp": len(p) - tp5, "fn": len(g) - tp5,
            "tp75": tp75, "fp75": len(p) - tp75, "fn75": len(g) - tp75,
            "error": err, "time_s": None if rec is None else rec.get("time_s"),
        }
        per_photo.append(row)
        for key in ("ALL", row["group"]):
            a = agg[key]
            a["photos"] += 1
            for k in ("tp", "fp", "fn", "tp75", "fp75", "fn75", "n_gt", "n_pred"):
                a[k] += row[k]
            a["errors"] += err is not None
            if row["time_s"] is not None:
                a["time_s"] += row["time_s"]
            if len(g) == 0:
                a["neg_photos"] += 1
                a["fp_on_neg"] += len(p)
                a["neg_photos_with_fp"] += len(p) > 0
    out = {}
    for key, a in agg.items():
        p, r, f = prf(a["tp"], a["fp"], a["fn"])
        _, _, f75 = prf(a["tp75"], a["fp75"], a["fn75"])
        out[key] = {
            "photos": int(a["photos"]), "gt_boxes": int(a["n_gt"]), "pred_boxes": int(a["n_pred"]),
            "TP": int(a["tp"]), "FP": int(a["fp"]), "FN": int(a["fn"]),
            "precision": p, "recall": r, "F1@0.5": f, "F1@0.75": f75,
            "errors": int(a["errors"]),
            "neg_photos": int(a["neg_photos"]), "FP_on_neg": int(a["fp_on_neg"]),
            "neg_photos_with_FP": int(a["neg_photos_with_fp"]),
            "time_total_s": round(a["time_s"], 1),
            "time_per_img_s": round(a["time_s"] / a["photos"], 3) if a["photos"] else None,
        }
    return out, per_photo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--pred", nargs="+", required=True, help="prediction JSONL files (globs ok)")
    ap.add_argument("--out", required=True, help="output prefix: writes <out>.md and <out>.json")
    ap.add_argument("--per-photo-dir", default=None, help="optional dir for per-photo TP/FP/FN files")
    args = ap.parse_args()

    gt, excluded = load_gt(args.gt)
    groups = load_groups(args.manifest)
    files = sorted({f for pat in args.pred for f in glob.glob(pat)} | {p for p in args.pred if Path(p).is_file()})
    files = [f for f in files if f.endswith(".jsonl")]

    results = {}
    for f in files:
        name = Path(f).stem
        preds = {int(r["photo_id"]): r for r in read_jsonl(f)}
        res, per_photo = evaluate(gt, preds, groups)
        results[name] = res
        if args.per_photo_dir:
            write_jsonl(Path(args.per_photo_dir) / f"{name}.jsonl", per_photo)

    order = sorted(results, key=lambda n: (-results[n]["ALL"]["F1@0.5"], results[n]["ALL"]["time_per_img_s"] or 1e9))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"gt": args.gt, "n_gt_photos": len(gt), "excluded_photo_ids": excluded, "results": results, "ranking": order}
    out.with_suffix(".json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    L = [f"# Leaderboard (main set)\n", f"Ground truth: `{args.gt}` — {len(gt)} photos"
         + (f", excluded (GT not final): {excluded}" if excluded else "") + "\n",
         "| # | config | F1@0.5 | P | R | F1@0.75 | TP | FP | FN | FP on empty photos (boxes / photos) | errors | s/img |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, n in enumerate(order, 1):
        a = results[n]["ALL"]
        L.append(f"| {i} | `{n}` | **{a['F1@0.5']:.3f}** | {a['precision']:.3f} | {a['recall']:.3f} | {a['F1@0.75']:.3f} | "
                 f"{a['TP']} | {a['FP']} | {a['FN']} | {a['FP_on_neg']} / {a['neg_photos_with_FP']} of {a['neg_photos']} | "
                 f"{a['errors']} | {a['time_per_img_s']} |")
    grp_names = sorted({g for r in results.values() for g in r if g != "ALL"})
    L += ["\n## F1@0.5 by group (P / R in brackets; for negative groups — FP boxes)\n",
          "| config | " + " | ".join(grp_names) + " |", "|---|" + "---|" * len(grp_names)]
    for n in order:
        cells = []
        for g in grp_names:
            a = results[n].get(g)
            if not a:
                cells.append("—")
            elif a["gt_boxes"] == 0:
                cells.append(f"FP={a['FP']} ({a['neg_photos_with_FP']}/{a['neg_photos']} photos)")
            else:
                cells.append(f"{a['F1@0.5']:.3f} ({a['precision']:.2f}/{a['recall']:.2f})")
        L.append(f"| `{n}` | " + " | ".join(cells) + " |")
    out.with_suffix(".md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
