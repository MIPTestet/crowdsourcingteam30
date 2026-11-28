#!/usr/bin/env python3
"""Draw ground truth (green) and predictions (red, with score) for selected photos.

    python scripts/visualize.py --images data/images/bbox_main --gt results/bbox/annotations_400.jsonl \
        --pred predictions/main_400/gdino_tiny.jsonl --ids 3535513 6588144 --out results/models/vis
    # or pick the worst photos automatically from evaluate.py per-photo output:
    python scripts/visualize.py ... --per-photo results/models/per_photo/gdino_tiny.jsonl --worst fp --n 12
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detect_common import list_images, load_image, read_jsonl  # noqa: E402


def draw(img, boxes, color, width, with_score=False):
    d = ImageDraw.Draw(img)
    W, H = img.size
    for b in boxes:
        x0, y0 = b["left"] * W, b["top"] * H
        x1, y1 = x0 + b["width"] * W, y0 + b["height"] * H
        d.rectangle([x0, y0, x1, y1], outline=color, width=width)
        if with_score and b.get("score") is not None:
            d.text((x0 + 3, y0 + 3), f"{b['score']:.2f}", fill=color)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--gt", default=None)
    ap.add_argument("--pred", default=None)
    ap.add_argument("--ids", nargs="*", type=int, default=[])
    ap.add_argument("--per-photo", default=None)
    ap.add_argument("--worst", choices=["fp", "fn", "both"], default="both")
    ap.add_argument("--group", default=None)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    images = list_images(args.images)
    gt = {int(r["photo_id"]): r.get("boxes", []) for r in read_jsonl(args.gt)} if args.gt else {}
    pred = {int(r["photo_id"]): r for r in read_jsonl(args.pred)} if args.pred else {}
    ids = list(args.ids)
    if args.per_photo:
        rows = read_jsonl(args.per_photo)
        if args.group:
            rows = [r for r in rows if r["group"] == args.group]
        key = {"fp": lambda r: r["fp"], "fn": lambda r: r["fn"], "both": lambda r: r["fp"] + r["fn"]}[args.worst]
        rows = [r for r in sorted(rows, key=key, reverse=True) if key(r) > 0]
        ids += [r["photo_id"] for r in rows[: args.n]]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for pid in ids:
        img = load_image(images[pid])
        lw = max(2, img.size[0] // 300)
        draw(img, gt.get(pid, []), (0, 220, 0), lw)
        p = pred.get(pid, {})
        draw(img, p.get("boxes", []), (255, 40, 40), lw, with_score=True)
        img.save(out / f"{pid}.jpg", quality=88)
    print(f"saved {len(ids)} images to {out}")


if __name__ == "__main__":
    main()
