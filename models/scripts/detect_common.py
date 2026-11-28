"""Shared helpers for the model-comparison stage (part 3).

Box format everywhere in this stage (same as the Contest):
    {"left": x0, "top": y0, "width": w, "height": h}   -- normalized to [0, 1],
origin in the top-left corner of the image as it is displayed (EXIF orientation applied).
Internal prediction files may additionally carry "score" per box; the Contest file does not.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageOps

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}


# ----------------------------------------------------------------------------- io

def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def list_images(images_dir: str | Path) -> dict[int, Path]:
    """Map photo_id -> file for files named <photo_id>.<ext>."""
    out: dict[int, Path] = {}
    for p in sorted(Path(images_dir).iterdir()):
        if p.suffix.lower() in IMAGE_EXTS and p.stem.isdigit():
            out[int(p.stem)] = p
    return out


def load_groups(manifest_csv: str | Path) -> dict[int, str]:
    with open(manifest_csv, encoding="utf-8") as f:
        return {int(r["photo_id"]): r["group"] for r in csv.DictReader(f)}


def load_image(path: str | Path) -> Image.Image:
    """Decode, apply EXIF orientation (what a browser / annotator sees), convert to RGB."""
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


# -------------------------------------------------------------------------- boxes

def xyxy_abs_to_norm(x0: float, y0: float, x1: float, y1: float, w: int, h: int) -> dict[str, float] | None:
    """Absolute xyxy pixels -> normalized left/top/width/height, clipped to the image."""
    x0, x1 = sorted((float(x0), float(x1)))
    y0, y1 = sorted((float(y0), float(y1)))
    x0, x1 = min(max(x0 / w, 0.0), 1.0), min(max(x1 / w, 0.0), 1.0)
    y0, y1 = min(max(y0 / h, 0.0), 1.0), min(max(y1 / h, 0.0), 1.0)
    if x1 - x0 <= 1e-6 or y1 - y0 <= 1e-6:
        return None
    return {"left": x0, "top": y0, "width": x1 - x0, "height": y1 - y0}


def to_xyxy(boxes: list[dict[str, float]]) -> np.ndarray:
    if not boxes:
        return np.zeros((0, 4), dtype=np.float64)
    return np.array(
        [[b["left"], b["top"], b["left"] + b["width"], b["top"] + b["height"]] for b in boxes],
        dtype=np.float64,
    )


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix0 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy0 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix1 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix1 - ix0, 0, None) * np.clip(iy1 - iy0, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def nms(boxes: list[dict[str, Any]], iou_thr: float) -> list[dict[str, Any]]:
    """Class-agnostic greedy NMS by score (boxes without score keep their order)."""
    order = sorted(range(len(boxes)), key=lambda i: -(boxes[i].get("score") or 0.0))
    xyxy = to_xyxy(boxes)
    keep: list[int] = []
    for i in order:
        if keep and iou_matrix(xyxy[i : i + 1], xyxy[keep]).max() > iou_thr:
            continue
        keep.append(i)
    return [boxes[i] for i in keep]


def postprocess_boxes(
    boxes: list[dict[str, Any]],
    score_threshold: float | None = None,
    nms_iou: float | None = None,
    max_boxes: int | None = None,
    min_area: float | None = None,
    keep_labels: list[str] | None = None,
    expand: float | None = None,
    drop_group_boxes: float | None = None,
) -> list[dict[str, Any]]:
    out = list(boxes)
    if keep_labels is not None:
        # distractor classes in the prompt ("dragonfly", "caterpillar", ...) only absorb
        # look-alikes; boxes labelled with them are dropped
        out = [b for b in out if b.get("label") is None or b["label"] in keep_labels]
    if score_threshold is not None:
        out = [b for b in out if b.get("score") is None or b["score"] >= score_threshold]
    if min_area is not None:
        out = [b for b in out if b["width"] * b["height"] >= min_area]
    if nms_iou is not None:
        out = nms(out, nms_iou)
    if drop_group_boxes:
        out = remove_group_boxes(out, drop_group_boxes)
    out.sort(key=lambda b: -(b.get("score") or 0.0))
    if max_boxes is not None:
        out = out[:max_boxes]
    if expand:
        out = [expand_box(b, expand) for b in out]
    return out


def remove_group_boxes(boxes: list[dict[str, Any]], cover: float) -> list[dict[str, Any]]:
    """Drop a box that contains >= 2 other boxes (each with >= `cover` of its area inside it):
    detectors often add one box around a pair/group on top of the per-individual boxes,
    while the rules require a separate box per butterfly."""
    xyxy = to_xyxy(boxes)
    area = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
    drop = set()
    for i in range(len(boxes)):
        inside = 0
        for j in range(len(boxes)):
            if i == j or area[j] >= area[i]:
                continue
            iw = max(0.0, min(xyxy[i, 2], xyxy[j, 2]) - max(xyxy[i, 0], xyxy[j, 0]))
            ih = max(0.0, min(xyxy[i, 3], xyxy[j, 3]) - max(xyxy[i, 1], xyxy[j, 1]))
            if area[j] > 0 and iw * ih / area[j] >= cover:
                inside += 1
        if inside >= 2:
            drop.add(i)
    return [b for k, b in enumerate(boxes) if k not in drop]


def expand_box(b: dict[str, Any], r: float) -> dict[str, Any]:
    """Grow a box by r * its width/height on every side (detectors tend to cut antennae/legs), clip to [0,1]."""
    x0 = max(0.0, b["left"] - r * b["width"])
    y0 = max(0.0, b["top"] - r * b["height"])
    x1 = min(1.0, b["left"] + b["width"] * (1 + r))
    y1 = min(1.0, b["top"] + b["height"] * (1 + r))
    return {**b, "left": x0, "top": y0, "width": x1 - x0, "height": y1 - y0}
