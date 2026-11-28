#!/usr/bin/env python3
"""Run one detector on a folder of images and save RAW predictions (low threshold, with scores).

The model receives only the image (and the fixed text prompt from the config) - no group, no
ground truth. Thresholds / NMS are applied later by scripts/postprocess.py, so one inference
run can be reused for threshold experiments.

Usage:
    python scripts/run_model.py --config configs/gdino_tiny.json \
        --images data/images/bbox_main --out predictions/main_400/raw/gdino_tiny.jsonl

Output: one JSON line per photo
    {"photo_id": 1, "boxes": [{"left","top","width","height","score"}], "error": null,
     "time_s": 0.41, "attempts": 1, ["raw_text": "..." for Qwen]}
plus <out>.meta.json (config, resolved weights revision, versions, device, timing) and
<out>.errors.log (every failed attempt with traceback; empty file = no errors).
Re-running with the same --out resumes: photos already processed without error are kept.
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detect_common import list_images, load_image, read_jsonl, xyxy_abs_to_norm  # noqa: E402


def pick_device(requested: str | None) -> str:
    if requested:
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def model_source(cfg: dict) -> tuple[str, dict]:
    """HF repo id (+ pinned revision) or a local snapshot folder given with --model-path."""
    if cfg.get("_model_path"):
        return cfg["_model_path"], {}
    return cfg["model_id"], {"revision": cfg.get("revision") or None}


# ------------------------------------------------------------------ Grounding DINO

class GroundingDino:
    def __init__(self, cfg: dict, device: str):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.cfg, self.device = cfg, device
        src, kw = model_source(cfg)
        self.processor = AutoProcessor.from_pretrained(src, **kw)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(src, **kw).to(device).eval()
        self.prompt = cfg["prompt"]  # lowercase phrases, each ending with "." e.g. "butterfly. moth."
        self.spans = None

    def _phrase_spans(self, input_ids: list[int]) -> list[tuple[str, list[int]]]:
        """Token positions of each phrase of the prompt (phrases are separated by '.')."""
        tok = self.processor.tokenizer
        special = set(tok.all_special_ids)
        dot = tok.convert_tokens_to_ids(".")
        spans, cur = [], []
        for i, t in enumerate(input_ids):
            if t in special or t == dot:
                if cur:
                    spans.append((tok.decode([input_ids[j] for j in cur]).strip(), cur))
                    cur = []
            else:
                cur.append(i)
        if cur:
            spans.append((tok.decode([input_ids[j] for j in cur]).strip(), cur))
        return spans

    @torch.inference_mode()
    def predict(self, img):
        w, h = img.size
        inputs = self.processor(images=img, text=self.prompt, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        if self.spans is None:
            self.spans = self._phrase_spans(inputs.input_ids[0].tolist())
        probs = outputs.logits[0].sigmoid()  # (queries, text tokens)
        # score of a query for a phrase = max over the phrase tokens; label = best phrase
        phrase_scores = torch.stack([probs[:, idx].max(dim=-1).values for _, idx in self.spans], dim=-1)
        scores, labels = phrase_scores.max(dim=-1)
        cx, cy, bw, bh = outputs.pred_boxes[0].unbind(-1)  # normalized to the (unpadded) image
        keep = scores >= self.cfg.get("box_threshold", 0.1)
        boxes = []
        for xa, ya, xb, yb, s, l in zip(
            ((cx - bw / 2) * w)[keep].tolist(), ((cy - bh / 2) * h)[keep].tolist(),
            ((cx + bw / 2) * w)[keep].tolist(), ((cy + bh / 2) * h)[keep].tolist(),
            scores[keep].tolist(), labels[keep].tolist(),
        ):
            b = xyxy_abs_to_norm(xa, ya, xb, yb, w, h)
            if b is not None:
                b["score"] = float(s)
                b["label"] = self.spans[l][0]
                boxes.append(b)
        return boxes, None


# -------------------------------------------------------------------------- OWLv2

class Owlv2:
    def __init__(self, cfg: dict, device: str):
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        self.cfg, self.device = cfg, device
        src, kw = model_source(cfg)
        self.processor = Owlv2Processor.from_pretrained(src, **kw)
        self.model = Owlv2ForObjectDetection.from_pretrained(src, **kw).to(device).eval()
        q = cfg["prompt"]
        self.queries = q if isinstance(q, list) else [q]

    @torch.inference_mode()
    def predict(self, img):
        w, h = img.size
        inputs = self.processor(text=[self.queries], images=img, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        # OWLv2 pads the image to a square (bottom/right) before resizing, so predicted boxes are
        # relative to the padded square of side max(w, h), not to the original w x h.
        side = max(w, h)
        logits = outputs.logits[0].sigmoid()  # (num_patches, num_queries)
        scores, labels = logits.max(dim=-1)
        cx, cy, bw, bh = outputs.pred_boxes[0].unbind(-1)  # normalized to the padded square
        x0, y0 = (cx - bw / 2) * side, (cy - bh / 2) * side
        x1, y1 = (cx + bw / 2) * side, (cy + bh / 2) * side
        keep = scores >= self.cfg.get("box_threshold", 0.05)
        boxes = []
        for xa, ya, xb, yb, s, l in zip(
            x0[keep].tolist(), y0[keep].tolist(), x1[keep].tolist(), y1[keep].tolist(),
            scores[keep].tolist(), labels[keep].tolist(),
        ):
            b = xyxy_abs_to_norm(xa, ya, xb, yb, w, h)
            if b is not None:
                b["score"] = float(s)
                b["label"] = self.queries[l]
                boxes.append(b)
        return boxes, None


# ------------------------------------------------------------------------ Qwen3-VL

class Qwen3VL:
    def __init__(self, cfg: dict, device: str):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.cfg, self.device = cfg, device
        src, kw = model_source(cfg)
        pkw = dict(kw)
        if cfg.get("max_pixels"):
            pkw["max_pixels"] = cfg["max_pixels"]
        self.processor = AutoProcessor.from_pretrained(src, **pkw)
        mkw = dict(kw)
        if cfg.get("load_in_4bit"):
            from transformers import BitsAndBytesConfig

            mkw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4"
            )
            mkw["device_map"] = device
        else:
            mkw["dtype"] = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(src, **mkw)
        if not cfg.get("load_in_4bit"):
            self.model = self.model.to(device)
        self.model.eval()
        self.scale = cfg.get("coord_scale", 1000)

    @torch.inference_mode()
    def predict(self, img):
        w, h = img.size
        messages = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": self.cfg["prompt"]}]}]
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        ).to(self.model.device)
        out = self.model.generate(**inputs, max_new_tokens=self.cfg.get("max_new_tokens", 512), do_sample=False)
        text = self.processor.batch_decode(out[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)[0]
        coords = parse_qwen_boxes(text)  # raises ValueError if the answer cannot be parsed
        boxes = []
        for x0, y0, x1, y1 in coords:
            if self.scale == "pixels":
                b = xyxy_abs_to_norm(x0, y0, x1, y1, w, h)
            else:
                b = xyxy_abs_to_norm(x0 / self.scale, y0 / self.scale, x1 / self.scale, y1 / self.scale, 1, 1)
            if b is not None:
                b["score"] = None
                boxes.append(b)
        return boxes, text


def parse_qwen_boxes(text: str) -> list[list[float]]:
    t = re.sub(r"```(?:json)?", "", text).strip()
    candidates = []
    if "[" in t and "]" in t:
        candidates.append(t[t.find("[") : t.rfind("]") + 1])
    for c in candidates:
        try:
            data = json.loads(c)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            data = [data]
        if not isinstance(data, list):
            continue
        out = []
        for item in data:
            if isinstance(item, dict) and "bbox_2d" in item:
                out.append([float(v) for v in item["bbox_2d"][:4]])
            elif isinstance(item, (list, tuple)) and len(item) == 4 and all(isinstance(v, (int, float)) for v in item):
                out.append([float(v) for v in item])
        if out or data == []:
            return out
    # fallback: tolerate truncated / slightly broken JSON
    found = re.findall(r'"bbox_2d"\s*:\s*\[\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\]', t)
    if found:
        return [[float(v) for v in f] for f in found]
    if re.fullmatch(r"\[\s*\]", t) or re.search(r"\bno (adult )?(butterfl|moth)", t, re.I):
        return []
    raise ValueError(f"cannot parse model answer: {text[:300]!r}")


MODELS = {"gdino": GroundingDino, "owlv2": Owlv2, "qwen3vl": Qwen3VL}


def resolved_revision(cfg: dict) -> str | None:
    """Commit hash of the HF snapshot actually used (to pin it in the final config)."""
    if cfg.get("_model_path"):
        rev = Path(cfg["_model_path"]) / "REVISION"
        return rev.read_text().strip() if rev.exists() else None
    try:
        from huggingface_hub import snapshot_download

        path = snapshot_download(cfg["model_id"], revision=cfg.get("revision") or None, local_files_only=True)
        return Path(path).name
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--images", required=True, help="folder with <photo_id>.<ext> files")
    ap.add_argument("--out", required=True, help="raw predictions JSONL")
    ap.add_argument("--device", default=None)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None, help="debug: only first N photos")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--model-path", default=None, help="local snapshot of config.model_id (offline servers)")
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    device = pick_device(args.device)
    if args.model_path:
        cfg["_model_path"] = args.model_path
    images = list_images(args.images)
    ids = sorted(images)
    if args.limit:
        ids = ids[: args.limit]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done: dict[int, dict] = {}
    if out.exists():
        for r in read_jsonl(out):
            if r.get("error") is None:
                done[int(r["photo_id"])] = r
    todo = [p for p in ids if p not in done]
    print(f"[{cfg['name']}] device={device} photos={len(ids)} cached={len(ids) - len(todo)} todo={len(todo)}", flush=True)

    t_load = time.time()
    model = MODELS[cfg["model"]](cfg, device)
    load_s = time.time() - t_load
    revision = resolved_revision(cfg)

    err_log = open(str(out) + ".errors.log", "a", encoding="utf-8")
    # warm-up (not timed, not saved)
    if todo:
        try:
            model.predict(load_image(images[todo[0]]))
        except Exception:
            pass

    records = dict(done)
    with open(out, "a", encoding="utf-8", newline="\n") as f:
        for n, pid in enumerate(todo, 1):
            rec = {"photo_id": pid, "boxes": [], "error": None}
            for attempt in range(1, args.retries + 2):
                try:
                    sync(device)
                    t0 = time.perf_counter()
                    img = load_image(images[pid])
                    boxes, raw_text = model.predict(img)
                    sync(device)
                    rec = {"photo_id": pid, "boxes": boxes, "error": None,
                           "time_s": round(time.perf_counter() - t0, 4), "attempts": attempt}
                    if raw_text is not None:
                        rec["raw_text"] = raw_text
                    break
                except Exception as e:  # keep going, log every failed attempt
                    msg = f"{type(e).__name__}: {e}"
                    err_log.write(f"{datetime.now(timezone.utc).isoformat()} photo_id={pid} attempt={attempt} {msg}\n{traceback.format_exc()}\n")
                    err_log.flush()
                    rec = {"photo_id": pid, "boxes": [], "error": msg, "attempts": attempt}
                    if device.startswith("cuda"):
                        torch.cuda.empty_cache()
            records[pid] = rec
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if n % 25 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)}  last={rec.get('time_s')}s  boxes={len(rec['boxes'])}  err={rec['error']}", flush=True)
    err_log.close()

    # rewrite the file: one line per photo, sorted, no stale error duplicates
    ordered = [records[p] for p in ids if p in records]
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for r in ordered:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    times = [r["time_s"] for r in ordered if r.get("time_s") is not None]
    import transformers

    meta = {
        "config": cfg,
        "config_path": str(args.config),
        "resolved_revision": revision,
        "images_dir": str(args.images),
        "n_photos": len(ordered),
        "n_errors": sum(r["error"] is not None for r in ordered),
        "device": device,
        "device_name": torch.cuda.get_device_name(0) if device.startswith("cuda") else platform.processor(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "python": sys.version.split()[0],
        "model_load_s": round(load_s, 2),
        "total_infer_s": round(sum(times), 2),
        "mean_s_per_image": round(sum(times) / len(times), 4) if times else None,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    Path(str(out) + ".meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: meta[k] for k in ("n_photos", "n_errors", "device", "total_infer_s", "mean_s_per_image", "resolved_revision")}))


if __name__ == "__main__":
    main()
