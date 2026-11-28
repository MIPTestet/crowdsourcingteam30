#!/usr/bin/env python3
"""End-to-end reproducible prediction with the FINAL fixed configuration (used for the Contest).

    python scripts/predict.py --config configs/final.json --images data/images/exam \
        --out predictions/exam/submission.jsonl [--model-path hf_models/gdino_tiny]

Steps: run_model.py (raw, with scores) -> postprocess.py (config's "postprocess" block)
-> make_submission.py (validation + Contest format). Intermediate files are kept next to --out.
No manual editing of boxes anywhere.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--expected-ids", default=None, help="defaults to the images folder")
    args = ap.parse_args()

    out = Path(args.out)
    stem = out.with_suffix("")
    raw, full = f"{stem}.raw.jsonl", f"{stem}.full.jsonl"
    cmd = [sys.executable, str(HERE / "run_model.py"), "--config", args.config, "--images", args.images, "--out", raw]
    if args.model_path:
        cmd += ["--model-path", args.model_path]
    if args.device:
        cmd += ["--device", args.device]
    run(cmd)
    run([sys.executable, str(HERE / "postprocess.py"), "--raw", raw, "--config", args.config, "--out", full])
    run([sys.executable, str(HERE / "make_submission.py"), "--pred", full,
         "--expected-ids", args.expected_ids or args.images, "--out", str(out)])


if __name__ == "__main__":
    main()
