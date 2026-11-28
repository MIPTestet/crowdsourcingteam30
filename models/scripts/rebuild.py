"""Rebuild the benchmark from saved detector outputs without model weights."""

import argparse
from pathlib import Path
import shlex
import subprocess
import sys


SCRIPTS = Path(__file__).resolve().parent
MODELS = SCRIPTS.parent
REPO = MODELS.parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, default=MODELS / "predictions/main_400/raw")
    parser.add_argument("--ground-truth", type=Path, default=REPO / "results/review/golden_set.jsonl")
    args = parser.parse_args()

    variants = []
    for line in (MODELS / "configs/leaderboard_variants.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        name, raw_name, options = line.split("|", 2)
        raw = args.raw_dir / f"{raw_name}.jsonl"
        if not raw.is_file():
            parser.error(f"missing raw predictions: {raw}")
        output = args.output_dir / "predictions" / f"{name}.jsonl"
        variants.append((raw, output, shlex.split(options)))

    for raw, output, options in variants:
        subprocess.run(
            [sys.executable, str(SCRIPTS / "postprocess.py"), "--raw", str(raw), "--out", str(output), *options],
            check=True,
        )

    results = args.output_dir / "results"
    subprocess.run(
        [
            sys.executable, str(SCRIPTS / "evaluate.py"),
            "--gt", str(args.ground_truth),
            "--manifest", str(REPO / "data/manifests/main_400.csv"),
            "--pred", *(str(output) for _, output, _ in variants),
            "--out", str(results / "leaderboard"),
            "--per-photo-dir", str(results / "per_photo"),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
