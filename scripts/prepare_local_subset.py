from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from speech_eval.data_loader import DATASET_SPECS, iter_hf_samples, save_local_subset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stream a small reproducible audio subset from Hugging Face and save local 16 kHz WAVs + manifest.csv."
    )
    parser.add_argument(
        "--dataset",
        choices=sorted(DATASET_SPECS.keys()),
        default="librispeech_clean",
    )
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--skip", type=int, default=0)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/samples/librispeech_clean_100"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    samples = list(iter_hf_samples(args.dataset, limit=args.limit, skip=args.skip))
    manifest_path = save_local_subset(samples, args.out_dir)

    total_sec = sum(s.duration_sec for s in samples)
    total_bytes = sum(p.stat().st_size for p in (args.out_dir / "wav").glob("*.wav"))
    print(f"Saved {len(samples)} clips from {args.dataset} to {args.out_dir}")
    print(f"Manifest: {manifest_path}")
    print(f"Total audio duration: {total_sec:.1f}s ({total_sec / 60.0:.2f} min)")
    print(f"Disk size: {total_bytes / (1024 * 1024):.2f} MB")


if __name__ == "__main__":
    main()
