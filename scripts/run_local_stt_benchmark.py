from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from speech_eval.audio import TARGET_SAMPLE_RATE, load_audio_file
from speech_eval.benchmark import (
    evaluate_utterances,
    parse_snr_arg,
    upsert_summary_row,
    write_rows_csv,
)
from speech_eval.data_loader import load_local_manifest
from speech_eval.stt import create_stt_backend, get_rss_mb
from speech_eval.vad import SileroVAD


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run local Apple Silicon STT + optional VAD + SNR benchmark on a prepared WAV manifest."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/samples/librispeech_clean_100/manifest.csv"),
    )
    parser.add_argument(
        "--engine",
        choices=["mlx-whisper", "faster-whisper"],
        required=True,
    )
    parser.add_argument("--model", default="tiny.en")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--compute-type", default="int8")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--snrs", nargs="+", default=["clean"])
    parser.add_argument("--noise-type", choices=["white", "pink"], default="white")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-vad", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("results/local_stt"))
    parser.add_argument("--summary-csv", type=Path, default=Path("results/local_stt_summary.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    startup_rss = get_rss_mb()

    records = load_local_manifest(args.manifest)
    if args.limit is not None:
        records = records[: args.limit]

    loaded_items = []
    for rec in records:
        wav, sr = load_audio_file(rec["resolved_audio_path"], target_sr=TARGET_SAMPLE_RATE)
        loaded_items.append(
            {
                "sample_id": rec["sample_id"],
                "transcript": rec["transcript"],
                "waveform": wav,
                "sample_rate": sr,
            }
        )

    dataset_name = records[0]["dataset"] if records else args.manifest.parent.name
    device_label = "apple_silicon_gpu" if args.engine == "mlx-whisper" else f"{args.device}_{args.cpu_threads}t"

    backend = create_stt_backend(
        engine=args.engine,
        model_name=args.model,
        device=args.device,
        compute_type=args.compute_type,
        cpu_threads=args.cpu_threads,
    )
    backend.warmup()

    vad = SileroVAD(onnx=True) if args.use_vad else None

    for snr_token in args.snrs:
        snr_label, snr_db = parse_snr_arg(snr_token)
        rows, summary = evaluate_utterances(
            items=loaded_items,
            backend=backend,
            dataset_name=dataset_name,
            snr_label=snr_label,
            snr_db=snr_db,
            noise_type=args.noise_type,
            seed=args.seed,
            vad=vad,
            baseline_rss_mb=startup_rss,
            device_label=device_label,
        )

        vad_tag = "vad" if args.use_vad else "novad"
        noise_tag = "clean" if snr_db is None else f"{args.noise_type}_{snr_label}"
        safe_model = args.model.replace("/", "_")
        out_csv = args.out_dir / f"{args.engine}_{safe_model}_{noise_tag}_{vad_tag}.csv"
        write_rows_csv(out_csv, rows)
        upsert_summary_row(args.summary_csv, summary)

        print(
            f"{summary['engine']} | {summary['model_name']} | {summary['compute_type']} | "
            f"snr={summary['snr_label']} | vad={summary['vad_enabled']} | "
            f"WER={summary['corpus_wer']:.4f} | CER={summary['corpus_cer']:.4f} | "
            f"RTF={summary['corpus_rtf']:.4f} (p95={summary['p95_rtf']:.4f}) | "
            f"PeakRSS={summary['peak_rss_mb']:.1f}MB"
        )


if __name__ == "__main__":
    main()
