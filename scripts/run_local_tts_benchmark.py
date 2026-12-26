from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from speech_eval.audio import save_wav
from speech_eval.tts import KokoroTTSBackend, ensure_kokoro_assets

DEFAULT_PROMPTS: list[dict[str, str]] = [
    {
        "prompt_id": "short_1",
        "length_bucket": "short",
        "text": "Q4 non-GAAP revenue grew 12 percent to 4.5 million dollars.",
    },
    {
        "prompt_id": "short_2",
        "length_bucket": "short",
        "text": "Gross margin improved by 50 basis points over the prior year.",
    },
    {
        "prompt_id": "short_3",
        "length_bucket": "short",
        "text": "Free cash flow remained positive across all operating segments.",
    },
    {
        "prompt_id": "medium_1",
        "length_bucket": "medium",
        "text": (
            "In the fourth quarter, total revenue reached 128 million dollars, up 9 percent year over year. "
            "Operating margin expanded by 120 basis points due to disciplined headcount planning. "
            "Management maintained full-year guidance while prioritizing cloud infrastructure investments."
        ),
    },
    {
        "prompt_id": "medium_2",
        "length_bucket": "medium",
        "text": (
            "Audio quality directly shapes downstream transcript analytics. "
            "When signal-to-noise ratio drops to zero decibels, word error rate rises sharply across lightweight models. "
            "Evaluating both transcription accuracy and entity recall reveals failure modes missed by word error rate alone."
        ),
    },
    {
        "prompt_id": "long_1",
        "length_bucket": "long",
        "text": (
            "Welcome to the quarterly speech analytics briefing. "
            "Across 57,390 real earnings call segments, lightweight models achieved fast throughput on a single GPU. "
            "However, noisy phone lines and accented speech drove overall word error rate close to 30 percent. "
            "At the utterance level, financial entity extraction F1 stayed above 98 percent when transcription was exact, "
            "but fell sharply once word error rate exceeded 35 percent. "
            "Splitting long text into sentence chunks lowers time-to-first-audio for local voice assistants "
            "without changing total synthesis quality or requiring cloud inference."
        ),
    },
    {
        "prompt_id": "long_2",
        "length_bucket": "long",
        "text": (
            "For edge deployment on Apple Silicon, latency and memory footprint matter as much as raw accuracy. "
            "Running Whisper on the Metal GPU delivers real-time factors well below one percent on clean audio, "
            "while quantized CPU execution remains practical when GPU resources are shared. "
            "Pairing fast local speech recognition with an 82-million-parameter ONNX text-to-speech engine "
            "enables private end-to-end voice workflows. "
            "Careful benchmarking across short, medium, and long inputs ensures predictable responsiveness under real workloads."
        ),
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark local Kokoro-ONNX TTS TTFA, RTF, and Peak RSS.")
    parser.add_argument("--variant", choices=["int8", "fp16", "fp32"], default="int8")
    parser.add_argument("--voice", default="af_sarah")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache/kokoro"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/local_tts"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(f"Ensuring Kokoro-ONNX assets ({args.variant}) in {args.cache_dir}...", flush=True)
    model_path, voices_path = ensure_kokoro_assets(args.cache_dir, variant=args.variant)
    print(
        f"Loaded {model_path.name} ({model_path.stat().st_size / (1024 * 1024):.1f} MB) + "
        f"{voices_path.name} ({voices_path.stat().st_size / (1024 * 1024):.1f} MB)",
        flush=True,
    )

    backend = KokoroTTSBackend(
        model_path=model_path,
        voices_path=voices_path,
        variant=args.variant,
        voice=args.voice,
        speed=args.speed,
    )
    backend.warmup()

    raw_rows: list[dict[str, object]] = []
    demo_dir = args.out_dir / "demo_audio"
    demo_dir.mkdir(parents=True, exist_ok=True)
    saved_buckets: set[str] = set()
    demo_meta: list[dict[str, str]] = []

    for mode in ("whole", "sentence_stream"):
        for prompt in DEFAULT_PROMPTS:
            for rep in range(1, args.repeats + 1):
                res = backend.benchmark_prompt(
                    prompt_id=prompt["prompt_id"],
                    text=prompt["text"],
                    length_bucket=prompt["length_bucket"],
                    mode=mode,
                )
                row = res.to_metrics_dict()
                row["repeat"] = rep
                raw_rows.append(row)

                if (
                    mode == "sentence_stream"
                    and rep == 1
                    and prompt["length_bucket"] not in saved_buckets
                ):
                    fname = f"tts_{args.variant}_{prompt['length_bucket']}.wav"
                    save_wav(demo_dir / fname, res.waveform, sample_rate=res.sample_rate)
                    saved_buckets.add(prompt["length_bucket"])
                    demo_meta.append(
                        {
                            "filename": fname,
                            "prompt_id": prompt["prompt_id"],
                            "length_bucket": prompt["length_bucket"],
                            "variant": args.variant,
                            "voice": args.voice,
                            "sample_rate": str(res.sample_rate),
                            "audio_sec": f"{res.audio_sec:.3f}",
                            "ttfa_sec": f"{res.ttfa_sec:.3f}",
                            "rtf": f"{res.rtf:.4f}",
                            "text": prompt["text"],
                        }
                    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    runs_csv = args.out_dir / f"local_tts_runs_{args.variant}.csv"
    with runs_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(raw_rows[0].keys()))
        writer.writeheader()
        writer.writerows(raw_rows)

    summary_rows: list[dict[str, object]] = []
    for mode in ("whole", "sentence_stream"):
        for bucket in ("short", "medium", "long"):
            subset = [r for r in raw_rows if r["mode"] == mode and r["length_bucket"] == bucket]
            ttfas = [float(r["ttfa_sec"]) for r in subset]
            totals = [float(r["total_sec"]) for r in subset]
            rtfs = [float(r["rtf"]) for r in subset]
            audios = [float(r["audio_sec"]) for r in subset]
            peaks = [float(r["peak_rss_mb"]) for r in subset]
            row = {
                "engine": "kokoro-onnx",
                "model_variant": args.variant,
                "voice": args.voice,
                "mode": mode,
                "length_bucket": bucket,
                "runs": len(subset),
                "mean_chars": round(float(np.mean([int(r["num_chars"]) for r in subset])), 1),
                "mean_audio_sec": round(float(np.mean(audios)), 3),
                "median_ttfa_sec": round(float(np.median(ttfas)), 4),
                "p95_ttfa_sec": round(float(np.percentile(ttfas, 95)), 4),
                "median_total_sec": round(float(np.median(totals)), 4),
                "median_rtf": round(float(np.median(rtfs)), 4),
                "p95_rtf": round(float(np.percentile(rtfs, 95)), 4),
                "peak_rss_mb": round(float(max(peaks)), 1),
            }
            summary_rows.append(row)
            print(
                f"kokoro-{args.variant} | {mode:15s} | {bucket:6s} | "
                f"audio={row['mean_audio_sec']:.2f}s | TTFA_p50={row['median_ttfa_sec']:.3f}s | "
                f"Total_p50={row['median_total_sec']:.3f}s | RTF_p50={row['median_rtf']:.4f} | "
                f"PeakRSS={row['peak_rss_mb']:.1f}MB"
            )

    summary_csv = args.out_dir / f"local_tts_summary_{args.variant}.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    if demo_meta:
        with (demo_dir / "tts_demo_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(demo_meta[0].keys()))
            writer.writeheader()
            writer.writerows(demo_meta)

    print(f"Saved summary to {summary_csv}")


if __name__ == "__main__":
    main()
