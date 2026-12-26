from __future__ import annotations

import argparse
import csv
import math
import platform
import sys
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from run_local_tts_benchmark import DEFAULT_PROMPTS
from speech_eval.audio import TARGET_SAMPLE_RATE
from speech_eval.metrics import aggregate_corpus_metrics, compute_error_breakdown
from speech_eval.stt import create_stt_backend
from speech_eval.tts import KokoroTTSBackend, ensure_kokoro_assets


def _resample_to_16k(waveform: np.ndarray, orig_sr: int) -> np.ndarray:
    arr = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if orig_sr == TARGET_SAMPLE_RATE:
        return arr
    gcd = math.gcd(orig_sr, TARGET_SAMPLE_RATE)
    return np.ascontiguousarray(
        resample_poly(arr, TARGET_SAMPLE_RATE // gcd, orig_sr // gcd),
        dtype=np.float32,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure round-trip TTS intelligibility (Kokoro-ONNX -> Whisper STT WER/CER)."
    )
    parser.add_argument("--tts-variant", choices=["int8", "fp16", "fp32"], default="int8")
    parser.add_argument("--tts-voice", default="af_sarah")
    parser.add_argument("--stt-engine", choices=["mlx-whisper", "faster-whisper"], default="mlx-whisper")
    parser.add_argument("--stt-model", default="base.en")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache/kokoro"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/local_tts"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path, voices_path = ensure_kokoro_assets(args.cache_dir, variant=args.tts_variant)
    tts = KokoroTTSBackend(
        model_path=model_path,
        voices_path=voices_path,
        variant=args.tts_variant,
        voice=args.tts_voice,
    )
    tts.warmup()

    stt = create_stt_backend(args.stt_engine, model_name=args.stt_model)
    stt.warmup()

    rows: list[dict[str, object]] = []
    breakdowns = []

    for prompt in DEFAULT_PROMPTS:
        tts_res = tts.benchmark_prompt(
            prompt_id=prompt["prompt_id"],
            text=prompt["text"],
            length_bucket=prompt["length_bucket"],
            mode="sentence_stream",
        )
        wav_16k = _resample_to_16k(tts_res.waveform, tts_res.sample_rate)
        stt_res = stt.transcribe(wav_16k, sample_rate=TARGET_SAMPLE_RATE)
        err = compute_error_breakdown(prompt["text"], stt_res.text, normalize=True)
        breakdowns.append(err)

        row = {
            "prompt_id": prompt["prompt_id"],
            "length_bucket": prompt["length_bucket"],
            "tts_variant": args.tts_variant,
            "tts_voice": args.tts_voice,
            "stt_engine": args.stt_engine,
            "stt_model": args.stt_model,
            "audio_sec": round(tts_res.audio_sec, 3),
            "wer": round(err.wer, 4),
            "cer": round(err.cer, 4),
            "substitutions": err.substitutions,
            "deletions": err.deletions,
            "insertions": err.insertions,
            "ref_words": err.ref_words,
            "reference_text": prompt["text"],
            "roundtrip_transcript": stt_res.text,
            "platform": f"{platform.system()}-{platform.machine()}",
        }
        rows.append(row)
        print(
            f"[{prompt['prompt_id']:8s} | {prompt['length_bucket']:6s}] "
            f"audio={row['audio_sec']:5.2f}s | RT-WER={row['wer']:.4f} | RT-CER={row['cer']:.4f} | "
            f"sub={err.substitutions} del={err.deletions} ins={err.insertions}"
        )

    corpus = aggregate_corpus_metrics(breakdowns)
    summary_row = {
        "prompt_id": "CORPUS_TOTAL",
        "length_bucket": "all",
        "tts_variant": args.tts_variant,
        "tts_voice": args.tts_voice,
        "stt_engine": args.stt_engine,
        "stt_model": args.stt_model,
        "audio_sec": round(sum(float(r["audio_sec"]) for r in rows), 3),
        "wer": round(float(corpus["corpus_wer"]), 4),
        "cer": round(float(corpus["corpus_cer"]), 4),
        "substitutions": corpus["substitutions"],
        "deletions": corpus["deletions"],
        "insertions": corpus["insertions"],
        "ref_words": corpus["ref_words"],
        "reference_text": "",
        "roundtrip_transcript": "",
        "platform": f"{platform.system()}-{platform.machine()}",
    }
    rows.append(summary_row)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = args.out_dir / f"tts_intelligibility_{args.tts_variant}.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(
        f"[CORPUS  | all   ] n={len(DEFAULT_PROMPTS)} | audio={summary_row['audio_sec']:.2f}s | "
        f"Round-Trip WER={summary_row['wer']:.4f} | Round-Trip CER={summary_row['cer']:.4f}"
    )
    print(f"Saved intelligibility report to {out_csv}")


if __name__ == "__main__":
    main()
