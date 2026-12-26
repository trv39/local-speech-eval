from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from speech_eval.pipeline import run_voice_pipeline_on_file
from speech_eval.stt import create_stt_backend
from speech_eval.tts import KokoroTTSBackend, ensure_kokoro_assets
from speech_eval.vad import SileroVAD


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="End-to-end local voice analytics pipeline: WAV -> VAD -> STT -> Financial NLP -> Kokoro TTS."
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        type=Path,
        required=True,
        help="One or more input WAV files.",
    )
    parser.add_argument("--stt-engine", choices=["mlx-whisper", "faster-whisper"], default="mlx-whisper")
    parser.add_argument("--stt-model", default="base.en")
    parser.add_argument("--use-vad", action="store_true")
    parser.add_argument("--vad-threshold", type=float, default=0.35)
    parser.add_argument("--tts-variant", choices=["int8", "fp16", "fp32"], default="int8")
    parser.add_argument("--tts-voice", default="af_sarah")
    parser.add_argument("--tts-mode", choices=["whole", "sentence_stream"], default="sentence_stream")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache/kokoro"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/voice_pipeline"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stt = create_stt_backend(args.stt_engine, model_name=args.stt_model)
    stt.warmup()

    model_path, voices_path = ensure_kokoro_assets(args.cache_dir, variant=args.tts_variant)
    tts = KokoroTTSBackend(
        model_path=model_path,
        voices_path=voices_path,
        variant=args.tts_variant,
        voice=args.tts_voice,
    )
    tts.warmup()

    vad = SileroVAD(onnx=True) if args.use_vad else None
    audio_out_dir = args.out_dir / "audio"
    audio_out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for wav_path in args.inputs:
        out_wav = audio_out_dir / f"{wav_path.stem}_summary.wav"
        res = run_voice_pipeline_on_file(
            input_path=wav_path,
            stt_backend=stt,
            tts_backend=tts,
            vad=vad,
            vad_threshold=args.vad_threshold,
            tts_mode=args.tts_mode,
            output_wav=out_wav,
        )
        row = res.to_metrics_dict()
        row["output_wav"] = out_wav.name
        rows.append(row)

        print(f"=== {res.input_name} ({res.audio_sec:.2f}s input -> {res.tts_audio_sec:.2f}s spoken summary) ===")
        print(f"  Transcript : {res.clean_transcript}")
        print(f"  Entities   : {row['entities'] or 'none'}")
        print(f"  Summary    : {res.spoken_summary}")
        print(
            f"  Waterfall  : load={row['load_ms']:.1f}ms | vad={row['vad_ms']:.1f}ms | "
            f"stt={row['stt_ms']:.1f}ms | nlp={row['nlp_ms']:.2f}ms | "
            f"tts_ttfa={row['tts_ttfa_ms']:.1f}ms -> E2E_TTFA={row['e2e_ttfa_ms']:.1f}ms "
            f"(E2E_Total={row['e2e_total_ms']:.1f}ms, PeakRSS={row['peak_rss_mb']:.1f}MB)"
        )

    csv_path = args.out_dir / "voice_pipeline_latency.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved pipeline latency waterfall to {csv_path}")


if __name__ == "__main__":
    main()
