from __future__ import annotations

import argparse
import csv
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from speech_eval.audio import TARGET_SAMPLE_RATE, add_noise_at_snr, load_audio_file
from speech_eval.benchmark import parse_snr_arg, summarize_latencies
from speech_eval.data_loader import load_local_manifest
from speech_eval.metrics import aggregate_corpus_metrics, compute_error_breakdown
from speech_eval.stt import create_stt_backend, get_rss_mb
from speech_eval.vad import SileroVAD


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run white vs. pink noise and Silero VAD threshold ablation on a local audio manifest."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/samples/librispeech_clean_100/manifest.csv"),
    )
    parser.add_argument("--models", nargs="+", default=["tiny.en", "base.en", "small.en"])
    parser.add_argument("--noise-types", nargs="+", default=["white", "pink"])
    parser.add_argument("--snrs", nargs="+", default=["clean", "10", "0"])
    parser.add_argument("--vad-thresholds", nargs="+", type=float, default=[0.3, 0.5, 0.7])
    parser.add_argument("--vad-model", default="base.en")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out-csv", type=Path, default=Path("results/local_noise_vad_ablation.csv"))
    return parser.parse_args()


def run_condition(
    items: list[dict[str, Any]],
    backend: Any,
    noise_type: str,
    snr_label: str,
    snr_db: float | None,
    vad: SileroVAD | None,
    vad_threshold: float | None,
    seed: int,
) -> dict[str, Any]:
    breakdowns = []
    rtfs = []
    speech_ratios = []
    total_audio_sec = 0.0
    total_vad_sec = 0.0
    total_stt_sec = 0.0
    peak_rss = get_rss_mb()

    for idx, item in enumerate(items):
        wav = item["waveform"]
        sr = item["sample_rate"]
        audio_sec = len(wav) / float(sr)

        if snr_db is None:
            proc = wav
        else:
            proc = add_noise_at_snr(wav, snr_db=snr_db, noise_type=noise_type, seed=seed + idx, clip=True)

        vad_sec = 0.0
        speech_ratio = 1.0
        stt_input = proc

        if vad is not None and vad_threshold is not None:
            vad_out = vad.segment_audio(proc, sample_rate=sr, threshold=vad_threshold)
            vad_sec = float(vad_out["vad_seconds"])
            speech_ratio = float(vad_out["speech_ratio"])
            stt_input = np.asarray(vad_out["speech_audio"], dtype=np.float32)

        res = backend.transcribe(stt_input, sample_rate=sr)
        err = compute_error_breakdown(item["transcript"], res.text, normalize=True)

        breakdowns.append(err)
        total_audio_sec += audio_sec
        total_vad_sec += vad_sec
        total_stt_sec += res.latency_sec
        speech_ratios.append(speech_ratio)
        rtfs.append((res.latency_sec + vad_sec) / audio_sec if audio_sec > 0 else 0.0)
        peak_rss = max(peak_rss, get_rss_mb())

    corpus = aggregate_corpus_metrics(breakdowns)
    lat = summarize_latencies(rtfs, total_stt_sec + total_vad_sec, total_audio_sec)

    return {
        "engine": backend.engine,
        "model_name": backend.model_name,
        "noise_type": "none" if snr_db is None else noise_type,
        "snr_label": snr_label,
        "vad_enabled": vad is not None,
        "vad_threshold": "none" if vad_threshold is None else f"{vad_threshold:.2f}",
        "utterances": corpus["utterances"],
        "total_audio_sec": round(total_audio_sec, 2),
        "mean_speech_ratio": round(float(np.mean(speech_ratios)), 4),
        "corpus_wer": round(float(corpus["corpus_wer"]), 4),
        "corpus_cer": round(float(corpus["corpus_cer"]), 4),
        "substitutions": corpus["substitutions"],
        "deletions": corpus["deletions"],
        "insertions": corpus["insertions"],
        "ref_words": corpus["ref_words"],
        "corpus_rtf": round(lat["corpus_rtf"], 4),
        "p95_rtf": round(lat["p95_rtf"], 4),
        "peak_rss_mb": round(peak_rss, 1),
        "platform": f"{platform.system()}-{platform.machine()}",
    }


def main() -> None:
    args = parse_args()
    records = load_local_manifest(args.manifest)
    if args.limit is not None:
        records = records[: args.limit]

    items = []
    for rec in records:
        wav, sr = load_audio_file(rec["resolved_audio_path"], target_sr=TARGET_SAMPLE_RATE)
        items.append(
            {
                "sample_id": rec["sample_id"],
                "transcript": rec["transcript"],
                "waveform": wav,
                "sample_rate": sr,
            }
        )

    vad = SileroVAD(onnx=True)
    rows: list[dict[str, Any]] = []
    t_all = time.perf_counter()

    for model_name in args.models:
        backend = create_stt_backend("mlx-whisper", model_name=model_name, fp16=True)
        backend.warmup()

        clean_row = run_condition(items, backend, "none", "clean", None, None, None, args.seed)
        rows.append(clean_row)
        print(
            f"[{model_name:8s} | clean | noise=none  | vad=none] "
            f"WER={clean_row['corpus_wer']:.4f} CER={clean_row['corpus_cer']:.4f} RTF={clean_row['corpus_rtf']:.4f}",
            flush=True,
        )

        for ntype in args.noise_types:
            for token in args.snrs:
                snr_label, snr_db = parse_snr_arg(token)
                if snr_db is None:
                    continue
                row = run_condition(items, backend, ntype, snr_label, snr_db, None, None, args.seed)
                rows.append(row)
                print(
                    f"[{model_name:8s} | {snr_label:5s} | noise={ntype:5s} | vad=none] "
                    f"WER={row['corpus_wer']:.4f} CER={row['corpus_cer']:.4f} RTF={row['corpus_rtf']:.4f}",
                    flush=True,
                )

        if model_name == args.vad_model:
            for ntype in args.noise_types:
                for token in args.snrs:
                    snr_label, snr_db = parse_snr_arg(token)
                    if snr_db is None:
                        continue
                    for thresh in args.vad_thresholds:
                        row = run_condition(items, backend, ntype, snr_label, snr_db, vad, thresh, args.seed)
                        rows.append(row)
                        print(
                            f"[{model_name:8s} | {snr_label:5s} | noise={ntype:5s} | vad={thresh:.2f}] "
                            f"WER={row['corpus_wer']:.4f} del={row['deletions']:4d} ins={row['insertions']:4d} "
                            f"speech_ratio={row['mean_speech_ratio']:.3f} RTF={row['corpus_rtf']:.4f}",
                            flush=True,
                        )

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(
        f"Saved {len(rows)} ablation rows to {args.out_csv} in {time.perf_counter() - t_all:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
