from __future__ import annotations

import argparse
import csv
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from speech_eval.data_loader import iter_hf_samples
from speech_eval.diagnostics import detect_repetition_loop, trim_repetition_loops
from speech_eval.metrics import aggregate_corpus_metrics, compute_error_breakdown
from speech_eval.nlp import aggregate_entity_metrics, evaluate_entity_extraction
from speech_eval.stt import create_stt_backend
from speech_eval.vad import SileroVAD


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit Whisper insertion/hallucination loops on Earnings-22 and benchmark mitigations."
    )
    parser.add_argument("--model", default="base.en")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--skip", type=int, default=0)
    parser.add_argument("--vad-threshold", type=float, default=0.35)
    parser.add_argument(
        "--out-summary",
        type=Path,
        default=Path("results/earnings22_hallucination_audit.csv"),
    )
    parser.add_argument(
        "--out-cases",
        type=Path,
        default=Path("results/earnings22_hallucination_cases.csv"),
    )
    return parser.parse_args()


def _summarize_strategy(
    name: str,
    model_name: str,
    samples: list[dict[str, Any]],
    hypotheses: list[str],
    total_proc_sec: float,
    total_audio_sec: float,
    mean_speech_ratio: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    breakdowns = []
    ent_results = []
    loop_utterances = 0
    severe_insertion_utts = 0
    per_utt: list[dict[str, Any]] = []

    for item, hyp in zip(samples, hypotheses):
        ref = item["transcript"]
        err = compute_error_breakdown(ref, hyp, normalize=True)
        ent = evaluate_entity_extraction(ref, hyp, apply_correction=True)
        has_loop = detect_repetition_loop(hyp)
        if has_loop:
            loop_utterances += 1
        if err.insertions >= 10:
            severe_insertion_utts += 1

        breakdowns.append(err)
        ent_results.append(ent)
        per_utt.append(
            {
                "sample_id": item["sample_id"],
                "audio_sec": round(item["duration_sec"], 2),
                "wer": round(err.wer, 4),
                "substitutions": err.substitutions,
                "deletions": err.deletions,
                "insertions": err.insertions,
                "ref_words": err.ref_words,
                "has_loop": has_loop,
                "reference": ref,
                "hypothesis": hyp,
            }
        )

    corpus = aggregate_corpus_metrics(breakdowns)
    ent_agg = aggregate_entity_metrics(ent_results)
    ref_w = max(1, int(corpus["ref_words"]))
    summary = {
        "strategy": name,
        "model_name": model_name,
        "utterances": corpus["utterances"],
        "total_audio_sec": round(total_audio_sec, 2),
        "corpus_wer": round(float(corpus["corpus_wer"]), 4),
        "corpus_cer": round(float(corpus["corpus_cer"]), 4),
        "substitutions": corpus["substitutions"],
        "deletions": corpus["deletions"],
        "insertions": corpus["insertions"],
        "insertion_rate": round(int(corpus["insertions"]) / ref_w, 4),
        "ref_words": corpus["ref_words"],
        "loop_utterances": loop_utterances,
        "severe_ins_utts_10plus": severe_insertion_utts,
        "entity_f1": round(float(ent_agg["f1"]), 4),
        "mean_speech_ratio": round(mean_speech_ratio, 4),
        "corpus_rtf": round(total_proc_sec / total_audio_sec if total_audio_sec > 0 else 0.0, 4),
        "platform": f"{platform.system()}-{platform.machine()}",
    }
    return summary, per_utt


def main() -> None:
    args = parse_args()
    print(f"Streaming {args.limit} clips from distil-whisper/earnings22 (skip={args.skip})...", flush=True)

    samples: list[dict[str, Any]] = []
    for sample in iter_hf_samples("earnings22", limit=args.limit, skip=args.skip):
        if sample.waveform.size == 0 or not sample.transcript:
            continue
        samples.append(
            {
                "sample_id": sample.sample_id,
                "transcript": sample.transcript,
                "waveform": sample.waveform,
                "sample_rate": sample.sample_rate,
                "duration_sec": sample.duration_sec,
            }
        )
    total_audio_sec = sum(s["duration_sec"] for s in samples)
    print(f"Loaded {len(samples)} valid clips ({total_audio_sec / 60.0:.1f} min of audio).", flush=True)

    backend = create_stt_backend("mlx-whisper", model_name=args.model, fp16=True)
    backend.warmup()
    vad = SileroVAD(onnx=True)

    raw_hyps: list[str] = []
    raw_stt_sec = 0.0
    for item in samples:
        res = backend.transcribe(item["waveform"], sample_rate=item["sample_rate"])
        raw_hyps.append(res.text)
        raw_stt_sec += res.latency_sec

    t_trim0 = time.perf_counter()
    trimmed_hyps = [trim_repetition_loops(h) for h in raw_hyps]
    trim_sec = time.perf_counter() - t_trim0

    vad_hyps: list[str] = []
    vad_proc_sec = 0.0
    speech_ratios: list[float] = []
    for item in samples:
        vout = vad.segment_audio(
            item["waveform"],
            sample_rate=item["sample_rate"],
            threshold=args.vad_threshold,
        )
        vad_proc_sec += float(vout["vad_seconds"])
        speech_ratios.append(float(vout["speech_ratio"]))
        speech_wav = np.asarray(vout["speech_audio"], dtype=np.float32)
        res = backend.transcribe(speech_wav, sample_rate=item["sample_rate"])
        vad_hyps.append(res.text)
        vad_proc_sec += res.latency_sec

    t_trim1 = time.perf_counter()
    vad_trimmed_hyps = [trim_repetition_loops(h) for h in vad_hyps]
    vad_trim_sec = time.perf_counter() - t_trim1

    mean_sr = float(np.mean(speech_ratios)) if speech_ratios else 1.0

    strategies = [
        ("baseline", raw_hyps, raw_stt_sec, 1.0),
        ("trim_loops", trimmed_hyps, raw_stt_sec + trim_sec, 1.0),
        (f"vad_{args.vad_threshold:.2f}", vad_hyps, vad_proc_sec, mean_sr),
        (f"vad_{args.vad_threshold:.2f}_plus_trim", vad_trimmed_hyps, vad_proc_sec + vad_trim_sec, mean_sr),
    ]

    summary_rows: list[dict[str, Any]] = []
    utt_by_strat: dict[str, list[dict[str, Any]]] = {}

    for name, hyps, proc_sec, sr_ratio in strategies:
        srow, per_utt = _summarize_strategy(
            name, args.model, samples, hyps, proc_sec, total_audio_sec, sr_ratio
        )
        summary_rows.append(srow)
        utt_by_strat[name] = per_utt
        print(
            f"[{name:18s}] WER={srow['corpus_wer']:.4f} | "
            f"sub={srow['substitutions']:4d} del={srow['deletions']:4d} ins={srow['insertions']:4d} "
            f"(ins_rate={srow['insertion_rate']:.4f}) | loops={srow['loop_utterances']:2d} | "
            f"ins>=10={srow['severe_ins_utts_10plus']:2d} | F1={srow['entity_f1']:.4f} | RTF={srow['corpus_rtf']:.4f}",
            flush=True,
        )

    args.out_summary.parent.mkdir(parents=True, exist_ok=True)
    with args.out_summary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    base_utts = utt_by_strat["baseline"]
    mit_key = f"vad_{args.vad_threshold:.2f}_plus_trim"
    mit_utts = utt_by_strat[mit_key]

    paired = []
    for b, m in zip(base_utts, mit_utts):
        if b["insertions"] >= 5 or b["has_loop"]:
            paired.append(
                {
                    "sample_id": b["sample_id"],
                    "audio_sec": b["audio_sec"],
                    "baseline_ins": b["insertions"],
                    "mitigated_ins": m["insertions"],
                    "ins_delta": m["insertions"] - b["insertions"],
                    "baseline_wer": b["wer"],
                    "mitigated_wer": m["wer"],
                    "baseline_loop": b["has_loop"],
                    "mitigated_loop": m["has_loop"],
                    "reference": b["reference"],
                    "baseline_hyp": b["hypothesis"],
                    "mitigated_hyp": m["hypothesis"],
                }
            )
    paired.sort(key=lambda r: (r["baseline_ins"], r["baseline_wer"]), reverse=True)
    if paired:
        with args.out_cases.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(paired[0].keys()))
            writer.writeheader()
            writer.writerows(paired[:25])

    print(f"Saved audit summary to {args.out_summary} and {len(paired[:25])} cases to {args.out_cases}", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
