from __future__ import annotations

import csv
import platform
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from speech_eval.audio import TARGET_SAMPLE_RATE, add_noise_at_snr
from speech_eval.metrics import (
    ErrorBreakdown,
    aggregate_corpus_metrics,
    compute_error_breakdown,
    normalize_transcript,
)
from speech_eval.nlp import (
    EntityEvalResult,
    aggregate_entity_metrics,
    evaluate_entity_extraction,
)
from speech_eval.stt import get_rss_mb

SUMMARY_KEY_FIELDS = (
    "engine",
    "model_name",
    "compute_type",
    "dataset",
    "noise_type",
    "snr_label",
    "vad_enabled",
)


def parse_snr_arg(value: str) -> tuple[str, float | None]:
    cleaned = value.strip().lower()
    if cleaned in ("clean", "none", "inf"):
        return "clean", None
    numeric = cleaned.replace("db", "").strip()
    snr_val = float(numeric)
    label = f"{int(snr_val)}dB" if snr_val.is_integer() else f"{snr_val:g}dB"
    return label, snr_val


def summarize_latencies(
    rtfs: list[float],
    total_proc_sec: float,
    total_audio_sec: float,
) -> dict[str, float]:
    if not rtfs:
        raise ValueError("rtfs must not be empty.")
    arr = np.asarray(rtfs, dtype=np.float64)
    corpus_rtf = total_proc_sec / total_audio_sec if total_audio_sec > 0 else 0.0
    return {
        "corpus_rtf": float(corpus_rtf),
        "mean_rtf": float(np.mean(arr)),
        "p50_rtf": float(np.percentile(arr, 50)),
        "p95_rtf": float(np.percentile(arr, 95)),
    }


def upsert_summary_row(
    summary_csv: Path,
    row: dict[str, Any],
    key_fields: tuple[str, ...] = SUMMARY_KEY_FIELDS,
) -> list[dict[str, str]]:
    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    existing: list[dict[str, str]] = []
    if summary_csv.exists():
        with summary_csv.open("r", newline="", encoding="utf-8") as handle:
            existing = list(csv.DictReader(handle))

    str_row = {k: str(v) for k, v in row.items()}
    new_key = tuple(str_row.get(k, "") for k in key_fields)

    replaced = False
    for idx, old in enumerate(existing):
        if tuple(old.get(k, "") for k in key_fields) == new_key:
            existing[idx] = str_row
            replaced = True
            break
    if not replaced:
        existing.append(str_row)

    fieldnames = list(str_row.keys())
    for item in existing:
        for key in item.keys():
            if key not in fieldnames:
                fieldnames.append(key)

    with summary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(existing)

    return existing


def write_rows_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def evaluate_utterances(
    items: Iterable[dict[str, Any]],
    backend: Any,
    dataset_name: str,
    snr_label: str = "clean",
    snr_db: float | None = None,
    noise_type: str = "white",
    seed: int = 42,
    vad: Any | None = None,
    eval_financial_nlp: bool = False,
    baseline_rss_mb: float | None = None,
    device_label: str = "",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    start_rss = get_rss_mb() if baseline_rss_mb is None else float(baseline_rss_mb)
    peak_rss = max(start_rss, get_rss_mb())

    utterance_rows: list[dict[str, Any]] = []
    breakdowns: list[ErrorBreakdown] = []
    raw_nlp_results: list[EntityEvalResult] = []
    cor_nlp_results: list[EntityEvalResult] = []
    rtfs: list[float] = []

    total_audio_sec = 0.0
    total_stt_sec = 0.0
    total_vad_sec = 0.0
    speech_ratios: list[float] = []

    for idx, item in enumerate(items):
        waveform = np.asarray(item["waveform"], dtype=np.float32)
        sr = int(item.get("sample_rate", TARGET_SAMPLE_RATE))
        ref_text = str(item.get("transcript", ""))
        sample_id = str(item.get("sample_id", f"sample_{idx:06d}"))
        audio_sec = len(waveform) / float(sr)

        if snr_db is not None:
            proc_audio = add_noise_at_snr(
                waveform,
                snr_db=snr_db,
                noise_type=noise_type,
                seed=seed + idx,
                clip=True,
            )
        else:
            proc_audio = waveform

        vad_sec = 0.0
        num_segments = 0
        speech_ratio = 1.0
        stt_input = proc_audio

        if vad is not None:
            vad_out = vad.segment_audio(proc_audio, sample_rate=sr)
            vad_sec = float(vad_out["vad_seconds"])
            num_segments = int(vad_out["num_segments"])
            speech_ratio = float(vad_out["speech_ratio"])
            stt_input = np.asarray(vad_out["speech_audio"], dtype=np.float32)

        stt_res = backend.transcribe(stt_input, sample_rate=sr)
        end_to_end_rtf = (stt_res.latency_sec + vad_sec) / audio_sec if audio_sec > 0 else 0.0

        err = compute_error_breakdown(ref_text, stt_res.text, normalize=True)
        breakdowns.append(err)
        rtfs.append(end_to_end_rtf)

        total_audio_sec += audio_sec
        total_stt_sec += stt_res.latency_sec
        total_vad_sec += vad_sec
        speech_ratios.append(speech_ratio)

        current_rss = get_rss_mb()
        if current_rss > peak_rss:
            peak_rss = current_rss

        row: dict[str, Any] = {
            "sample_id": sample_id,
            "dataset": dataset_name,
            "engine": backend.engine,
            "model_name": backend.model_name,
            "compute_type": backend.compute_type,
            "noise_type": "none" if snr_db is None else noise_type,
            "snr_label": snr_label,
            "vad_enabled": vad is not None,
            "audio_sec": round(audio_sec, 4),
            "vad_sec": round(vad_sec, 4),
            "stt_sec": round(stt_res.latency_sec, 4),
            "rtf": round(end_to_end_rtf, 4),
            "num_segments": num_segments,
            "speech_ratio": round(speech_ratio, 4),
            "wer": round(err.wer, 4),
            "cer": round(err.cer, 4),
            "substitutions": err.substitutions,
            "deletions": err.deletions,
            "insertions": err.insertions,
            "ref_words": err.ref_words,
            "reference": ref_text,
            "hypothesis": stt_res.text,
            "reference_norm": normalize_transcript(ref_text),
            "hypothesis_norm": normalize_transcript(stt_res.text),
        }

        if eval_financial_nlp:
            raw_ent = evaluate_entity_extraction(ref_text, stt_res.text, apply_correction=False)
            cor_ent = evaluate_entity_extraction(ref_text, stt_res.text, apply_correction=True)
            raw_nlp_results.append(raw_ent)
            cor_nlp_results.append(cor_ent)
            row["raw_entity_f1"] = round(raw_ent.f1, 4)
            row["corrected_entity_f1"] = round(cor_ent.f1, 4)

        utterance_rows.append(row)

    if not breakdowns:
        raise ValueError("No utterances were evaluated.")

    corpus = aggregate_corpus_metrics(breakdowns)
    lat = summarize_latencies(rtfs, total_stt_sec + total_vad_sec, total_audio_sec)

    summary: dict[str, Any] = {
        "engine": backend.engine,
        "model_name": backend.model_name,
        "compute_type": backend.compute_type,
        "device": device_label or getattr(backend, "device", "apple_silicon_gpu"),
        "dataset": dataset_name,
        "noise_type": "none" if snr_db is None else noise_type,
        "snr_label": snr_label,
        "vad_enabled": vad is not None,
        "utterances": corpus["utterances"],
        "total_audio_sec": round(total_audio_sec, 2),
        "total_vad_sec": round(total_vad_sec, 3),
        "total_stt_sec": round(total_stt_sec, 3),
        "mean_speech_ratio": round(float(np.mean(speech_ratios)), 4),
        "corpus_wer": round(float(corpus["corpus_wer"]), 4),
        "corpus_cer": round(float(corpus["corpus_cer"]), 4),
        "substitutions": corpus["substitutions"],
        "deletions": corpus["deletions"],
        "insertions": corpus["insertions"],
        "ref_words": corpus["ref_words"],
        "corpus_rtf": round(lat["corpus_rtf"], 4),
        "p50_rtf": round(lat["p50_rtf"], 4),
        "p95_rtf": round(lat["p95_rtf"], 4),
        "baseline_rss_mb": round(start_rss, 1),
        "peak_rss_mb": round(peak_rss, 1),
        "rss_delta_mb": round(max(0.0, peak_rss - start_rss), 1),
        "platform": f"{platform.system()}-{platform.machine()}",
    }

    if eval_financial_nlp and raw_nlp_results:
        raw_agg = aggregate_entity_metrics(raw_nlp_results)
        cor_agg = aggregate_entity_metrics(cor_nlp_results)
        summary["raw_entity_f1"] = round(float(raw_agg["f1"]), 4)
        summary["corrected_entity_f1"] = round(float(cor_agg["f1"]), 4)
        summary["ref_entities"] = int(raw_agg["ref_entities"])

    return utterance_rows, summary
