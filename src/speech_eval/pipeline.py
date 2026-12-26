from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from speech_eval.audio import TARGET_SAMPLE_RATE, load_audio_file, save_wav
from speech_eval.diagnostics import detect_repetition_loop, trim_repetition_loops
from speech_eval.nlp import correct_financial_terms, extract_financial_entities
from speech_eval.stt import get_rss_mb


def build_spoken_summary(
    clean_transcript: str,
    entities: list[tuple[str, str]],
    audio_sec: float,
) -> str:
    cleaned = (clean_transcript or "").strip()
    if not cleaned:
        return "No speech was detected in the audio clip."

    grouped: dict[str, list[str]] = {
        "PERIOD": [],
        "METRIC": [],
        "CURRENCY": [],
        "PERCENT": [],
    }
    for label, val in entities:
        if label in grouped and val not in grouped[label]:
            grouped[label].append(val)

    total_unique = sum(len(v) for v in grouped.values())
    if total_unique == 0:
        preview = " ".join(cleaned.split()[:18]).rstrip(".!?")
        return (
            f"Transcribed {audio_sec:.1f} seconds of audio with no financial entities detected. "
            f"Transcript excerpt: {preview}."
        )

    parts = [
        f"Analyzed {audio_sec:.1f} seconds of earnings audio and extracted {total_unique} financial entities."
    ]
    if grouped["PERIOD"]:
        parts.append(f"Reporting periods mentioned: {', '.join(grouped['PERIOD'][:4])}.")
    if grouped["METRIC"]:
        parts.append(f"Key metrics referenced: {', '.join(grouped['METRIC'][:5])}.")
    if grouped["CURRENCY"]:
        spoken_curr = [
            (f"{c[1:]} dollars" if c.startswith("$") else (f"{c[1:]} euros" if c.startswith("€") else (f"{c[1:]} pounds" if c.startswith("£") else c))) for c in grouped["CURRENCY"][:4]
        ]
        parts.append(f"Monetary figures: {', '.join(spoken_curr)}.")
    if grouped["PERCENT"]:
        spoken_pct = [
            p.replace("%", " percent").replace("bps", "basis points")
            for p in grouped["PERCENT"][:4]
        ]
        parts.append(f"Rates and margins: {', '.join(spoken_pct)}.")

    return " ".join(parts)


@dataclass(frozen=True)
class VoicePipelineResult:
    input_name: str
    audio_sec: float
    vad_enabled: bool
    speech_ratio: float
    raw_transcript: str
    clean_transcript: str
    loop_detected: bool
    entities: tuple[tuple[str, str], ...]
    spoken_summary: str
    load_sec: float
    vad_sec: float
    stt_sec: float
    nlp_sec: float
    tts_ttfa_sec: float
    tts_total_sec: float
    end_to_end_ttfa_sec: float
    end_to_end_total_sec: float
    tts_audio_sec: float
    tts_sample_rate: int
    peak_rss_mb: float
    output_waveform: np.ndarray

    def to_metrics_dict(self) -> dict[str, Any]:
        return {
            "input_name": self.input_name,
            "audio_sec": round(self.audio_sec, 3),
            "vad_enabled": self.vad_enabled,
            "speech_ratio": round(self.speech_ratio, 4),
            "loop_detected": self.loop_detected,
            "num_entities": len(self.entities),
            "entities": "; ".join(f"{k}:{v}" for k, v in self.entities),
            "load_ms": round(self.load_sec * 1000.0, 2),
            "vad_ms": round(self.vad_sec * 1000.0, 2),
            "stt_ms": round(self.stt_sec * 1000.0, 2),
            "nlp_ms": round(self.nlp_sec * 1000.0, 2),
            "tts_ttfa_ms": round(self.tts_ttfa_sec * 1000.0, 2),
            "tts_total_ms": round(self.tts_total_sec * 1000.0, 2),
            "e2e_ttfa_ms": round(self.end_to_end_ttfa_sec * 1000.0, 2),
            "e2e_total_ms": round(self.end_to_end_total_sec * 1000.0, 2),
            "tts_audio_sec": round(self.tts_audio_sec, 3),
            "peak_rss_mb": round(self.peak_rss_mb, 1),
            "clean_transcript": self.clean_transcript,
            "spoken_summary": self.spoken_summary,
        }


def run_voice_pipeline(
    waveform: np.ndarray,
    sample_rate: int,
    stt_backend: Any,
    tts_backend: Any,
    input_name: str = "clip",
    vad: Any | None = None,
    vad_threshold: float = 0.35,
    tts_mode: str = "sentence_stream",
    load_sec: float = 0.0,
) -> VoicePipelineResult:
    audio_sec = len(waveform) / float(sample_rate) if sample_rate > 0 else 0.0
    peak_rss = get_rss_mb()

    vad_sec = 0.0
    speech_ratio = 1.0
    stt_input = np.asarray(waveform, dtype=np.float32)

    if vad is not None:
        vout = vad.segment_audio(stt_input, sample_rate=sample_rate, threshold=vad_threshold)
        vad_sec = float(vout["vad_seconds"])
        speech_ratio = float(vout["speech_ratio"])
        stt_input = np.asarray(vout["speech_audio"], dtype=np.float32)
        peak_rss = max(peak_rss, get_rss_mb())

    stt_res = stt_backend.transcribe(stt_input, sample_rate=sample_rate)
    stt_sec = float(stt_res.latency_sec)
    raw_text = stt_res.text
    peak_rss = max(peak_rss, get_rss_mb())

    t_nlp0 = time.perf_counter()
    loop_detected = detect_repetition_loop(raw_text)
    trimmed = trim_repetition_loops(raw_text)
    clean_text = correct_financial_terms(trimmed)
    entities = extract_financial_entities(clean_text)
    spoken_summary = build_spoken_summary(clean_text, entities, audio_sec)
    nlp_sec = time.perf_counter() - t_nlp0

    tts_res = tts_backend.benchmark_prompt(
        prompt_id=input_name,
        text=spoken_summary,
        length_bucket="pipeline",
        mode=tts_mode,
    )
    peak_rss = max(peak_rss, float(tts_res.peak_rss_mb), get_rss_mb())

    e2e_ttfa = load_sec + vad_sec + stt_sec + nlp_sec + float(tts_res.ttfa_sec)
    e2e_total = load_sec + vad_sec + stt_sec + nlp_sec + float(tts_res.total_sec)

    return VoicePipelineResult(
        input_name=input_name,
        audio_sec=audio_sec,
        vad_enabled=vad is not None,
        speech_ratio=speech_ratio,
        raw_transcript=raw_text,
        clean_transcript=clean_text,
        loop_detected=loop_detected,
        entities=tuple(entities),
        spoken_summary=spoken_summary,
        load_sec=load_sec,
        vad_sec=vad_sec,
        stt_sec=stt_sec,
        nlp_sec=nlp_sec,
        tts_ttfa_sec=float(tts_res.ttfa_sec),
        tts_total_sec=float(tts_res.total_sec),
        end_to_end_ttfa_sec=e2e_ttfa,
        end_to_end_total_sec=e2e_total,
        tts_audio_sec=float(tts_res.audio_sec),
        tts_sample_rate=int(tts_res.sample_rate),
        peak_rss_mb=peak_rss,
        output_waveform=tts_res.waveform,
    )


def run_voice_pipeline_on_file(
    input_path: str | Path,
    stt_backend: Any,
    tts_backend: Any,
    vad: Any | None = None,
    vad_threshold: float = 0.35,
    tts_mode: str = "sentence_stream",
    output_wav: str | Path | None = None,
) -> VoicePipelineResult:
    path = Path(input_path)
    t0 = time.perf_counter()
    wav, sr = load_audio_file(path, target_sr=TARGET_SAMPLE_RATE)
    load_sec = time.perf_counter() - t0

    result = run_voice_pipeline(
        waveform=wav,
        sample_rate=sr,
        stt_backend=stt_backend,
        tts_backend=tts_backend,
        input_name=path.stem,
        vad=vad,
        vad_threshold=vad_threshold,
        tts_mode=tts_mode,
        load_sec=load_sec,
    )
    if output_wav is not None and result.output_waveform.size > 0:
        save_wav(output_wav, result.output_waveform, sample_rate=result.tts_sample_rate)
    return result
