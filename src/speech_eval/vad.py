from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from speech_eval.audio import TARGET_SAMPLE_RATE, to_mono_float32

SUPPORTED_VAD_SAMPLE_RATES = (8000, 16000)


@dataclass(frozen=True)
class SpeechSegment:
    start_sample: int
    end_sample: int
    sample_rate: int = TARGET_SAMPLE_RATE

    def __post_init__(self) -> None:
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive.")
        if self.start_sample < 0 or self.end_sample < self.start_sample:
            raise ValueError(
                f"Invalid segment bounds: start={self.start_sample}, end={self.end_sample}."
            )

    @property
    def start_sec(self) -> float:
        return self.start_sample / self.sample_rate

    @property
    def end_sec(self) -> float:
        return self.end_sample / self.sample_rate

    @property
    def duration_sec(self) -> float:
        return (self.end_sample - self.start_sample) / self.sample_rate


def merge_close_segments(
    segments: list[SpeechSegment],
    max_gap_sec: float = 0.0,
) -> list[SpeechSegment]:
    if max_gap_sec < 0:
        raise ValueError("max_gap_sec must be non-negative.")
    if not segments:
        return []

    sr = segments[0].sample_rate
    if any(seg.sample_rate != sr for seg in segments):
        raise ValueError("All segments must share the same sample_rate.")

    ordered = sorted(segments, key=lambda s: (s.start_sample, s.end_sample))
    max_gap_samples = int(round(max_gap_sec * sr))
    merged = [ordered[0]]

    for seg in ordered[1:]:
        prev = merged[-1]
        if seg.start_sample <= prev.end_sample + max_gap_samples:
            merged[-1] = SpeechSegment(
                start_sample=prev.start_sample,
                end_sample=max(prev.end_sample, seg.end_sample),
                sample_rate=sr,
            )
        else:
            merged.append(seg)

    return merged


def extract_speech_audio(
    waveform: np.ndarray,
    segments: list[SpeechSegment],
) -> np.ndarray:
    arr = to_mono_float32(waveform)
    if not segments:
        return np.empty(0, dtype=np.float32)

    merged = merge_close_segments(segments, max_gap_sec=0.0)
    n = len(arr)
    slices = []
    for seg in merged:
        start = min(seg.start_sample, n)
        end = min(seg.end_sample, n)
        if end > start:
            slices.append(arr[start:end])

    if not slices:
        return np.empty(0, dtype=np.float32)
    return np.concatenate(slices).astype(np.float32, copy=False)


def compute_speech_ratio(total_samples: int, segments: list[SpeechSegment]) -> float:
    if total_samples <= 0:
        raise ValueError("total_samples must be positive.")
    if not segments:
        return 0.0
    merged = merge_close_segments(segments, max_gap_sec=0.0)
    speech_samples = sum(
        max(0, min(seg.end_sample, total_samples) - min(seg.start_sample, total_samples))
        for seg in merged
    )
    return float(min(1.0, speech_samples / total_samples))


class SileroVAD:
    def __init__(self, onnx: bool = True) -> None:
        from silero_vad import load_silero_vad

        self.onnx = onnx
        self._model = load_silero_vad(onnx=onnx)

    def detect(
        self,
        waveform: np.ndarray,
        sample_rate: int = TARGET_SAMPLE_RATE,
        threshold: float = 0.5,
        min_speech_duration_ms: int = 250,
        min_silence_duration_ms: int = 100,
        speech_pad_ms: int = 30,
        max_gap_sec: float = 0.0,
    ) -> list[SpeechSegment]:
        if sample_rate not in SUPPORTED_VAD_SAMPLE_RATES:
            raise ValueError(
                f"Silero VAD supports sample rates {SUPPORTED_VAD_SAMPLE_RATES}, got {sample_rate}."
            )
        import torch
        from silero_vad import get_speech_timestamps

        mono = to_mono_float32(waveform)
        tensor = torch.from_numpy(mono)
        raw_segments = get_speech_timestamps(
            tensor,
            self._model,
            sampling_rate=sample_rate,
            threshold=threshold,
            min_speech_duration_ms=min_speech_duration_ms,
            min_silence_duration_ms=min_silence_duration_ms,
            speech_pad_ms=speech_pad_ms,
            return_seconds=False,
        )
        segments = [
            SpeechSegment(
                start_sample=int(item["start"]),
                end_sample=int(item["end"]),
                sample_rate=sample_rate,
            )
            for item in raw_segments
        ]
        if max_gap_sec > 0.0:
            segments = merge_close_segments(segments, max_gap_sec=max_gap_sec)
        return segments

    def segment_audio(
        self,
        waveform: np.ndarray,
        sample_rate: int = TARGET_SAMPLE_RATE,
        threshold: float = 0.5,
        min_speech_duration_ms: int = 250,
        min_silence_duration_ms: int = 100,
        speech_pad_ms: int = 30,
        max_gap_sec: float = 0.0,
    ) -> dict[str, object]:
        mono = to_mono_float32(waveform)
        t0 = time.perf_counter()
        segments = self.detect(
            mono,
            sample_rate=sample_rate,
            threshold=threshold,
            min_speech_duration_ms=min_speech_duration_ms,
            min_silence_duration_ms=min_silence_duration_ms,
            speech_pad_ms=speech_pad_ms,
            max_gap_sec=max_gap_sec,
        )
        elapsed = time.perf_counter() - t0
        speech_audio = extract_speech_audio(mono, segments)
        return {
            "segments": segments,
            "num_segments": len(segments),
            "speech_audio": speech_audio,
            "speech_ratio": compute_speech_ratio(len(mono), segments),
            "vad_seconds": elapsed,
        }
