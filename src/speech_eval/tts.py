from __future__ import annotations

import platform
import re
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from speech_eval.stt import get_rss_mb

KOKORO_RELEASE_BASE = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1"
)
KOKORO_MODEL_FILES: dict[str, str] = {
    "int8": "kokoro-v1.0.int8.onnx",
    "fp16": "kokoro-v1.0.fp16.onnx",
    "fp32": "kokoro-v1.0.onnx",
}
KOKORO_VOICES_FILE = "voices-v1.0.bin"

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    if not cleaned:
        return []
    return [part.strip() for part in _SENTENCE_SPLIT_RE.split(cleaned) if part.strip()]


def ensure_kokoro_assets(
    cache_dir: str | Path = "data/cache/kokoro",
    variant: str = "int8",
) -> tuple[Path, Path]:
    if variant not in KOKORO_MODEL_FILES:
        raise ValueError(
            f"Unsupported Kokoro variant {variant!r}. Choose from {sorted(KOKORO_MODEL_FILES)}."
        )
    target_dir = Path(cache_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    model_name = KOKORO_MODEL_FILES[variant]
    model_path = target_dir / model_name
    voices_path = target_dir / KOKORO_VOICES_FILE

    for fname, dest in ((model_name, model_path), (KOKORO_VOICES_FILE, voices_path)):
        if not dest.exists() or dest.stat().st_size == 0:
            url = f"{KOKORO_RELEASE_BASE}/{fname}"
            tmp_dest = dest.with_suffix(dest.suffix + ".part")
            urllib.request.urlretrieve(url, str(tmp_dest))
            tmp_dest.replace(dest)

    return model_path, voices_path


@dataclass(frozen=True)
class TTSResult:
    prompt_id: str
    length_bucket: str
    mode: str
    model_variant: str
    voice: str
    num_chars: int
    num_words: int
    num_chunks: int
    sample_rate: int
    audio_sec: float
    ttfa_sec: float
    total_sec: float
    rtf: float
    peak_rss_mb: float
    waveform: np.ndarray

    def to_metrics_dict(self) -> dict[str, object]:
        return {
            "engine": "kokoro-onnx",
            "model_variant": self.model_variant,
            "voice": self.voice,
            "prompt_id": self.prompt_id,
            "length_bucket": self.length_bucket,
            "mode": self.mode,
            "num_chars": self.num_chars,
            "num_words": self.num_words,
            "num_chunks": self.num_chunks,
            "sample_rate": self.sample_rate,
            "audio_sec": round(self.audio_sec, 4),
            "ttfa_sec": round(self.ttfa_sec, 4),
            "total_sec": round(self.total_sec, 4),
            "rtf": round(self.rtf, 4),
            "peak_rss_mb": round(self.peak_rss_mb, 1),
            "platform": f"{platform.system()}-{platform.machine()}",
        }


def benchmark_synthesizer(
    synth_fn: Callable[[str], tuple[np.ndarray, int]],
    prompt_id: str,
    text: str,
    length_bucket: str,
    mode: str,
    model_variant: str,
    voice: str,
    rss_fn: Callable[[], float] = get_rss_mb,
) -> TTSResult:
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    if not cleaned:
        raise ValueError("Input text must not be empty.")
    if mode not in ("whole", "sentence_stream"):
        raise ValueError(f"Unsupported mode {mode!r}. Use 'whole' or 'sentence_stream'.")

    chunks = [cleaned] if mode == "whole" else split_sentences(cleaned)
    audio_parts: list[np.ndarray] = []
    sample_rate = 0
    ttfa_sec = 0.0
    peak_rss = float(rss_fn())

    t0 = time.perf_counter()
    for idx, chunk in enumerate(chunks):
        samples, sr = synth_fn(chunk)
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if idx == 0:
            ttfa_sec = time.perf_counter() - t0
            sample_rate = int(sr)
        audio_parts.append(arr)
        cur_rss = float(rss_fn())
        if cur_rss > peak_rss:
            peak_rss = cur_rss
    total_sec = time.perf_counter() - t0

    waveform = (
        np.concatenate(audio_parts).astype(np.float32, copy=False)
        if audio_parts
        else np.empty(0, dtype=np.float32)
    )
    audio_sec = len(waveform) / float(sample_rate) if sample_rate > 0 else 0.0
    rtf = total_sec / audio_sec if audio_sec > 0 else 0.0

    return TTSResult(
        prompt_id=prompt_id,
        length_bucket=length_bucket,
        mode=mode,
        model_variant=model_variant,
        voice=voice,
        num_chars=len(cleaned),
        num_words=len(cleaned.split()),
        num_chunks=len(chunks),
        sample_rate=sample_rate,
        audio_sec=float(audio_sec),
        ttfa_sec=float(ttfa_sec),
        total_sec=float(total_sec),
        rtf=float(rtf),
        peak_rss_mb=float(peak_rss),
        waveform=waveform,
    )


class KokoroTTSBackend:
    def __init__(
        self,
        model_path: str | Path,
        voices_path: str | Path,
        variant: str = "int8",
        voice: str = "af_sarah",
        speed: float = 1.0,
        lang: str = "en-us",
    ) -> None:
        from kokoro_onnx import Kokoro

        self.variant = variant
        self.voice = voice
        self.speed = speed
        self.lang = lang
        self._kokoro = Kokoro(str(model_path), str(voices_path))

    def warmup(self) -> None:
        self._kokoro.create(
            "Warmup.",
            voice=self.voice,
            speed=self.speed,
            lang=self.lang,
        )

    def synthesize_chunk(self, text: str) -> tuple[np.ndarray, int]:
        samples, sr = self._kokoro.create(
            text,
            voice=self.voice,
            speed=self.speed,
            lang=self.lang,
        )
        return np.asarray(samples, dtype=np.float32).reshape(-1), int(sr)

    def benchmark_prompt(
        self,
        prompt_id: str,
        text: str,
        length_bucket: str,
        mode: str = "sentence_stream",
    ) -> TTSResult:
        return benchmark_synthesizer(
            synth_fn=self.synthesize_chunk,
            prompt_id=prompt_id,
            text=text,
            length_bucket=length_bucket,
            mode=mode,
            model_variant=self.variant,
            voice=self.voice,
            rss_fn=get_rss_mb,
        )
