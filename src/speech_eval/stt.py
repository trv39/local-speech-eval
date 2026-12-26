from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import psutil

from speech_eval.audio import TARGET_SAMPLE_RATE, prepare_audio

MLX_MODEL_MAP: dict[str, str] = {
    "tiny.en": "mlx-community/whisper-tiny.en-mlx",
    "base.en": "mlx-community/whisper-base.en-mlx",
    "small.en": "mlx-community/whisper-small.en-mlx",
}


def resolve_mlx_repo(model_name: str) -> str:
    if model_name in MLX_MODEL_MAP:
        return MLX_MODEL_MAP[model_name]
    if "/" in model_name:
        return model_name
    raise ValueError(
        f"Unknown MLX model {model_name!r}. Use one of {sorted(MLX_MODEL_MAP)} or a Hugging Face repo ID."
    )


def get_rss_mb() -> float:
    return float(psutil.Process().memory_info().rss / (1024 * 1024))


@dataclass(frozen=True)
class STTResult:
    text: str
    latency_sec: float
    audio_sec: float
    rtf: float
    engine: str
    model_name: str
    compute_type: str


def build_stt_result(
    text: str,
    latency_sec: float,
    audio_sec: float,
    engine: str,
    model_name: str,
    compute_type: str,
) -> STTResult:
    rtf = latency_sec / audio_sec if audio_sec > 0 else 0.0
    return STTResult(
        text=text.strip(),
        latency_sec=float(latency_sec),
        audio_sec=float(audio_sec),
        rtf=float(rtf),
        engine=engine,
        model_name=model_name,
        compute_type=compute_type,
    )


class MlxWhisperBackend:
    engine = "mlx-whisper"

    def __init__(self, model_name: str = "tiny.en", fp16: bool = True) -> None:
        self.model_name = model_name
        self.repo_id = resolve_mlx_repo(model_name)
        self.fp16 = fp16
        self.compute_type = "fp16" if fp16 else "fp32"

    def warmup(self) -> None:
        import mlx_whisper

        silence = np.zeros(TARGET_SAMPLE_RATE, dtype=np.float32)
        mlx_whisper.transcribe(
            silence,
            path_or_hf_repo=self.repo_id,
            fp16=self.fp16,
            language="en",
            temperature=0.0,
            condition_on_previous_text=False,
        )

    def transcribe(
        self,
        waveform: np.ndarray,
        sample_rate: int = TARGET_SAMPLE_RATE,
    ) -> STTResult:
        if waveform.size == 0:
            return build_stt_result("", 0.0, 0.0, self.engine, self.model_name, self.compute_type)

        import mlx_whisper

        audio, sr = prepare_audio(waveform, orig_sr=sample_rate, target_sr=TARGET_SAMPLE_RATE)
        audio_sec = len(audio) / float(sr)

        t0 = time.perf_counter()
        out = mlx_whisper.transcribe(
            audio,
            path_or_hf_repo=self.repo_id,
            fp16=self.fp16,
            language="en",
            temperature=0.0,
            condition_on_previous_text=False,
        )
        elapsed = time.perf_counter() - t0
        return build_stt_result(
            text=str(out.get("text", "")),
            latency_sec=elapsed,
            audio_sec=audio_sec,
            engine=self.engine,
            model_name=self.model_name,
            compute_type=self.compute_type,
        )


class FasterWhisperBackend:
    engine = "faster-whisper"

    def __init__(
        self,
        model_name: str = "tiny.en",
        device: str = "cpu",
        compute_type: str = "int8",
        cpu_threads: int = 4,
        beam_size: int = 1,
    ) -> None:
        from faster_whisper import WhisperModel

        self.model_name = model_name
        self.device = device
        self.compute_type = compute_type
        self.cpu_threads = cpu_threads
        self.beam_size = beam_size
        self._model = WhisperModel(
            model_name,
            device=device,
            compute_type=compute_type,
            cpu_threads=cpu_threads,
        )

    def warmup(self) -> None:
        silence = np.zeros(TARGET_SAMPLE_RATE, dtype=np.float32)
        segments, _ = self._model.transcribe(
            silence,
            language="en",
            beam_size=self.beam_size,
            temperature=0.0,
            vad_filter=False,
            condition_on_previous_text=False,
        )
        list(segments)

    def transcribe(
        self,
        waveform: np.ndarray,
        sample_rate: int = TARGET_SAMPLE_RATE,
    ) -> STTResult:
        if waveform.size == 0:
            return build_stt_result("", 0.0, 0.0, self.engine, self.model_name, self.compute_type)

        audio, sr = prepare_audio(waveform, orig_sr=sample_rate, target_sr=TARGET_SAMPLE_RATE)
        audio_sec = len(audio) / float(sr)

        t0 = time.perf_counter()
        segments, _ = self._model.transcribe(
            audio,
            language="en",
            beam_size=self.beam_size,
            temperature=0.0,
            vad_filter=False,
            condition_on_previous_text=False,
        )
        text = " ".join(seg.text.strip() for seg in segments if seg.text.strip())
        elapsed = time.perf_counter() - t0
        return build_stt_result(
            text=text,
            latency_sec=elapsed,
            audio_sec=audio_sec,
            engine=self.engine,
            model_name=self.model_name,
            compute_type=self.compute_type,
        )


def create_stt_backend(
    engine: str,
    model_name: str = "tiny.en",
    device: str = "cpu",
    compute_type: str = "int8",
    cpu_threads: int = 4,
    beam_size: int = 1,
    fp16: bool = True,
) -> MlxWhisperBackend | FasterWhisperBackend:
    if engine == "mlx-whisper":
        return MlxWhisperBackend(model_name=model_name, fp16=fp16)
    if engine == "faster-whisper":
        return FasterWhisperBackend(
            model_name=model_name,
            device=device,
            compute_type=compute_type,
            cpu_threads=cpu_threads,
            beam_size=beam_size,
        )
    raise ValueError(f"Unsupported engine {engine!r}. Choose 'mlx-whisper' or 'faster-whisper'.")
