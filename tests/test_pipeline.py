import numpy as np
import pytest

from speech_eval.pipeline import build_spoken_summary, run_voice_pipeline
from speech_eval.stt import STTResult
from speech_eval.tts import TTSResult


class _MockSTT:
    def __init__(self, text: str, latency_sec: float = 0.08) -> None:
        self._text = text
        self._latency = latency_sec

    def transcribe(self, waveform: np.ndarray, sample_rate: int = 16000) -> STTResult:
        audio_sec = len(waveform) / float(sample_rate)
        return STTResult(
            text=self._text,
            latency_sec=self._latency,
            audio_sec=audio_sec,
            rtf=self._latency / audio_sec if audio_sec > 0 else 0.0,
            engine="mock-stt",
            model_name="base.en",
            compute_type="fp16",
        )


class _MockTTS:
    def benchmark_prompt(self, prompt_id: str, text: str, length_bucket: str, mode: str) -> TTSResult:
        return TTSResult(
            prompt_id=prompt_id,
            length_bucket=length_bucket,
            mode=mode,
            model_variant="int8",
            voice="af_sarah",
            num_chars=len(text),
            num_words=len(text.split()),
            num_chunks=2,
            sample_rate=24000,
            audio_sec=3.0,
            ttfa_sec=0.35,
            total_sec=0.90,
            rtf=0.30,
            peak_rss_mb=512.0,
            waveform=np.zeros(24000 * 3, dtype=np.float32),
        )


class _MockVAD:
    def segment_audio(self, waveform: np.ndarray, sample_rate: int = 16000, threshold: float = 0.35) -> dict:
        return {
            "segments": [],
            "num_segments": 1,
            "speech_audio": waveform,
            "speech_ratio": 0.9,
            "vad_seconds": 0.02,
        }


def test_build_spoken_summary_with_and_without_entities():
    with_ent = build_spoken_summary(
        "In q4 2022 ebitda grew 12% to $4.5 million.",
        [("PERIOD", "q4"), ("METRIC", "ebitda"), ("PERCENT", "12%"), ("CURRENCY", "$4.5 million")],
        5.0,
    )
    assert "4 financial entities" in with_ent
    assert "4.5 million dollars" in with_ent
    assert "12 percent" in with_ent

    no_ent = build_spoken_summary("Hello world.", [], 2.0)
    assert "no financial entities detected" in no_ent
    assert ".." not in no_ent

    assert "No speech" in build_spoken_summary("", [], 1.0)


def test_run_voice_pipeline_trims_loops_and_tracks_waterfall():
    wav = np.zeros(16000 * 4, dtype=np.float32)
    stt = _MockSTT("In Q 4 non gap e bit da grew 12 percent thank you thank you thank you thank you")
    res = run_voice_pipeline(
        waveform=wav,
        sample_rate=16000,
        stt_backend=stt,
        tts_backend=_MockTTS(),
        input_name="demo_clip",
        vad=_MockVAD(),
        load_sec=0.01,
    )
    assert res.loop_detected is True
    assert "q4" in res.clean_transcript.lower()
    assert "ebitda" in res.clean_transcript.lower()
    assert ("PERCENT", "12%") in res.entities
    assert pytest.approx(res.end_to_end_ttfa_sec, rel=1e-3) == 0.01 + 0.02 + 0.08 + res.nlp_sec + 0.35
    assert res.end_to_end_total_sec > res.end_to_end_ttfa_sec
    assert res.to_metrics_dict()["num_entities"] >= 3
