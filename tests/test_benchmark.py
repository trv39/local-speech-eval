from pathlib import Path

import numpy as np
import pytest

from speech_eval.benchmark import (
    evaluate_utterances,
    parse_snr_arg,
    summarize_latencies,
    upsert_summary_row,
)
from speech_eval.stt import STTResult


class _FakeBackend:
    engine = "fake-stt"
    model_name = "tiny.en"
    compute_type = "fp16"

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self._idx = 0

    def transcribe(self, waveform: np.ndarray, sample_rate: int = 16000) -> STTResult:
        text = self._responses[self._idx]
        self._idx += 1
        audio_sec = len(waveform) / float(sample_rate)
        return STTResult(
            text=text,
            latency_sec=0.1,
            audio_sec=audio_sec,
            rtf=0.1 / audio_sec if audio_sec > 0 else 0.0,
            engine=self.engine,
            model_name=self.model_name,
            compute_type=self.compute_type,
        )


def test_parse_snr_arg():
    assert parse_snr_arg("clean") == ("clean", None)
    assert parse_snr_arg("20") == ("20dB", 20.0)
    assert parse_snr_arg("10dB") == ("10dB", 10.0)
    assert parse_snr_arg("0") == ("0dB", 0.0)


def test_summarize_latencies_and_upsert(tmp_path: Path):
    lat = summarize_latencies([0.01, 0.02, 0.03, 0.04, 0.05], 0.3, 10.0)
    assert pytest.approx(lat["corpus_rtf"], rel=1e-6) == 0.03
    assert pytest.approx(lat["p50_rtf"], rel=1e-6) == 0.03

    csv_path = tmp_path / "summary.csv"
    r1 = {
        "engine": "mlx-whisper",
        "model_name": "tiny.en",
        "compute_type": "fp16",
        "dataset": "librispeech_clean",
        "noise_type": "none",
        "snr_label": "clean",
        "vad_enabled": False,
        "corpus_wer": 0.05,
    }
    upsert_summary_row(csv_path, r1)
    r1_updated = dict(r1, corpus_wer=0.04)
    rows = upsert_summary_row(csv_path, r1_updated)
    assert len(rows) == 1
    assert rows[0]["corpus_wer"] == "0.04"


def test_evaluate_utterances_clean_and_noisy_with_nlp():
    t = np.linspace(0.0, 1.0, 16000, endpoint=False, dtype=np.float32)
    wave = (0.2 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    items = [
        {"sample_id": "s1", "transcript": "EBITDA grew 12% in Q4", "waveform": wave, "sample_rate": 16000},
        {"sample_id": "s2", "transcript": "Revenue was $5 million", "waveform": wave, "sample_rate": 16000},
    ]
    backend = _FakeBackend(["e bit da grew 12 percent in Q 4", "Revenue was $5 million"])

    rows, summary = evaluate_utterances(
        items=items,
        backend=backend,
        dataset_name="test_ds",
        snr_label="10dB",
        snr_db=10.0,
        noise_type="white",
        eval_financial_nlp=True,
    )
    assert len(rows) == 2
    assert summary["utterances"] == 2
    assert summary["snr_label"] == "10dB"
    assert summary["corrected_entity_f1"] > summary["raw_entity_f1"]
