import time

import numpy as np
import pytest

from speech_eval.tts import benchmark_synthesizer, ensure_kokoro_assets, split_sentences


def test_split_sentences_handles_punctuation_and_empty():
    text = "Revenue grew 12%. Margin hit 40%! Outlook is strong."
    assert split_sentences(text) == [
        "Revenue grew 12%.",
        "Margin hit 40%!",
        "Outlook is strong.",
    ]
    assert split_sentences("   ") == []
    assert split_sentences("No punctuation here") == ["No punctuation here"]


def test_benchmark_synthesizer_streaming_reduces_ttfa():
    def fake_synth(chunk: str) -> tuple[np.ndarray, int]:
        time.sleep(0.01)
        return np.zeros(max(1, len(chunk)) * 100, dtype=np.float32), 24000

    text = "First sentence here. Second sentence follows. Third sentence concludes."
    whole = benchmark_synthesizer(fake_synth, "p1", text, "long", "whole", "int8", "af_sarah", lambda: 250.0)
    stream = benchmark_synthesizer(fake_synth, "p1", text, "long", "sentence_stream", "int8", "af_sarah", lambda: 250.0)

    assert whole.num_chunks == 1
    assert stream.num_chunks == 3
    assert stream.ttfa_sec < stream.total_sec
    assert stream.sample_rate == 24000
    assert stream.audio_sec > 0.0
    assert stream.rtf > 0.0


def test_tts_validation_errors():
    def fake_synth(chunk: str) -> tuple[np.ndarray, int]:
        return np.zeros(100, dtype=np.float32), 24000

    with pytest.raises(ValueError):
        benchmark_synthesizer(fake_synth, "p", "   ", "short", "whole", "int8", "af_sarah", lambda: 100.0)
    with pytest.raises(ValueError):
        benchmark_synthesizer(fake_synth, "p", "Hi.", "short", "bad_mode", "int8", "af_sarah", lambda: 100.0)
    with pytest.raises(ValueError):
        ensure_kokoro_assets(variant="invalid_variant")
