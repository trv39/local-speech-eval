import numpy as np
import pytest

from speech_eval.vad import (
    SileroVAD,
    SpeechSegment,
    compute_speech_ratio,
    extract_speech_audio,
    merge_close_segments,
)


def test_merge_close_segments_orders_and_merges():
    s1 = SpeechSegment(0, 8000, 16000)
    s2 = SpeechSegment(10000, 16000, 16000)
    s3 = SpeechSegment(24000, 32000, 16000)

    assert len(merge_close_segments([s3, s1, s2], max_gap_sec=0.0)) == 3

    merged = merge_close_segments([s3, s1, s2], max_gap_sec=0.2)
    assert merged == [
        SpeechSegment(0, 16000, 16000),
        SpeechSegment(24000, 32000, 16000),
    ]


def test_extract_and_speech_ratio_handle_overlaps_and_empty():
    overlap = [SpeechSegment(0, 10000, 16000), SpeechSegment(5000, 16000, 16000)]
    wav = np.arange(32000, dtype=np.float32)

    assert pytest.approx(compute_speech_ratio(32000, overlap), rel=1e-6) == 0.5
    extracted = extract_speech_audio(wav, overlap)
    assert len(extracted) == 16000
    assert extracted[0] == 0.0 and extracted[-1] == 15999.0

    assert len(extract_speech_audio(wav, [])) == 0
    assert compute_speech_ratio(32000, []) == 0.0


def test_segment_validation_errors():
    with pytest.raises(ValueError):
        SpeechSegment(-1, 100, 16000)
    with pytest.raises(ValueError):
        SpeechSegment(200, 100, 16000)
    with pytest.raises(ValueError):
        SpeechSegment(0, 100, 0)
    with pytest.raises(ValueError):
        merge_close_segments([SpeechSegment(0, 100, 16000)], max_gap_sec=-0.1)
    with pytest.raises(ValueError):
        compute_speech_ratio(0, [])


def test_silero_vad_onnx_on_silence_and_invalid_sr():
    vad = SileroVAD(onnx=True)
    silence = np.zeros(16000 * 2, dtype=np.float32)
    result = vad.segment_audio(silence, sample_rate=16000)
    assert result["num_segments"] == 0
    assert result["speech_ratio"] == 0.0
    assert len(result["speech_audio"]) == 0
    assert result["vad_seconds"] >= 0.0

    with pytest.raises(ValueError):
        vad.detect(silence, sample_rate=44100)
