from pathlib import Path

import numpy as np
import pytest

from speech_eval.audio import save_wav
from speech_eval.data_loader import (
    AudioSample,
    decode_hf_audio,
    extract_sample_id,
    extract_speaker_id,
    load_local_manifest,
    save_local_subset,
)


def _tone(sr: int = 16000, sec: float = 0.5) -> np.ndarray:
    t = np.linspace(0.0, sec, int(sr * sec), endpoint=False, dtype=np.float32)
    return (0.2 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)


def test_extract_ids_for_librispeech_and_earnings22():
    assert extract_sample_id({"id": "1089-134686-0000"}, "librispeech_clean", 0) == "1089-134686-0000"
    assert extract_sample_id({"file_id": "4483589", "segment_id": "117"}, "earnings22", 2) == "4483589_117"
    assert extract_sample_id({}, "librispeech_clean", 7) == "librispeech_clean_000007"
    assert extract_speaker_id({"speaker_id": 1089}, "librispeech_clean") == "1089"
    assert extract_speaker_id({"file_id": "4483589"}, "earnings22") == "4483589"


def test_decode_hf_audio_array_and_bytes(tmp_path: Path):
    tone = _tone(sr=8000, sec=0.5)
    decoded, sr = decode_hf_audio({"array": tone, "sampling_rate": 8000}, target_sr=16000)
    assert sr == 16000
    assert len(decoded) == 8000

    wav_path = tmp_path / "clip.wav"
    save_wav(wav_path, _tone(sr=16000, sec=0.25), sample_rate=16000)
    decoded_b, sr_b = decode_hf_audio({"bytes": wav_path.read_bytes()}, target_sr=16000)
    assert sr_b == 16000
    assert len(decoded_b) == 4000

    with pytest.raises(ValueError):
        decode_hf_audio({})


def test_save_and_load_local_subset(tmp_path: Path):
    sample = AudioSample(
        sample_id="1089-134686-0000",
        dataset="librispeech_clean",
        split="test",
        transcript="HE HOPED THERE WOULD BE STEW FOR DINNER",
        waveform=_tone(sr=16000, sec=0.5),
        sample_rate=16000,
        duration_sec=0.5,
        speaker_id="1089",
    )
    manifest = save_local_subset([sample], tmp_path / "subset")
    rows = load_local_manifest(manifest)
    assert len(rows) == 1
    assert rows[0]["sample_id"] == "1089-134686-0000"
    assert Path(rows[0]["resolved_audio_path"]).exists()
