from pathlib import Path

import numpy as np
import pytest

from speech_eval.audio import (
    add_noise_at_snr,
    generate_noise,
    load_audio_bytes,
    load_audio_file,
    measure_snr_db,
    prepare_audio,
    resample_audio,
    save_wav,
    to_mono_float32,
)


def _sine_wave(sr: int = 16000, duration: float = 1.0, amp: float = 0.1) -> np.ndarray:
    t = np.linspace(0.0, duration, int(sr * duration), endpoint=False, dtype=np.float32)
    return (amp * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)


def test_stereo_to_mono_and_int16_scaling():
    sine = _sine_wave()
    stereo = np.stack([sine, -sine], axis=1)
    mono = to_mono_float32(stereo)
    assert mono.ndim == 1
    assert mono.dtype == np.float32
    assert np.allclose(mono, 0.0, atol=1e-6)

    int16_sig = np.array([0, 16384, -32768], dtype=np.int16)
    scaled = to_mono_float32(int16_sig)
    assert scaled.dtype == np.float32
    assert np.isclose(scaled[1], 0.5, atol=1e-4)
    assert np.isclose(scaled[2], -1.0, atol=1e-4)


def test_resample_48k_to_16k():
    sine_48k = _sine_wave(sr=48000, duration=1.0, amp=0.2)
    resampled, sr = prepare_audio(sine_48k, orig_sr=48000, target_sr=16000)
    assert sr == 16000
    assert len(resampled) == 16000
    assert resampled.dtype == np.float32


@pytest.mark.parametrize("noise_type", ["white", "pink"])
@pytest.mark.parametrize("target_snr", [20.0, 10.0, 5.0, 0.0])
def test_add_noise_hits_target_snr(noise_type: str, target_snr: float):
    sine = _sine_wave(amp=0.1)
    noisy = add_noise_at_snr(sine, snr_db=target_snr, noise_type=noise_type, seed=123, clip=False)
    measured = measure_snr_db(sine, noisy)
    assert abs(measured - target_snr) < 0.05


def test_deterministic_noise_and_clipping():
    sine = _sine_wave(amp=0.9)
    n1 = add_noise_at_snr(sine, snr_db=0.0, noise_type="pink", seed=7, clip=True)
    n2 = add_noise_at_snr(sine, snr_db=0.0, noise_type="pink", seed=7, clip=True)
    assert np.array_equal(n1, n2)
    assert n1.max() <= 1.0 and n1.min() >= -1.0


def test_wav_roundtrip_file_and_bytes(tmp_path: Path):
    sine = _sine_wave(sr=16000, duration=0.5, amp=0.25)
    wav_path = tmp_path / "sample.wav"
    save_wav(wav_path, sine, sample_rate=16000)

    loaded, sr = load_audio_file(wav_path, target_sr=16000)
    assert sr == 16000
    assert len(loaded) == len(sine)
    assert np.allclose(loaded, sine, atol=1e-3)

    loaded_bytes, sr_b = load_audio_bytes(wav_path.read_bytes(), target_sr=16000)
    assert sr_b == 16000
    assert np.allclose(loaded_bytes, loaded, atol=1e-6)


def test_invalid_inputs_raise_value_error():
    sine = _sine_wave()
    with pytest.raises(ValueError):
        to_mono_float32(np.array([]))
    with pytest.raises(ValueError):
        to_mono_float32(np.zeros((2, 2, 2)))
    with pytest.raises(ValueError):
        resample_audio(sine, orig_sr=0)
    with pytest.raises(ValueError):
        add_noise_at_snr(np.zeros(1000, dtype=np.float32), snr_db=10.0)
    with pytest.raises(ValueError):
        generate_noise(1000, noise_type="brown")
