from __future__ import annotations

import io
import math
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

TARGET_SAMPLE_RATE = 16000


def to_mono_float32(waveform: np.ndarray) -> np.ndarray:
    arr = np.asarray(waveform)
    if arr.size == 0:
        raise ValueError("Audio waveform is empty.")
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    elif arr.ndim != 1:
        raise ValueError(f"Expected 1D or 2D audio array, got {arr.ndim}D.")

    if np.issubdtype(arr.dtype, np.integer):
        info = np.iinfo(arr.dtype)
        scale = float(max(abs(info.min), abs(info.max)))
        arr = arr.astype(np.float32) / scale
    else:
        arr = arr.astype(np.float32, copy=False)

    return np.ascontiguousarray(arr, dtype=np.float32)


def resample_audio(
    waveform: np.ndarray,
    orig_sr: int,
    target_sr: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    if orig_sr <= 0 or target_sr <= 0:
        raise ValueError("Sample rates must be positive integers.")
    mono = to_mono_float32(waveform)
    if orig_sr == target_sr:
        return mono
    gcd = math.gcd(orig_sr, target_sr)
    up = target_sr // gcd
    down = orig_sr // gcd
    resampled = resample_poly(mono, up, down)
    return np.ascontiguousarray(resampled, dtype=np.float32)


def prepare_audio(
    waveform: np.ndarray,
    orig_sr: int,
    target_sr: int = TARGET_SAMPLE_RATE,
) -> tuple[np.ndarray, int]:
    return resample_audio(waveform, orig_sr=orig_sr, target_sr=target_sr), target_sr


def compute_rms(waveform: np.ndarray) -> float:
    arr = np.asarray(waveform, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Audio waveform is empty.")
    return float(np.sqrt(np.mean(np.square(arr))))


def generate_noise(
    num_samples: int,
    noise_type: str = "white",
    seed: int = 42,
) -> np.ndarray:
    if num_samples <= 0:
        raise ValueError("num_samples must be positive.")
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(num_samples)

    if noise_type == "white":
        noise = white
    elif noise_type == "pink":
        spectrum = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(num_samples)
        scale = np.ones_like(freqs)
        scale[1:] = 1.0 / np.sqrt(freqs[1:])
        scale[0] = 0.0
        noise = np.fft.irfft(spectrum * scale, n=num_samples)
    else:
        raise ValueError(f"Unsupported noise_type: {noise_type!r}. Use 'white' or 'pink'.")

    rms = compute_rms(noise)
    if rms > 0:
        noise = noise / rms
    return noise.astype(np.float32)


def add_noise_at_snr(
    signal: np.ndarray,
    snr_db: float,
    noise_type: str = "white",
    seed: int = 42,
    clip: bool = True,
) -> np.ndarray:
    clean = to_mono_float32(signal).astype(np.float64)
    signal_rms = compute_rms(clean)
    if signal_rms == 0.0:
        raise ValueError("Cannot add SNR-scaled noise to silent audio.")

    noise = generate_noise(len(clean), noise_type=noise_type, seed=seed).astype(np.float64)
    noise_rms = compute_rms(noise)
    target_noise_rms = signal_rms / (10.0 ** (snr_db / 20.0))
    scaled_noise = noise * (target_noise_rms / noise_rms)
    noisy = clean + scaled_noise

    if clip:
        noisy = np.clip(noisy, -1.0, 1.0)
    return noisy.astype(np.float32)


def measure_snr_db(clean: np.ndarray, noisy: np.ndarray) -> float:
    clean_arr = to_mono_float32(clean).astype(np.float64)
    noisy_arr = to_mono_float32(noisy).astype(np.float64)
    if clean_arr.shape != noisy_arr.shape:
        raise ValueError("clean and noisy waveforms must have the same shape.")
    noise_arr = noisy_arr - clean_arr
    noise_rms = compute_rms(noise_arr)
    if noise_rms == 0.0:
        return float("inf")
    signal_rms = compute_rms(clean_arr)
    return float(20.0 * np.log10(signal_rms / noise_rms))


def load_audio_bytes(
    raw_bytes: bytes,
    target_sr: int = TARGET_SAMPLE_RATE,
) -> tuple[np.ndarray, int]:
    import soundfile as sf

    waveform, orig_sr = sf.read(io.BytesIO(raw_bytes), always_2d=False)
    return prepare_audio(waveform, orig_sr=orig_sr, target_sr=target_sr)


def load_audio_file(
    path: str | Path,
    target_sr: int = TARGET_SAMPLE_RATE,
) -> tuple[np.ndarray, int]:
    import soundfile as sf

    waveform, orig_sr = sf.read(str(path), always_2d=False)
    return prepare_audio(waveform, orig_sr=orig_sr, target_sr=target_sr)


def save_wav(
    path: str | Path,
    waveform: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> None:
    import soundfile as sf

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), to_mono_float32(waveform), sample_rate, subtype="PCM_16")
