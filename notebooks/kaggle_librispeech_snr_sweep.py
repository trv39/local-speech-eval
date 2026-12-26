from __future__ import annotations

import argparse
import csv
import gc
import io
import math
import platform
import re
import time
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import resample_poly

TARGET_SR = 16000
_PUNCT_RE = re.compile(r"[^\w\s']")
_WHITESPACE_RE = re.compile(r"\s+")

DATASET_SPECS = {
    "librispeech_clean": ("openslr/librispeech_asr", "clean", "test"),
    "librispeech_other": ("openslr/librispeech_asr", "other", "test"),
}


def normalize_transcript(text: str) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text).lower()
    text = text.replace("\u2019", "'").replace("\u2018", "'").replace("-", " ")
    text = _PUNCT_RE.sub(" ", text)
    text = re.sub(r"(?<!\w)'|'(?!\w)", " ", text)
    return _WHITESPACE_RE.sub(" ", text).strip()


def to_mono_float32(waveform: np.ndarray) -> np.ndarray:
    arr = np.asarray(waveform)
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    if np.issubdtype(arr.dtype, np.integer):
        info = np.iinfo(arr.dtype)
        arr = arr.astype(np.float32) / float(max(abs(info.min), abs(info.max)))
    else:
        arr = arr.astype(np.float32, copy=False)
    return np.ascontiguousarray(arr, dtype=np.float32)


def resample_to_16k(waveform: np.ndarray, orig_sr: int) -> np.ndarray:
    mono = to_mono_float32(waveform)
    if orig_sr == TARGET_SR:
        return mono
    gcd = math.gcd(orig_sr, TARGET_SR)
    return np.ascontiguousarray(resample_poly(mono, TARGET_SR // gcd, orig_sr // gcd), dtype=np.float32)


def decode_audio_field(audio_field: dict[str, Any]) -> np.ndarray:
    import soundfile as sf

    raw_bytes = audio_field.get("bytes")
    if raw_bytes is not None:
        wav, sr = sf.read(io.BytesIO(raw_bytes), always_2d=False)
        return resample_to_16k(wav, int(sr))
    arr = audio_field.get("array")
    sr = audio_field.get("sampling_rate")
    if arr is not None and sr is not None:
        return resample_to_16k(np.asarray(arr), int(sr))
    raise ValueError("Audio row missing usable bytes or array.")


def add_noise_at_snr(signal: np.ndarray, snr_db: float, noise_type: str = "white", seed: int = 42) -> np.ndarray:
    clean = signal.astype(np.float64)
    sig_rms = float(np.sqrt(np.mean(np.square(clean))))
    if sig_rms == 0.0:
        return signal.astype(np.float32)
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(len(clean))
    if noise_type == "pink":
        spec = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(len(clean))
        scale = np.ones_like(freqs)
        scale[1:] = 1.0 / np.sqrt(freqs[1:])
        scale[0] = 0.0
        noise = np.fft.irfft(spec * scale, n=len(clean))
    else:
        noise = white
    noise_rms = float(np.sqrt(np.mean(np.square(noise))))
    target_noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    noisy = clean + noise * (target_noise_rms / noise_rms)
    return np.clip(noisy, -1.0, 1.0).astype(np.float32)


def parse_snr_arg(value: str) -> tuple[str, float | None]:
    cleaned = value.strip().lower()
    if cleaned in ("clean", "none", "inf"):
        return "clean", None
    snr_val = float(cleaned.replace("db", "").strip())
    label = f"{int(snr_val)}dB" if snr_val.is_integer() else f"{snr_val:g}dB"
    return label, snr_val


def load_manifest_to_ram(manifest_path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    import soundfile as sf

    base_dir = manifest_path.parent
    cached: list[dict[str, Any]] = []
    with manifest_path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            wav, sr = sf.read(str((base_dir / row["audio_path"]).resolve()), always_2d=False)
            wav16 = resample_to_16k(wav, int(sr))
            wav_i16 = np.clip(np.round(wav16 * 32767.0), -32768, 32767).astype(np.int16)
            cached.append(
                {
                    "sample_id": row["sample_id"],
                    "transcript": row["transcript"],
                    "wav_i16": wav_i16,
                }
            )
            if limit is not None and len(cached) >= limit:
                break
    return cached


def load_split_to_ram(dataset_key: str, limit: int | None = None) -> list[dict[str, Any]]:
    from datasets import Audio, load_dataset

    repo, config, split = DATASET_SPECS[dataset_key]
    ds = load_dataset(repo, config, split=split, streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))

    cached: list[dict[str, Any]] = []
    for idx, row in enumerate(ds):
        wav = decode_audio_field(row["audio"])
        wav_i16 = np.clip(np.round(wav * 32767.0), -32768, 32767).astype(np.int16)
        cached.append(
            {
                "sample_id": str(row.get("id", f"{dataset_key}_{idx:06d}")),
                "transcript": str(row.get("text", "")).strip(),
                "wav_i16": wav_i16,
            }
        )
        if limit is not None and len(cached) >= limit:
            break
    return cached


def run_vad_filter(wav: np.ndarray, vad_model: Any) -> tuple[np.ndarray, float, float]:
    import torch
    from silero_vad import get_speech_timestamps

    t0 = time.perf_counter()
    segs = get_speech_timestamps(
        torch.from_numpy(wav),
        vad_model,
        sampling_rate=TARGET_SR,
        threshold=0.5,
        min_speech_duration_ms=250,
        min_silence_duration_ms=100,
        speech_pad_ms=30,
        return_seconds=False,
    )
    vad_sec = time.perf_counter() - t0
    if not segs:
        return np.empty(0, dtype=np.float32), 0.0, vad_sec
    chunks = [wav[int(s["start"]) : int(s["end"])] for s in segs if int(s["end"]) > int(s["start"])]
    if not chunks:
        return np.empty(0, dtype=np.float32), 0.0, vad_sec
    speech = np.concatenate(chunks).astype(np.float32, copy=False)
    ratio = min(1.0, len(speech) / float(len(wav))) if len(wav) > 0 else 0.0
    return speech, ratio, vad_sec


def compute_counts(ref_text: str, hyp_text: str) -> tuple[int, int, int, int, int, int, int, int]:
    import jiwer

    ref = normalize_transcript(ref_text)
    hyp = normalize_transcript(hyp_text)
    if not ref and not hyp:
        return 0, 0, 0, 0, 0, 0, 0, 0
    if not ref:
        return 0, 0, len(hyp.split()), 0, 0, 0, len(hyp), 0
    if not hyp:
        return 0, len(ref.split()), 0, len(ref.split()), 0, len(ref), 0, len(ref)
    w = jiwer.process_words(ref, hyp)
    c = jiwer.process_characters(ref, hyp)
    ref_w = int(w.hits + w.substitutions + w.deletions)
    ref_c = int(c.hits + c.substitutions + c.deletions)
    return (
        int(w.substitutions),
        int(w.deletions),
        int(w.insertions),
        ref_w,
        int(c.substitutions),
        int(c.deletions),
        int(c.insertions),
        ref_c,
    )


def upsert_summary(summary_csv: Path, row: dict[str, Any]) -> None:
    key_fields = ("dataset", "model_name", "compute_type", "noise_type", "snr_label", "vad_enabled")
    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    existing: list[dict[str, str]] = []
    if summary_csv.exists():
        with summary_csv.open("r", newline="", encoding="utf-8") as f:
            existing = list(csv.DictReader(f))

    str_row = {k: str(v) for k, v in row.items()}
    new_key = tuple(str_row.get(k, "") for k in key_fields)
    replaced = False
    for i, old in enumerate(existing):
        if tuple(old.get(k, "") for k in key_fields) == new_key:
            existing[i] = str_row
            replaced = True
            break
    if not replaced:
        existing.append(str_row)

    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(str_row.keys()))
        writer.writeheader()
        writer.writerows(existing)


def save_demo_clips(
    clean_items: list[dict[str, Any]],
    other_items: list[dict[str, Any]],
    out_dir: Path,
    snrs: list[str],
    noise_type: str,
    seed: int,
) -> None:
    import soundfile as sf

    demo_dir = out_dir / "demo_audio"
    demo_dir.mkdir(parents=True, exist_ok=True)
    meta_rows: list[dict[str, str]] = []

    if clean_items:
        sample = clean_items[0]
        clean_wav = sample["wav_i16"].astype(np.float32) / 32768.0
        for token in snrs:
            label, snr_db = parse_snr_arg(token)
            wav = clean_wav if snr_db is None else add_noise_at_snr(clean_wav, snr_db, noise_type=noise_type, seed=seed)
            fname = f"librispeech_clean_{label}.wav"
            sf.write(str(demo_dir / fname), wav, TARGET_SR, subtype="PCM_16")
            meta_rows.append(
                {
                    "filename": fname,
                    "sample_id": sample["sample_id"],
                    "dataset": "librispeech_clean",
                    "snr_label": label,
                    "noise_type": "none" if snr_db is None else noise_type,
                    "transcript": sample["transcript"],
                }
            )

    if other_items:
        sample = other_items[0]
        other_wav = sample["wav_i16"].astype(np.float32) / 32768.0
        fname = "librispeech_other_clean.wav"
        sf.write(str(demo_dir / fname), other_wav, TARGET_SR, subtype="PCM_16")
        meta_rows.append(
            {
                "filename": fname,
                "sample_id": sample["sample_id"],
                "dataset": "librispeech_other",
                "snr_label": "clean",
                "noise_type": "none",
                "transcript": sample["transcript"],
            }
        )

    if meta_rows:
        with (demo_dir / "demo_manifest.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(meta_rows[0].keys()))
            writer.writeheader()
            writer.writerows(meta_rows)


def evaluate_pass(
    items: list[dict[str, Any]],
    model: Any,
    dataset_key: str,
    model_name: str,
    compute_type: str,
    device_name: str,
    snr_label: str,
    snr_db: float | None,
    noise_type: str,
    seed: int,
    vad_model: Any | None,
) -> dict[str, Any]:
    total_sub = total_del = total_ins = total_ref_w = 0
    total_csub = total_cdel = total_cins = total_ref_c = 0
    total_audio_sec = total_stt_sec = total_vad_sec = 0.0
    rtfs: list[float] = []
    speech_ratios: list[float] = []

    for idx, item in enumerate(items):
        wav = item["wav_i16"].astype(np.float32) / 32768.0
        audio_sec = len(wav) / float(TARGET_SR)
        proc = wav if snr_db is None else add_noise_at_snr(wav, snr_db=snr_db, noise_type=noise_type, seed=seed + idx)

        vad_sec = 0.0
        speech_ratio = 1.0
        stt_input = proc
        if vad_model is not None:
            stt_input, speech_ratio, vad_sec = run_vad_filter(proc, vad_model)

        if stt_input.size == 0:
            hyp = ""
            stt_sec = 0.0
        else:
            t0 = time.perf_counter()
            segments, _ = model.transcribe(
                stt_input,
                language="en",
                beam_size=1,
                temperature=0.0,
                vad_filter=False,
                condition_on_previous_text=False,
            )
            hyp = " ".join(s.text.strip() for s in segments if s.text.strip())
            stt_sec = time.perf_counter() - t0

        ws, wd, wi, rw, cs, cd, ci, rc = compute_counts(item["transcript"], hyp)
        total_sub += ws
        total_del += wd
        total_ins += wi
        total_ref_w += rw
        total_csub += cs
        total_cdel += cd
        total_cins += ci
        total_ref_c += rc

        total_audio_sec += audio_sec
        total_stt_sec += stt_sec
        total_vad_sec += vad_sec
        speech_ratios.append(speech_ratio)
        rtfs.append((stt_sec + vad_sec) / audio_sec if audio_sec > 0 else 0.0)

    corpus_wer = (total_sub + total_del + total_ins) / total_ref_w if total_ref_w > 0 else float(total_ins)
    corpus_cer = (total_csub + total_cdel + total_cins) / total_ref_c if total_ref_c > 0 else float(total_cins)
    corpus_rtf = (total_stt_sec + total_vad_sec) / total_audio_sec if total_audio_sec > 0 else 0.0
    arr_rtf = np.asarray(rtfs, dtype=np.float64)

    return {
        "engine": "faster-whisper",
        "model_name": model_name,
        "compute_type": compute_type,
        "device": device_name,
        "dataset": dataset_key,
        "noise_type": "none" if snr_db is None else noise_type,
        "snr_label": snr_label,
        "vad_enabled": vad_model is not None,
        "utterances": len(items),
        "total_audio_sec": round(total_audio_sec, 2),
        "total_vad_sec": round(total_vad_sec, 3),
        "total_stt_sec": round(total_stt_sec, 3),
        "mean_speech_ratio": round(float(np.mean(speech_ratios)), 4),
        "corpus_wer": round(float(corpus_wer), 4),
        "corpus_cer": round(float(corpus_cer), 4),
        "substitutions": total_sub,
        "deletions": total_del,
        "insertions": total_ins,
        "ref_words": total_ref_w,
        "corpus_rtf": round(float(corpus_rtf), 4),
        "p50_rtf": round(float(np.percentile(arr_rtf, 50)), 4),
        "p95_rtf": round(float(np.percentile(arr_rtf, 95)), 4),
        "platform": f"{platform.system()}-{platform.machine()}",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Kaggle/Local LibriSpeech SNR and VAD sweep.")
    parser.add_argument("--models", nargs="+", default=["tiny.en", "base.en"])
    parser.add_argument("--snrs", nargs="+", default=["clean", "20", "10", "5", "0"])
    parser.add_argument("--vad-snrs", nargs="+", default=["10", "0"])
    parser.add_argument("--noise-type", choices=["white", "pink"], default="white")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--compute-type", default="auto")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--local-manifest", type=Path, default=None)
    parser.add_argument("--skip-other", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("results/kaggle_librispeech"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    import torch
    from faster_whisper import WhisperModel
    from silero_vad import load_silero_vad

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    compute_type = ("float16" if device == "cuda" else "int8") if args.compute_type == "auto" else args.compute_type
    device_name = torch.cuda.get_device_name(0) if device == "cuda" and torch.cuda.is_available() else f"cpu_{args.cpu_threads}t"
    print(f"Using device={device} ({device_name}), compute_type={compute_type}", flush=True)

    if args.local_manifest is not None:
        print(f"Loading local manifest {args.local_manifest}...", flush=True)
        clean_items = load_manifest_to_ram(args.local_manifest, limit=args.limit)
    else:
        print("Streaming librispeech_clean into RAM...", flush=True)
        clean_items = load_split_to_ram("librispeech_clean", limit=args.limit)
    print(f"Loaded {len(clean_items)} clips for clean split", flush=True)

    other_items: list[dict[str, Any]] = []
    if not args.skip_other:
        print("Streaming librispeech_other into RAM...", flush=True)
        other_items = load_split_to_ram("librispeech_other", limit=args.limit)
        print(f"Loaded {len(other_items)} clips for other split", flush=True)

    save_demo_clips(clean_items, other_items, args.out_dir, args.snrs, args.noise_type, args.seed)
    summary_csv = args.out_dir / "kaggle_librispeech_summary.csv"
    vad_model = load_silero_vad(onnx=True)

    for model_name in args.models:
        model = WhisperModel(
            model_name,
            device=device,
            compute_type=compute_type,
            cpu_threads=args.cpu_threads,
        )
        segs, _ = model.transcribe(np.zeros(TARGET_SR, dtype=np.float32), language="en", beam_size=1)
        list(segs)

        for token in args.snrs:
            snr_label, snr_db = parse_snr_arg(token)
            row = evaluate_pass(
                clean_items, model, "librispeech_clean", model_name, compute_type, device_name,
                snr_label, snr_db, args.noise_type, args.seed, vad_model=None,
            )
            upsert_summary(summary_csv, row)
            print(f"[clean | {model_name} | {snr_label} | vad=False] WER={row['corpus_wer']:.4f} CER={row['corpus_cer']:.4f} RTF={row['corpus_rtf']:.4f}", flush=True)

        if model_name == args.models[0]:
            for token in args.vad_snrs:
                snr_label, snr_db = parse_snr_arg(token)
                row = evaluate_pass(
                    clean_items, model, "librispeech_clean", model_name, compute_type, device_name,
                    snr_label, snr_db, args.noise_type, args.seed, vad_model=vad_model,
                )
                upsert_summary(summary_csv, row)
                print(f"[clean | {model_name} | {snr_label} | vad=True ] WER={row['corpus_wer']:.4f} CER={row['corpus_cer']:.4f} RTF={row['corpus_rtf']:.4f} speech_ratio={row['mean_speech_ratio']:.3f}", flush=True)

        if other_items:
            row = evaluate_pass(
                other_items, model, "librispeech_other", model_name, compute_type, device_name,
                "clean", None, args.noise_type, args.seed, vad_model=None,
            )
            upsert_summary(summary_csv, row)
            print(f"[other | {model_name} | clean | vad=False] WER={row['corpus_wer']:.4f} CER={row['corpus_cer']:.4f} RTF={row['corpus_rtf']:.4f}", flush=True)

        del model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    print(f"Done. Summary saved to {summary_csv}", flush=True)


if __name__ == "__main__":
    main()
