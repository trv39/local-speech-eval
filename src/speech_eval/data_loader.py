from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

from speech_eval.audio import (
    TARGET_SAMPLE_RATE,
    load_audio_bytes,
    load_audio_file,
    prepare_audio,
    save_wav,
)

DATASET_SPECS: dict[str, dict[str, str]] = {
    "librispeech_clean": {
        "repo": "openslr/librispeech_asr",
        "config": "clean",
        "split": "test",
        "text_col": "text",
    },
    "librispeech_other": {
        "repo": "openslr/librispeech_asr",
        "config": "other",
        "split": "test",
        "text_col": "text",
    },
    "earnings22": {
        "repo": "distil-whisper/earnings22",
        "config": "chunked",
        "split": "test",
        "text_col": "transcription",
    },
}

MANIFEST_FIELDS = [
    "sample_id",
    "dataset",
    "split",
    "audio_path",
    "duration_sec",
    "speaker_id",
    "transcript",
]


@dataclass
class AudioSample:
    sample_id: str
    dataset: str
    split: str
    transcript: str
    waveform: np.ndarray
    sample_rate: int
    duration_sec: float
    speaker_id: str = ""


def extract_sample_id(row: dict, dataset_key: str, index: int) -> str:
    if dataset_key.startswith("librispeech"):
        raw_id = row.get("id")
        if raw_id:
            return str(raw_id)
    elif dataset_key == "earnings22":
        fid = row.get("file_id")
        sid = row.get("segment_id")
        if fid is not None and sid is not None:
            return f"{fid}_{sid}"
    return f"{dataset_key}_{index:06d}"


def extract_speaker_id(row: dict, dataset_key: str) -> str:
    if dataset_key.startswith("librispeech"):
        val = row.get("speaker_id")
        return "" if val is None else str(val)
    if dataset_key == "earnings22":
        val = row.get("file_id")
        return "" if val is None else str(val)
    return ""


def _decode_bytes_with_av(raw_bytes: bytes, target_sr: int) -> tuple[np.ndarray, int]:
    import av

    resampler = av.AudioResampler(format="flt", layout="mono", rate=target_sr)
    chunks: list[np.ndarray] = []
    with av.open(io.BytesIO(raw_bytes)) as container:
        stream = next(s for s in container.streams if s.type == "audio")
        for frame in container.decode(stream):
            for resampled in resampler.resample(frame):
                chunks.append(resampled.to_ndarray().reshape(-1).astype(np.float32))
        for resampled in resampler.resample(None):
            chunks.append(resampled.to_ndarray().reshape(-1).astype(np.float32))
    if not chunks:
        raise ValueError("No audio frames decoded from stream.")
    waveform = np.ascontiguousarray(np.concatenate(chunks), dtype=np.float32)
    return waveform, target_sr


def decode_hf_audio(
    audio_field: dict,
    target_sr: int = TARGET_SAMPLE_RATE,
) -> tuple[np.ndarray, int]:
    if not isinstance(audio_field, dict):
        raise ValueError(f"Expected dict for audio field, got {type(audio_field).__name__}.")

    raw_bytes = audio_field.get("bytes")
    if raw_bytes is not None:
        try:
            return load_audio_bytes(raw_bytes, target_sr=target_sr)
        except Exception:
            return _decode_bytes_with_av(raw_bytes, target_sr=target_sr)

    array = audio_field.get("array")
    sampling_rate = audio_field.get("sampling_rate")
    if array is not None and sampling_rate is not None:
        return prepare_audio(np.asarray(array), orig_sr=int(sampling_rate), target_sr=target_sr)

    path = audio_field.get("path")
    if path and Path(path).exists():
        return load_audio_file(path, target_sr=target_sr)

    raise ValueError("Audio field contains no usable bytes, array, or existing file path.")


def iter_hf_samples(
    dataset_key: str,
    limit: int | None = None,
    skip: int = 0,
    target_sr: int = TARGET_SAMPLE_RATE,
) -> Iterator[AudioSample]:
    if dataset_key not in DATASET_SPECS:
        raise ValueError(
            f"Unknown dataset_key {dataset_key!r}. Choose from {sorted(DATASET_SPECS)}."
        )
    if skip < 0:
        raise ValueError("skip must be non-negative.")
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive when specified.")

    from datasets import Audio, load_dataset

    spec = DATASET_SPECS[dataset_key]
    ds = load_dataset(
        spec["repo"],
        spec["config"],
        split=spec["split"],
        streaming=True,
    )
    ds = ds.cast_column("audio", Audio(decode=False))

    yielded = 0
    for idx, row in enumerate(ds):
        if idx < skip:
            continue
        waveform, sr = decode_hf_audio(row["audio"], target_sr=target_sr)
        transcript = str(row.get(spec["text_col"], "")).strip()
        sample_id = extract_sample_id(row, dataset_key, idx)
        speaker_id = extract_speaker_id(row, dataset_key)
        yield AudioSample(
            sample_id=sample_id,
            dataset=dataset_key,
            split=spec["split"],
            transcript=transcript,
            waveform=waveform,
            sample_rate=sr,
            duration_sec=len(waveform) / float(sr),
            speaker_id=speaker_id,
        )
        yielded += 1
        if limit is not None and yielded >= limit:
            break


def save_local_subset(
    samples: Iterable[AudioSample],
    out_dir: str | Path,
    manifest_name: str = "manifest.csv",
) -> Path:
    base_dir = Path(out_dir)
    audio_dir = base_dir / "wav"
    audio_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = base_dir / manifest_name

    rows: list[dict[str, str]] = []
    for sample in samples:
        safe_name = f"{sample.sample_id.replace('/', '_')}.wav"
        wav_path = audio_dir / safe_name
        save_wav(wav_path, sample.waveform, sample_rate=sample.sample_rate)
        rows.append(
            {
                "sample_id": sample.sample_id,
                "dataset": sample.dataset,
                "split": sample.split,
                "audio_path": f"wav/{safe_name}",
                "duration_sec": f"{sample.duration_sec:.3f}",
                "speaker_id": sample.speaker_id,
                "transcript": sample.transcript,
            }
        )

    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    return manifest_path


def load_local_manifest(manifest_path: str | Path) -> list[dict[str, str]]:
    path = Path(manifest_path)
    base_dir = path.parent
    records: list[dict[str, str]] = []
    with path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            row["resolved_audio_path"] = str((base_dir / row["audio_path"]).resolve())
            records.append(row)
    return records
