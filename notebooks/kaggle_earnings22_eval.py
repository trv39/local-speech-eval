from __future__ import annotations

import argparse
import csv
import io
import json
import math
import platform
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import resample_poly

TARGET_SR = 16000
_PUNCT_RE = re.compile(r"[^\w\s']")
_WHITESPACE_RE = re.compile(r"\s+")

FINANCIAL_CORRECTION_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:e[\s\-]?bit[\s\-]?da|ebit[\s\-]+da|e[\s\-]?b[\s\-]?i[\s\-]?t[\s\-]?d[\s\-]?a)\b", re.IGNORECASE), "ebitda"),
    (re.compile(r"\bnon[\s\-]+(?:gap|g\s*a\s*a\s*p)\b", re.IGNORECASE), "non-gaap"),
    (re.compile(r"\bg\s+a\s+a\s+p\b", re.IGNORECASE), "gaap"),
    (re.compile(r"\be\s+p\s+s\b", re.IGNORECASE), "eps"),
    (re.compile(r"\b(?:cap[\s\-]+ex|cap[\s\-]+x)\b", re.IGNORECASE), "capex"),
    (re.compile(r"\b(?:op[\s\-]+ex|op[\s\-]+x)\b", re.IGNORECASE), "opex"),
    (re.compile(r"\bf\s+c\s+f\b", re.IGNORECASE), "fcf"),
    (re.compile(r"\ba\s+r\s+r\b", re.IGNORECASE), "arr"),
    (re.compile(r"\bb\s+p\s+s\b", re.IGNORECASE), "bps"),
    (re.compile(r"\by\s+o\s+y\b", re.IGNORECASE), "yoy"),
    (re.compile(r"\bs\s+g\s+(?:and|&)\s+a\b", re.IGNORECASE), "sg&a"),
    (re.compile(r"\br\s+(?:and|&)\s+d\b", re.IGNORECASE), "r&d"),
    (re.compile(r"\b(?:q|queue)\s*(?:1|one)\b", re.IGNORECASE), "q1"),
    (re.compile(r"\b(?:q|queue)\s*(?:2|two)\b", re.IGNORECASE), "q2"),
    (re.compile(r"\b(?:q|queue)\s*(?:3|three)\b", re.IGNORECASE), "q3"),
    (re.compile(r"\b(?:q|queue)\s*(?:4|four)\b", re.IGNORECASE), "q4"),
    (re.compile(r"\bf\s*y\s*(\d{2,4})\b", re.IGNORECASE), r"fy\1"),
]

_ORDINAL_QUARTER_MAP = {
    "first": "q1",
    "1st": "q1",
    "second": "q2",
    "2nd": "q2",
    "third": "q3",
    "3rd": "q3",
    "fourth": "q4",
    "4th": "q4",
}

_MAGNITUDE_MAP = {
    "k": "thousand",
    "thousand": "thousand",
    "m": "million",
    "mm": "million",
    "million": "million",
    "b": "billion",
    "bn": "billion",
    "billion": "billion",
    "t": "trillion",
    "trillion": "trillion",
}

_CURRENCY_SYMBOL_RE = re.compile(
    r"\$\s*(\d+(?:,\d{3})*(?:\.\d+)?)(?:\s*(thousand|million|billion|trillion|bn|mm|k|m|b|t)\b)?",
    re.IGNORECASE,
)
_CURRENCY_WORD_RE = re.compile(
    r"\b(\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:(thousand|million|billion|trillion)\s+)?(?:u\.?s\.?\s*)?dollars?\b",
    re.IGNORECASE,
)
_PERCENT_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(?:%|(?:percent|per\s+cent)\b)",
    re.IGNORECASE,
)
_BPS_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(?:bps|basis\s+points?)\b",
    re.IGNORECASE,
)
_QUARTER_RE = re.compile(
    r"\b(q[1-4])\b|\b(first|1st|second|2nd|third|3rd|fourth|4th)\s+quarter\b",
    re.IGNORECASE,
)
_FISCAL_YEAR_RE = re.compile(
    r"\b(fy\s*\d{2,4}|20[0-3]\d)\b",
    re.IGNORECASE,
)

_METRIC_TERMS = [
    "free cash flow",
    "operating margin",
    "gross margin",
    "net income",
    "cash flow",
    "non-gaap",
    "non gaap",
    "revenue",
    "revenues",
    "ebitda",
    "guidance",
    "margin",
    "margins",
    "capex",
    "opex",
    "gaap",
    "sg&a",
    "r&d",
    "eps",
    "fcf",
    "arr",
]

_METRIC_CANONICAL = {
    "non gaap": "non-gaap",
    "revenues": "revenue",
    "margins": "margin",
}

_METRIC_PATTERN = re.compile(
    r"(?<!\w)(" + "|".join(re.escape(t) for t in _METRIC_TERMS) + r")(?!\w)",
    re.IGNORECASE,
)


def _normalize_number(num_str: str) -> str:
    cleaned = num_str.replace(",", "")
    try:
        val = float(cleaned)
        return str(int(val)) if val.is_integer() else f"{val:g}"
    except ValueError:
        return cleaned


def normalize_transcript(text: str) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text).lower()
    text = text.replace("\u2019", "'").replace("\u2018", "'").replace("-", " ")
    text = _PUNCT_RE.sub(" ", text)
    text = re.sub(r"(?<!\w)'|'(?!\w)", " ", text)
    return _WHITESPACE_RE.sub(" ", text).strip()


def correct_financial_terms(text: str) -> str:
    if not text:
        return ""
    corrected = text
    for pattern, replacement in FINANCIAL_CORRECTION_RULES:
        corrected = pattern.sub(replacement, corrected)
    return re.sub(r"\s+", " ", corrected).strip()


def extract_financial_entities(text: str) -> list[tuple[str, str]]:
    if not text:
        return []
    entities: list[tuple[str, str]] = []
    lowered = text.lower()

    for m in _CURRENCY_SYMBOL_RE.finditer(lowered):
        num = _normalize_number(m.group(1))
        mag = _MAGNITUDE_MAP.get(m.group(2).lower(), "") if m.group(2) else ""
        entities.append(("CURRENCY", f"${num} {mag}".strip()))

    for m in _CURRENCY_WORD_RE.finditer(lowered):
        num = _normalize_number(m.group(1))
        mag = _MAGNITUDE_MAP.get(m.group(2).lower(), "") if m.group(2) else ""
        entities.append(("CURRENCY", f"${num} {mag}".strip()))

    for m in _PERCENT_RE.finditer(lowered):
        entities.append(("PERCENT", f"{_normalize_number(m.group(1))}%"))

    for m in _BPS_RE.finditer(lowered):
        entities.append(("PERCENT", f"{_normalize_number(m.group(1))} bps"))

    for m in _QUARTER_RE.finditer(lowered):
        if m.group(1):
            entities.append(("PERIOD", m.group(1).lower()))
        elif m.group(2):
            entities.append(("PERIOD", _ORDINAL_QUARTER_MAP[m.group(2).lower()]))

    for m in _FISCAL_YEAR_RE.finditer(lowered):
        entities.append(("PERIOD", re.sub(r"\s+", "", m.group(1).lower())))

    for m in _METRIC_PATTERN.finditer(lowered):
        raw = m.group(1).lower()
        entities.append(("METRIC", _METRIC_CANONICAL.get(raw, raw)))

    return entities


def eval_entities_counts(ref_text: str, hyp_text: str, apply_correction: bool) -> tuple[int, int, int, int, int]:
    r_in = correct_financial_terms(ref_text) if apply_correction else ref_text
    h_in = correct_financial_terms(hyp_text) if apply_correction else hyp_text
    rc = Counter(extract_financial_entities(r_in))
    hc = Counter(extract_financial_entities(h_in))
    tp = sum((rc & hc).values())
    r_tot = sum(rc.values())
    h_tot = sum(hc.values())
    return tp, h_tot - tp, r_tot - tp, r_tot, h_tot


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    if tp == 0 and fp == 0 and fn == 0:
        return 1.0, 1.0, 1.0
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return float(p), float(r), float(f1)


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


def _decode_bytes_av(raw_bytes: bytes) -> np.ndarray:
    import av

    resampler = av.AudioResampler(format="flt", layout="mono", rate=TARGET_SR)
    chunks: list[np.ndarray] = []
    with av.open(io.BytesIO(raw_bytes)) as container:
        stream = next(s for s in container.streams if s.type == "audio")
        for frame in container.decode(stream):
            for resampled in resampler.resample(frame):
                chunks.append(resampled.to_ndarray().reshape(-1).astype(np.float32))
        for resampled in resampler.resample(None):
            chunks.append(resampled.to_ndarray().reshape(-1).astype(np.float32))
    if not chunks:
        return np.empty(0, dtype=np.float32)
    return np.ascontiguousarray(np.concatenate(chunks), dtype=np.float32)


def decode_audio_field(audio_field: dict[str, Any]) -> np.ndarray:
    import soundfile as sf

    raw_bytes = audio_field.get("bytes")
    if raw_bytes is not None:
        try:
            wav, sr = sf.read(io.BytesIO(raw_bytes), always_2d=False)
            return resample_to_16k(wav, int(sr))
        except Exception:
            return _decode_bytes_av(raw_bytes)
    arr = audio_field.get("array")
    sr = audio_field.get("sampling_rate")
    if arr is not None and sr is not None:
        return resample_to_16k(np.asarray(arr), int(sr))
    raise ValueError("Audio row missing usable bytes or array.")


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


def init_model_stats(model_name: str, compute_type: str, device_name: str) -> dict[str, Any]:
    return {
        "model_name": model_name,
        "compute_type": compute_type,
        "device": device_name,
        "utterances": 0,
        "total_audio_sec": 0.0,
        "total_stt_sec": 0.0,
        "sub": 0,
        "del": 0,
        "ins": 0,
        "ref_w": 0,
        "csub": 0,
        "cdel": 0,
        "cins": 0,
        "ref_c": 0,
        "raw_tp": 0,
        "raw_fp": 0,
        "raw_fn": 0,
        "raw_ref_ent": 0,
        "cor_tp": 0,
        "cor_fp": 0,
        "cor_fn": 0,
        "cor_ref_ent": 0,
        "wer_buckets": {
            "exact_0": {"tp": 0, "fp": 0, "fn": 0, "n": 0},
            "low_0_15": {"tp": 0, "fp": 0, "fn": 0, "n": 0},
            "mid_15_35": {"tp": 0, "fp": 0, "fn": 0, "n": 0},
            "high_35_plus": {"tp": 0, "fp": 0, "fn": 0, "n": 0},
        },
    }


def wer_bucket_name(wer: float) -> str:
    if wer == 0.0:
        return "exact_0"
    if wer <= 0.15:
        return "low_0_15"
    if wer <= 0.35:
        return "mid_15_35"
    return "high_35_plus"


def build_summary_rows(state: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for model_name, st in state["models"].items():
        rw = st["ref_w"]
        rc = st["ref_c"]
        corpus_wer = (st["sub"] + st["del"] + st["ins"]) / rw if rw > 0 else float(st["ins"])
        corpus_cer = (st["csub"] + st["cdel"] + st["cins"]) / rc if rc > 0 else float(st["cins"])
        corpus_rtf = st["total_stt_sec"] / st["total_audio_sec"] if st["total_audio_sec"] > 0 else 0.0
        rp, rr, rf1 = prf(st["raw_tp"], st["raw_fp"], st["raw_fn"])
        cp, cr, cf1 = prf(st["cor_tp"], st["cor_fp"], st["cor_fn"])
        rows.append(
            {
                "engine": "faster-whisper",
                "model_name": model_name,
                "compute_type": st["compute_type"],
                "device": st["device"],
                "dataset": "earnings22_chunked",
                "utterances": st["utterances"],
                "total_audio_sec": round(st["total_audio_sec"], 2),
                "total_stt_sec": round(st["total_stt_sec"], 3),
                "corpus_wer": round(corpus_wer, 4),
                "corpus_cer": round(corpus_cer, 4),
                "substitutions": st["sub"],
                "deletions": st["del"],
                "insertions": st["ins"],
                "ref_words": rw,
                "corpus_rtf": round(corpus_rtf, 4),
                "raw_entity_precision": round(rp, 4),
                "raw_entity_recall": round(rr, 4),
                "raw_entity_f1": round(rf1, 4),
                "corrected_entity_precision": round(cp, 4),
                "corrected_entity_recall": round(cr, 4),
                "corrected_entity_f1": round(cf1, 4),
                "entity_f1_gain": round(cf1 - rf1, 4),
                "ref_entities": st["raw_ref_ent"],
                "platform": f"{platform.system()}-{platform.machine()}",
            }
        )
    return rows


def build_bucket_rows(state: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for model_name, st in state["models"].items():
        for bucket, vals in st["wer_buckets"].items():
            p, r, f1 = prf(vals["tp"], vals["fp"], vals["fn"])
            rows.append(
                {
                    "model_name": model_name,
                    "wer_bucket": bucket,
                    "utterances": vals["n"],
                    "entity_tp": vals["tp"],
                    "entity_fp": vals["fp"],
                    "entity_fn": vals["fn"],
                    "entity_precision": round(p, 4),
                    "entity_recall": round(r, 4),
                    "entity_f1": round(f1, 4),
                }
            )
    return rows


def flush_outputs(out_dir: Path, state: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "checkpoint_state.json"
    ckpt_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    summary_rows = build_summary_rows(state)
    if summary_rows:
        with (out_dir / "kaggle_earnings22_summary.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            w.writerows(summary_rows)

    bucket_rows = build_bucket_rows(state)
    if bucket_rows:
        with (out_dir / "kaggle_earnings22_wer_vs_entity_f1.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(bucket_rows[0].keys()))
            w.writeheader()
            w.writerows(bucket_rows)

    examples = state.get("examples", [])
    if examples:
        with (out_dir / "kaggle_earnings22_examples.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(examples[0].keys()))
            w.writeheader()
            w.writerows(examples)


def iter_samples(local_manifest: Path | None, skip: int, limit: int | None):
    if local_manifest is not None:
        import soundfile as sf

        base_dir = local_manifest.parent
        yielded = 0
        with local_manifest.open("r", newline="", encoding="utf-8") as f:
            for idx, row in enumerate(csv.DictReader(f)):
                if idx < skip:
                    continue
                wav, sr = sf.read(str((base_dir / row["audio_path"]).resolve()), always_2d=False)
                yield idx, row["sample_id"], row["transcript"], resample_to_16k(wav, int(sr))
                yielded += 1
                if limit is not None and yielded >= limit:
                    break
        return

    from datasets import Audio, load_dataset

    ds = load_dataset("distil-whisper/earnings22", "chunked", split="test", streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))
    yielded = 0
    for idx, row in enumerate(ds):
        if idx < skip:
            continue
        transcript = str(row.get("transcription") or row.get("text") or "").strip()
        fid = row.get("file_id")
        sid = row.get("segment_id")
        sample_id = f"{fid}_{sid}" if fid is not None and sid is not None else f"earnings22_{idx:06d}"
        wav = decode_audio_field(row["audio"])
        yield idx, sample_id, transcript, wav
        yielded += 1
        if limit is not None and yielded >= limit:
            break


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Streamed Earnings-22 STT + financial entity benchmark with checkpointing.")
    parser.add_argument("--models", nargs="+", default=["tiny.en", "base.en"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--compute-type", default="auto")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=1000)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--local-manifest", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("results/kaggle_earnings22"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    import soundfile as sf
    import torch
    from faster_whisper import WhisperModel

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    compute_type = ("float16" if device == "cuda" else "int8") if args.compute_type == "auto" else args.compute_type
    device_name = torch.cuda.get_device_name(0) if device == "cuda" and torch.cuda.is_available() else f"cpu_{args.cpu_threads}t"
    print(f"Using device={device} ({device_name}), compute_type={compute_type}", flush=True)

    ckpt_path = args.out_dir / "checkpoint_state.json"
    if args.resume and ckpt_path.exists():
        state = json.loads(ckpt_path.read_text(encoding="utf-8"))
        start_idx = int(state.get("processed_rows", 0))
        print(f"Resuming from row {start_idx}...", flush=True)
    else:
        state = {
            "processed_rows": 0,
            "skipped_empty": 0,
            "models": {m: init_model_stats(m, compute_type, device_name) for m in args.models},
            "examples": [],
            "demo_clips_saved": 0,
        }
        start_idx = 0

    models = {}
    for m in args.models:
        mdl = WhisperModel(m, device=device, compute_type=compute_type, cpu_threads=args.cpu_threads)
        segs, _ = mdl.transcribe(np.zeros(TARGET_SR, dtype=np.float32), language="en", beam_size=1)
        list(segs)
        models[m] = mdl

    demo_dir = args.out_dir / "demo_audio"
    demo_dir.mkdir(parents=True, exist_ok=True)
    demo_rows: list[dict[str, str]] = []
    t_start = time.perf_counter()

    for idx, sample_id, ref_text, wav in iter_samples(args.local_manifest, skip=start_idx, limit=args.limit):
        state["processed_rows"] = idx + 1
        if wav.size == 0 or not ref_text:
            state["skipped_empty"] += 1
            continue

        audio_sec = len(wav) / float(TARGET_SR)
        ref_entities_count = len(extract_financial_entities(ref_text))

        if state["demo_clips_saved"] < 3 and ref_entities_count >= 2 and 3.0 <= audio_sec <= 15.0:
            fname = f"earnings22_{sample_id}.wav"
            sf.write(str(demo_dir / fname), wav, TARGET_SR, subtype="PCM_16")
            demo_rows.append({"filename": fname, "sample_id": sample_id, "duration_sec": f"{audio_sec:.2f}", "transcript": ref_text})
            state["demo_clips_saved"] += 1

        for model_name, mdl in models.items():
            t0 = time.perf_counter()
            segs, _ = mdl.transcribe(
                wav,
                language="en",
                beam_size=1,
                temperature=0.0,
                vad_filter=False,
                condition_on_previous_text=False,
            )
            hyp = " ".join(s.text.strip() for s in segs if s.text.strip())
            stt_sec = time.perf_counter() - t0

            ws, wd, wi, rw, cs, cd, ci, rc = compute_counts(ref_text, hyp)
            utt_wer = (ws + wd + wi) / rw if rw > 0 else float(wi)

            rtp, rfp, rfn, rref, _ = eval_entities_counts(ref_text, hyp, apply_correction=False)
            ctp, cfp, cfn, cref, _ = eval_entities_counts(ref_text, hyp, apply_correction=True)

            st = state["models"][model_name]
            st["utterances"] += 1
            st["total_audio_sec"] += audio_sec
            st["total_stt_sec"] += stt_sec
            st["sub"] += ws
            st["del"] += wd
            st["ins"] += wi
            st["ref_w"] += rw
            st["csub"] += cs
            st["cdel"] += cd
            st["cins"] += ci
            st["ref_c"] += rc
            st["raw_tp"] += rtp
            st["raw_fp"] += rfp
            st["raw_fn"] += rfn
            st["raw_ref_ent"] += rref
            st["cor_tp"] += ctp
            st["cor_fp"] += cfp
            st["cor_fn"] += cfn
            st["cor_ref_ent"] += cref

            bname = wer_bucket_name(utt_wer)
            b = st["wer_buckets"][bname]
            b["tp"] += rtp
            b["fp"] += rfp
            b["fn"] += rfn
            b["n"] += 1

            if len(state["examples"]) < 60 and rref > 0 and (ctp > rtp or (rfn > 0 and len(state["examples"]) < 25)):
                _, _, rf1 = prf(rtp, rfp, rfn)
                _, _, cf1 = prf(ctp, cfp, cfn)
                state["examples"].append(
                    {
                        "sample_id": sample_id,
                        "model_name": model_name,
                        "utt_wer": round(utt_wer, 4),
                        "raw_entity_f1": round(rf1, 4),
                        "corrected_entity_f1": round(cf1, 4),
                        "reference": ref_text,
                        "hypothesis": hyp,
                        "hypothesis_corrected": correct_financial_terms(hyp),
                    }
                )

        if state["processed_rows"] % args.checkpoint_every == 0:
            flush_outputs(args.out_dir, state)
            elapsed_min = (time.perf_counter() - t_start) / 60.0
            first_m = args.models[0]
            st0 = state["models"][first_m]
            w0 = (st0["sub"] + st0["del"] + st0["ins"]) / max(1, st0["ref_w"])
            _, _, rf0 = prf(st0["raw_tp"], st0["raw_fp"], st0["raw_fn"])
            _, _, cf0 = prf(st0["cor_tp"], st0["cor_fp"], st0["cor_fn"])
            print(
                f"Checkpoint row={state['processed_rows']} | elapsed={elapsed_min:.1f}m | "
                f"{first_m}: WER={w0:.4f} raw_F1={rf0:.4f} cor_F1={cf0:.4f}",
                flush=True,
            )

    flush_outputs(args.out_dir, state)
    if demo_rows:
        with (demo_dir / "demo_manifest.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(demo_rows[0].keys()))
            w.writeheader()
            w.writerows(demo_rows)

    for row in build_summary_rows(state):
        print(
            f"[earnings22 | {row['model_name']}] n={row['utterances']} | "
            f"WER={row['corpus_wer']:.4f} | CER={row['corpus_cer']:.4f} | "
            f"RTF={row['corpus_rtf']:.4f} | raw_F1={row['raw_entity_f1']:.4f} -> cor_F1={row['corrected_entity_f1']:.4f}",
            flush=True,
        )
    print(f"Done. Summary saved to {args.out_dir / 'kaggle_earnings22_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
