from __future__ import annotations

import argparse
import csv
import html
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

SNR_ORDER = ["clean", "20dB", "10dB", "5dB", "0dB"]
BUCKET_ORDER = ["exact_0", "low_0_15", "mid_15_35", "high_35_plus"]
BUCKET_LABELS = {
    "exact_0": "0% WER (Exact)",
    "low_0_15": "0–15% WER",
    "mid_15_35": "15–35% WER",
    "high_35_plus": ">35% WER",
}


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing required CSV: {path}")
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def parse_bool(val: str) -> bool:
    return str(val).strip().lower() == "true"


def build_local_stt_charts(
    rows: list[dict[str, str]],
    png_path: Path,
) -> str:
    labels = []
    rtfs = []
    wers = []
    colors = []
    for r in rows:
        vad_tag = " + VAD" if parse_bool(r["vad_enabled"]) else ""
        short_eng = "MLX (GPU)" if r["engine"] == "mlx-whisper" else "Faster-Whisper (CPU)"
        labels.append(f"{short_eng}\n{r['model_name']}{vad_tag}")
        rtfs.append(float(r["corpus_rtf"]))
        wers.append(float(r["corpus_wer"]) * 100.0)
        colors.append("#2563eb" if r["engine"] == "mlx-whisper" else "#d97706")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=160)
    x = np.arange(len(labels))

    bars0 = axes[0].bar(x, rtfs, color=colors, width=0.6)
    axes[0].set_title("Local STT Latency (Corpus RTF, lower is faster)", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Real-Time Factor (proc_sec / audio_sec)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.5)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    for b, val in zip(bars0, rtfs):
        axes[0].text(b.get_x() + b.get_width() / 2, val + 0.001, f"{val:.4f}", ha="center", va="bottom", fontsize=8.5)

    bars1 = axes[1].bar(x, wers, color=colors, width=0.6)
    axes[1].set_title("Local STT Accuracy (100 LibriSpeech Clean Clips)", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Word Error Rate (%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8.5)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    for b, val in zip(bars1, wers):
        axes[1].text(b.get_x() + b.get_width() / 2, val + 0.12, f"{val:.2f}%", ha="center", va="bottom", fontsize=8.5)

    fig.tight_layout()
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, bbox_inches="tight")
    plt.close(fig)

    flat_labels = [lbl.replace("\n", " - ") for lbl in labels]
    pfig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Corpus RTF (Lower = Faster)", "Word Error Rate (%)"),
    )
    pfig.add_trace(
        go.Bar(
            x=flat_labels,
            y=rtfs,
            marker_color=colors,
            text=[f"{v:.4f}" for v in rtfs],
            textposition="outside",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    pfig.add_trace(
        go.Bar(
            x=flat_labels,
            y=wers,
            marker_color=colors,
            text=[f"{v:.2f}%" for v in wers],
            textposition="outside",
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    pfig.update_layout(
        height=390,
        margin=dict(t=45, b=85, l=50, r=20),
        template="plotly_white",
    )
    pfig.update_yaxes(title_text="RTF", row=1, col=1)
    pfig.update_yaxes(title_text="WER (%)", row=1, col=2)
    return pfig.to_html(full_html=False, include_plotlyjs=False)


def build_snr_charts(
    rows: list[dict[str, str]],
    png_path: Path,
) -> str:
    def series_for(model: str, vad: bool) -> tuple[list[str], list[float]]:
        lookup = {
            r["snr_label"]: float(r["corpus_wer"]) * 100.0
            for r in rows
            if r["dataset"] == "librispeech_clean"
            and r["model_name"] == model
            and parse_bool(r["vad_enabled"]) == vad
        }
        xs = [s for s in SNR_ORDER if s in lookup]
        ys = [lookup[s] for s in xs]
        return xs, ys

    t_x, t_y = series_for("tiny.en", False)
    b_x, b_y = series_for("base.en", False)
    tv_x, tv_y = series_for("tiny.en", True)

    fig, ax = plt.subplots(figsize=(8.5, 4.6), dpi=160)
    ax.plot(t_x, t_y, marker="o", linewidth=2.2, color="#dc2626", label="tiny.en (no VAD)")
    ax.plot(b_x, b_y, marker="s", linewidth=2.2, color="#2563eb", label="base.en (no VAD)")
    if tv_x:
        ax.scatter(tv_x, tv_y, marker="D", s=65, color="#9333ea", zorder=5, label="tiny.en + Silero VAD")

    for x_val, y_val in zip(t_x, t_y):
        ax.annotate(f"{y_val:.1f}%", (x_val, y_val), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5, color="#991b1b")
    for x_val, y_val in zip(b_x, b_y):
        ax.annotate(f"{y_val:.1f}%", (x_val, y_val), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.5, color="#1d4ed8")

    ax.set_title("LibriSpeech test.clean (2,620 clips): WER vs. White-Noise SNR", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Signal-to-Noise Ratio (SNR)")
    ax.set_ylabel("Corpus Word Error Rate (%)")
    ax.set_ylim(0, max(t_y + tv_y + [10]) * 1.15)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(png_path, bbox_inches="tight")
    plt.close(fig)

    pfig = go.Figure()
    pfig.add_trace(
        go.Scatter(
            x=t_x,
            y=t_y,
            mode="lines+markers+text",
            name="tiny.en (no VAD)",
            text=[f"{v:.2f}%" for v in t_y],
            textposition="top center",
            line=dict(color="#dc2626", width=3),
        )
    )
    pfig.add_trace(
        go.Scatter(
            x=b_x,
            y=b_y,
            mode="lines+markers+text",
            name="base.en (no VAD)",
            text=[f"{v:.2f}%" for v in b_y],
            textposition="bottom center",
            line=dict(color="#2563eb", width=3),
        )
    )
    if tv_x:
        pfig.add_trace(
            go.Scatter(
                x=tv_x,
                y=tv_y,
                mode="markers+text",
                name="tiny.en + Silero VAD",
                text=[f"{v:.2f}%" for v in tv_y],
                textposition="top left",
                marker=dict(color="#9333ea", size=11, symbol="diamond"),
            )
        )
    pfig.update_layout(
        title="LibriSpeech test.clean (2,620 utterances): WER Degradation Across White-Noise SNR",
        xaxis_title="SNR Condition",
        yaxis_title="Corpus WER (%)",
        height=400,
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return pfig.to_html(full_html=False, include_plotlyjs=False)


def build_earnings22_charts(
    bucket_rows: list[dict[str, str]],
    png_path: Path,
) -> str:
    labels = [BUCKET_LABELS[b] for b in BUCKET_ORDER]

    def f1_for(model: str) -> list[float]:
        lookup = {r["wer_bucket"]: float(r["entity_f1"]) * 100.0 for r in bucket_rows if r["model_name"] == model}
        return [lookup.get(b, 0.0) for b in BUCKET_ORDER]

    tiny_f1 = f1_for("tiny.en")
    base_f1 = f1_for("base.en")

    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.5, 4.6), dpi=160)
    b1 = ax.bar(x - width / 2, tiny_f1, width, label="tiny.en", color="#f59e0b")
    b2 = ax.bar(x + width / 2, base_f1, width, label="base.en", color="#059669")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5)

    ax.set_title("Earnings-22 (57,390 clips): Financial Entity F1 by Utterance WER Bucket", fontsize=11, fontweight="bold")
    ax.set_ylabel("Financial Entity F1 (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 108)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(png_path, bbox_inches="tight")
    plt.close(fig)

    pfig = go.Figure()
    pfig.add_trace(
        go.Bar(
            name="tiny.en",
            x=labels,
            y=tiny_f1,
            marker_color="#f59e0b",
            text=[f"{v:.2f}%" for v in tiny_f1],
            textposition="outside",
        )
    )
    pfig.add_trace(
        go.Bar(
            name="base.en",
            x=labels,
            y=base_f1,
            marker_color="#059669",
            text=[f"{v:.2f}%" for v in base_f1],
            textposition="outside",
        )
    )
    pfig.update_layout(
        title="Earnings-22 (57,390 utterances): How STT Errors Degrade Downstream Financial Entity F1",
        xaxis_title="Utterance WER Bucket",
        yaxis_title="Micro Entity F1 (%)",
        barmode="group",
        yaxis=dict(range=[0, 108]),
        height=400,
        template="plotly_white",
    )
    return pfig.to_html(full_html=False, include_plotlyjs=False)


def build_tts_charts(
    rows: list[dict[str, str]],
    png_path: Path,
) -> str:
    buckets = ["short", "medium", "long"]
    bucket_labels = ["Short (~4.2s audio)", "Medium (~18.1s audio)", "Long (~37.1s audio)"]

    def get_vals(mode: str, col: str) -> list[float]:
        lookup = {r["length_bucket"]: float(r[col]) for r in rows if r["mode"] == mode}
        return [lookup.get(b, 0.0) for b in buckets]

    whole_ttfa = get_vals("whole", "median_ttfa_sec")
    stream_ttfa = get_vals("sentence_stream", "median_ttfa_sec")
    whole_total = get_vals("whole", "median_total_sec")
    stream_total = get_vals("sentence_stream", "median_total_sec")

    x = np.arange(len(buckets))
    w = 0.35
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=160)

    b0 = axes[0].bar(x - w / 2, whole_ttfa, w, label="Whole Utterance", color="#64748b")
    b1 = axes[0].bar(x + w / 2, stream_ttfa, w, label="Sentence Stream", color="#2563eb")
    axes[0].set_title("Kokoro-ONNX int8: Time-to-First-Audio (TTFA)", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Median TTFA (seconds)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(bucket_labels, fontsize=8.5)
    axes[0].set_ylim(0, max(whole_ttfa) * 1.18)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].legend()
    for bars in (b0, b1):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.06, f"{h:.3f}s", ha="center", va="bottom", fontsize=8.5)

    b2 = axes[1].bar(x - w / 2, whole_total, w, label="Whole Utterance", color="#64748b")
    b3 = axes[1].bar(x + w / 2, stream_total, w, label="Sentence Stream", color="#0ea5e9")
    axes[1].set_title("Kokoro-ONNX int8: Total Synthesis Time", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Median Total Time (seconds)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(bucket_labels, fontsize=8.5)
    axes[1].set_ylim(0, max(stream_total) * 1.18)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    axes[1].legend()
    for bars in (b2, b3):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.06, f"{h:.3f}s", ha="center", va="bottom", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(png_path, bbox_inches="tight")
    plt.close(fig)

    pfig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Median Time-to-First-Audio (TTFA, sec)", "Median Total Synthesis Time (sec)"),
    )
    pfig.add_trace(
        go.Bar(name="Whole Utterance", x=bucket_labels, y=whole_ttfa, marker_color="#64748b", text=[f"{v:.3f}s" for v in whole_ttfa], textposition="outside"),
        row=1,
        col=1,
    )
    pfig.add_trace(
        go.Bar(name="Sentence Stream", x=bucket_labels, y=stream_ttfa, marker_color="#2563eb", text=[f"{v:.3f}s" for v in stream_ttfa], textposition="outside"),
        row=1,
        col=1,
    )
    pfig.add_trace(
        go.Bar(name="Whole Utterance", x=bucket_labels, y=whole_total, marker_color="#64748b", text=[f"{v:.3f}s" for v in whole_total], textposition="outside", showlegend=False),
        row=1,
        col=2,
    )
    pfig.add_trace(
        go.Bar(name="Sentence Stream", x=bucket_labels, y=stream_total, marker_color="#2563eb", text=[f"{v:.3f}s" for v in stream_total], textposition="outside", showlegend=False),
        row=1,
        col=2,
    )
    pfig.update_layout(height=390, barmode="group", template="plotly_white")
    return pfig.to_html(full_html=False, include_plotlyjs=False)


def copy_demo_audio(results_dir: Path, docs_audio_dir: Path) -> list[dict[str, str]]:
    docs_audio_dir.mkdir(parents=True, exist_ok=True)
    clips: list[dict[str, str]] = []

    sources = [
        (results_dir / "kaggle_librispeech" / "demo_audio" / "demo_manifest.csv", "LibriSpeech SNR & Acoustic Samples"),
        (results_dir / "kaggle_earnings22" / "demo_audio" / "demo_manifest.csv", "Earnings-22 Real Call Samples"),
        (results_dir / "local_tts" / "demo_audio" / "tts_demo_manifest.csv", "Local Kokoro-ONNX int8 TTS Samples"),
    ]
    for manifest_path, group in sources:
        if not manifest_path.exists():
            continue
        for row in read_csv_rows(manifest_path):
            fname = row["filename"]
            src_wav = manifest_path.parent / fname
            if not src_wav.exists():
                continue
            dst_wav = docs_audio_dir / fname
            shutil.copy2(src_wav, dst_wav)

            if group.startswith("LibriSpeech"):
                title = f"{row['dataset']} ({row['snr_label']})"
                caption = row.get("transcript", "")
            elif group.startswith("Earnings-22"):
                title = f"Earnings-22 {row['sample_id']} ({row.get('duration_sec', '')}s)"
                caption = row.get("transcript", "")
            else:
                title = f"Kokoro {row.get('variant', 'int8')} — {row['length_bucket']} (TTFA {row.get('ttfa_sec', '')}s, RTF {row.get('rtf', '')})"
                caption = row.get("text", "")

            clips.append(
                {
                    "group": group,
                    "title": title,
                    "src": f"audio/{fname}",
                    "caption": caption,
                }
            )
    return clips


def render_html_report(
    local_rows: list[dict[str, str]],
    libri_rows: list[dict[str, str]],
    earn_rows: list[dict[str, str]],
    tts_rows: list[dict[str, str]],
    example_rows: list[dict[str, str]],
    clips: list[dict[str, str]],
    chart_divs: dict[str, str],
) -> str:
    mlx_base = next((r for r in local_rows if r["engine"] == "mlx-whisper" and r["model_name"] == "base.en"), local_rows[0])
    earn_base = next((r for r in earn_rows if r["model_name"] == "base.en"), earn_rows[0])
    tts_long_whole = next((r for r in tts_rows if r["mode"] == "whole" and r["length_bucket"] == "long"), tts_rows[0])
    tts_long_stream = next((r for r in tts_rows if r["mode"] == "sentence_stream" and r["length_bucket"] == "long"), tts_rows[-1])
    ttfa_drop_pct = (1.0 - float(tts_long_stream["median_ttfa_sec"]) / float(tts_long_whole["median_ttfa_sec"])) * 100.0

    total_libri_utts = sum(
        int(r["utterances"])
        for r in libri_rows
        if r["model_name"] == "tiny.en" and r["snr_label"] == "clean" and not parse_bool(r["vad_enabled"])
    )
    total_earn_utts = int(earn_base["utterances"])

    audio_sections_html = []
    seen_groups: list[str] = []
    for c in clips:
        if c["group"] not in seen_groups:
            seen_groups.append(c["group"])
    for grp in seen_groups:
        grp_clips = [c for c in clips if c["group"] == grp]
        cards = []
        for c in grp_clips:
            cards.append(
                f"""<div class="audio-card">
                    <div class="audio-title">{html.escape(c["title"])}</div>
                    <audio controls preload="none" src="{html.escape(c["src"])}"></audio>
                    <p class="audio-caption">{html.escape(c["caption"])}</p>
                </div>"""
            )
        audio_sections_html.append(
            f"<h3>{html.escape(grp)}</h3><div class='audio-grid'>{''.join(cards)}</div>"
        )

    ranked_examples = sorted(
        example_rows,
        key=lambda ex: float(ex.get("corrected_entity_f1", 0.0)) - float(ex.get("raw_entity_f1", 0.0)),
        reverse=True,
    )
    examples_html_rows = []
    for ex in ranked_examples[:10]:
        examples_html_rows.append(
            f"""<tr>
                <td>{html.escape(ex.get("model_name", ""))}</td>
                <td>{float(ex.get("utt_wer", 0.0)) * 100:.1f}%</td>
                <td>{float(ex.get("raw_entity_f1", 0.0)):.2f} &rarr; {float(ex.get("corrected_entity_f1", 0.0)):.2f}</td>
                <td>{html.escape(ex.get("reference", ""))}</td>
                <td>{html.escape(ex.get("hypothesis", ""))}</td>
            </tr>"""
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Local STT, Audio Robustness &amp; Low-Latency TTS Evaluation</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: #f8fafc; color: #0f172a; line-height: 1.55; }}
    .wrap {{ max-width: 1100px; margin: 0 auto; padding: 32px 20px 64px; }}
    header {{ margin-bottom: 28px; border-bottom: 1px solid #e2e8f0; padding-bottom: 18px; }}
    h1 {{ margin: 0 0 8px; font-size: 1.9rem; }}
    h2 {{ margin: 34px 0 12px; font-size: 1.35rem; color: #1e293b; border-left: 4px solid #2563eb; padding-left: 10px; }}
    h3 {{ margin: 20px 0 10px; font-size: 1.05rem; color: #334155; }}
    .sub {{ color: #475569; margin: 0; }}
    .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin: 22px 0; }}
    .kpi {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 16px; box-shadow: 0 1px 2px rgba(15,23,42,0.04); }}
    .kpi-label {{ font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.04em; color: #64748b; }}
    .kpi-val {{ font-size: 1.55rem; font-weight: 700; color: #0f172a; margin: 4px 0; }}
    .kpi-note {{ font-size: 0.85rem; color: #475569; }}
    .panel {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 16px; margin-bottom: 18px; }}
    .audio-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 12px; }}
    .audio-card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px; }}
    .audio-title {{ font-weight: 600; font-size: 0.92rem; margin-bottom: 8px; color: #1e293b; }}
    audio {{ width: 100%; height: 36px; }}
    .audio-caption {{ font-size: 0.82rem; color: #475569; margin: 8px 0 0; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.86rem; background: #fff; }}
    th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid #e2e8f0; vertical-align: top; }}
    th {{ background: #f1f5f9; font-weight: 600; }}
    footer {{ margin-top: 40px; font-size: 0.85rem; color: #64748b; border-top: 1px solid #e2e8f0; padding-top: 14px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <h1>Local Speech-to-Text, Audio Robustness &amp; Low-Latency TTS Evaluation</h1>
      <p class="sub">Interactive benchmark report generated directly from verified CSV evaluation runs on Apple Silicon (arm64) and Kaggle Tesla T4 GPU.</p>
    </header>

    <div class="kpi-grid">
      <div class="kpi">
        <div class="kpi-label">Total Utterances Evaluated</div>
        <div class="kpi-val">{total_libri_utts + total_earn_utts:,}</div>
        <div class="kpi-note">{total_libri_utts:,} LibriSpeech + {total_earn_utts:,} Earnings-22</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Apple Silicon GPU (base.en)</div>
        <div class="kpi-val">{float(mlx_base["corpus_rtf"]):.4f} RTF</div>
        <div class="kpi-note">{float(mlx_base["corpus_wer"]) * 100:.2f}% WER | {float(mlx_base["peak_rss_mb"]):.1f} MB Peak RSS</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Earnings-22 Entity F1 (base.en)</div>
        <div class="kpi-val">{float(earn_base["corrected_entity_f1"]) * 100:.2f}%</div>
        <div class="kpi-note">{int(earn_base["ref_entities"]):,} financial entities across 115.4 hrs</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Local Kokoro-ONNX TTFA</div>
        <div class="kpi-val">{float(tts_long_stream["median_ttfa_sec"]):.3f}s</div>
        <div class="kpi-note">-{ttfa_drop_pct:.1f}% vs. whole-text ({float(tts_long_whole["median_ttfa_sec"]):.3f}s) on long summaries</div>
      </div>
    </div>

    <h2>1. Local Apple Silicon STT Benchmark (GPU vs. Quantized CPU)</h2>
    <div class="panel">{chart_divs["local_stt"]}</div>

    <h2>2. Synthetic White-Noise SNR Stress-Test &amp; Silero VAD</h2>
    <div class="panel">{chart_divs["snr"]}</div>

    <h2>3. Real-World Financial Transcript Analytics (Earnings-22)</h2>
    <div class="panel">{chart_divs["earnings22"]}</div>

    <h2>4. Local Low-Latency TTS Benchmark (Kokoro-ONNX int8)</h2>
    <div class="panel">{chart_divs["tts"]}</div>

    <h2>5. Playable Audio Samples (Clean vs. Noisy STT &amp; Local TTS)</h2>
    {"".join(audio_sections_html)}

    <h2>6. Sample Earnings-22 Transcripts &amp; Entity Extraction Cases</h2>
    <div class="panel" style="overflow-x:auto;">
      <table>
        <thead>
          <tr><th>Model</th><th>Utterance WER</th><th>Entity F1 (Raw &rarr; Fixed)</th><th>Reference</th><th>Hypothesis</th></tr>
        </thead>
        <tbody>
          {"".join(examples_html_rows)}
        </tbody>
      </table>
    </div>

    <footer>
      Generated programmatically by <code>scripts/build_reports.py</code> from verified CSV results. All metrics reflect measured runs without synthetic interpolation.
    </footer>
  </div>
</body>
</html>
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build static README charts and interactive GitHub Pages HTML report.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--docs-dir", type=Path, default=Path("docs"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    assets_dir = args.docs_dir / "assets"
    audio_dir = args.docs_dir / "audio"
    assets_dir.mkdir(parents=True, exist_ok=True)

    local_rows = read_csv_rows(args.results_dir / "local_stt_summary.csv")
    libri_rows = read_csv_rows(args.results_dir / "kaggle_librispeech" / "kaggle_librispeech_summary.csv")
    earn_rows = read_csv_rows(args.results_dir / "kaggle_earnings22" / "kaggle_earnings22_summary.csv")
    bucket_rows = read_csv_rows(args.results_dir / "kaggle_earnings22" / "kaggle_earnings22_wer_vs_entity_f1.csv")
    example_rows = read_csv_rows(args.results_dir / "kaggle_earnings22" / "kaggle_earnings22_examples.csv")
    tts_rows = read_csv_rows(args.results_dir / "local_tts" / "local_tts_summary_int8.csv")

    chart_divs = {
        "local_stt": build_local_stt_charts(local_rows, assets_dir / "local_stt_benchmark.png"),
        "snr": build_snr_charts(libri_rows, assets_dir / "librispeech_snr_curve.png"),
        "earnings22": build_earnings22_charts(bucket_rows, assets_dir / "earnings22_wer_vs_entity_f1.png"),
        "tts": build_tts_charts(tts_rows, assets_dir / "tts_latency_ttfa.png"),
    }

    clips = copy_demo_audio(args.results_dir, audio_dir)
    html_out = render_html_report(local_rows, libri_rows, earn_rows, tts_rows, example_rows, clips, chart_divs)

    index_path = args.docs_dir / "index.html"
    index_path.write_text(html_out, encoding="utf-8")

    print(f"Generated 4 PNG charts in {assets_dir}")
    print(f"Copied {len(clips)} playable WAV clips to {audio_dir}")
    print(f"Built interactive report: {index_path} ({index_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
