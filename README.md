# Local Speech-to-Text, Audio Robustness & Low-Latency TTS Evaluation

A modular, reproducible speech AI evaluation suite and end-to-end local voice analytics pipeline benchmarked across **62,949 utterances (~126.2 hours of audio)** on Apple Silicon (`arm64`) and Kaggle NVIDIA Tesla T4 GPU.

> **Interactive Report & Playable Audio Samples:** Open [`docs/index.html`](docs/index.html) locally (or enable GitHub Pages on `/docs`). Full verified tables and caveats are documented in [`METRICS.md`](METRICS.md).

## Key Engineering Findings

1. **Apple Silicon GPU vs. Quantized CPU (`mlx-whisper` vs. `faster-whisper`):** Across `tiny.en`, `base.en`, and `small.en`, Metal GPU inference ran **3.7x–5.6x faster** than 4-thread `int8` CPU (`0.0057–0.0254` RTF vs. `0.0211–0.1431` RTF) with lower peak memory (`428–1,397 MB`).
2. **Noise Resilience Scales Faster Than Clean WER Suggests:** On clean LibriSpeech audio, `base.en` (`4.28%`) and `small.en` (`3.69%`) are within 0.59 points. Under **0 dB white noise**, `small.en` cuts WER more than in half (`11.44%` vs. `24.49%` for `base.en` and `39.36%` for `tiny.en`) while running ~41x real-time (`0.0246` RTF) on Apple Silicon GPU.
3. **VAD Is Not a Free Lunch Under Heavy Noise:** Sweeping Silero VAD thresholds (`0.30` / `0.50` / `0.70`) at 0 dB white noise showed aggressive filtering clipped quiet speech edges (`speech_ratio` dropped to `0.758`), pushing `base.en` deletions from `78` to `130` and WER from `24.49%` (no VAD) to `31.18%`.
4. **Headline WER Hides Downstream Financial NLP Quality:** Across all **57,390 Earnings-22 utterances** (`18,171` financial entities), `tiny.en` (`29.90%` WER) and `base.en` (`29.87%` WER) look tied on WER, yet `base.en` beat `tiny.en` by **+3.87 F1 points** on financial entity extraction (`85.46%` vs. `81.59%`). Entity F1 drops monotonically from **98.43%** (`0%` WER) to **65.15%** (`>35%` WER).
5. **Pairing Gentle VAD With Post-Decode Loop Trimming Cuts Hallucinations:** On a 200-clip Earnings-22 audit, gentle VAD (`0.35`) boosted entity F1 (+1.66 pts) but triggered a Whisper repetition loop; adding `trim_repetition_loops` eliminated loops, cut insertions by **-15.4%** (`104` -> `88`), and achieved the lowest WER (`19.27%`).
6. **Sentence-Chunked TTS Streaming Cuts TTFA by 85.8%:** On local `kokoro-onnx` (`int8`, 108.8 MB), sentence-level chunking reduced median Time-to-First-Audio on ~37s summaries from **3.223s to 0.459s** (`7.0x` faster) while staying >10x real-time (`0.0938` RTF).
7. **Sub-Second End-to-End Local Voice Pipeline (<1 GB RAM):** Wiring `WAV -> Silero VAD (0.35) -> mlx-whisper (base.en) -> Loop Trim + Financial NLP -> Kokoro-ONNX (int8)` achieved **629.5–678.1 ms E2E TTFA** across 8.8s–13.3s earnings clips (`959–982 MB` Peak RSS), showing TTS first-chunk synthesis (~80% of TTFA) is the primary latency bottleneck.

## Visual Benchmarks

### Apple Silicon Local STT (GPU vs. Quantized CPU)
![Local Apple Silicon STT Benchmark](docs/assets/local_stt_benchmark.png)

### Kaggle LibriSpeech SNR Stress-Test (2,620 Clips) & Noise/VAD Ablation
![LibriSpeech White-Noise SNR Curve](docs/assets/librispeech_snr_curve.png)
![White vs Pink Noise and Silero VAD Threshold Ablation](docs/assets/noise_vad_ablation.png)

### Earnings-22 Financial Entity Extraction (57,390 Clips) & Hallucination Audit
![Earnings-22 WER vs Financial Entity F1](docs/assets/earnings22_wer_vs_entity_f1.png)
![Earnings-22 Hallucination Mitigation Audit](docs/assets/earnings22_hallucination_audit.png)

### Local Low-Latency TTS & End-to-End Voice Pipeline Waterfall
![Kokoro-ONNX TTS Latency and TTFA](docs/assets/tts_latency_ttfa.png)
![End-to-End Local Voice Pipeline Waterfall](docs/assets/voice_pipeline_waterfall.png)

## Architecture & Repository Layout

```text
local-speech-eval/
├── src/speech_eval/
│   ├── audio.py          # 16kHz mono float32 prep, deterministic white/pink SNR noise
│   ├── metrics.py        # Transcript normalization, utterance/corpus micro WER, CER, RTF
│   ├── vad.py            # Silero VAD (ONNX) wrapper, segment merging, speech ratio
│   ├── data_loader.py    # Streaming HF loader (Audio decode=False) + local manifest I/O
│   ├── stt.py            # mlx-whisper (Metal GPU) & faster-whisper (CPU/CUDA) backends
│   ├── nlp.py            # Financial entity extraction & conservative post-processing
│   ├── diagnostics.py    # Whisper n-gram repetition-loop detector & trimmer
│   ├── benchmark.py      # Shared evaluation harness & summary CSV upserts
│   ├── tts.py            # Kokoro-ONNX backend, whole vs. sentence-stream TTFA profiler
│   └── pipeline.py       # End-to-end local WAV -> VAD -> STT -> NLP -> TTS pipeline
├── scripts/              # Reproducible local CLI benchmarks, pipeline runner & report builder
├── notebooks/            # Self-contained Kaggle GPU sweep scripts (LibriSpeech & Earnings-22)
├── tests/                # 44 pytest unit tests covering all modules
├── results/              # Verified CSV summaries & demo audio manifests
├── docs/                 # GitHub Pages interactive report (index.html, PNGs, playable WAVs)
└── METRICS.md            # Complete metric tables & methodological caveats
```

## Quickstart (Apple Silicon / Python 3.12)

```zsh
# 1. Install dependencies & run the full 44-test suite
pip install -r requirements.txt
pytest -v

# 2. Prepare the lightweight 100-clip local LibriSpeech subset (~20 MB)
python scripts/prepare_local_subset.py --dataset librispeech_clean --limit 100

# 3. Run local STT, noise/VAD ablation, and TTS benchmarks
python scripts/run_local_stt_benchmark.py --engine mlx-whisper --model base.en --snrs clean
python scripts/run_noise_vad_ablation.py
python scripts/run_local_tts_benchmark.py --variant int8 --repeats 3

# 4. Run the end-to-end local voice analytics pipeline on any WAV clip
python scripts/run_voice_pipeline.py \
  --inputs results/kaggle_earnings22/demo_audio/earnings22_*.wav \
  --stt-engine mlx-whisper --stt-model base.en --use-vad --vad-threshold 0.35

# 5. Rebuild all 7 PNG charts and docs/index.html
python scripts/build_reports.py
```
