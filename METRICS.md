# Benchmark Metrics & Methodology

All metrics below come directly from recorded CSV evaluation runs in `results/`. Corpus WER and CER are **micro-averaged** (total edit operations divided by total reference words/characters) after deterministic transcript normalization (`src/speech_eval/metrics.py`).

## 1. Local Apple Silicon STT Benchmark (`results/local_stt_summary.csv`)

Evaluated on 100 `openslr/librispeech_asr` `test.clean` clips on macOS Apple Silicon (`Darwin-arm64`), running each configuration in an isolated Python process after model warmup to measure clean Peak RSS.

| Engine | Model | Precision / Device | VAD | Corpus WER | Corpus CER | Corpus RTF | p95 RTF | Peak RSS (MB) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `mlx-whisper` | `tiny.en` | `fp16` (Metal GPU) | Off | 5.78% | 2.37% | 0.0057 | 0.0097 | 427.8 |
| `mlx-whisper` | `tiny.en` | `fp16` (Metal GPU) | On (`0.50`) | 5.72% | 2.25% | 0.0082 | 0.0121 | 625.3 |
| `mlx-whisper` | `base.en` | `fp16` (Metal GPU) | Off | 4.28% | 1.84% | 0.0097 | 0.0170 | 660.8 |
| `mlx-whisper` | `small.en` | `fp16` (Metal GPU) | Off | **3.69%** | **1.44%** | 0.0254 | 0.0470 | 1,396.5 |
| `faster-whisper` | `tiny.en` | `int8` (CPU, 4 threads) | Off | 5.72% | 2.33% | 0.0211 | 0.0496 | 465.5 |
| `faster-whisper` | `base.en` | `int8` (CPU, 4 threads) | Off | 4.65% | 2.02% | 0.0446 | 0.1124 | 737.7 |
| `faster-whisper` | `small.en` | `int8` (CPU, 4 threads) | Off | 3.80% | 1.48% | 0.1431 | 0.3626 | 1,454.4 |

*Takeaway:* Apple Silicon Metal GPU (`mlx-whisper`) ran **3.7x–5.6x faster** than 4-thread `int8` CPU (`faster-whisper`) across all three model sizes while using slightly lower Peak RSS.

## 2. Full LibriSpeech SNR Stress-Test (`results/kaggle_librispeech/kaggle_librispeech_summary.csv`)

Evaluated on Kaggle NVIDIA Tesla T4 (`faster-whisper`, `float16`, greedy decoding `beam_size=1`) across all **2,620 `test.clean` clips** (19,452.48s, 52,576 ref words) and **2,939 `test.other` clips** (19,229.57s, 52,343 ref words) — **5,559 total utterances (10.74 hours)**.

| Split | Model | Noise / SNR | Silero VAD | Corpus WER | Corpus CER | Corpus RTF | Mean Speech Ratio |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `test.clean` | `tiny.en` | Clean | Off | 6.46% | 2.68% | 0.0074 | 1.0000 |
| `test.clean` | `tiny.en` | White 20 dB | Off | 7.96% | 3.52% | 0.0073 | 1.0000 |
| `test.clean` | `tiny.en` | White 10 dB | Off | 14.01% | 7.00% | 0.0073 | 1.0000 |
| `test.clean` | `tiny.en` | White 5 dB | Off | 24.69% | 13.61% | 0.0073 | 1.0000 |
| `test.clean` | `tiny.en` | White 0 dB | Off | 49.59% | 30.85% | 0.0075 | 1.0000 |
| `test.clean` | `tiny.en` | White 10 dB | On (`0.50`) | 15.19% | 7.66% | 0.0198 | 0.8122 |
| `test.clean` | `tiny.en` | White 0 dB | On (`0.50`) | 54.46% | 34.85% | 0.0196 | 0.7789 |
| `test.other` | `tiny.en` | Clean | Off | 15.19% | 7.49% | 0.0076 | 1.0000 |
| `test.clean` | `base.en` | Clean | Off | **4.92%** | **2.06%** | 0.0106 | 1.0000 |
| `test.clean` | `base.en` | White 20 dB | Off | 5.57% | 2.35% | 0.0104 | 1.0000 |
| `test.clean` | `base.en` | White 10 dB | Off | 9.39% | 4.40% | 0.0104 | 1.0000 |
| `test.clean` | `base.en` | White 5 dB | Off | 15.97% | 8.47% | 0.0103 | 1.0000 |
| `test.clean` | `base.en` | White 0 dB | Off | **33.67%** | **20.14%** | 0.0104 | 1.0000 |
| `test.other` | `base.en` | Clean | Off | **12.01%** | **5.92%** | 0.0112 | 1.0000 |

## 3. White vs. Pink Noise & VAD Threshold Ablation (`results/local_noise_vad_ablation.csv`)

27 runs on the 100-clip local LibriSpeech subset (`mlx-whisper`, Apple Silicon GPU).

| Model | Clean WER | 10 dB White | 0 dB White | 10 dB Pink | 0 dB Pink | 0 dB White RTF |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `tiny.en` | 5.78% | 8.50% | 39.36% | 7.43% | 24.65% | 0.0057 |
| `base.en` | 4.28% | 5.35% | 24.49% | 5.03% | 16.10% | 0.0089 |
| `small.en` | **3.69%** | **3.96%** | **11.44%** | **3.90%** | **8.66%** | 0.0246 |

**Silero VAD threshold sweep on `base.en` at 0 dB:**
* **White 0 dB:** No VAD `24.49%` WER -> VAD `0.30` `25.45%` (`78` del, `0.867` speech ratio) -> VAD `0.50` `28.34%` (`92` del, `0.811`) -> VAD `0.70` `31.18%` (`130` del, `0.758`).
* **Pink 0 dB:** No VAD `16.10%` WER -> VAD `0.30` `17.43%` (`34` del) -> VAD `0.50` `20.16%` (`80` del) -> VAD `0.70` `22.99%` (`108` del).
* **Pink 10 dB:** VAD `0.50` slightly improved WER (`4.97%` vs. `5.03%` no VAD) by reducing insertions.

## 4. Full Earnings-22 Financial NLP Benchmark (`results/kaggle_earnings22/`)

Evaluated on Kaggle Tesla T4 (`faster-whisper`, `float16`) across all **57,390 utterances** (**415,567.21s = 115.44 hours**, **1,018,132 reference words**, **18,171 reference financial entities**).

| Model | Corpus WER | Corpus CER | Substitutions | Deletions | Insertions | Corpus RTF | Raw Entity F1 | Corrected Entity F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `tiny.en` | 29.90% | 19.44% | 138,914 | 97,909 | 67,647 | 0.0069 | 81.59% | 81.63% (+0.04 pts) |
| `base.en` | 29.87% | 20.54% | 105,742 | 98,669 | 99,746 | 0.0103 | **85.46%** | **85.49%** (+0.04 pts) |

**Entity F1 vs. Utterance WER Bucket (`kaggle_earnings22_wer_vs_entity_f1.csv`):**

| Utterance WER Bucket | `tiny.en` Utterances | `tiny.en` Entity F1 | `base.en` Utterances | `base.en` Entity F1 |
| :--- | :---: | :---: | :---: | :---: |
| `0%` (Exact) | 6,746 | 98.41% | 7,846 | 98.43% |
| `0–15%` | 10,897 | 92.48% | 13,074 | 92.96% |
| `15–35%` | 19,956 | 84.55% | 19,917 | 85.82% |
| `>35%` | 19,791 | 60.91% | 16,553 | 65.15% |

*Takeaway:* `tiny.en` and `base.en` appear tied on headline WER (`29.90%` vs. `29.87%`), yet `base.en` reduced word substitutions by 33,172 and outperformed `tiny.en` by **+3.87 F1 points** on downstream financial entity extraction.

## 5. Earnings-22 Hallucination & Insertion Audit (`results/earnings22_hallucination_audit.csv`)

200 real `earnings22` clips (19.3 minutes) run on Apple Silicon GPU (`mlx-whisper` `base.en`).

| Strategy | Corpus WER | Substitutions | Deletions | Insertions (Rate) | Loops Detected | Utts w/ >=10 Ins | Entity F1 | Corpus RTF |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | 19.42% | 277 | 254 | 104 (3.18%) | 0 | 1 | 77.55% | 0.0103 |
| `trim_loops` | 19.42% | 277 | 254 | 104 (3.18%) | 0 | 1 | 77.55% | 0.0103 |
| `vad_0.35` | 20.12% | 274 | 268 | 116 (3.55%) | 1 | 1 | **79.21%** | 0.0117 |
| `vad_0.35_plus_trim` | **19.27%** | 274 | 268 | **88 (2.69%)** | **0** | **0** | **79.21%** | 0.0117 |

*Takeaway:* Gentle VAD (`0.35`) alone boosted entity F1 by +1.66 points but triggered one Whisper repetition loop. Pairing VAD with `trim_repetition_loops` eliminated the loop, cut insertions by **-15.4%** (`104` -> `88`), and achieved the lowest WER (`19.27%`) and highest entity F1 (`79.21%`).

## 6. Local Low-Latency TTS Benchmark & Intelligibility (`results/local_tts/`)

Evaluated on Apple Silicon CPU with `kokoro-v1.0.int8.onnx` (108.8 MB) + `voices-v1.0.bin` (26.9 MB), voice `af_sarah`, 3 repeats per prompt after warmup, with `whole` and `sentence_stream` run in **isolated Python processes** for clean Peak RSS measurement (`local_tts_summary_int8.csv`).

| Mode | Length Bucket | Mean Audio (s) | Median TTFA (s) | Median Total (s) | Median RTF | Peak RSS (MB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `whole` | Short | 4.20 | 0.410 | 0.410 | 0.1055 | 553.1 |
| `whole` | Medium | 18.33 | 1.626 | 1.626 | 0.0889 | 1,227.2 |
| `whole` | Long | 37.35 | 3.336 | 3.336 | 0.0892 | 1,353.5 |
| `sentence_stream` | Short | 4.20 | 0.403 | 0.404 | 0.1026 | **551.5** |
| `sentence_stream` | Medium | 17.96 | **0.518** (-68.1%) | 1.752 | 0.0971 | **768.3** (-37.4%) |
| `sentence_stream` | Long | 36.92 | **0.472** (-85.9%) | 3.526 | 0.0961 | **916.0** (-32.3%) |

**Round-Trip TTS Intelligibility (`kokoro-onnx int8` -> `mlx-whisper base.en`, `tts_intelligibility_int8.csv`):**

| Prompt Bucket | Prompts | Total Audio (s) | Round-Trip WER | Round-Trip CER | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `short_2`, `short_3`, `medium_2` | 3 | 25.34 | **0.00%** | **0.00%** | Exact round-trip match |
| `short_1`, `medium_1`, `long_1`, `long_2` | 4 | 97.01 | 3.75%–33.33% | 2.49%–32.76% | Mainly numeric/symbol formatting (`12 percent` vs. `12%`) |
| **Corpus Total** | **7** | **122.35** | **5.02%** | **4.11%** | 100% intelligible local financial & technical speech |

## 7. End-to-End Local Voice Pipeline Waterfall (`results/voice_pipeline/voice_pipeline_latency.csv`)

Full local pipeline (`WAV -> Silero VAD 0.35 -> mlx-whisper base.en -> Loop Trim + Multi-Currency Financial NLP -> Kokoro-ONNX int8 sentence_stream`) executed on 3 real `earnings22` clips on Apple Silicon:

| Input Clip | Input / Output Audio | Entities Extracted | Load (ms) | VAD (ms) | STT (ms) | NLP (ms) | TTS TTFA (ms) | **E2E TTFA (ms)** | E2E Total (ms) | Peak RSS (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `earnings22_4483589_202` | 8.76s / 13.95s | 4 (`€257 million`, `ebitda`, `47%`, `margin`) | 4.6 | 18.3 | 79.0 | 0.16 | 527.7 | **629.6** | 1,605.2 | 962.4 |
| `earnings22_4483589_226` | 12.24s / 11.40s | 3 (`100%`, `98%`, `q4`) | 0.4 | 27.5 | 105.9 | 0.14 | 540.5 | **674.5** | 1,343.7 | 980.8 |
| `earnings22_4483589_600` | 13.32s / 8.38s | 2 (`margin`, `r&d`) | 0.5 | 30.2 | 114.2 | 0.15 | 534.3 | **679.4** | 1,006.4 | 982.8 |

*Takeaway:* Mean end-to-end TTFA is **661 ms** under **1 GB Peak RSS**, with Kokoro TTS first-chunk synthesis (~80% of TTFA) as the primary latency bottleneck.
