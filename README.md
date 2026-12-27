# Speechably

A speaking coach that runs entirely in the browser. Record or upload a talk, and Speechably transcribes it, measures pace and pauses, and
compares two things most tools mix together: how the voice sounds and what the words say. Lines where the two seem to disagree are marked
for a second listen. No account, no API key, and the recording stays on the device
unless you choose to share a line.

**Live demo:** [speechably.clabianco.fyi](https://speechably.clabianco.fyi). The first analysis downloads about 0.3 GB of models, which the browser then keeps.

![Reviewing a talk: player, transcript, tone and pace](docs/media/demo.gif)

## Results

| Component | Tested on, and who decided the right answer | Measured result |
| --- | --- | --- |
| Words model: RoBERTa fine-tuned here | 1,000 real written sentences from EmoBank, rated by people | Agreement on positive against negative (CCC) **0.82**, against 0.49 for a word-count baseline. Gain +0.33, 95% CI [0.28, 0.38] |
| Voice against words | Acted speech, five voices kept out of development, 600 built-in mismatches and 697 matches. Voice: the style the actor was told to use. Words: another published model | AUROC **0.955** [0.923, 0.982], against 0.678 for the previous version. Gain +0.276, 95% CI [0.203, 0.355] |
| Does the voice score read the words? | 2,582 synthetic clips, 14 speakers never fitted. The style and sentence each clip was made with | Before: yes, it told positive from negative sentences with AUROC 0.895. After: 0.484, where 0.5 is chance |
| **Outside test:** voice against words on TV and video | 3,143 Mandarin clips from 145 videos, such as films, series, interviews and vlogs (CH-SIMS v2). People rated the voice and the words apart | AUROC **0.624**, 95% CI [0.591, 0.655], where 0.5 is chance. Real but weak, and **not measurably better than the previous version** |
| **Outside test:** naming a voice's tone | 240 acted English clips (VocalAffectBench). The emotion each speaker was asked to perform | Balanced accuracy **0.502** [0.431, 0.573], where guessing scores 0.33. Place 9 of 11 among published audio models |
| **Everyday video** | 2,446 YouTube clips (CMU-MOSEI). People rated the overall sentiment while watching | **No benefit shown.** The voice adds 0.2% of explained variation beyond the words, 95% CI [−0.1, 0.6] |
| Speed in the browser | One 2-minute recording, 4 cores of a server processor | 79 s, 1.9 GB of memory at peak |
| Tests | Counted from the source | 84 Python and 83 JavaScript, plus browser tests of the review, coach, study and sharing flows |

This page is built by `python scripts/make_readme.py` from the files in `reports/`, and CI fails if a number here has no source or is out of date. Every other number has a row in
[docs/NUMBERS.csv](docs/NUMBERS.csv). Full method, tables and references: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

**How to read it.** The words model is tested on real text. The voice result is strong on acted speech only. It has not been shown to help on everyday talks,
so the app labels its tone feature experimental.

## Architecture

```mermaid
flowchart LR
  U[Recording or upload] --> F[16 kHz audio + voice activity]
  F --> T[Transcript: Whisper base.en]
  T --> S[Lines cut at real pauses]
  S --> V[Voice model: distilled WavLM, audio only]
  S --> W[Words model: RoBERTa, text only]
  S --> D[Pace and pauses]
  V --> X[Compare: match, app-flagged mismatch, neutral voice or can't tell]
  W --> X
  X --> UI[React timeline and transcript]
  D --> UI
  N[Research notes] --> R[Search in the browser: MiniLM] --> C[Coach: Gemini, with your own key]
  UI --> C
```

| Layer | Built with |
| --- | --- |
| Models | WavLM-base-plus distilled to 4 bits for the voice, RoBERTa fine-tuned on EmoBank for the words, Whisper for transcripts, all in ONNX Runtime Web |
| Evaluation | PyTorch, scikit-learn, NumPy, pandas, bootstrap intervals over speakers or videos |
| Frontend | React, Web Workers, WebAssembly with cross-origin isolation, IndexedDB |
| Edge | Cloudflare Workers, D1 for saved reviews and the study, R2 for clips people choose to share |
| Optional server | Flask, faster-whisper, background jobs, SQLite, per-user rate limits, Docker |
| Operations | GitHub Actions, Slurm jobs on V100 GPUs for training and evaluation |

The two models are kept apart on purpose. A model that hears both can answer from the words alone, which hides the lines the app looks for.
The voice model never sees the transcript, and the words model never hears the audio.

## Voice against words

**The problem.** The first voice score came from a published speech emotion model. On clips where tone and words were varied separately, it turned out to follow the
words. The old benchmark could not show this, because its voices spoke only neutral sentences and one input alone nearly passed it.

**The fix.** A small classifier now reads the voice model's inner layers instead of its final score. It was trained on synthetic speech where every tone appears with every kind of
sentence, so the words are no use as a shortcut.

| Method, 14 unseen synthetic speakers | AUROC, built-in mismatch above match [95% CI] | Voice score reads the words |
| --- | --- | --- |
| Words alone | 0.490 [0.435, 0.551] | |
| Voice alone | 0.533 [0.487, 0.572] | |
| Previous version | 0.571 [0.516, 0.626] | 0.895 |
| Previous scores, corrected for the words | 0.659 [0.603, 0.716] | 0.526 |
| One classifier on voice and words together | 0.639 [0.587, 0.691] | |
| **Classifier on the voice model's inner layers** | **0.881** [0.855, 0.905] | 0.484 |

- The method was chosen on 14 other speakers, and the plan was written before anything was fitted.
- On the five acted voices the version fixed before the test scored 0.955. The live app leaves out one step, a choice made after seeing the
  results. It scores 0.964, flags 6% of neutral lines instead of 15%, and finds 71% of built-in mismatches instead of 84%.
- Stored in 4 bits for the browser, the voice model takes 113 MiB and scores 0.961 against 0.964 at full precision.

## Outside tests

The gain above comes from acted and synthetic voices, so the shipped model was also run on two public datasets it had never met, with the plan written first and nothing tuned.

- **People's own ratings, TV and video.** The voice score ranks rater-labelled mismatches above matches with AUROC 0.624. That beats chance, loudness and length. It does not beat the previous version: the
  difference is +0.010, 95% CI [−0.028, 0.039].
- **Acted voices, against ten published audio models.** The model finds 72.5% of neutral voices, 45.6% of unhappy ones and 32.5% of happy ones. It says "neutral" too often, and misses most angry voices.
  Of the ten, 5 are clearly better and the rest are too close to call. The model is 113 MiB and runs in a browser tab.

So the fix removed a real flaw, and the tone feature is still not good enough to trust on its own. Tables: [docs/BENCHMARKS.md](docs/BENCHMARKS.md#1-outside-tests-of-the-shipped-voice-model).

## Words model

RoBERTa-base with mean pooling, trained on 8,062 EmoBank sentences, with the epoch chosen on 999 others. The baseline is ridge regression on word and character counts, tuned on the same
sentences.

| Agreement with people's ratings (CCC) | Baseline | RoBERTa | Gain [95% CI] |
| --- | --- | --- | --- |
| Negative to positive | 0.49 | **0.82** | +0.33 [0.28, 0.38] |
| Calm to excited | 0.32 | 0.56 | +0.24 [0.18, 0.30] |
| Controlled to in control | 0.19 | 0.52 | +0.34 [0.27, 0.41] |

## The coach

With a Gemini key, a person can ask about a review. The app sends the transcript with its labels and the three closest of 56 short research notes, found by a small model in the browser.

- The coach may cite only the notes it was given. The app removes any other citation and links the papers under the reply.
- On 32 unseen questions from Stack Exchange, a useful note is in the top three for 75%, against 53% for keyword search. A language model decided which notes
  are useful and no person has checked it, so this shows agreement with that model.
- The key stays in the browser. It is sent with each request and never stored on a server.

## Speed

Measured in headless Chromium on 4 cores of an Intel Xeon Gold 6148, one run each. Laptops and phones have not been measured.

| Recording | Total | Transcript | Voice model | Peak memory |
| --- | --- | --- | --- | --- |
| 29 s | 30 s | 12 s | 11 s | 1.8 GB |
| 60 s | 47 s | 22 s | 17 s | 1.9 GB |
| 120 s | 79 s | 39 s | 32 s | 1.9 GB |

## Engineering

| Measure | Value |
| --- | --- |
| Lines of code | 5,128 React and CSS, 5,717 browser inference, 621 Worker, 3,382 Python server, 5,117 training and export |
| Automated tests | 84 Python, 83 JavaScript, plus end-to-end browser tests |
| CI | Tests, production build with warnings as errors, cross-origin isolation in a real browser, study and sharing flows against a local Worker, Docker build, number check |
| Model files | Checked against SHA-256 hashes before use |
| Studies built in | A blind listening study and a randomized test of the coach, with sample sizes and analysis fixed in advance. No results yet |

## Run it

The browser app, with Node 22:

```bash
cd frontend && npm ci && REACT_APP_API_URL=/api npm run build && node local.cjs    # http://127.0.0.1:8798
```

The sample review works at once. Analyzing a recording also needs the model files: see [docs/STUDIO.md](docs/STUDIO.md).

The optional Python server, which runs version 2 of the method:

```bash
docker build -t speechably . && docker run -p 7860:7860 -e SECRET_KEY=dev speechably    # http://localhost:7860
```

| Server setting | Default | Purpose |
| --- | --- | --- |
| `TEXT_AFFECT_MODEL` | unset | Words model: a Hub repository or folder from `training/finetune_text_vad.py` |
| `WHISPER_MODEL` | `base.en` | Local transcription when no Gemini key is given |
| `ACOUSTIC_MODEL_REVISION` | pinned | The voice model loads custom code, so its commit is pinned |
| `FUSION_CONFIG_PATH` | `backend/fusion_config.json` | Fitted parameters |

| Server endpoint | Purpose |
| --- | --- |
| `POST /api/upload` | Start an analysis |
| `GET /api/jobs/<id>` | Progress and result |
| `GET /api/analysis/<id>` | A saved analysis |
| `POST /api/chat` | Ask the coach (needs a key) |
| `GET /api/healthcheck` | Health check |

Tests: `python -m pytest -q backend/tests training/external`, then in `frontend/`, `npm test -- --watchAll=false` and `npm run test:edge`. Deployment: [docs/STUDIO.md](docs/STUDIO.md).

## Reproduce the results

```bash
pip install -r training/requirements-train.txt
# words model and its baseline
python training/finetune_text_vad.py --emobank data/emobank.csv --out runs/text-vad
python training/text_baseline.py --help
# voice against words: the method comparison
python training/distill/crema_asis_features.py --help
python training/distill/compare_heads.py --features features --out reports/voice_head.json
# the shipped voice model: features, fit, export
python training/distill/fit_tone.py --help
python training/distill/export_tone.py --help
# outside tests
python training/external/score.py --help
python training/external/report.py --help
python scripts/make_readme.py
```

The datasets are not included. Each script says which files it needs. To measure on your own recordings: [training/FINETUNING.md](training/FINETUNING.md).

## Repository layout

| Path | Contents |
| --- | --- |
| `frontend/src/studio/` | The app: review, practice, library, coach |
| `frontend/public/` | Browser inference: audio, scoring, workers |
| `frontend/edge/` | Cloudflare Worker: accounts, study, sharing |
| `backend/` | Optional Python server and its tests |
| `training/` | Training, distillation, baselines and tests of the models |
| `browser_export/` | Export and compression for the browser |
| `reports/` | Measured results as JSON |
| `docs/` | Benchmarks, study plans, setup, number ledger |

## Limitations

- **Tone on real talks is unproven.** The voice result comes from acted and synthetic speech, and everyday video showed no benefit.
- **The cutoffs behind the labels are a design choice.** They were set on acted and synthetic voices to meet targets nobody has measured. How many flags are right in real talks is unknown.
- It hears unhappy, neutral or happy. It does not detect sarcasm, boredom or nerves.
- Neutral lines from two of the six acted voices were flagged far more often than the rest, so results will vary by speaker.
- Transcripts come from a small Whisper model and can contain errors. English only.

## Data sources and terms

- **Training:** EmoBank (Buechel & Hahn 2017), CC BY-SA 4.0. CREMA-D (Cao et al. 2014), ODbL. CREMA-ASIS (Chen et al. 2026), ODbL. LibriSpeech, CC BY 4.0.
- **Cutoffs and testing, never training:** Expresso (Nguyen et al. 2023), CC BY-NC 4.0. **Testing only:** EmoV-DB, CMU-MOSEI, MUStARD, CH-SIMS v2.0 (Liu et al. 2022) and VocalAffectBench (Debaupte et al. 2026). None of this audio is redistributed.
- **Study clips:** AMI Meeting Corpus, CC BY 4.0.
- **Voice model:** distilled from the Odyssey 2024 challenge baseline (Goncalves et al. 2024), MIT.
- **Privacy:** recordings stay on the device unless the person chooses to share a line. On the optional server, uploads are deleted after analysis.
- Training and evaluation ran on UCSB's Pod cluster, administered by the Center for Scientific Computing at UCSB (CNSI and MRL, an NSF MRSEC, DMR-2308708) and
  purchased through NSF CNS-1725797.

MIT licence. The April 2025 hackathon app is tagged `v1-hackathon`.
