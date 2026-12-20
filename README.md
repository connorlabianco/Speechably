# Speechably

A speaking coach that checks whether your tone matches your words. Upload a recording of yourself
speaking. Speechably transcribes it, scores how your **voice** sounds with an audio-only model and
what your **words** say with a text-only model, and flags the moments where the two disagree:
"you said you're thrilled, but you sounded flat". Listeners believe the voice, so those are the
moments worth fixing. It runs without an API key; adding your own Gemini key unlocks richer
coaching and a coach you can chat with.

**Try it: [speechably.connoralabianco.workers.dev](https://speechably.connoralabianco.workers.dev).** No account needed. The whole analysis runs in your browser, so the recording never leaves your device; the first visit downloads about 0.45 GB of models (0.3 GB with the fast voice model), which the browser then keeps. See [APP.md](APP.md) for setup, testing and deployment.

The benchmark figures below come from the Python pipeline. The in-browser version was measured against it on held-out data: see [Browser app](#browser-app).

## Results

| Component | Measured result |
| --- | --- |
| Tone-vs-words contradiction detection | AUROC **0.926** vs 0.640 for v1, a gain of **+0.287** (95% CI [+0.269, +0.305]), on 6,340 voice-text pairs from 64 held-out speakers |
| Contradiction detection inside the app | Precision **0.909**, recall 0.561: weak cases are held back as "uncertain" instead of flagged |
| Voice channel (WavLM) | AUROC 0.876 arousal, 0.860 valence, 0.863 dominance against what listeners heard from the audio alone, 64 held-out speakers |
| Words channel (RoBERTa, fine-tuned here) | CCC **0.82** valence, 0.56 arousal, 0.52 dominance on the EmoBank test split (1,000 sentences) |
| Real TV sarcasm, zero-shot | AUROC 0.665 [0.600, 0.706] with the residual score; the shipped polarity score is at chance (0.500) on 690 MUStARD utterances. [Why](#real-sarcasm-mustard) |
| Speed | 19 s to analyse 60 s of speech on 2 CPU cores, the free Hugging Face tier |
| Service | 65 automated tests (52 Python, 13 JavaScript); Docker image; CI runs the tests, the frontend build, a headless-browser check and the Docker build |

Every number in this README comes from measured reports in `reports/` (the Browser app section from
`reports/browser_inference.json`). Every threshold and fitted parameter comes from a separate calibration split; the test
split was scored once.

## Architecture

```mermaid
flowchart LR
  U[Upload: video or audio] --> F[ffmpeg 16 kHz + voice activity]
  F --> T[Transcript: Whisper locally, or Gemini with your key]
  T --> S[Utterances snapped to real pauses]
  S --> V[Voice channel: WavLM valence, arousal, dominance + prosody]
  S --> W[Words channel: RoBERTa or Gemini, text only]
  V --> X[Fusion: calibrated P of contradiction, reliability gate, conflict type]
  W --> X
  X --> C[Coaching: rule-based, or Gemini with your key]
  X --> UI[React timeline, transcript and chat]
```

| Layer | Built with |
| --- | --- |
| Models | WavLM (MSP-Podcast) for the voice, RoBERTa fine-tuned on EmoBank for the words, faster-whisper for transcripts, Gemini optional |
| Fusion and evaluation | NumPy, scikit-learn logistic calibration, speaker-clustered bootstrap, pandas |
| Service | Flask, background jobs, SQLite, guest accounts, per-user rate limits |
| Frontend | React, Recharts, browser speech recognition and synthesis for voice chat |
| Operations | Docker (Hugging Face Spaces), GitHub Actions, Slurm on a V100 cluster for training and evaluation |

The two channels are kept apart on purpose. Audio-language models lean on the literal words and
miss tone when the two conflict, so one model hearing both would hide the very mismatches the app
looks for. The voice model never sees the transcript, and the text model never hears the audio.

## Tone-vs-words contradiction

**Method.** Each channel gets a calibrated probability that it is positive, from a logistic
regression fitted on held-out calibration data. The probability that they contradict each other is
the chance that exactly one of them is positive: p_v(1 - p_w) + (1 - p_v)p_w. Voice reliability
(short, quiet, clipped or mostly silent audio) shrinks it toward "can't tell". Signed residuals of
the voice against what the words predict decide the conflict type: possible sarcasm, flat delivery,
sounds unsure, tense delivery or upbeat on serious content. Lexically neutral sentences are handled
apart: an expressive voice there adds information rather than contradicting anything.

v1 compared raw scores from two raters on different scales, so a constant offset between them looked
like disagreement. Calibrating each channel to its own decision boundary removes that offset, and
that is where most of the gain comes from.

**Benchmark.** No public corpus of natural speech is labelled for tone-word contradiction. This one
pairs real emotional audio with real emotional text, so the answer is known by construction:
CREMA-D clips whose audio-only crowd vote is unanimous (happy vs anger, disgust, fear, sad) with
EmoBank sentences in the top or bottom 15% of rated valence. Label: the polarities differ. Each clip
gets two positive and two negative sentences (50% contradictions). Calibration: 27
CREMA-D speakers with EmoBank dev. Test: 64 other speakers, 1,585 clips,
305 EmoBank test sentences. It tests the fusion step, not natural sarcasm; the
next section does that.

| Method | Calibration AUROC | Test AUROC (95% CI) | Balanced accuracy* | Calibration error |
| --- | --- | --- | --- | --- |
| v1 as shipped: distance between scores + hand-set mixture | 0.610 | 0.640 [0.624, 0.654] | 0.587 | 0.319 |
| v1 + its own calibration script | 0.530 | 0.593 [0.571, 0.612] | 0.557 | 0.238 |
| Baseline: absolute valence gap | 0.601 | 0.637 [0.612, 0.658] | 0.598 | - |
| Residual: how unusual is this voice for these words | 0.618 | 0.630 [0.613, 0.644] | 0.610 | 0.055 |
| Residual, dimension weights learned | 0.648 | 0.659 [0.637, 0.679] | 0.629 | 0.026 |
| &nbsp;&nbsp;without rater-offset correction | 0.595 | 0.616 [0.591, 0.638] | 0.587 | - |
| &nbsp;&nbsp;without per-dimension noise scaling | 0.648 | 0.659 [0.638, 0.679] | 0.630 | - |
| **Polarity: P(the two channels' polarities differ) (shipped)** | 0.905 | 0.926 [0.915, 0.937] | 0.841 | 0.099 |

\*At the threshold chosen on the calibration split by Youden's J.

- Paired difference, shipped minus v1, same speakers: +0.287 [+0.269, +0.305].
- Per speaker, shipped: median AUROC 0.929, 10th percentile 0.857, worst 0.78.
- Per speaker, v1: median AUROC 0.644, 10th percentile 0.557, worst 0.48.
- The method that ships was chosen by calibration AUROC, before the test split was scored.
- Inside the app (`fuse_utterances` with `backend/fusion_config.json`): precision 0.909, recall 0.561, balanced accuracy 0.752.

## Voice channel

`3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes`, pinned to a commit, run through the app's own
inference code. Labels are CREMA-D's audio-only crowd votes: what listeners heard from the voice
without the face. CREMA-D has categories rather than continuous ratings, so each dimension is tested
on the contrast it must get right (4,769 clips, 64 held-out speakers).

| Dimension | Contrast | AUROC (95% CI) | Per-speaker median / 10th percentile |
| --- | --- | --- | --- |
| Arousal | anger, fear, happy vs sad, neutral | 0.876 [0.863, 0.889] | 0.873 / 0.796 |
| Valence | happy vs anger, disgust, fear, sad | 0.860 [0.835, 0.881] | 0.866 / 0.710 |
| Dominance | anger vs fear, sad | 0.863 [0.838, 0.887] | 0.879 / 0.734 |

Within an emotion, predicted arousal also tracks how intense listeners rated the clip (Spearman:
anger 0.68, fear 0.40, happy 0.27, disgust 0.18, sad 0.12). CREMA-D is acted speech, so these are an upper bound for a laptop microphone.

## Words channel

RoBERTa-base with mean pooling, trained here on EmoBank (loss: MSE + 1 - CCC; epoch chosen on dev).
Splits: 8,062 train, 999 dev, 1,000 test sentences.

| | Valence | Arousal | Dominance |
| --- | --- | --- | --- |
| Test CCC | **0.821** | 0.562 | 0.524 |
| Test Pearson r | 0.822 | 0.567 | 0.534 |

Valence is far easier from text than from audio, and arousal the other way round. That asymmetry is
why the app keeps both channels.

## Real sarcasm: MUStARD

690 sitcom utterances (345 sarcastic, 21 speakers). The shipped
configuration was applied unchanged; nothing was tuned on it.

| Score | AUROC (95% CI) | Big Bang Theory / Friends / Golden Girls |
| --- | --- | --- |
| Polarity (shipped) | 0.500 [0.455, 0.533] | 0.52 / 0.48 / 0.77 |
| Residual: unusual voice for these words | 0.665 [0.600, 0.706] | 0.57 / 0.72 / 0.85 |
| v1 as shipped | 0.641 [0.567, 0.704] | 0.54 / 0.68 / 0.95 |
| Words' valence alone | 0.533 [0.482, 0.610] | 0.61 / 0.50 / 0.63 |
| Voice's valence alone (lower = more negative) | 0.300 [0.255, 0.368] | 0.38 / 0.24 / 0.10 |

On sitcom sarcasm the polarity score is at chance, but the non-directional residual score is not.
The last row explains why: sarcastic lines here sound more positive, not less. TV sarcasm is
exaggerated enthusiasm, not a sour tone on happy words, which is a different contradiction from the
one the benchmark above measures. The app's "possible sarcasm" note is coaching wording for a
mismatch, not a sarcasm detector. A sarcasm-specific head that combines both scores with
exaggeration features, fitted with leave-one-show-out validation, is the next step.

## Speed

A 60-second recording analysed end to end in keyless mode on 2
CPU cores (median of 3 runs after the models were loaded; the first run, including model
loading, took 33 s).

| Stage | Seconds |
| --- | --- |
| Extract 16 kHz audio (ffmpeg) | 0.6 |
| Transcribe (Whisper base.en, int8) | 4.5 |
| Voice model (WavLM) and prosody | 13.6 |
| Words model (RoBERTa) | 0.3 |
| Fusion | <0.1 |
| Coaching text (rule-based) | <0.1 |
| **Total** | **19.0** |

## Browser app

The studio can run the whole analysis on the user's device: Whisper, the voice model (WavLM, 4-bit) and the
words model (RoBERTa, 8-bit) in ONNX Runtime Web, and the Python segmentation, prosody and fusion ported to
JavaScript. Measured on held-out data and in headless Chromium on 4 desktop cores
(`reports/browser_inference.json`, method in `docs/STUDIO.md`):

| Check | Result |
| --- | --- |
| Contradiction detection, 6,340 held-out pairs | AUROC 0.927, same as the full-precision models (0.926) |
| Agreement with the Python server, 60 recordings, same transcript | 99.1% of 325 utterance statuses (kappa 0.94); the same 6 contradictions flagged |
| Agreement with its own transcript | 93.5% of statuses; transcripts differ by 2.2% of words |
| Speed and memory, 2-minute recording | 105 s end to end, 2.05 GB peak; one thread instead of four makes the voice stage 3.2x slower |
| Distilled voice model (WavLM-base-plus, trained on one V100) | Held-out AUROC 0.927, precision 0.898 vs 0.910; offered in the app as the fast choice and picked automatically on devices with 4 GB of memory or 4 cores or fewer |
| Fast choice in the app, same 2-minute recording | 75.9 s instead of 111.9 s end to end, the same status on all 22 lines |

## Engineering

| Measure | Value |
| --- | --- |
| Python lines, tests excluded (backend / training) | 3,363 / 1,997 |
| JavaScript lines, tests excluded (frontend app and in-browser pipeline) | 6,509 |
| Automated tests | 52 Python, 13 JavaScript |
| CI | Tests, frontend build with warnings as errors, cross-origin isolation check in headless Chromium, Docker build |

## Run it

The demo needs no account and no API key. Analysis runs on open models in the container.

```bash
docker build -t speechably . && docker run -p 7860:7860 -e SECRET_KEY=dev speechably   # http://localhost:7860
```

Without Docker, use Python 3.11 and Node 20:

```bash
cd backend && pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements.txt
SECRET_KEY=dev python app.py                      # http://localhost:5000
cd ../frontend && npm ci && npm start             # http://localhost:3000
cd ../backend && python -m pytest -q tests        # tests fake the models; needs ffmpeg
```

**Bring your own key.** The key button in the header opens a dialog with a link to get a free
Gemini key. The key stays in the browser, for the tab or, if chosen, on that device, and travels
with each request in an `X-Gemini-Key` header. The server never stores or logs it. With a key,
Gemini transcribes and writes the coaching, and the coach chat and practice conversations unlock.

| Setting | Default | Purpose |
| --- | --- | --- |
| `TEXT_AFFECT_MODEL` | unset | Words model: a Hub repo or folder from `training/finetune_text_vad.py`. Unset: Gemini rates the words |
| `WHISPER_MODEL` | `base.en` | Local transcription when no key is given |
| `ACOUSTIC_MODEL_REVISION` | pinned | The voice model loads custom code, so its commit is pinned |
| `FUSION_CONFIG_PATH` | `backend/fusion_config.json` | Fitted fusion parameters |
| `GEMINI_MODELS` | `gemini-3.6-flash,gemini-3-flash-preview,gemini-2.5-flash` | Tried in order |

| Endpoint | Purpose |
| --- | --- |
| `POST /api/upload` | Start an analysis (background job) |
| `GET /api/jobs/<id>` | Progress and result |
| `GET /api/analysis/<id>` | A saved analysis; `/export-pdf` for a PDF |
| `POST /api/chat` | Coach chat about an analysis (needs a key) |
| `GET /api/capabilities` | Whether keyless mode and the local models are available |
| `GET /api/healthcheck` | Health check |

Deploy to a Hugging Face Space with `scripts/deploy_space.sh <user>/<space>`.

## Reproduce the results

```bash
pip install -r training/requirements-train.txt
python training/cremad.py download --root data/cremad
python training/cremad.py manifest --root data/cremad --out data/cremad/manifest.csv
ACOUSTIC_DEVICE=cuda python training/cremad.py predict --manifest data/cremad/manifest.csv --out eval/voice_preds.csv
python training/finetune_text_vad.py --emobank data/emobank.csv --out runs/text-vad
python training/eval_voice_cremad.py --preds eval/voice_preds.csv --out eval/voice
python training/bench_incongruence.py --voice eval/voice_preds.csv --text_dev runs/text-vad/dev_predictions.csv \
    --text_test runs/text-vad/test_predictions.csv --out eval/contradiction
python scripts/make_readme.py
```

To measure on your own recordings, see `training/FINETUNING.md`.

## Repository layout

| Path | Contents |
| --- | --- |
| `backend/services/` | Pipeline, voice and words models, fusion, transcription, Gemini client |
| `backend/api/`, `backend/app.py` | Flask API, jobs, accounts, rate limits |
| `backend/tests/` | Unit and end-to-end tests |
| `frontend/` | React app |
| `training/` | Data preparation, fine-tuning and evaluation scripts |
| `reports/` | Measured results as JSON |
| `scripts/` | README generator, speed benchmark, deploy scripts |

## Limitations

- The contradiction benchmark uses acted speech paired with written sentences. Natural speech on a
  laptop microphone has not been rated yet.
- The shipped fusion parameters were fitted for the local words model. With Gemini rating the words,
  refit them before trusting conflict flags.
- Voice calibration is population-level, so a naturally very low or very high voice can bias arousal
  and dominance.
- Transcript timestamps are snapped to pauses, but a word near a boundary can land in the
  neighbouring utterance.

## Data sources and terms

- **CREMA-D** (Cao et al. 2014), ODbL / DbCL. **EmoBank** (Buechel & Hahn 2017), CC BY-SA 4.0.
  **MUStARD** (Castro et al. 2019), MIT; the clips come from TV shows and are not redistributed.
- **Voice model:** Odyssey 2024 challenge baseline (Goncalves et al. 2024), MIT.
- Uploaded media is deleted after analysis; only the transcript and scores are stored.

MIT licence. v1, the April 2025 hackathon version, is tagged `v1-hackathon`.
