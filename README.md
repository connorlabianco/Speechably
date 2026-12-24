# Speechably

A speaking coach that checks whether your tone matches your words. Upload a recording of yourself
speaking. Speechably transcribes it, scores how your **voice** sounds with an audio-only model and
what your **words** say with a text-only model, and flags the moments where the two disagree:
"you said you're thrilled, but you sounded annoyed". Those are the moments worth another take. It runs without an API key; adding your own Gemini key unlocks richer
coaching and a coach you can chat with.

**Try it: [speechably.clabianco.fyi](https://speechably.clabianco.fyi).** No account needed. The whole analysis runs in your browser and your recording stays on your device, unless you choose to share lines you rate ([Privacy](https://speechably.clabianco.fyi/privacy)). The first analysis downloads about 0.3 GB of models, which the browser then keeps. See [APP.md](APP.md) for setup, testing and deployment.

## Results

| Component | Measured result |
| --- | --- |
| Mismatch between tone and words, five human voices never used in development (acted speech) | AUROC **0.96** against 0.68 and 0.80 for the previous version's fast and accurate models; +0.29 on the fast one (95% CI [0.21, 0.38]) |
| False flags on neutral speech, six unseen voices | **6%**, down from 45% (fast) and 29% (accurate) |
| Same check on the compressed browser model | AUROC **0.961**, within the 0.01 allowed in advance; it flags 68% of mismatches instead of 71%, and 7 to 8% of acted lines get a different label |
| Everyday speech | **No benefit shown yet.** On 2,446 spontaneous clips the voice added 0.2 points of explained variation beyond the words (95% CI [-0.1, 0.6]). A [listening study](docs/STUDY.md) is built to test this with people |
| Words channel (RoBERTa, fine-tuned here) | CCC **0.82** valence, 0.56 arousal, 0.52 dominance on the EmoBank test split (1,000 sentences) |
| Speed in the browser, 2-minute recording, 4 desktop cores | 79 s and 1.9 GB of memory at peak |
| Coach's research search, 32 unseen real questions with a useful note | A useful note in the top three for **75%** (95% CI [59%, 88%]), against 53% for keyword search |
| Tests | 79 Python and 76 JavaScript, plus browser tests of the review, the coach, the A/B tests and voice sharing |

An earlier version of this page reported 0.93. That benchmark paired voices with sentences from another dataset, and its
voices spoke only 12 neutral sentences, so it could not show that the voice score was partly reading the words. On speech
where tone and words vary separately, the same version scored 0.57 to 0.58. See [what changed](#tone-against-words).

Thresholds and fitted parameters come from speakers who are not in the test sets. The final test was scored once. Numbers for
the current model are in `reports/tone_model.json`.

## Architecture

```mermaid
flowchart LR
  U[Upload: video or audio] --> F[ffmpeg 16 kHz + voice activity]
  F --> T[Transcript: Whisper locally, or Gemini with your key]
  T --> S[Utterances snapped to real pauses]
  S --> V[Voice channel: distilled WavLM, unhappy / neutral / happy]
  S --> W[Words channel: RoBERTa, text only]
  V --> X[Compare: match, mismatch, neutral voice or can't tell]
  W --> X
  X --> C[Coaching: rule-based, or Gemini with your key]
  N[56 research notes and, if chosen, past talks] --> R[Search in the browser: MiniLM] --> C
  X --> UI[React timeline, transcript and chat]
```

| Layer | Built with |
| --- | --- |
| Models | WavLM (MSP-Podcast) for the voice, RoBERTa fine-tuned on EmoBank for the words, faster-whisper for transcripts, Gemini optional |
| Evaluation | NumPy, PyTorch, scikit-learn, speaker-clustered bootstrap, pandas |
| Service | Flask, background jobs, SQLite, guest accounts, per-user rate limits |
| Frontend | React, Recharts, browser speech recognition and synthesis for voice chat |
| Edge | Cloudflare Workers, D1 for reviews and the study, R2 for shared clips |
| Operations | Docker (Hugging Face Spaces), GitHub Actions, Slurm on a V100 cluster for training and evaluation |

The two channels are kept apart on purpose. Audio-language models lean on the literal words and
miss tone when the two conflict, so one model hearing both would hide the very mismatches the app
looks for. The voice model never sees the transcript, and the text model never hears the audio.

## The coach

With a Gemini key you can ask about a review. The app sends the whole transcript with its labels, plus the three closest of
56 short research notes on pace, pauses, nerves, slides, gestures and similar topics. The notes are found by a small model
that runs in the browser (23 MB, or keyword search until it has loaded). If you choose, it also searches your earlier talks.

- The coach may cite only the sources it was given. The app removes any other citation number and links the cited papers
  under the reply. This stops invented references. It does not prove that a cited paper supports the sentence.
- Each note states one finding from a paper's abstract, with a link. The practical tips are ours, and the coach is told to give
  them no citation.
- When no note fits, the coach should cite nothing. It did so for 21 of 32 test questions, up from 0 of 20 in the first version.
- The search was tested on real questions from Stack Exchange that were labelled before any search was run. Whether the notes
  make Gemini's answers better is being tested two ways: blind rating on fixed questions, and a randomized A/B test with a plan
  written in advance ([plan](docs/COACH_TEST.md)). Neither has results yet. Details: [Benchmarks, section 7](docs/BENCHMARKS.md#7-the-coachs-research-search).

## Tone against words

**Method.** The voice model is WavLM-base-plus, distilled from a larger speech emotion model. A small network reads the
average of its middle layers and gives the chance that a line sounds unhappy, neutral or happy. A logistic model does the
same for the words. The score is how far the two point in opposite directions, from -1 to 1. Each line gets one of four
outcomes: match, mismatch, neutral voice or can't tell. Mismatches are marked strong or possible, and the three strongest
show first.

**What changed and why.** The first row is one synthetic test. The next three are averages over four development tests, which
move by about 0.01 when the model is refitted on other speakers.

| Change | Reason | Effect on the fast model |
| --- | --- | --- |
| A classifier on the voice model's inner features, trained and tested on speech where tone and words vary separately (CREMA-ASIS) | The final voice score partly read the words, and the old benchmark hid it | 0.57 to 0.88 on 14 synthetic speakers left out of the fitting |
| Neutral as its own class | The model had never been given a neutral voice | +0.026 |
| Middle layers instead of the last | The last layer favors words over tone | +0.019 |
| A small network, with vocoded copies of the training clips | Tone cues are not purely linear | +0.025 |
| 30 audiobook readers as neutral examples | Neutral false flags jumped from 10% on synthetic voices to 37% on real ones | 37% to 11% on two development voices, at a cost: mismatches caught fell from 77% to 50% |

Tried and dropped: softening acted speech, contrastive learning, erasing word sentiment, per-speaker baselines, and adding
the original CREMA-D recordings.

**Final test**, scored once: two Expresso speakers and three EmoV-DB speakers, 651 mismatches and 719 matches.
The version fixed before this test scored 0.955 (95% CI [0.923, 0.982]). The "Now" column is a variant chosen after seeing the results.

| | Previous, fast | Previous, accurate | Now |
| --- | --- | --- | --- |
| Ranks a mismatch above a match (AUROC, 0.5 is guessing) | 0.68 | 0.80 | **0.96** |
| Mismatches flagged | 46% | 30% | **71%** |
| Neutral lines wrongly flagged (six voices) | 45% | 29% | **6%** |
| Matching lines wrongly flagged | 18% | 3% | **3%** |
| Neutral lines wrongly flagged, 80 audiobook readers | 44% | 39% | **1%** |
| Flags that are right, assuming 10 of 100 lines are mismatches | 10% | 10% | **55%** |
| Right among the three strongest flags, same assumption | 33% | not measured | **78%** |

- The choice to leave out a per-user adjustment was made after seeing these results. With it, AUROC is 0.955, more
  mismatches are caught (84%) and more neutral lines are flagged (15%).
- The last two rows, and the 93% (95% CI [68, 100]) of strong flags that were right, assume 10 mismatches in 100 lines. How common they
  are in real talks has not been measured. With 3 in 100, the three strongest flags are right 59% of the time, not 78%.
- Strong flags cover only 1 in 10 mismatches.
- The cutoffs were set on synthetic and acted voices to meet targets that were chosen, not measured: 10% of neutral voices flagged,
  and 80% of strong flags right. They have not been checked on real talks.
- Contamination was checked. Audiobook readers who had helped train the encoder were replaced by 80 others, and exposing
  the encoder to the test clips on purpose did not raise the score. That check used the adjusted version (-0.015, 95% CI
  [-0.041, 0.004]); without the adjustment the scores were 0.943 after the test clips and 0.952 after unrelated speech.
- The encoder had heard 4 of the 14 synthetic test speakers during distillation. It showed no advantage on them (-0.011, 95%
  CI [-0.031, 0.004]).

**Earlier benchmark.** Version 2 (December 2026) used calibrated polarity probabilities and scored 0.926 on
CREMA-D voices paired with EmoBank text, against 0.640 for the distance method it replaced (after Jing and Laban 2026, with
hand-set values). The April 2025 hackathon app did not compare voice and words. The full comparison and its flaw are in
[docs/BENCHMARKS.md](docs/BENCHMARKS.md). The optional Python server still runs version 2.

## Voice scores on the server

The Python server uses the larger model the browser version was distilled from
(`3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes`, pinned to a commit). Against what listeners heard from the audio alone
(CREMA-D, 4,769 clips, 64 held-out speakers): AUROC 0.876 for arousal, 0.860 for valence, 0.863 for dominance. Details in
[docs/BENCHMARKS.md](docs/BENCHMARKS.md).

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
version 2 configuration was applied unchanged; nothing was tuned on it. The current model has not been tested on it.

| Score | AUROC (95% CI) | Big Bang Theory / Friends / Golden Girls |
| --- | --- | --- |
| Polarity (version 2) | 0.500 [0.455, 0.533] | 0.52 / 0.48 / 0.77 |
| Residual: unusual voice for these words | 0.665 [0.600, 0.706] | 0.57 / 0.72 / 0.85 |
| Distance method, hand-set values | 0.641 [0.567, 0.704] | 0.54 / 0.68 / 0.95 |
| Words' valence alone | 0.533 [0.482, 0.610] | 0.61 / 0.50 / 0.63 |
| Voice's valence alone (lower = more negative) | 0.300 [0.255, 0.368] | 0.38 / 0.24 / 0.10 |

On sitcom sarcasm the polarity score is at chance, but the non-directional residual score is not.
The last row explains why: sarcastic lines here sound more positive, not less. TV sarcasm is
exaggerated enthusiasm, not a sour tone on happy words, which is a different contradiction from the
one the benchmark above measures. The app's "possible sarcasm" note is coaching wording for a
mismatch, not a sarcasm detector. A sarcasm-specific head that combines both scores with
exaggeration features, fitted with leave-one-show-out validation, is the next step.

## Speed on the server

Version 2 on the free Hugging Face tier (2 CPU cores), median of 3 runs: 19.0 s for a 60-second recording, of which 13.6 s
is the voice model and 4.5 s the transcript.

## Browser app

Whisper, the voice model (4-bit) and the words model (8-bit) run in ONNX Runtime Web, with the Python segmentation and
prosody ported to JavaScript (`docs/STUDIO.md`).

| Check | Result |
| --- | --- |
| Compressed models against full precision, five unseen voices | AUROC 0.961 against 0.964. Mismatches flagged 68% against 71%, neutral lines 7.8% against 7.7% |
| Label changes from compression | 0.6% of audiobook lines, 7 to 8% of acted lines |
| Known clips in a real browser | 15 of 16 synthetic lines got the expected label, the other "can't tell" |
| Time for a 2-minute recording, 4 desktop cores | 79 s. The previous version took 62 to 76 s with its fast model and 105 to 112 s with its accurate one, in two sessions each |
| Time for 29 s and 60 s recordings | 30 s and 47 s |
| Peak memory | 1.9 GB |
| 983 lines with emotional words from real meetings, no ratings | Flags 7% of them; the previous version flagged 46%. Which flags are right is what the study asks |
| Phones and natural laptop recordings | Not measured |

## Listening study and A/B test

The offline tests cannot say whether flags match what people hear in everyday speech. `docs/STUDY.md` describes a study
built into the app, starting with a pilot:

- **Blind comparison:** listeners rate a line the model picked and a matched random line from real meetings.
- **Within-talk comparison:** people rate four of their own lines before seeing any label.
- **A/B test:** half of new visitors get a listening tutorial, half get the sample review.
- **Guards:** server-side randomisation, an optional A/A check, a fixed sample size, and an analysis script that hides results until
  it is reached. In simulation its false alarm rate is close to 5%.

Voice sharing is a separate choice: nothing is uploaded unless the person says yes. No results yet.

## Engineering

| Measure | Value |
| --- | --- |
| Automated tests | 79 Python and 76 JavaScript |
| CI | Tests, frontend build with warnings as errors, cross-origin isolation check, the study and sharing flow against a local Worker, Docker build |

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
# version 2 benchmark
python training/bench_incongruence.py --voice eval/voice_preds.csv --text_dev runs/text-vad/dev_predictions.csv \
    --text_test runs/text-vad/test_predictions.csv --out eval/contradiction
```

The current model: `training/distill/fit_tone.py` (features, then fit), `export_tone.py`, and
`browser_export/build_browser_pack.py`. The fit script documents its training table.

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
| `scripts/` | Study clips and report, deploy scripts |

## Limitations

- Tested on acted speech. No benefit has been shown on everyday speech, and no human graders have rated the flags.
- It hears happy against unhappy. A flat voice on excited words is labeled "neutral voice" with a tip, not flagged. It does
  not detect sarcasm, boredom or nerves.
- About half of possible flags are wrong when mismatches are rare, so treat them as lines to replay.
- Two of the five test voices cause most of the false flags. Results will vary by speaker.
- The server option runs version 2, with its own thresholds fitted for the local words model.
- Transcript timestamps are snapped to pauses, but a word near a boundary can land in the
  neighbouring utterance.

## Data sources and terms

- **CREMA-D** (Cao et al. 2014), ODbL / DbCL. **CREMA-ASIS** (Chen et al. 2026), synthetic speech built on CREMA-D.
  **EmoBank** (Buechel & Hahn 2017), CC BY-SA 4.0. **LibriSpeech**, CC BY 4.0. **AMI Meeting Corpus**, CC BY 4.0 (study clips).
- Choosing cutoffs and testing, never training: **Expresso** (Nguyen et al. 2023), CC BY-NC 4.0. Testing only: **EmoV-DB**
  (Adigwe et al. 2018). Neither is redistributed.
- **MUStARD** (Castro et al. 2019), MIT; the clips come from TV shows and are not redistributed.
- **Voice model:** Odyssey 2024 challenge baseline (Goncalves et al. 2024), MIT.
- On the server option, uploaded media is deleted after analysis; only the transcript and scores are stored.
- Training and evaluation ran on UCSB's Pod cluster.

MIT licence. The April 2025 hackathon app is tagged `v1-hackathon`.
