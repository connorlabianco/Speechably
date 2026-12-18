# Speechably

**A speaking coach that checks whether your tone matches your words.**

Upload a recording of yourself speaking. Speechably transcribes it and scores **how your voice sounds**
(an audio-only model) and **what your words say** (a text-only model) separately. Then it flags the
moments where the two disagree: "you said you're thrilled, but you sounded flat". Listeners believe
the voice, so those are the moments worth fixing.

- **Live demo:** _Hugging Face Space link goes here after deploy_ · works without an API key
- **v1** (April 2025 hackathon) is tagged [`v1-hackathon`](../../tree/v1-hackathon). What changed is [below](#what-changed-from-v1).

## Results (held-out speakers, 95% CIs from a speaker bootstrap)

| What | Data | Metric | Result |
|---|---|---|---|
| Voice-vs-words contradiction detection (v2) | CREMA-D voice × EmoBank text, 64 unseen speakers, 6,340 pairs | AUROC | **0.926** [0.915, 0.937] |
| Same task, v1 method (as shipped) | same pairs | AUROC | 0.640 [0.624, 0.654] |
| Improvement v2 − v1 (paired, same speakers) | | ΔAUROC | **+0.287** [0.269, 0.305] |
| Voice channel: high vs low arousal | CREMA-D, audio-only crowd labels, 64 unseen speakers | AUROC | 0.876 [0.863, 0.889] |
| Voice channel: positive vs negative valence | same | AUROC | 0.860 [0.835, 0.881] |
| Voice channel: dominant vs submissive | same | AUROC | 0.863 [0.838, 0.887] |
| Words channel (RoBERTa fine-tuned here) | EmoBank official test split, 1,000 sentences | CCC V / A / D | **0.82 / 0.56 / 0.52** |
| Real TV sarcasm, zero-shot (nothing tuned on it) | MUStARD, 690 utterances | AUROC | 0.665 [0.600, 0.706] with the residual score; the polarity score is at chance (0.50). [Why](docs/BENCHMARKS.md#4-real-sarcasm-zero-shot-mustard) |

All numbers come from scripts in [`training/`](training/) and were run on UCSB's Pod cluster (V100).
Every threshold and fitted parameter comes from a separate calibration split (30% of speakers,
EmoBank dev). The test split was scored once and never used to choose anything. How the
contradiction benchmark is built, and what it does and does not show, is in
[docs/BENCHMARKS.md](docs/BENCHMARKS.md). In short: it pairs real emotional audio with real emotional
text, so the right answer is known by construction. It is not a natural-sarcasm benchmark, and the
MUStARD row shows how much harder that is.

**Retired numbers.** v1's "97% accuracy" was the old model's own score on acted, studio speech
(SAVEE/RAVDESS/TESS), not a measurement on natural speech, so it does not appear here.

## How it works

```
upload ─► ffmpeg 16 kHz ─► energy VAD ─► transcript (Whisper locally, or Gemini with your key)
                                              │
                 utterances = sentences, boundaries snapped to real pauses
                     ┌────────────────────────┴────────────────────────┐
          VOICE (audio only)                                  WORDS (text only)
          WavLM, MSP-Podcast → valence/arousal/dominance      RoBERTa fine-tuned on EmoBank
          + prosody: pitch range, energy, SNR, pauses         (or Gemini) → valence/arousal/dominance
                     └────────────────────────┬────────────────────────┘
                     FUSION (backend/services/fusion.py)
       P(contradiction) = p_v(1 − p_w) + (1 − p_v)·p_w  →  reliability gate  →  conflict type
                                              │
             timeline + coaching (rule-based locally, or Gemini with your key)
```

**Why two separate channels?** Audio-language models lean on the literal words and miss tone when
the two conflict. One model hearing both would hide the very mismatches the app is built to find.
So the voice model never sees the transcript, and the text model never hears the audio.

**How disagreement is measured (v2).** Each channel gets a *calibrated* probability that it is
positive (logistic regressions fitted on the calibration split). The probability that they disagree
is the chance that exactly one of them is positive. Two ideas carry most of the gain:

1. *The channels are different raters on different scales.* The voice model rarely outputs extreme
   valence, and the text model uses a wider range. v1 compared raw 0–1 scores, so a constant offset
   between raters looked like disagreement. Calibrating each channel to its own decision boundary
   removes that offset. This is where most of the gain over v1 comes from.
2. *The probability is fitted, not hand-set.* v1 turned a distance into a "probability" with a
   Gaussian mixture whose parameters were guesses. v2's output is a calibrated probability with an
   expected calibration error that is reported, and the decision threshold comes from the
   calibration split (Youden's J).

A reliability gate (short, quiet, clipped or mostly silent audio) shrinks the probability toward
"can't tell" and marks it *uncertain* rather than calling a conflict. Lexically neutral sentences
("the next slide shows Q3 revenue") are handled separately: an expressive voice there *adds*
information rather than contradicting anything (status `voice_adds`). The one exception is a tense
voice on calm content, the classic sign of nerves (`tense_delivery`). Signed residuals of the voice
against what the words predict decide the conflict type: `possible_sarcasm`, `flat_delivery`,
`sounds_unsure`, `tense_delivery` or `upbeat_on_serious`.

**Where it breaks.** On real sitcom sarcasm, the polarity score is at chance. Sarcastic lines there
sound *more* upbeat, not less: exaggerated enthusiasm rather than a sour tone. A second,
non-directional score ("how unusual is this voice for these words") does better (AUROC 0.665), and a
sarcasm-specific head is the next step. See [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

Benchmarks, limitations and references: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## What changed from v1

| | v1 (hackathon, April 2025) | v2 |
|---|---|---|
| Segmentation | Fixed 4–7 s chunks; a sort bug put segment 10 before segment 2 | Sentences snapped to real pauses; long ones windowed |
| Voice model | wav2vec2 fine-tuned on ~30 actors (acted speech), 7 categories | WavLM trained on MSP-Podcast (natural speech), valence/arousal/dominance, pinned revision |
| Words | One Gemini prompt saw labels and text together | Separate text-only rater: a local RoBERTa (EmoBank CCC 0.82 valence) or Gemini |
| Disagreement | Hand-set distance mixture, never validated | Calibrated P(contradiction), reliability gate, typed conflicts; AUROC 0.64 → 0.93 on held-out speakers |
| Keys | Hard-coded Deepgram key in the frontend | Bring your own Gemini key, sent per request and never stored. **Works with no key at all** (local Whisper + local text model + rule-based coaching) |
| Evaluation | A model-card number | Speaker-independent benchmarks with bootstrap CIs, per-speaker spread, ablations and an out-of-domain check |
| Engineering | Single-process Flask, synchronous uploads, committed SQLite DB | Background jobs with progress, guest accounts, rate limits, Docker image for Hugging Face Spaces, GitHub Actions CI (tests, frontend build, Docker build) |

## Run it

```bash
# Docker (what the Space runs)
docker build -t speechably . && docker run -p 7860:7860 -e SECRET_KEY=dev speechably

# or locally
cd backend && python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements.txt
SECRET_KEY=dev python app.py                       # http://localhost:5000
cd ../frontend && npm ci && npm start              # http://localhost:3000

# tests (torch, Whisper and Gemini are faked; needs ffmpeg)
cd backend && python -m pytest -q tests
```

Key settings ([`backend/.env.example`](backend/.env.example)):

| Variable | Default | Purpose |
|---|---|---|
| `TEXT_AFFECT_MODEL` | unset | Local words rater (Hub id or folder from `training/finetune_text_vad.py`). Unset → Gemini |
| `WHISPER_MODEL` | `base.en` | Local transcription when no Gemini key is given |
| `ACOUSTIC_MODEL_REVISION` | pinned in Dockerfile | The voice model uses `trust_remote_code`, so its commit is pinned |
| `FUSION_CONFIG_PATH` | `backend/fusion_config.json` | Fitted fusion parameters from `training/bench_incongruence.py` |
| `GEMINI_MODELS` | `gemini-3.6-flash,gemini-3-flash-preview,gemini-2.5-flash` | Tried in order |
| `KEYLESS_MODE` | `1` | Allow analysis without a key |

Deploying to a Hugging Face Space: `scripts/deploy_space.sh <user>/<space>` (see the script header).

## Reproduce the benchmarks

```bash
pip install -r training/requirements-train.txt
python training/cremad.py download --root data/cremad && python training/cremad.py manifest --root data/cremad --out data/cremad/manifest.csv
ACOUSTIC_DEVICE=cuda python training/cremad.py predict --manifest data/cremad/manifest.csv --out eval/cremad_voice_preds.csv
python training/finetune_text_vad.py --emobank data/emobank.csv --out runs/text-vad
python training/eval_voice_cremad.py --preds eval/cremad_voice_preds.csv --out eval/voice
python training/bench_incongruence.py --voice eval/cremad_voice_preds.csv \
    --text_dev runs/text-vad/dev_predictions.csv --text_test runs/text-vad/test_predictions.csv --out eval/incongruence
```

Your own recordings: [`training/FINETUNING.md`](training/FINETUNING.md) covers building a rated test set and refitting.

## Privacy

Uploaded media is deleted as soon as analysis finishes; only the transcript and scores are kept. A
Gemini key travels per request in an `X-Gemini-Key` header and is never logged or stored. Keyless
mode sends nothing to third parties.

## License

MIT. The voice model (3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes) is MIT. CREMA-D is
ODbL/DbCL, EmoBank is CC BY-SA 4.0 and MUStARD is MIT. Check a dataset's licence before publishing
weights trained on it.
