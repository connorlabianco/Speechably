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
| Words model: RoBERTa fine-tuned here | {{words_model/sentences/test|int}} real written sentences from EmoBank, rated by people | Agreement on positive against negative (CCC) **{{words_model/test_ccc/valence/fine_tuned|.2f}}**, against {{words_model/test_ccc/valence/baseline|.2f}} for a word-count baseline. Gain {{words_model/test_ccc/valence/gain|+.2f}}, 95% CI {{words_model/test_ccc/valence/gain_ci95|.2f}} |
| Voice against words | Acted speech, five voices kept out of development, {{tone_model/final_test/mismatches}} built-in mismatches and {{tone_model/final_test/matches}} matches. Voice: the style the actor was told to use. Words: another published model | AUROC **{{tone_model/final_test/fixed_in_advance/auroc|.3f}}** {{tone_model/final_test/fixed_in_advance/ci95|.3f}}, against {{tone_model/final_test/version_2_fast/auroc|.3f}} for the previous version. Gain {{tone_model/final_test/fixed_in_advance/gain_over_version_2|+.3f}}, 95% CI {{tone_model/final_test/fixed_in_advance/gain_ci95|.3f}} |
| Does the voice score read the words? | {{voice_head/test/clips|int}} synthetic clips, {{voice_head/test/speakers}} speakers never fitted. The style and sentence each clip was made with | Before: yes, it told positive from negative sentences with AUROC {{voice_head/test_results/Version 2, as shipped/reads_the_words_auroc|.3f}}. After: {{voice_head/shipped_choice/reads_the_words_auroc|.3f}}, where 0.5 is chance |
| **Outside test:** voice against words on TV and video | {{external/rated_voices/clips_in_main_measure|int}} Mandarin clips from {{external/rated_voices/videos|int}} videos, such as films, series, interviews and vlogs (CH-SIMS v2). People rated the voice and the words apart | AUROC **{{external/rated_voices/main_auroc/auroc|.3f}}**, 95% CI {{external/rated_voices/main_auroc/ci95|.3f}}, where 0.5 is chance. Real but weak, and **not measurably better than the previous version** |
| **Outside test:** naming a voice's tone | {{external/acted_voices/clips|int}} acted English clips (VocalAffectBench). The emotion each speaker was asked to perform | Balanced accuracy **{{external/acted_voices/systems/speechably/balanced_accuracy|.3f}}** {{external/acted_voices/systems/speechably/ci95|.3f}}, where guessing scores 0.33. Place {{external/acted_voices/place/rank|int}} of {{external/acted_voices/place/of|int}} among published audio models |
| **Everyday video** | {{tone_model/real_speech_mosei/clips|int}} YouTube clips (CMU-MOSEI). People rated the overall sentiment while watching | **No benefit shown.** The voice adds {{tone_model/real_speech_mosei/fixed_in_advance/added|pct1}} of explained variation beyond the words, 95% CI {{tone_model/real_speech_mosei/fixed_in_advance/ci95|pct1}} |
| Speed in the browser | One 2-minute recording, 4 cores of a server processor | {{tone_model/real_browser/speed/2/total_s|.0f}} s, {{tone_model/real_browser/speed/2/peak_gb|.1f}} GB of memory at peak |
| Tests | Counted from the source | {{count/python_tests}} Python and {{count/javascript_tests}} JavaScript, plus browser tests of the review, coach, study and sharing flows |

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

| Method, {{voice_head/test/speakers}} unseen synthetic speakers | AUROC, built-in mismatch above match [95% CI] | Voice score reads the words |
| --- | --- | --- |
| Words alone | {{voice_head/test_results/Words alone/auroc|.3f}} {{voice_head/test_results/Words alone/ci95|.3f}} | |
| Voice alone | {{voice_head/test_results/Voice alone/auroc|.3f}} {{voice_head/test_results/Voice alone/ci95|.3f}} | |
| Previous version | {{voice_head/test_results/Version 2, as shipped/auroc|.3f}} {{voice_head/test_results/Version 2, as shipped/ci95|.3f}} | {{voice_head/test_results/Version 2, as shipped/reads_the_words_auroc|.3f}} |
| Previous scores, corrected for the words | {{voice_head/test_results/Final voice scores, corrected for the words/auroc|.3f}} {{voice_head/test_results/Final voice scores, corrected for the words/ci95|.3f}} | {{voice_head/test_results/Final voice scores, corrected for the words/reads_the_words_auroc|.3f}} |
| One classifier on voice and words together | {{voice_head/test_results/One classifier on voice, words and their products/auroc|.3f}} {{voice_head/test_results/One classifier on voice, words and their products/ci95|.3f}} | |
| **Classifier on the voice model's inner layers** | **{{voice_head/shipped_choice/auroc|.3f}}** {{voice_head/shipped_choice/ci95|.3f}} | {{voice_head/shipped_choice/reads_the_words_auroc|.3f}} |

- The method was chosen on {{voice_head/development/speakers}} other speakers, and the plan was written before anything was fitted.
- On the five acted voices the version fixed before the test scored {{tone_model/final_test/fixed_in_advance/auroc|.3f}}. The live app leaves out one step, a choice made after seeing the
  results. It scores {{tone_model/final_test/live/auroc|.3f}}, flags {{tone_model/final_test/live/neutral_flagged|pct}} of neutral lines instead of {{tone_model/final_test/fixed_in_advance/neutral_flagged|pct}}, and finds {{tone_model/final_test/live/mismatches_flagged|pct}} of built-in mismatches instead of {{tone_model/final_test/fixed_in_advance/mismatches_flagged|pct}}.
- Stored in 4 bits for the browser, the voice model takes {{tone_model/browser_model/voice_mib}} MiB and scores {{tone_model/browser_model/compressed/auroc|.3f}} against {{tone_model/browser_model/full_precision/auroc|.3f}} at full precision.

## Outside tests

The gain above comes from acted and synthetic voices, so the shipped model was also run on two public datasets it had never met, with the plan written first and nothing tuned.

- **People's own ratings, TV and video.** The voice score ranks rater-labelled mismatches above matches with AUROC {{external/rated_voices/main_auroc/auroc|.3f}}. That beats chance, loudness and length. It does not beat the previous version: the
  difference is {{external/rated_voices/compared_inside_word_tone/previous fast version/current_minus_this/0|+.3f}}, 95% CI [{{external/rated_voices/compared_inside_word_tone/previous fast version/current_minus_this/1|.3f}}, {{external/rated_voices/compared_inside_word_tone/previous fast version/current_minus_this/2|.3f}}].
- **Acted voices, against ten published audio models.** The model finds {{external/acted_voices/systems/speechably/recall/neutral|pct1}} of neutral voices, {{external/acted_voices/systems/speechably/recall/negative|pct1}} of unhappy ones and {{external/acted_voices/systems/speechably/recall/positive|pct1}} of happy ones. It says "neutral" too often, and misses most angry voices.
  Of the ten, {{external/acted_voices/place/clearly_better|int}} are clearly better and the rest are too close to call. The model is {{tone_model/browser_model/voice_mib|int}} MiB and runs in a browser tab.

So the fix removed a real flaw, and the tone feature is still not good enough to trust on its own. Tables: [docs/BENCHMARKS.md](docs/BENCHMARKS.md#1-outside-tests-of-the-shipped-voice-model).

## Words model

RoBERTa-base with mean pooling, trained on {{words_model/sentences/train|int}} EmoBank sentences, with the epoch chosen on {{words_model/sentences/dev}} others. The baseline is ridge regression on word and character counts, tuned on the same
sentences.

| Agreement with people's ratings (CCC) | Baseline | RoBERTa | Gain [95% CI] |
| --- | --- | --- | --- |
| Negative to positive | {{words_model/test_ccc/valence/baseline|.2f}} | **{{words_model/test_ccc/valence/fine_tuned|.2f}}** | {{words_model/test_ccc/valence/gain|+.2f}} {{words_model/test_ccc/valence/gain_ci95|.2f}} |
| Calm to excited | {{words_model/test_ccc/arousal/baseline|.2f}} | {{words_model/test_ccc/arousal/fine_tuned|.2f}} | {{words_model/test_ccc/arousal/gain|+.2f}} {{words_model/test_ccc/arousal/gain_ci95|.2f}} |
| Controlled to in control | {{words_model/test_ccc/dominance/baseline|.2f}} | {{words_model/test_ccc/dominance/fine_tuned|.2f}} | {{words_model/test_ccc/dominance/gain|+.2f}} {{words_model/test_ccc/dominance/gain_ci95|.2f}} |

## The coach

With a Gemini key, a person can ask about a review. The app sends the transcript with its labels and the three closest of {{count/coach_notes}} short research notes, found by a small model in the browser.

- The coach may cite only the notes it was given. The app removes any other citation and links the papers under the reply.
- On {{coach_search/questions/test/0}} unseen questions from Stack Exchange, a useful note is in the top three for {{coach_search/test/multi-qa-MiniLM-L6-cos-v1/hit_at_3/0|pct}}, against {{coach_search/test/keyword/hit_at_3/0|pct}} for keyword search. A language model decided which notes
  are useful and no person has checked it, so this shows agreement with that model.
- The key stays in the browser. It is sent with each request and never stored on a server.

## Speed

Measured in headless Chromium on 4 cores of an Intel Xeon Gold 6148, one run each. Laptops and phones have not been measured.

| Recording | Total | Transcript | Voice model | Peak memory |
| --- | --- | --- | --- | --- |
| {{tone_model/real_browser/speed/0/recording_s}} s | {{tone_model/real_browser/speed/0/total_s|.0f}} s | {{tone_model/real_browser/speed/0/transcribe_s|.0f}} s | {{tone_model/real_browser/speed/0/voice_s|.0f}} s | {{tone_model/real_browser/speed/0/peak_gb|.1f}} GB |
| {{tone_model/real_browser/speed/1/recording_s}} s | {{tone_model/real_browser/speed/1/total_s|.0f}} s | {{tone_model/real_browser/speed/1/transcribe_s|.0f}} s | {{tone_model/real_browser/speed/1/voice_s|.0f}} s | {{tone_model/real_browser/speed/1/peak_gb|.1f}} GB |
| {{tone_model/real_browser/speed/2/recording_s}} s | {{tone_model/real_browser/speed/2/total_s|.0f}} s | {{tone_model/real_browser/speed/2/transcribe_s|.0f}} s | {{tone_model/real_browser/speed/2/voice_s|.0f}} s | {{tone_model/real_browser/speed/2/peak_gb|.1f}} GB |

## Engineering

| Measure | Value |
| --- | --- |
| Lines of code | {{count/lines_app|int}} React and CSS, {{count/lines_browser_models|int}} browser inference, {{count/lines_worker|int}} Worker, {{count/lines_backend|int}} Python server, {{count/lines_training|int}} training and export |
| Automated tests | {{count/python_tests}} Python, {{count/javascript_tests}} JavaScript, plus end-to-end browser tests |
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
