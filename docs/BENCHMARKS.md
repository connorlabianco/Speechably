# Benchmarks

## 0. Current model: tone against words where the two vary separately

Run on 2026-12-21 and 2026-12-22 on UCSB's Pod cluster. Replaces section 3 as the measure of mismatch detection.

**Why a new benchmark.** Section 3 pairs CREMA-D voices with EmoBank sentences. CREMA-D has 12 neutral sentences, so that
test cannot show whether the voice score also reacts to what is said. It does: with CREMA-ASIS (Chen et al. 2026), where
the same tones are spoken with positive, neutral and negative words, the version 2 voice score moved 0.18 when only the
words changed and 0.07 when only the tone changed (accurate model). Its AUROC there is 0.58 (accurate) and 0.57 (fast).

**Data.** Fitting: 63 CREMA-ASIS speakers and 30 LibriSpeech readers. Choices and cutoffs: 14 other CREMA-ASIS speakers, two
Expresso speakers, development halves of the rest. Final, scored once: Expresso ex03 and ex04, EmoV-DB bea, jenie and sam
(josh for neutral lines only), EMIS, and half of CMU-MOSEI. No speaker is in two groups. The encoder itself had
heard 4 of the 14 CREMA-ASIS speakers while it was distilled, with no measurable advantage (-0.011 [-0.031, 0.004]).

**Model.** `training/distill/fit_tone.py`. The script was checked by refitting: scores correlate 0.996 with the shipped
model, and the average of four development measures is 0.881 against 0.885.

| Final test, fast model | Version 2 | Now | Change [95% CI] |
|---|---|---|---|
| Mismatch AUROC, 5 voices, 651 mismatches and 719 matches | 0.678 | **0.964** | +0.285 [0.210, 0.375] |
| Mismatches flagged | 0.459 | 0.712 | +0.253 [0.170, 0.337] |
| Neutral lines flagged, 6 voices | 0.447 | 0.064 | -0.383 [-0.500, -0.257] |
| Matching lines flagged | 0.184 | 0.028 | -0.157 [-0.259, -0.058] |
| Flags that are right, 10 mismatches among 90 neutral lines | 0.102 | 0.553 | +0.450 [0.259, 0.871] |
| Neutral lines flagged, 80 LibriSpeech readers | 0.435 | 0.011 | -0.424 |
| EMIS, other synthetic voices, AUROC | 0.555 | 0.703 | |
| **CMU-MOSEI, spontaneous speech: variation explained beyond the words** | 0.010 | 0.002 [-0.001, 0.006] | **no benefit shown** |

Intervals resample voices and sentences. Version 2 with the accurate model reached 0.799 on the five voices; the same
new method on the accurate model reaches 0.956, so the smaller fast model ships.

**How far to trust a flag.** Simulated talks of 100 lines, on the same five voices. That 10 of the 100 are mismatches is an
assumption, and every share of right flags depends on it:

| Flags | Right [95% CI] | Mismatches covered |
|---|---|---|
| All | 51% [33, 100] | 71% |
| Strong (score at least 0.879) | 93% [68, 100] | 11% |
| Possible | 47% [30, 96] | 60% |
| Three strongest in a talk | 78% | |

With 3 mismatches in 100 lines instead, the three strongest flags are right 59% of the time. The real rate has not been measured.

In talks with no mismatch, 56% still show a possible flag and 7% a strong one.

**Caution.** Leaving out the per-user adjustment was decided after the final test. The locked version with it scored 0.955.
The strong and possible labels were set on development voices to meet chosen targets (80% of strong flags right), then described on voices already used once. All voices here
act. The final sets are used up, so a later version needs new recordings.

**Browser version.** The app stores the voice model in 4 bits (113 MiB) and the words model in 8 bits. The rule, set before the check,
was a mean AUROC within 0.01 of the full model with the same cutoffs. It passed: 0.961 against 0.964. It flags 68% of
mismatches (71% in full precision), 2.4% of matches (2.8%) and 7.8% of neutral lines (7.7%, five voices). Compression
changes the label on 7 to 8% of acted lines and 0.6% of audiobook lines, mostly near a cutoff. An 8-bit voice model (124 MiB) is
closer to full precision on 40 clips (mean tone error 0.007 against 0.036) and is the first thing to try if labels prove
unstable.

---

The sections below describe version 2, which the optional Python server still runs. Run on 2026-12-18 on UCSB's Pod cluster (1× V100 per job). The code is in `training/`, and every
number below is printed by those scripts. Raw outputs (`metrics.json`, `voice_metrics.json`,
`mustard_metrics.json` and per-pair score tables) are kept with the experiment folder; rerun the
commands in the README to regenerate them.

**Split discipline.** CREMA-D actors are split by a fixed seed: 27 calibration speakers and 64 test
speakers, with no speaker in both. Every fitted parameter, the choice of method the app ships and
every threshold come from the calibration side. Calibration text is EmoBank *dev*, test text is
EmoBank *test*, and the text model never saw either (it was trained on EmoBank *train*). The 95% CIs
resample speakers (cluster bootstrap, 1,000 reps), so they reflect speaker-to-speaker variation, not
just clip count.

## 1. Voice channel: does it hear what listeners hear?

Model: `3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes` at commit `00d0e12`, run through the
app's own inference code (`backend/services/acoustic_model.py`).

Ground truth: CREMA-D's **audio-only** crowd vote (listeners heard the voice without the face).
The test set has 64 speakers and only clips with a single-label vote. CREMA-D has categories, not
continuous ratings, so each dimension is tested on the contrast it must get right:

| Dimension | Contrast | AUROC [95% CI] | Per-speaker median / 10th pct |
|---|---|---|---|
| Arousal | anger, fear, happy vs sad, neutral | **0.876** [0.863, 0.889] | 0.873 / 0.796 |
| Valence | happy vs anger, disgust, fear, sad | **0.860** [0.835, 0.881] | 0.866 / 0.710 |
| Dominance | anger vs fear, sad | **0.863** [0.838, 0.887] | 0.879 / 0.734 |

Within an emotion, predicted arousal also tracks how intense listeners rated the clip (Spearman ρ:
anger 0.68, fear 0.40, happy 0.27, disgust 0.18, sad 0.12).

Sanity check before the full run, because the model loads custom code whose call signature had never been exercised here.
On 5 clips per emotion, mean predicted arousal ranked sad 0.30 < neutral 0.36 < disgust 0.38 <
anger 0.50 < fear 0.59 < happy 0.63. That is the expected order, so the model's input
normalisation and output order (arousal, dominance, valence) are wired correctly.

What this does **not** show: CCC on natural, continuous ratings. That needs MSP-Podcast (licensed)
or your own rated recordings (`training/FINETUNING.md`). CREMA-D is acted speech, so these numbers
are an upper bound on what to expect from a laptop microphone.

## 2. Words channel: RoBERTa fine-tuned on EmoBank

`training/finetune_text_vad.py`: roberta-base, mean pooling, loss = MSE + (1 − CCC), 5 epochs, epoch
picked on dev mean CCC. EmoBank official split: 8,062 train, 999 dev, 1,000 test sentences.

| | Valence | Arousal | Dominance |
|---|---|---|---|
| Test CCC | **0.821** | 0.562 | 0.524 |
| Test Pearson r | 0.822 | 0.567 | 0.534 |

Valence from text is far easier than arousal or dominance, the mirror image of the voice channel.
That asymmetry is why the app keeps both channels.

## 3. Voice-vs-words contradiction detection

Superseded by section 0. There is no public corpus of natural speech labelled for tone-word contradiction. This benchmark
follows the idea of CREMA-ASIS (Chen et al. 2026), which was not used at the time:

- **Voice:** CREMA-D clips whose audio-only vote is unanimous and matches the acted emotion
  (happy = positive; anger, disgust, fear, sad = negative).
- **Words:** EmoBank sentences in the top or bottom 15% of gold valence for their split, rated by
  the text model.
- **Label:** 1 when the polarities differ. Each clip is paired with two positive and two negative
  sentences, so the classes are balanced (50%).

The voice model never sees text and the text model never hears audio, so pairing a clip with a
sentence the actor did not say is a fair test of the **fusion step**, exactly as the app uses it.
It is not a test of natural sarcasm; section 4 is.

Test: 64 speakers, 1,585 clips, 305 sentences, 6,340 pairs.

The *distance method* is the first one built for this version, before the polarity method replaced it. It follows Jing and Laban (2026):
the distance between voice and words in valence, arousal and dominance, turned into a probability by a two-part Gaussian mixture.
Ours uses other models and gives dominance half weight, so this is not a test of their system. The April 2025 hackathon app did not compare voice and words.

| Method | Calib AUROC | **Test AUROC [95% CI]** | Balanced acc.* | ECE |
|---|---|---|---|---|
| Distance method, hand-set values | 0.610 | 0.640 [0.624, 0.654] | 0.587 | 0.319 |
| Distance method, mixture fitted | 0.530 | 0.593 [0.571, 0.612] | 0.557 | 0.238 |
| Baseline: absolute valence gap | 0.601 | 0.637 [0.612, 0.658] | 0.598 | – |
| v2 residual ("how unusual is this voice for these words") | 0.618 | 0.630 [0.613, 0.644] | 0.610 | 0.055 |
| v2 residual, dimension weights learned | 0.648 | 0.659 [0.637, 0.679] | 0.629 | 0.026 |
|  ↳ ablation: no rater-offset correction | 0.595 | 0.616 [0.591, 0.638] | 0.587 | – |
|  ↳ ablation: no per-dimension noise scaling | 0.648 | 0.659 [0.638, 0.679] | 0.630 | – |
| **v2 polarity: P(polarities differ) from calibrated per-channel probabilities** | **0.905** | **0.926 [0.915, 0.937]** | **0.841** | 0.099 |

\*At the threshold chosen on the calibration split by Youden's J. Max-F1 is a degenerate choice at 50%
prevalence, because flagging everything already scores F1 = 0.667.

- Paired difference, v2 polarity − distance method with hand-set values, on the same speakers: **ΔAUROC = +0.287
  [0.269, 0.305]**. In every one of 1,000 bootstrap resamples, v2 was ahead.
- Per speaker: v2 polarity median AUROC 0.929, 10th percentile 0.857, worst speaker 0.78. For
  the distance method: median 0.644, 10th percentile 0.557, worst 0.48.
- Version 2 ships the method with the best **calibration** AUROC (polarity). The choice was made
  before looking at test.
- Running each test pair through the app's own `fuse_utterances` with the shipped config
  (`backend/fusion_config.json`) gives precision **0.91** and recall 0.56 (balanced accuracy
  0.75). Recall is lower than the raw score suggests because the app holds back weak cases on
  purpose: 9% go to *uncertain*, and neutral-sounding sentences go to *voice adds*. On contradictory
  pairs the flagged types are mostly `possible_sarcasm` and `flat_delivery`.

What it tells you: on clean, acted speech, voice-vs-words polarity disagreement is detectable far
better than the distance method managed. Most of the gain comes from calibrating each channel to its own decision
boundary instead of comparing raw scores from two raters with different scales.

## 4. Real sarcasm, zero-shot: MUStARD

MUStARD (Castro et al. 2019) has 690 utterances from four TV shows, half of them sarcastic, by 21
speakers. The shipped config was applied unchanged; nothing was tuned on MUStARD.

| Score | AUROC [95% CI] | BBT / Friends / Golden Girls |
|---|---|---|
| v2 polarity (shipped) | 0.500 [0.455, 0.533] | 0.52 / 0.48 / 0.77 |
| v2 residual (unusualness) | **0.665** [0.600, 0.706] | 0.57 / 0.72 / 0.85 |
| Distance method, hand-set values | 0.641 [0.567, 0.704] | 0.54 / 0.68 / 0.95 |
| Words valence alone | 0.533 [0.482, 0.610] | |
| Voice valence alone (lower = more negative) | 0.300 [0.255, 0.368] | |

The finding: on sitcom sarcasm, the polarity score is at chance, but the non-directional "unusual
voice for these words" score is not. The reason is in the last row. Sarcastic lines here sound
**more** positive, not less: voice valence ranks sincere lines above sarcastic ones only 30% of the
time, so as a sarcasm detector it would score 0.70 the other way round. TV sarcasm is exaggerated
enthusiasm, not a sour tone on happy words. That is a different contradiction from the one the
in-domain benchmark measures.

Consequences for the app and the next step:

- The `possible_sarcasm` text says "can come across as sarcastic or unconvinced". It is coaching
  wording for a mismatch, not a sarcasm detector, and the README never claims one.
- A sarcasm-specific head would combine the polarity and residual scores with exaggeration features
  (arousal and pitch-range z-scores), fitted with leave-one-show-out CV on MUStARD.
- Fine-tuning the voice model is not justified by these numbers: the voice channel already
  separates the categories well (section 1). The failure is in how the two channels' disagreement
  maps onto sarcasm, not in the voice model.

## 5. Not measured yet

- CCC on real users' recordings (natural speech, laptop mic). This needs a small rated set; see
  `training/FINETUNING.md`.
- Gemini as the words rater. The shipped `fusion_config.json` is fitted for the local RoBERTa rater.
  With Gemini rating the words, refit before trusting conflict flags (see `training/FINETUNING.md`).

- Whether the coach's answers are better with the research notes than without. `scripts/coach_answers.mjs` collects both
  versions with your own Gemini key and makes a sheet for blind rating.

## 6. Known limitations

- Transcript timestamps are approximate. They are snapped to pauses, but a word near a boundary can
  land in the neighbouring utterance.
- Voice calibration is population-level, so a naturally very low or very high voice can bias
  arousal and dominance. Per-user baselines from a user's own history are a natural next step.
- `possible_sarcasm` is coaching wording for a mismatch, not a sarcasm detector (section 4).

## 7. The coach's research search

**Question.** When a speaker asks something, is a research note that helps among the three the coach receives?

**Data.** 56 notes (`frontend/src/studio/coachNotes.json`) and 310 real question titles from five Stack Exchange sites
(CC BY-SA). 54 questions have at least one useful note and 256 have none. The method was chosen on 40% and scored once on the
other 60%. The plan was written before any search was run: [`reports/coach/plan.md`](../reports/coach/plan.md).

| Method, on 32 unseen questions with a useful note | Useful note in the top three | MRR@10 |
| --- | --- | --- |
| Keyword search (BM25) | 0.53 [0.34, 0.69] | 0.45 |
| all-MiniLM-L6-v2 | 0.66 [0.50, 0.81] | 0.56 |
| bge-small-en-v1.5 | 0.66 [0.50, 0.81] | 0.64 |
| **multi-qa-MiniLM-L6-cos-v1 (used)** | **0.75 [0.59, 0.88]** | **0.58** |
| Keywords and MiniLM combined | 0.66 [0.50, 0.81] | 0.55 |

Brackets are 95% bootstrap intervals over questions. The gain over keyword search is 0.22 in the top three (95% CI [0.06,
0.41]) and 0.13 in MRR (95% CI [0.04, 0.22]). Four notes were corrected after the first scoring, which gave 0.75 against 0.56. The three embedding models are too close to rank. The browser version returns
the same 24 of 32 (`frontend/e2e/search_parity.cjs`), takes about 9 ms a question, and needs a few seconds to load.

**What did not work.** A score cutoff was meant to keep the coach silent when no note fits. It hid useful notes too: with it,
34% of answerable questions got a useful note and 88% of the others got none. So the app has no cutoff and leaves the
choice to Gemini.

**Does Gemini cite only what fits?** Not at first: it cited a note for 20 of 20 questions where none fits. Three versions of
the instructions were compared on the 40%, and the best was scored on the 60% with `gemini-3.5-flash-lite`. As the app shows
citations, it now cites nothing for 21 of 32 such questions, and it cites a useful note for 20 of 32 questions that have one,
down from 24. So one in three off-topic questions still gets a study that does not answer it. How citations are counted was changed after
the results: [plan and results](../reports/coach/answers_plan.md).

**Limits.** The labels come from one pass without a second rater. Most questions are from academics, not from people using
the app. The test is small, so the intervals are wide. The notes summarize abstracts, not full papers.

Repeat it with `npm install --no-save @huggingface/transformers@3.8.1` and `node scripts/coach_search.mjs`.

## 8. How fast is too fast

The app used to call any line above 180 words a minute "Fast pace", and that label replaced the one on tone. The limit had never
been tested. On 846 TED talks (155 hours), 31 to 40% of 15-second stretches are above 180, and 86 to 91% of talks have one.
Short lines are worse: they contain no pauses, and small timing errors double their pace.

Now pace is measured over at least 15 seconds around a line, pauses included, and shown next to the tone label. "Fast stretch" means
above 225 words a minute, which holds for 4 to 6% of stretches in TED talks, alike in both halves of the talks. Ranges depend on whether sounds
that the transcripts mark as unrecognized count as words. The limit says what is unusual in good talks. It does not say that listeners
stop following. `scripts/pace_reference.py`, `reports/pace.json`.

## References

- Adigwe et al. (2018). The Emotional Voices Database: Towards Controlling the Emotion Dimension in Voice Generation Systems. arXiv:1806.09514.
- Carletta et al. (2005). The AMI Meeting Corpus: A Pre-announcement. *MLMI*.
- Chen, S. et al. (2022). WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing. *IEEE JSTSP* 16(6).
- Nguyen et al. (2023). EXPRESSO: A Benchmark and Analysis of Discrete Expressive Speech Resynthesis. *Interspeech*.
- Panayotov et al. (2015). Librispeech: An ASR corpus based on public domain audio books. *ICASSP*.
- Bagher Zadeh et al. (2018). Multimodal Language Analysis in the Wild: CMU-MOSEI Dataset and Interpretable Dynamic Fusion Graph. *ACL*.

- Cao et al. (2014). CREMA-D: Crowd-sourced Emotional Multimodal Actors Dataset. *IEEE Trans. Affective Computing* 5(4).
- Buechel & Hahn (2017). EmoBank: Studying the Impact of Annotation Perspective and Representation Format on Dimensional Emotion Analysis. *EACL*.
- Castro et al. (2019). Towards Multimodal Sarcasm Detection (An _Obviously_ Perfect Paper). *ACL* (MUStARD).
- Goncalves et al. (2024). Odyssey 2024 Speech Emotion Recognition Challenge: Dataset, Baseline Framework, and Results. Source of the voice model.
- Ben-David et al. (2016). Prosody and semantics are separate but not separable channels in the perception of emotional speech. *JSLHR* 59(1).
- Chen et al. (2026). When Vocal Tone and Literal Meaning Diverge: An Acoustic-Semantic Incongruity Study for Large Audio-Language Models (CREMA-ASIS). arXiv:2608.28966.
- Jing and Laban (2026). Incongruence-Aware Evaluation of Multimodal Speech Emotion Recognition in Audio Large Language Models. arXiv:2610.40883.
- Huang et al. (2026). When Tone and Words Disagree: Towards Robust SER under Acoustic-Semantic Conflict. arXiv:2601.04564.
- Li et al. (2025). InconVAD: A Two-Stage Dual-Tower Framework for Multimodal Emotion Inconsistency Detection. arXiv:2509.20140.
