# Benchmarks

Run on 2026-12-18 on UCSB's Pod cluster (1× V100 per job). The code is in `training/`, and every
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

There is no public corpus of natural speech labelled for tone-word contradiction. CREMA-ASIS (Chen et
al. 2026) builds one from CREMA-D but has not released it. This benchmark follows the same idea:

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

| Method | Calib AUROC | **Test AUROC [95% CI]** | Balanced acc.* | ECE |
|---|---|---|---|---|
| v1 as shipped (distance + hand-set GMM) | 0.610 | 0.640 [0.624, 0.654] | 0.587 | 0.319 |
| v1 + its own calibration script | 0.530 | 0.593 [0.571, 0.612] | 0.557 | 0.238 |
| Baseline: absolute valence gap | 0.601 | 0.637 [0.612, 0.658] | 0.598 | – |
| v2 residual ("how unusual is this voice for these words") | 0.618 | 0.630 [0.613, 0.644] | 0.610 | 0.055 |
| v2 residual, dimension weights learned | 0.648 | 0.659 [0.637, 0.679] | 0.629 | 0.026 |
|  ↳ ablation: no rater-offset correction | 0.595 | 0.616 [0.591, 0.638] | 0.587 | – |
|  ↳ ablation: no per-dimension noise scaling | 0.648 | 0.659 [0.638, 0.679] | 0.630 | – |
| **v2 polarity: P(polarities differ) from calibrated per-channel probabilities** | **0.905** | **0.926 [0.915, 0.937]** | **0.841** | 0.099 |

\*At the threshold chosen on the calibration split by Youden's J. Max-F1 is a degenerate choice at 50%
prevalence, because flagging everything already scores F1 = 0.667.

- Paired difference, v2 polarity − v1 as shipped, on the same speakers: **ΔAUROC = +0.287
  [0.269, 0.305]**. In every one of 1,000 bootstrap resamples, v2 was ahead.
- Per speaker: v2 polarity median AUROC 0.929, 10th percentile 0.857, worst speaker 0.78. For
  v1: median 0.644, 10th percentile 0.557, worst 0.48.
- The app ships the method with the best **calibration** AUROC (polarity). The choice was made
  before looking at test.
- Running each test pair through the app's own `fuse_utterances` with the shipped config
  (`backend/fusion_config.json`) gives precision **0.91** and recall 0.56 (balanced accuracy
  0.75). Recall is lower than the raw score suggests because the app holds back weak cases on
  purpose: 9% go to *uncertain*, and neutral-sounding sentences go to *voice adds*. On contradictory
  pairs the flagged types are mostly `possible_sarcasm` and `flat_delivery`.

What it tells you: on clean, acted speech, voice-vs-words polarity disagreement is detectable far
better than v1 managed. Most of the gain comes from calibrating each channel to its own decision
boundary instead of comparing raw scores from two raters with different scales.

## 4. Real sarcasm, zero-shot: MUStARD

MUStARD (Castro et al. 2019) has 690 utterances from four TV shows, half of them sarcastic, by 21
speakers. The shipped config was applied unchanged; nothing was tuned on MUStARD.

| Score | AUROC [95% CI] | BBT / Friends / Golden Girls |
|---|---|---|
| v2 polarity (shipped) | 0.500 [0.455, 0.533] | 0.52 / 0.48 / 0.77 |
| v2 residual (unusualness) | **0.665** [0.600, 0.706] | 0.57 / 0.72 / 0.85 |
| v1 as shipped | 0.641 [0.567, 0.704] | 0.54 / 0.68 / 0.95 |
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
- End-to-end latency on the free Hugging Face CPU tier.

## 6. Known limitations

- Transcript timestamps are approximate. They are snapped to pauses, but a word near a boundary can
  land in the neighbouring utterance.
- Voice calibration is population-level, so a naturally very low or very high voice can bias
  arousal and dominance. Per-user baselines from a user's own history are a natural next step.
- `possible_sarcasm` is coaching wording for a mismatch, not a sarcasm detector (section 4).

## References

- Cao et al. (2014). CREMA-D: Crowd-sourced Emotional Multimodal Actors Dataset. *IEEE Trans. Affective Computing* 5(4).
- Buechel & Hahn (2017). EmoBank: Studying the Impact of Annotation Perspective and Representation Format on Dimensional Emotion Analysis. *EACL*.
- Castro et al. (2019). Towards Multimodal Sarcasm Detection (An _Obviously_ Perfect Paper). *ACL* (MUStARD).
- Goncalves et al. (2024). Odyssey 2024 Speech Emotion Recognition Challenge: Dataset, Baseline Framework, and Results. Source of the voice model.
- Ben-David et al. (2016). Prosody and semantics are separate but not separable channels in the perception of emotional speech. *JSLHR* 59(1).
- Chen et al. (2026). When Vocal Tone and Literal Meaning Diverge: An Acoustic-Semantic Incongruity Study for Large Audio-Language Models (CREMA-ASIS). arXiv:2608.28966.
- Huang et al. (2026). When Tone and Words Disagree: Towards Robust SER under Acoustic-Semantic Conflict. arXiv:2601.04564.
- Li et al. (2025). InconVAD: A Two-Stage Dual-Tower Framework for Multimodal Emotion Inconsistency Detection. arXiv:2509.20140.
