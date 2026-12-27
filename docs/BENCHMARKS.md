# Benchmarks

Every result below is read from a file in `reports/` when this page is built (`python scripts/make_readme.py`). Each section says
what the data is, who decided the right answer, and what could make the number wrong.

One term is used three ways, always with its full name:

- **Built-in mismatch** between voice tone and word tone: the clip was made that way, for example a happy sentence spoken in an angry style.
- **Rater-labelled mismatch:** people rated the voice and the words apart, and the two ratings disagree.
- **App-flagged mismatch:** the app says so.

## 1. Outside tests of the shipped voice model

Two public datasets that played no part in building the app. The [plan](../training/external/PLAN.md) was written before any score existed, nothing was tuned on either, and no
cutoff is used. The model is the 4-bit file that the app ships.

**Voice against words, rated by people.** CH-SIMS v2.0 (Liu et al. 2022): 4,403 clips from 145 videos: films, TV series, interviews and vlogs, in Mandarin. Raters
judged the voice with the words blurred, and the words from the transcript alone. In 285 clips the two ratings have opposite signs: these are the rater-labelled mismatches. In
2,858 they have the same sign. The app's words model reads only English, so the raters' word rating takes its place, and this tests the voice half alone.

- **The score is above chance and weak:** AUROC **0.624**, 95% CI [0.591, 0.655], videos resampled. The four combinations count equally, so the words alone score 0.5.
- **It is not measurably better than version 2,** as the table shows. The large gain on acted and synthetic speech (sections 2 and 3) did not show up here.

| Ranked inside positive and inside negative words | AUROC [95% CI] | Positive words | Negative words | Current version minus this [95% CI] | Raters' voice rating explained beyond their word rating, in percent |
| --- | --- | --- | --- | --- | --- |
| **Current version** | 0.642 [0.601, 0.681] | 0.718 | 0.566 |  | 1.7% [1.0, 2.5] |
| Version 2, fast | 0.632 [0.597, 0.671] | 0.705 | 0.558 | +0.010 [−0.028, 0.039] | 1.0% [0.4, 1.6] |
| Version 2, accurate | 0.658 [0.625, 0.697] | 0.721 | 0.595 | −0.016 [−0.059, 0.020] | 1.6% [1.0, 2.3] |
| Loudness alone | 0.488 [0.440, 0.538] | 0.555 | 0.420 | +0.154 [0.098, 0.209] |  |
| Length alone | 0.514 [0.478, 0.555] | 0.475 | 0.552 | +0.128 [0.067, 0.186] |  |

What could make this wrong: the voice model learned from English, much of the set is acted for television, and blurring the words may blur the voice too.

**Naming the tone of a voice, against published systems.** VocalAffectBench (Debaupte et al. 2026): 240 English recordings by people asked to perform an emotion, checked by
one reviewer. Angry, disgusted, fearful and sad count as unhappy. Balanced accuracy is the mean of the three shares found, so guessing scores 0.33. The other systems' answers are the
ones published with the dataset.

| System | Balanced accuracy [95% CI] | Unhappy found | Neutral found | Happy found | Speechably minus this [95% CI] |
| --- | --- | --- | --- | --- | --- |
| `hopper_audio_perception_1` | 0.792 [0.729, 0.850] | 82.5% | 90.0% | 65.0% | −0.290 [−0.379, −0.200] |
| `oruk_resonance_2` | 0.719 [0.654, 0.779] | 58.1% | 87.5% | 70.0% | −0.217 [−0.302, −0.129] |
| `gemini_3_8_flash` | 0.702 [0.635, 0.767] | 58.1% | 87.5% | 65.0% | −0.200 [−0.292, −0.110] |
| `gemini_3_5_flash` | 0.631 [0.560, 0.704] | 69.4% | 75.0% | 45.0% | −0.129 [−0.231, −0.029] |
| `hume_prosody` | 0.606 [0.537, 0.671] | 34.4% | 85.0% | 62.5% | −0.104 [−0.196, −0.015] |
| `tr_qwen3_5_omni_plus` | 0.544 [0.467, 0.621] | 50.6% | 65.0% | 47.5% | −0.042 [−0.152, 0.071] |
| `modal_inkling` | 0.535 [0.469, 0.602] | 40.6% | 85.0% | 35.0% | −0.033 [−0.129, 0.067] |
| `inworld_voice_profile` | 0.510 [0.456, 0.567] | 25.6% | 97.5% | 30.0% | −0.008 [−0.087, 0.069] |
| **Speechably, 4-bit voice model** | **0.502** [0.431, 0.573] | 45.6% | 72.5% | 32.5% |  |
| `tr_voxtral_small` | 0.481 [0.406, 0.558] | 61.9% | 47.5% | 35.0% | +0.021 [−0.083, 0.125] |
| `openai_realtime` | 0.458 [0.400, 0.519] | 25.0% | 87.5% | 25.0% | +0.044 [−0.052, 0.135] |
| Speechably's words model alone | 0.442 [0.369, 0.513] | 25.0% | 70.0% | 37.5% | +0.060 [−0.048, 0.169] |

- **Speechably ranks 9th of 11.** Clearly better: 5. Too close to call: the other 5. Speechably's voice model is 113 MiB and runs in a browser.
- **It says "neutral" too often.** It finds only 25% of angry voices. Its order is better than its label: a happy voice gets a happier score than an unhappy one with AUROC
  0.877 [0.815, 0.925], against 0.771 for the words alone and 0.902 for version 2.
- What could make this wrong: the release hides which clips share a speaker, so the intervals are too narrow, and the recordings are acted.

`training/external/`, `reports/external.json`.

## 2. Reading the voice without reading the words

**Question.** Speech emotion models are trained on speech where tone and words usually agree. Does the voice score partly read the words?

**Data.** CREMA-ASIS (Chen et al. 2026): synthetic voices that say positive, neutral and negative sentences in five styles, so tone and
words vary separately. Fitted on 63 speakers, chosen on 14, tested once on
14 others: 1,270 built-in mismatches and 1,312 matches.
The right answer is the style and the sentence tone each clip was made with. The methods and the measure
were written down before anything was fitted. The four voice and word combinations count equally, so the words alone score 0.5.

| Method (fast voice model) | AUROC, built-in mismatch above match [95% CI] | Gain over version 2 [95% CI] | Voice score reads the words |
| --- | --- | --- | --- |
| Words alone | 0.490 [0.435, 0.551] | | |
| Clip length alone | 0.491 [0.456, 0.526] | | |
| Voice alone | 0.533 [0.487, 0.572] | | |
| Version 2, as shipped | 0.571 [0.516, 0.626] | | 0.895 |
| Final voice scores, refitted | 0.623 [0.553, 0.688] | +0.052 [−0.030, 0.127] | 0.835 |
| Final voice scores, corrected for the words | 0.659 [0.603, 0.716] | +0.088 [0.017, 0.154] | 0.526 |
| How unusual the voice is for these words | 0.688 [0.650, 0.724] | +0.117 [0.041, 0.184] | 0.580 |
| One classifier on voice, words and their products | 0.639 [0.587, 0.691] | +0.069 [−0.001, 0.130] | |
| **Linear classifier on the voice model's inner features (chosen on development speakers)** | **0.881** [0.855, 0.905] | **+0.310** [0.262, 0.359] | 0.484 |

The last column holds the speaking style fixed and asks whether the voice score still tells positive from negative sentences. 0.5 means
it does not. Version 2's score did, and the old benchmark (section 5) hid it, because its voices spoke only neutral sentences.

The shipped model builds on the last row. It reads three groups of middle layers instead of the last ones, uses a small network, and
adds a neutral class with audiobook readers as neutral examples (`training/distill/fit_tone.py`). Those later choices were made on
development speakers and were not each scored on a test set, so no separate gain is claimed for them.

What could make this wrong: the voices are synthetic, and the voice model had heard the original recordings of 4 of the 14 test speakers
while it was distilled. `training/distill/compare_heads.py`.

## 3. The shipped voice model on acted speech

**Data.** Five voices that played no part in development: two Expresso speakers and three EmoV-DB speakers, 600 built-in mismatches and
697 matches. The voice side of the right answer is the style the speaker was told to use. The words side is
the label of another published model (`cardiffnlp/twitter-roberta-base-sentiment-latest, confidence 0.6 or more`), so on that side the score is agreement with a model, not with
people. The test was scored once.

| | Version 2, fast | Version 2, accurate | **Fixed before the test** | Live in the app (chosen afterwards) |
| --- | --- | --- | --- | --- |
| AUROC, built-in mismatch above match | 0.678 | 0.799 | **0.955** | 0.964 |
| 95% CI, voices and sentences resampled | [0.586, 0.773] | [0.676, 0.917] | [0.923, 0.982] | [0.939, 0.985] |
| Gain over version 2, fast | | | +0.276 [0.203, 0.355] | +0.285 [0.206, 0.366] |
| Each voice | [0.593, 0.526, 0.675, 0.800, 0.798] | [0.691, 0.609, 0.790, 0.964, 0.943] | [0.908, 0.947, 0.945, 0.989, 0.986] | [0.937, 0.953, 0.950, 0.990, 0.989] |
| Built-in mismatches flagged | 46% | 30% | 84% | 71% |
| Matches flagged | 18% | 3% | 5% | 3% |
| Neutral lines flagged, six voices | 45% | 29% | 15% | 6% |
| EMIS, other synthetic voices, AUROC | 0.555 | 0.570 | 0.740 | 0.703 |

- **Which number to quote.** The version fixed before the test. The live app leaves out one step, an adjustment to each speaker's usual
  score. That choice was made after seeing these results, so its score is not a clean test.
- **What the live choice cost.** It flags fewer neutral lines and also finds fewer built-in mismatches.
- **The cutoffs are a design choice.** They were set on synthetic and acted voices to meet targets that were picked, not
  measured. The AUROC does not depend on them. The share of flags that are right is not reported, because it depends on
  how common real mismatches between voice tone and word tone are, and nobody has measured that.
- **What could make this wrong.** Actors told to sound angry may be easier to hear than people giving a talk, and the words model that labelled the test
  dropped every line it was unsure about.
- The final sets are used up. A later version needs new recordings.

**Compressed for the browser.** The voice model is stored in 4 bits (113 MiB). The rule: mean AUROC within 0.01 of full precision, same cutoffs, set before the check. It passed.

| Live version | Full precision | In the browser |
| --- | --- | --- |
| AUROC, built-in mismatch above match | 0.964 | 0.961 |
| Built-in mismatches flagged | 71% | 68% |
| Matches flagged | 2.8% | 2.4% |
| Label changes, acted lines | | 7% |
| Label changes, audiobook lines | | 0.6% |

**Everyday video, CMU-MOSEI.** 2,446 clips from 702 YouTube videos of people talking. People rated the overall
sentiment while watching, so the right answer mixes face, voice and words. The words alone explain 48% of the variation. The question is how much the voice adds.

| Voice score | Variation explained beyond the words [95% CI], in percent |
| --- | --- |
| Fixed before the test | 0.2% [−0.1, 0.6] |
| Live in the app | 0.5% [−0.1, 1.1] |
| Version 2, fast | 1.0% [0.2, 1.9] |
| Version 2, accurate | 3.0% [1.8, 4.4] |

The current versions show no benefit here. Version 2 adds a little, but its voice score also reads the words (section 2), so its gain cannot be credited to tone.

## 4. Words model

RoBERTa-base with mean pooling, fine-tuned here on EmoBank (Buechel & Hahn 2017): 8,062 training sentences, 999 to
choose the epoch, 1,000 for the test (`training/finetune_text_vad.py`). The right answer is people's ratings of real written sentences. The baseline
is ridge regression on word and character counts, tuned on the same development sentences (`training/text_baseline.py`).

| Agreement with people (CCC, 1 is perfect) [95% CI] | Baseline | RoBERTa | Gain |
| --- | --- | --- | --- |
| Valence: negative to positive | 0.493 [0.443, 0.540] | **0.821** [0.797, 0.843] | +0.328 [0.281, 0.377] |
| Arousal: calm to excited | 0.324 [0.260, 0.385] | 0.562 [0.505, 0.612] | +0.238 [0.182, 0.296] |
| Dominance: controlled to in control | 0.186 [0.124, 0.245] | 0.524 [0.466, 0.576] | +0.338 [0.270, 0.407] |

What could make this wrong: the sentences come from news, blogs, essays and fiction, not from talks.

## 5. Version 2, kept on the optional Python server

**The benchmark.** Happy, angry, disgusted, fearful and sad CREMA-D clips paired with clearly positive or negative EmoBank sentences: 6,340 pairs, 64
speakers who are not in the 27 calibration speakers. The voice label is a unanimous vote of listeners who heard the audio only.

| Method | AUROC, built-in mismatch above match [95% CI] |
| --- | --- |
| Distance between voice and words, after Jing and Laban (2026), hand-set values | 0.640 [0.624, 0.654] |
| The same, fitted | 0.593 [0.571, 0.612] |
| Gap in valence | 0.637 [0.612, 0.658] |
| How unusual the voice is for these words | 0.659 [0.637, 0.679] |
| Calibrated chance that the two disagree (shipped) | 0.926 [0.915, 0.937] |

**Why this score should not be quoted.** 84.5% of the voices are unhappy, so a positive sentence is nearly always a built-in mismatch. The words
alone, with the voice ignored, score 0.844. With the four combinations counted equally, version 2 scores 0.668 and the words alone
0.503 (`training/check_shortcut.py`). Every other test on this page counts them equally from the start.

**The server's voice model** (`3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes`, a published model used unchanged) against what listeners heard in the audio alone:
4,769 CREMA-D clips, 64 speakers.

| | Contrast | AUROC [95% CI] | Median speaker | Worst speaker |
| --- | --- | --- | --- | --- |
| Arousal | anger, fear, happy against sad, neutral | 0.876 [0.863, 0.889] | 0.873 | 0.653 |
| Valence | happy against anger, disgust, fear, sad | 0.860 [0.835, 0.881] | 0.866 | 0.586 |
| Dominance | anger against fear, sad | 0.863 [0.838, 0.887] | 0.879 | 0.608 |

**Sarcasm on television, MUStARD.** 690 lines, 345 marked sarcastic by the people who built the set. Version 2 was applied unchanged. Its score is
at chance, 0.500 [0.455, 0.533]. How unusual the voice is for the words does better, 0.665 [0.600, 0.706]. The reason: sarcastic
lines here sound more positive, not less (voice alone, lower is more negative: 0.300). So the app does not claim to detect sarcasm. The current model has not
been tested on this set.

## 6. Speed

Intel Xeon Gold 6148, 4 cores, headless Chromium, 4 threads. One run each.

| Recording | Total | Transcript | Voice | Peak memory |
| --- | --- | --- | --- | --- |
| 29 s | 30.1 s | 11.6 s | 10.6 s | 1.8 GB |
| 60 s | 47.4 s | 21.6 s | 17.4 s | 1.9 GB |
| 120 s | 79.4 s | 38.7 s | 31.7 s | 1.91 GB |

These cores belong to a server processor. Laptops and phones have not been measured. Of 16 known synthetic lines run through the real browser,
15 got the expected label and the other "can't tell".

## 7. The coach's research search

**Question.** When a speaker asks something, is a research note that helps among the three the coach receives?

**Data.** 56 notes (`frontend/src/studio/coachNotes.json`) and 310 real question titles from five Stack Exchange sites (CC BY-SA). The right answers, which notes
help which question, were written by a language model in one pass before any search was run. **No person has checked them.** The method was chosen on
40% of the questions and scored once on the rest: [plan](../reports/coach/plan.md).

| Method, 32 unseen questions with a useful note | Useful note in the top three [95% CI] | MRR@10 |
| --- | --- | --- |
| Keyword search (BM25) | 0.531 [0.344, 0.688] | 0.451 |
| all-MiniLM-L6-v2 | 0.656 [0.500, 0.813] | 0.558 |
| bge-small-en-v1.5 | 0.656 [0.500, 0.813] | 0.641 |
| **multi-qa-MiniLM-L6-cos-v1 (used)** | **0.750** [0.594, 0.875] | 0.581 |

The three embedding models are too close to rank.

**Citing only what fits.** With the first instructions, Gemini cited nothing for 0 of 20 questions that no note answers. With the
current ones it cites nothing for 21 of 32. The cost: it cites a useful note for 20 of 32 questions that have one, down from
24. How citations are counted was changed after the results:
[plan and results](../reports/coach/answers_plan.md).

What could make this wrong: the labels, and the small number of questions.

## 8. How fast is too fast

The app once called any line above 180 words a minute fast. On 846 TED talks (155 hours), 31% to 40% of 15-second stretches are
above that. The app now measures pace over at least 15 seconds, pauses included, and says "fast stretch" above 225 words a minute, which holds for 4% to
6% of those stretches. This says what is unusual in TED talks. It does not say when listeners stop following. `scripts/pace_reference.py`.

## 9. Not measured

- Whether people giving real talks find the flags right or useful. The [listening study](STUDY.md) and the [coach test](COACH_TEST.md) are built to ask this and have no results.
- How often voice tone and word tone really disagree in talks.
- Laptop microphones, phones, accents and languages other than English on the whole app.
- Gemini as the words model on the server. Its settings were fitted for RoBERTa.

## References

- Adigwe et al. (2018). The Emotional Voices Database: Towards Controlling the Emotion Dimension in Voice Generation Systems. arXiv:1806.09514.
- Bagher Zadeh et al. (2018). Multimodal Language Analysis in the Wild: CMU-MOSEI Dataset and Interpretable Dynamic Fusion Graph. *ACL*.
- Buechel & Hahn (2017). EmoBank: Studying the Impact of Annotation Perspective and Representation Format on Dimensional Emotion Analysis. *EACL*.
- Cao et al. (2014). CREMA-D: Crowd-sourced Emotional Multimodal Actors Dataset. *IEEE Trans. Affective Computing*.
- Castro et al. (2019). Towards Multimodal Sarcasm Detection (An _Obviously_ Perfect Paper). *ACL*.
- Chen, S. et al. (2022). WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing. *IEEE JSTSP*.
- Chen et al. (2026). When Vocal Tone and Literal Meaning Diverge: An Acoustic-Semantic Incongruity Study for Large Audio-Language Models (CREMA-ASIS). arXiv:2608.28966.
- Goncalves et al. (2024). Odyssey 2024 Speech Emotion Recognition Challenge: Dataset, Baseline Framework, and Results.
- Jing and Laban (2026). Incongruence-Aware Evaluation of Multimodal Speech Emotion Recognition in Audio Large Language Models. arXiv:2610.40883.
- Debaupte et al. (2026). VocalAffectBench: Evaluating Vocal Emotion Recognition in AI Audio Models. Dataset, besimple-ai/vocal-affect-bench on Hugging Face. arXiv:2608.28932.
- Liu et al. (2022). Make Acoustic and Visual Cues Matter: CH-SIMS v2.0 Dataset and AV-Mixup Consistent Module. *ICMI*. arXiv:2209.02604.
- Nguyen et al. (2023). EXPRESSO: A Benchmark and Analysis of Discrete Expressive Speech Resynthesis. *Interspeech*.
- Panayotov et al. (2015). Librispeech: An ASR corpus based on public domain audio books. *ICASSP*.
