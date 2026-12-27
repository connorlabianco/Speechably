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

**Voice against words, rated by people.** CH-SIMS v2.0 (Liu et al. 2022): {{external/rated_voices/clips_labelled|int}} clips from {{external/rated_voices/videos|int}} videos: films, TV series, interviews and vlogs, in Mandarin. Raters
judged the voice with the words blurred, and the words from the transcript alone. In {{external/rated_voices/opposite_signs|int}} clips the two ratings have opposite signs: these are the rater-labelled mismatches. In
{{external/rated_voices/same_sign|int}} they have the same sign. The app's words model reads only English, so the raters' word rating takes its place, and this tests the voice half alone.

- **The score is above chance and weak:** AUROC **{{external/rated_voices/main_auroc/auroc|.3f}}**, 95% CI {{external/rated_voices/main_auroc/ci95|.3f}}, videos resampled. The four combinations count equally, so the words alone score 0.5.
- **It is not measurably better than version 2,** as the table shows. The large gain on acted and synthetic speech (sections 2 and 3) did not show up here.

| Ranked inside positive and inside negative words | AUROC [95% CI] | Positive words | Negative words | Current version minus this [95% CI] | Raters' voice rating explained beyond their word rating, in percent |
| --- | --- | --- | --- | --- | --- |
| **Current version** | {{external/rated_voices/compared_inside_word_tone/current version/auroc|.3f}} {{external/rated_voices/compared_inside_word_tone/current version/ci95|.3f}} | {{external/rated_voices/compared_inside_word_tone/current version/positive_words|.3f}} | {{external/rated_voices/compared_inside_word_tone/current version/negative_words|.3f}} |  | {{external/rated_voices/voice_rating_explained_beyond_words/current version/added|pct1}} {{external/rated_voices/voice_rating_explained_beyond_words/current version/ci95|pct1}} |
| Version 2, fast | {{external/rated_voices/compared_inside_word_tone/previous fast version/auroc|.3f}} {{external/rated_voices/compared_inside_word_tone/previous fast version/ci95|.3f}} | {{external/rated_voices/compared_inside_word_tone/previous fast version/positive_words|.3f}} | {{external/rated_voices/compared_inside_word_tone/previous fast version/negative_words|.3f}} | {{external/rated_voices/compared_inside_word_tone/previous fast version/current_minus_this/0|+.3f}} [{{external/rated_voices/compared_inside_word_tone/previous fast version/current_minus_this/1|.3f}}, {{external/rated_voices/compared_inside_word_tone/previous fast version/current_minus_this/2|.3f}}] | {{external/rated_voices/voice_rating_explained_beyond_words/previous fast version/added|pct1}} {{external/rated_voices/voice_rating_explained_beyond_words/previous fast version/ci95|pct1}} |
| Version 2, accurate | {{external/rated_voices/compared_inside_word_tone/server model/auroc|.3f}} {{external/rated_voices/compared_inside_word_tone/server model/ci95|.3f}} | {{external/rated_voices/compared_inside_word_tone/server model/positive_words|.3f}} | {{external/rated_voices/compared_inside_word_tone/server model/negative_words|.3f}} | {{external/rated_voices/compared_inside_word_tone/server model/current_minus_this/0|+.3f}} [{{external/rated_voices/compared_inside_word_tone/server model/current_minus_this/1|.3f}}, {{external/rated_voices/compared_inside_word_tone/server model/current_minus_this/2|.3f}}] | {{external/rated_voices/voice_rating_explained_beyond_words/server model/added|pct1}} {{external/rated_voices/voice_rating_explained_beyond_words/server model/ci95|pct1}} |
| Loudness alone | {{external/rated_voices/compared_inside_word_tone/loudness/auroc|.3f}} {{external/rated_voices/compared_inside_word_tone/loudness/ci95|.3f}} | {{external/rated_voices/compared_inside_word_tone/loudness/positive_words|.3f}} | {{external/rated_voices/compared_inside_word_tone/loudness/negative_words|.3f}} | {{external/rated_voices/compared_inside_word_tone/loudness/current_minus_this/0|+.3f}} [{{external/rated_voices/compared_inside_word_tone/loudness/current_minus_this/1|.3f}}, {{external/rated_voices/compared_inside_word_tone/loudness/current_minus_this/2|.3f}}] |  |
| Length alone | {{external/rated_voices/compared_inside_word_tone/length/auroc|.3f}} {{external/rated_voices/compared_inside_word_tone/length/ci95|.3f}} | {{external/rated_voices/compared_inside_word_tone/length/positive_words|.3f}} | {{external/rated_voices/compared_inside_word_tone/length/negative_words|.3f}} | {{external/rated_voices/compared_inside_word_tone/length/current_minus_this/0|+.3f}} [{{external/rated_voices/compared_inside_word_tone/length/current_minus_this/1|.3f}}, {{external/rated_voices/compared_inside_word_tone/length/current_minus_this/2|.3f}}] |  |

What could make this wrong: the voice model learned from English, much of the set is acted for television, and blurring the words may blur the voice too.

**Naming the tone of a voice, against published systems.** VocalAffectBench (Debaupte et al. 2026): {{external/acted_voices/clips|int}} English recordings by people asked to perform an emotion, checked by
one reviewer. Angry, disgusted, fearful and sad count as unhappy. Balanced accuracy is the mean of the three shares found, so guessing scores 0.33. The other systems' answers are the
ones published with the dataset.

| System | Balanced accuracy [95% CI] | Unhappy found | Neutral found | Happy found | Speechably minus this [95% CI] |
| --- | --- | --- | --- | --- | --- |
| `hopper_audio_perception_1` | {{external/acted_voices/systems/hopper_audio_perception_1/balanced_accuracy|.3f}} {{external/acted_voices/systems/hopper_audio_perception_1/ci95|.3f}} | {{external/acted_voices/systems/hopper_audio_perception_1/recall/negative|pct1}} | {{external/acted_voices/systems/hopper_audio_perception_1/recall/neutral|pct1}} | {{external/acted_voices/systems/hopper_audio_perception_1/recall/positive|pct1}} | {{external/acted_voices/systems/hopper_audio_perception_1/speechably_minus_this/0|+.3f}} [{{external/acted_voices/systems/hopper_audio_perception_1/speechably_minus_this/1|.3f}}, {{external/acted_voices/systems/hopper_audio_perception_1/speechably_minus_this/2|.3f}}] |
| `oruk_resonance_2` | {{external/acted_voices/systems/oruk_resonance_2/balanced_accuracy|.3f}} {{external/acted_voices/systems/oruk_resonance_2/ci95|.3f}} | {{external/acted_voices/systems/oruk_resonance_2/recall/negative|pct1}} | {{external/acted_voices/systems/oruk_resonance_2/recall/neutral|pct1}} | {{external/acted_voices/systems/oruk_resonance_2/recall/positive|pct1}} | {{external/acted_voices/systems/oruk_resonance_2/speechably_minus_this/0|+.3f}} [{{external/acted_voices/systems/oruk_resonance_2/speechably_minus_this/1|.3f}}, {{external/acted_voices/systems/oruk_resonance_2/speechably_minus_this/2|.3f}}] |
| `gemini_3_8_flash` | {{external/acted_voices/systems/gemini_3_8_flash/balanced_accuracy|.3f}} {{external/acted_voices/systems/gemini_3_8_flash/ci95|.3f}} | {{external/acted_voices/systems/gemini_3_8_flash/recall/negative|pct1}} | {{external/acted_voices/systems/gemini_3_8_flash/recall/neutral|pct1}} | {{external/acted_voices/systems/gemini_3_8_flash/recall/positive|pct1}} | {{external/acted_voices/systems/gemini_3_8_flash/speechably_minus_this/0|+.3f}} [{{external/acted_voices/systems/gemini_3_8_flash/speechably_minus_this/1|.3f}}, {{external/acted_voices/systems/gemini_3_8_flash/speechably_minus_this/2|.3f}}] |
| `gemini_3_5_flash` | {{external/acted_voices/systems/gemini_3_5_flash/balanced_accuracy|.3f}} {{external/acted_voices/systems/gemini_3_5_flash/ci95|.3f}} | {{external/acted_voices/systems/gemini_3_5_flash/recall/negative|pct1}} | {{external/acted_voices/systems/gemini_3_5_flash/recall/neutral|pct1}} | {{external/acted_voices/systems/gemini_3_5_flash/recall/positive|pct1}} | {{external/acted_voices/systems/gemini_3_5_flash/speechably_minus_this/0|+.3f}} [{{external/acted_voices/systems/gemini_3_5_flash/speechably_minus_this/1|.3f}}, {{external/acted_voices/systems/gemini_3_5_flash/speechably_minus_this/2|.3f}}] |
| `hume_prosody` | {{external/acted_voices/systems/hume_prosody/balanced_accuracy|.3f}} {{external/acted_voices/systems/hume_prosody/ci95|.3f}} | {{external/acted_voices/systems/hume_prosody/recall/negative|pct1}} | {{external/acted_voices/systems/hume_prosody/recall/neutral|pct1}} | {{external/acted_voices/systems/hume_prosody/recall/positive|pct1}} | {{external/acted_voices/systems/hume_prosody/speechably_minus_this/0|+.3f}} [{{external/acted_voices/systems/hume_prosody/speechably_minus_this/1|.3f}}, {{external/acted_voices/systems/hume_prosody/speechably_minus_this/2|.3f}}] |
| `tr_qwen3_5_omni_plus` | {{external/acted_voices/systems/tr_qwen3_5_omni_plus/balanced_accuracy|.3f}} {{external/acted_voices/systems/tr_qwen3_5_omni_plus/ci95|.3f}} | {{external/acted_voices/systems/tr_qwen3_5_omni_plus/recall/negative|pct1}} | {{external/acted_voices/systems/tr_qwen3_5_omni_plus/recall/neutral|pct1}} | {{external/acted_voices/systems/tr_qwen3_5_omni_plus/recall/positive|pct1}} | {{external/acted_voices/systems/tr_qwen3_5_omni_plus/speechably_minus_this/0|+.3f}} [{{external/acted_voices/systems/tr_qwen3_5_omni_plus/speechably_minus_this/1|.3f}}, {{external/acted_voices/systems/tr_qwen3_5_omni_plus/speechably_minus_this/2|.3f}}] |
| `modal_inkling` | {{external/acted_voices/systems/modal_inkling/balanced_accuracy|.3f}} {{external/acted_voices/systems/modal_inkling/ci95|.3f}} | {{external/acted_voices/systems/modal_inkling/recall/negative|pct1}} | {{external/acted_voices/systems/modal_inkling/recall/neutral|pct1}} | {{external/acted_voices/systems/modal_inkling/recall/positive|pct1}} | {{external/acted_voices/systems/modal_inkling/speechably_minus_this/0|+.3f}} [{{external/acted_voices/systems/modal_inkling/speechably_minus_this/1|.3f}}, {{external/acted_voices/systems/modal_inkling/speechably_minus_this/2|.3f}}] |
| `inworld_voice_profile` | {{external/acted_voices/systems/inworld_voice_profile/balanced_accuracy|.3f}} {{external/acted_voices/systems/inworld_voice_profile/ci95|.3f}} | {{external/acted_voices/systems/inworld_voice_profile/recall/negative|pct1}} | {{external/acted_voices/systems/inworld_voice_profile/recall/neutral|pct1}} | {{external/acted_voices/systems/inworld_voice_profile/recall/positive|pct1}} | {{external/acted_voices/systems/inworld_voice_profile/speechably_minus_this/0|+.3f}} [{{external/acted_voices/systems/inworld_voice_profile/speechably_minus_this/1|.3f}}, {{external/acted_voices/systems/inworld_voice_profile/speechably_minus_this/2|.3f}}] |
| **Speechably, 4-bit voice model** | **{{external/acted_voices/systems/speechably/balanced_accuracy|.3f}}** {{external/acted_voices/systems/speechably/ci95|.3f}} | {{external/acted_voices/systems/speechably/recall/negative|pct1}} | {{external/acted_voices/systems/speechably/recall/neutral|pct1}} | {{external/acted_voices/systems/speechably/recall/positive|pct1}} |  |
| `tr_voxtral_small` | {{external/acted_voices/systems/tr_voxtral_small/balanced_accuracy|.3f}} {{external/acted_voices/systems/tr_voxtral_small/ci95|.3f}} | {{external/acted_voices/systems/tr_voxtral_small/recall/negative|pct1}} | {{external/acted_voices/systems/tr_voxtral_small/recall/neutral|pct1}} | {{external/acted_voices/systems/tr_voxtral_small/recall/positive|pct1}} | {{external/acted_voices/systems/tr_voxtral_small/speechably_minus_this/0|+.3f}} [{{external/acted_voices/systems/tr_voxtral_small/speechably_minus_this/1|.3f}}, {{external/acted_voices/systems/tr_voxtral_small/speechably_minus_this/2|.3f}}] |
| `openai_realtime` | {{external/acted_voices/systems/openai_realtime/balanced_accuracy|.3f}} {{external/acted_voices/systems/openai_realtime/ci95|.3f}} | {{external/acted_voices/systems/openai_realtime/recall/negative|pct1}} | {{external/acted_voices/systems/openai_realtime/recall/neutral|pct1}} | {{external/acted_voices/systems/openai_realtime/recall/positive|pct1}} | {{external/acted_voices/systems/openai_realtime/speechably_minus_this/0|+.3f}} [{{external/acted_voices/systems/openai_realtime/speechably_minus_this/1|.3f}}, {{external/acted_voices/systems/openai_realtime/speechably_minus_this/2|.3f}}] |
| Speechably's words model alone | {{external/acted_voices/systems/words alone/balanced_accuracy|.3f}} {{external/acted_voices/systems/words alone/ci95|.3f}} | {{external/acted_voices/systems/words alone/recall/negative|pct1}} | {{external/acted_voices/systems/words alone/recall/neutral|pct1}} | {{external/acted_voices/systems/words alone/recall/positive|pct1}} | {{external/acted_voices/systems/words alone/speechably_minus_this/0|+.3f}} [{{external/acted_voices/systems/words alone/speechably_minus_this/1|.3f}}, {{external/acted_voices/systems/words alone/speechably_minus_this/2|.3f}}] |

- **Speechably ranks {{external/acted_voices/place/rank|int}}th of {{external/acted_voices/place/of|int}}.** Clearly better: {{external/acted_voices/place/clearly_better|int}}. Too close to call: the other {{external/acted_voices/place/no_clear_difference|int}}. Speechably's voice model is {{tone_model/browser_model/voice_mib|int}} MiB and runs in a browser.
- **It says "neutral" too often.** It finds only {{external/acted_voices/recall_by_emotion/angry|pct}} of angry voices. Its order is better than its label: a happy voice gets a happier score than an unhappy one with AUROC
  {{external/acted_voices/happy_above_unhappy_auroc/current version/auroc|.3f}} {{external/acted_voices/happy_above_unhappy_auroc/current version/ci95|.3f}}, against {{external/acted_voices/happy_above_unhappy_auroc/words alone/auroc|.3f}} for the words alone and {{external/acted_voices/happy_above_unhappy_auroc/previous fast version/auroc|.3f}} for version 2.
- What could make this wrong: the release hides which clips share a speaker, so the intervals are too narrow, and the recordings are acted.

`training/external/`, `reports/external.json`.

## 2. Reading the voice without reading the words

**Question.** Speech emotion models are trained on speech where tone and words usually agree. Does the voice score partly read the words?

**Data.** CREMA-ASIS (Chen et al. 2026): synthetic voices that say positive, neutral and negative sentences in five styles, so tone and
words vary separately. Fitted on {{voice_head/speakers_fitted}} speakers, chosen on {{voice_head/development/speakers}}, tested once on
{{voice_head/test/speakers}} others: {{voice_head/test/mismatches|int}} built-in mismatches and {{voice_head/test/matches|int}} matches.
The right answer is the style and the sentence tone each clip was made with. The methods and the measure
were written down before anything was fitted. The four voice and word combinations count equally, so the words alone score 0.5.

| Method (fast voice model) | AUROC, built-in mismatch above match [95% CI] | Gain over version 2 [95% CI] | Voice score reads the words |
| --- | --- | --- | --- |
| Words alone | {{voice_head/test_results/Words alone/auroc|.3f}} {{voice_head/test_results/Words alone/ci95|.3f}} | | |
| Clip length alone | {{voice_head/test_results/Clip length alone/auroc|.3f}} {{voice_head/test_results/Clip length alone/ci95|.3f}} | | |
| Voice alone | {{voice_head/test_results/Voice alone/auroc|.3f}} {{voice_head/test_results/Voice alone/ci95|.3f}} | | |
| Version 2, as shipped | {{voice_head/test_results/Version 2, as shipped/auroc|.3f}} {{voice_head/test_results/Version 2, as shipped/ci95|.3f}} | | {{voice_head/test_results/Version 2, as shipped/reads_the_words_auroc|.3f}} |
| Final voice scores, refitted | {{voice_head/test_results/Final voice scores, refitted/auroc|.3f}} {{voice_head/test_results/Final voice scores, refitted/ci95|.3f}} | {{voice_head/test_results/Final voice scores, refitted/gain|+.3f}} {{voice_head/test_results/Final voice scores, refitted/gain_ci95|.3f}} | {{voice_head/test_results/Final voice scores, refitted/reads_the_words_auroc|.3f}} |
| Final voice scores, corrected for the words | {{voice_head/test_results/Final voice scores, corrected for the words/auroc|.3f}} {{voice_head/test_results/Final voice scores, corrected for the words/ci95|.3f}} | {{voice_head/test_results/Final voice scores, corrected for the words/gain|+.3f}} {{voice_head/test_results/Final voice scores, corrected for the words/gain_ci95|.3f}} | {{voice_head/test_results/Final voice scores, corrected for the words/reads_the_words_auroc|.3f}} |
| How unusual the voice is for these words | {{voice_head/test_results/How unusual the voice is for these words/auroc|.3f}} {{voice_head/test_results/How unusual the voice is for these words/ci95|.3f}} | {{voice_head/test_results/How unusual the voice is for these words/gain|+.3f}} {{voice_head/test_results/How unusual the voice is for these words/gain_ci95|.3f}} | {{voice_head/test_results/How unusual the voice is for these words/reads_the_words_auroc|.3f}} |
| One classifier on voice, words and their products | {{voice_head/test_results/One classifier on voice, words and their products/auroc|.3f}} {{voice_head/test_results/One classifier on voice, words and their products/ci95|.3f}} | {{voice_head/test_results/One classifier on voice, words and their products/gain|+.3f}} {{voice_head/test_results/One classifier on voice, words and their products/gain_ci95|.3f}} | |
| **Linear classifier on the voice model's inner features (chosen on development speakers)** | **{{voice_head/shipped_choice/auroc|.3f}}** {{voice_head/shipped_choice/ci95|.3f}} | **{{voice_head/shipped_choice/gain|+.3f}}** {{voice_head/shipped_choice/gain_ci95|.3f}} | {{voice_head/shipped_choice/reads_the_words_auroc|.3f}} |

The last column holds the speaking style fixed and asks whether the voice score still tells positive from negative sentences. 0.5 means
it does not. Version 2's score did, and the old benchmark (section 5) hid it, because its voices spoke only neutral sentences.

The shipped model builds on the last row. It reads three groups of middle layers instead of the last ones, uses a small network, and
adds a neutral class with audiobook readers as neutral examples (`training/distill/fit_tone.py`). Those later choices were made on
development speakers and were not each scored on a test set, so no separate gain is claimed for them.

What could make this wrong: the voices are synthetic, and the voice model had heard the original recordings of 4 of the 14 test speakers
while it was distilled. `training/distill/compare_heads.py`.

## 3. The shipped voice model on acted speech

**Data.** Five voices that played no part in development: two Expresso speakers and three EmoV-DB speakers, {{tone_model/final_test/mismatches}} built-in mismatches and
{{tone_model/final_test/matches}} matches. The voice side of the right answer is the style the speaker was told to use. The words side is
the label of another published model (`{{tone_model/final_test/words_label}}`), so on that side the score is agreement with a model, not with
people. The test was scored once.

| | Version 2, fast | Version 2, accurate | **Fixed before the test** | Live in the app (chosen afterwards) |
| --- | --- | --- | --- | --- |
| AUROC, built-in mismatch above match | {{tone_model/final_test/version_2_fast/auroc|.3f}} | {{tone_model/final_test/version_2_accurate/auroc|.3f}} | **{{tone_model/final_test/fixed_in_advance/auroc|.3f}}** | {{tone_model/final_test/live/auroc|.3f}} |
| 95% CI, voices and sentences resampled | {{tone_model/final_test/version_2_fast/ci95|.3f}} | {{tone_model/final_test/version_2_accurate/ci95|.3f}} | {{tone_model/final_test/fixed_in_advance/ci95|.3f}} | {{tone_model/final_test/live/ci95|.3f}} |
| Gain over version 2, fast | | | {{tone_model/final_test/fixed_in_advance/gain_over_version_2|+.3f}} {{tone_model/final_test/fixed_in_advance/gain_ci95|.3f}} | {{tone_model/final_test/live/gain_over_version_2|+.3f}} {{tone_model/final_test/live/gain_ci95|.3f}} |
| Each voice | {{tone_model/final_test/version_2_fast/by_voice|.3f}} | {{tone_model/final_test/version_2_accurate/by_voice|.3f}} | {{tone_model/final_test/fixed_in_advance/by_voice|.3f}} | {{tone_model/final_test/live/by_voice|.3f}} |
| Built-in mismatches flagged | {{tone_model/final_test/version_2_fast/mismatches_flagged|pct}} | {{tone_model/final_test/version_2_accurate/mismatches_flagged|pct}} | {{tone_model/final_test/fixed_in_advance/mismatches_flagged|pct}} | {{tone_model/final_test/live/mismatches_flagged|pct}} |
| Matches flagged | {{tone_model/final_test/version_2_fast/matches_flagged|pct}} | {{tone_model/final_test/version_2_accurate/matches_flagged|pct}} | {{tone_model/final_test/fixed_in_advance/matches_flagged|pct}} | {{tone_model/final_test/live/matches_flagged|pct}} |
| Neutral lines flagged, six voices | {{tone_model/final_test/version_2_fast/neutral_flagged|pct}} | {{tone_model/final_test/version_2_accurate/neutral_flagged|pct}} | {{tone_model/final_test/fixed_in_advance/neutral_flagged|pct}} | {{tone_model/final_test/live/neutral_flagged|pct}} |
| EMIS, other synthetic voices, AUROC | {{tone_model/final_test/version_2_fast/other_synthetic_voices_auroc|.3f}} | {{tone_model/final_test/version_2_accurate/other_synthetic_voices_auroc|.3f}} | {{tone_model/final_test/fixed_in_advance/other_synthetic_voices_auroc|.3f}} | {{tone_model/final_test/live/other_synthetic_voices_auroc|.3f}} |

- **Which number to quote.** The version fixed before the test. The live app leaves out one step, an adjustment to each speaker's usual
  score. That choice was made after seeing these results, so its score is not a clean test.
- **What the live choice cost.** It flags fewer neutral lines and also finds fewer built-in mismatches.
- **The cutoffs are a design choice.** They were set on synthetic and acted voices to meet targets that were picked, not
  measured. The AUROC does not depend on them. The share of flags that are right is not reported, because it depends on
  how common real mismatches between voice tone and word tone are, and nobody has measured that.
- **What could make this wrong.** Actors told to sound angry may be easier to hear than people giving a talk, and the words model that labelled the test
  dropped every line it was unsure about.
- The final sets are used up. A later version needs new recordings.

**Compressed for the browser.** The voice model is stored in 4 bits ({{tone_model/browser_model/voice_mib}} MiB). The rule: {{tone_model/browser_model/rule}}. It passed.

| Live version | Full precision | In the browser |
| --- | --- | --- |
| AUROC, built-in mismatch above match | {{tone_model/browser_model/full_precision/auroc|.3f}} | {{tone_model/browser_model/compressed/auroc|.3f}} |
| Built-in mismatches flagged | {{tone_model/browser_model/full_precision/mismatches_flagged|pct}} | {{tone_model/browser_model/compressed/mismatches_flagged|pct}} |
| Matches flagged | {{tone_model/browser_model/full_precision/matches_flagged|pct1}} | {{tone_model/browser_model/compressed/matches_flagged|pct1}} |
| Label changes, acted lines | | {{tone_model/browser_model/label_changes/expresso_final|pct}} |
| Label changes, audiobook lines | | {{tone_model/browser_model/label_changes/librispeech_clean|pct1}} |

**Everyday video, CMU-MOSEI.** {{tone_model/real_speech_mosei/clips|int}} clips from {{tone_model/real_speech_mosei/videos}} YouTube videos of people talking. People rated the overall
sentiment while watching, so the right answer mixes face, voice and words. The words alone explain {{tone_model/real_speech_mosei/words_alone|pct}} of the variation. The question is how much the voice adds.

| Voice score | Variation explained beyond the words [95% CI], in percent |
| --- | --- |
| Fixed before the test | {{tone_model/real_speech_mosei/fixed_in_advance/added|pct1}} {{tone_model/real_speech_mosei/fixed_in_advance/ci95|pct1}} |
| Live in the app | {{tone_model/real_speech_mosei/live/added|pct1}} {{tone_model/real_speech_mosei/live/ci95|pct1}} |
| Version 2, fast | {{tone_model/real_speech_mosei/version_2_fast/added|pct1}} {{tone_model/real_speech_mosei/version_2_fast/ci95|pct1}} |
| Version 2, accurate | {{tone_model/real_speech_mosei/version_2_accurate/added|pct1}} {{tone_model/real_speech_mosei/version_2_accurate/ci95|pct1}} |

The current versions show no benefit here. Version 2 adds a little, but its voice score also reads the words (section 2), so its gain cannot be credited to tone.

## 4. Words model

RoBERTa-base with mean pooling, fine-tuned here on EmoBank (Buechel & Hahn 2017): {{words_model/sentences/train|int}} training sentences, {{words_model/sentences/dev}} to
choose the epoch, {{words_model/sentences/test|int}} for the test (`training/finetune_text_vad.py`). The right answer is people's ratings of real written sentences. The baseline
is ridge regression on word and character counts, tuned on the same development sentences (`training/text_baseline.py`).

| Agreement with people (CCC, 1 is perfect) [95% CI] | Baseline | RoBERTa | Gain |
| --- | --- | --- | --- |
| Valence: negative to positive | {{words_model/test_ccc/valence/baseline|.3f}} {{words_model/test_ccc/valence/baseline_ci95|.3f}} | **{{words_model/test_ccc/valence/fine_tuned|.3f}}** {{words_model/test_ccc/valence/fine_tuned_ci95|.3f}} | {{words_model/test_ccc/valence/gain|+.3f}} {{words_model/test_ccc/valence/gain_ci95|.3f}} |
| Arousal: calm to excited | {{words_model/test_ccc/arousal/baseline|.3f}} {{words_model/test_ccc/arousal/baseline_ci95|.3f}} | {{words_model/test_ccc/arousal/fine_tuned|.3f}} {{words_model/test_ccc/arousal/fine_tuned_ci95|.3f}} | {{words_model/test_ccc/arousal/gain|+.3f}} {{words_model/test_ccc/arousal/gain_ci95|.3f}} |
| Dominance: controlled to in control | {{words_model/test_ccc/dominance/baseline|.3f}} {{words_model/test_ccc/dominance/baseline_ci95|.3f}} | {{words_model/test_ccc/dominance/fine_tuned|.3f}} {{words_model/test_ccc/dominance/fine_tuned_ci95|.3f}} | {{words_model/test_ccc/dominance/gain|+.3f}} {{words_model/test_ccc/dominance/gain_ci95|.3f}} |

What could make this wrong: the sentences come from news, blogs, essays and fiction, not from talks.

## 5. Version 2, kept on the optional Python server

**The benchmark.** Happy, angry, disgusted, fearful and sad CREMA-D clips paired with clearly positive or negative EmoBank sentences: {{version_2/info/test_pairs|int}} pairs, {{version_2/info/test_speakers}}
speakers who are not in the {{version_2/info/calib_speakers}} calibration speakers. The voice label is a unanimous vote of listeners who heard the audio only.

| Method | AUROC, built-in mismatch above match [95% CI] |
| --- | --- |
| Distance between voice and words, after Jing and Laban (2026), hand-set values | {{version_2/methods/v1_shipped/auroc|.3f}} {{version_2/methods/v1_shipped/ci95|.3f}} |
| The same, fitted | {{version_2/methods/v1_calibrated/auroc|.3f}} {{version_2/methods/v1_calibrated/ci95|.3f}} |
| Gap in valence | {{version_2/methods/baseline_valence_gap/auroc|.3f}} {{version_2/methods/baseline_valence_gap/ci95|.3f}} |
| How unusual the voice is for these words | {{version_2/methods/v2_residual_learned_weights/auroc|.3f}} {{version_2/methods/v2_residual_learned_weights/ci95|.3f}} |
| Calibrated chance that the two disagree (shipped) | {{version_2/methods/v2_polarity/auroc|.3f}} {{version_2/methods/v2_polarity/ci95|.3f}} |

**Why this score should not be quoted.** {{version_2/shortcut/unhappy_voice_share|pct1}} of the voices are unhappy, so a positive sentence is nearly always a built-in mismatch. The words
alone, with the voice ignored, score {{version_2/shortcut/words_alone|.3f}}. With the four combinations counted equally, version 2 scores {{version_2/shortcut/equal_cells|.3f}} and the words alone
{{version_2/shortcut/words_alone_equal_cells|.3f}} (`training/check_shortcut.py`). Every other test on this page counts them equally from the start.

**The server's voice model** (`{{voice_server/model}}`, a published model used unchanged) against what listeners heard in the audio alone:
{{voice_server/clips|int}} CREMA-D clips, {{voice_server/speakers}} speakers.

| | Contrast | AUROC [95% CI] | Median speaker | Worst speaker |
| --- | --- | --- | --- | --- |
| Arousal | anger, fear, happy against sad, neutral | {{voice_server/arousal/auroc|.3f}} {{voice_server/arousal/ci95|.3f}} | {{voice_server/arousal/speaker_median|.3f}} | {{voice_server/arousal/speaker_worst|.3f}} |
| Valence | happy against anger, disgust, fear, sad | {{voice_server/valence/auroc|.3f}} {{voice_server/valence/ci95|.3f}} | {{voice_server/valence/speaker_median|.3f}} | {{voice_server/valence/speaker_worst|.3f}} |
| Dominance | anger against fear, sad | {{voice_server/dominance/auroc|.3f}} {{voice_server/dominance/ci95|.3f}} | {{voice_server/dominance/speaker_median|.3f}} | {{voice_server/dominance/speaker_worst|.3f}} |

**Sarcasm on television, MUStARD.** {{mustard/utterances}} lines, {{mustard/sarcastic}} marked sarcastic by the people who built the set. Version 2 was applied unchanged. Its score is
at chance, {{mustard/methods/v2_polarity/auroc|.3f}} {{mustard/methods/v2_polarity/ci95|.3f}}. How unusual the voice is for the words does better, {{mustard/methods/v2_residual/auroc|.3f}} {{mustard/methods/v2_residual/ci95|.3f}}. The reason: sarcastic
lines here sound more positive, not less (voice alone, lower is more negative: {{mustard/methods/voice_valence_only/auroc|.3f}}). So the app does not claim to detect sarcasm. The current model has not
been tested on this set.

## 6. Speed

{{tone_model/real_browser/machine}}. One run each.

| Recording | Total | Transcript | Voice | Peak memory |
| --- | --- | --- | --- | --- |
| {{tone_model/real_browser/speed/0/recording_s}} s | {{tone_model/real_browser/speed/0/total_s}} s | {{tone_model/real_browser/speed/0/transcribe_s}} s | {{tone_model/real_browser/speed/0/voice_s}} s | {{tone_model/real_browser/speed/0/peak_gb}} GB |
| {{tone_model/real_browser/speed/1/recording_s}} s | {{tone_model/real_browser/speed/1/total_s}} s | {{tone_model/real_browser/speed/1/transcribe_s}} s | {{tone_model/real_browser/speed/1/voice_s}} s | {{tone_model/real_browser/speed/1/peak_gb}} GB |
| {{tone_model/real_browser/speed/2/recording_s}} s | {{tone_model/real_browser/speed/2/total_s}} s | {{tone_model/real_browser/speed/2/transcribe_s}} s | {{tone_model/real_browser/speed/2/voice_s}} s | {{tone_model/real_browser/speed/2/peak_gb}} GB |

These cores belong to a server processor. Laptops and phones have not been measured. Of {{tone_model/real_browser/known_synthetic_lines/of}} known synthetic lines run through the real browser,
{{tone_model/real_browser/known_synthetic_lines/expected_label}} got the expected label and the other "can't tell".

## 7. The coach's research search

**Question.** When a speaker asks something, is a research note that helps among the three the coach receives?

**Data.** {{coach_search/notes}} notes (`frontend/src/studio/coachNotes.json`) and 310 real question titles from five Stack Exchange sites (CC BY-SA). The right answers, which notes
help which question, were written by a language model in one pass before any search was run. **No person has checked them.** The method was chosen on
40% of the questions and scored once on the rest: [plan](../reports/coach/plan.md).

| Method, {{coach_search/questions/test/0}} unseen questions with a useful note | Useful note in the top three [95% CI] | MRR@10 |
| --- | --- | --- |
| Keyword search (BM25) | {{coach_search/test/keyword/hit_at_3/0|.3f}} [{{coach_search/test/keyword/hit_at_3/1|.3f}}, {{coach_search/test/keyword/hit_at_3/2|.3f}}] | {{coach_search/test/keyword/mrr_at_10/0|.3f}} |
| all-MiniLM-L6-v2 | {{coach_search/test/all-MiniLM-L6-v2/hit_at_3/0|.3f}} [{{coach_search/test/all-MiniLM-L6-v2/hit_at_3/1|.3f}}, {{coach_search/test/all-MiniLM-L6-v2/hit_at_3/2|.3f}}] | {{coach_search/test/all-MiniLM-L6-v2/mrr_at_10/0|.3f}} |
| bge-small-en-v1.5 | {{coach_search/test/bge-small-en-v1.5/hit_at_3/0|.3f}} [{{coach_search/test/bge-small-en-v1.5/hit_at_3/1|.3f}}, {{coach_search/test/bge-small-en-v1.5/hit_at_3/2|.3f}}] | {{coach_search/test/bge-small-en-v1.5/mrr_at_10/0|.3f}} |
| **multi-qa-MiniLM-L6-cos-v1 (used)** | **{{coach_search/test/multi-qa-MiniLM-L6-cos-v1/hit_at_3/0|.3f}}** [{{coach_search/test/multi-qa-MiniLM-L6-cos-v1/hit_at_3/1|.3f}}, {{coach_search/test/multi-qa-MiniLM-L6-cos-v1/hit_at_3/2|.3f}}] | {{coach_search/test/multi-qa-MiniLM-L6-cos-v1/mrr_at_10/0|.3f}} |

The three embedding models are too close to rank.

**Citing only what fits.** With the first instructions, Gemini cited nothing for {{coach_answers/first_run_as_released/nothing_cited_when_none_fits/0}} of {{coach_answers/first_run_as_released/nothing_cited_when_none_fits/1}} questions that no note answers. With the
current ones it cites nothing for {{coach_answers/final_on_the_60%/in_the_app/nothing_cited_when_none_fits/0}} of {{coach_answers/final_on_the_60%/in_the_app/nothing_cited_when_none_fits/1}}. The cost: it cites a useful note for {{coach_answers/final_on_the_60%/in_the_app/useful_note_cited/0}} of {{coach_answers/final_on_the_60%/in_the_app/useful_note_cited/1}} questions that have one, down from
{{coach_answers/first_run_as_released/useful_note_cited/0}}. How citations are counted was changed after the results:
[plan and results](../reports/coach/answers_plan.md).

What could make this wrong: the labels, and the small number of questions.

## 8. How fast is too fast

The app once called any line above 180 words a minute fast. On {{pace/talks}} TED talks ({{pace/hours_of_speech|.0f}} hours), {{pace/without_unknown_sounds/share_over_180|pct}} to {{pace/with_unknown_sounds/share_over_180|pct}} of 15-second stretches are
above that. The app now measures pace over at least {{pace/limits/seconds}} seconds, pauses included, and says "fast stretch" above {{pace/limits/fast}} words a minute, which holds for {{pace/without_unknown_sounds/share_over_fast_in_each_half/1|pct}} to
{{pace/with_unknown_sounds/share_over_fast_in_each_half/1|pct}} of those stretches. This says what is unusual in TED talks. It does not say when listeners stop following. `scripts/pace_reference.py`.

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
