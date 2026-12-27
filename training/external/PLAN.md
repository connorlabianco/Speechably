# External tests of the shipped voice model
Written 26 December 2026 (Pacific), after reading both data cards and counting labels, before any model score existed.
Nothing is trained, tuned or picked on these data. Whatever comes out is reported.

Model under test: the file the app ships, `export/tone/tone_q4.onnx` (version tone-1, 4-bit). Its "tone" output is the current
version; its "vad" output is the previous fast version (version 2). No threshold is used anywhere below.

## Test A. Unhappy, neutral or happy voice, against published systems
- Data: VocalAffectBench, 280 human recordings, 52 speaker accounts, recorded May to June 2026.
- Who decided the right answer: the emotion the speaker was told to perform, checked by one reviewer. Acted speech.
- Grouping: the benchmark paper's own valence view. angry, disgusted, fearful, sad = negative; happy = positive; neutral; surprised left out. 240 clips.
- Reading: the app's own code cuts the clip into windows of at most 10 s at pauses and averages the three probabilities by length. The answer is the largest one.
- Main measure: balanced accuracy, the mean of the three groups' recall. Guessing or always giving one answer scores 1/3. Plain accuracy is
  also given because the paper uses it, but always answering "negative" already scores 160/240.
- Rivals: the ten systems whose answers are published with the benchmark, same clips, same grouping. The paper's mapping is used as published.
- Shortcuts: the words alone (Whisper base.en and the app's words model), loudness alone, length alone.
- Also: AUROC, negative against positive, for the current version, the previous fast version and the larger server model.
- 95% ranges: clips resampled within group, 10,000 draws. The release hides which clips share a speaker, so the ranges are too narrow.

## Test B. Voice against words, both rated by people
- Data: CH-SIMS v2.0 (Liu et al. 2022), 4,402 clips with labels. TV, film, interviews, talk shows, vlogs. Mandarin.
- Who decided the right answer: seven raters. For the voice they heard the clip with the words blurred. For the words they saw only the transcript.
- A rater-labelled mismatch between voice tone and word tone: the two ratings have opposite signs. A match: the same sign. Clips with a 0 on either side are left out.
- Score: -(happy - unhappy from the app's voice model) x the sign of the raters' word rating. The raters' word rating stands in for the app's words
  model, which reads only English. So this tests the voice half of the feature, not the whole app.
- Main measure: AUROC, mismatch above match, the four voice and word combinations counted equally, so the words alone score 0.5 by construction.
- Second measure: share of variation in the raters' voice rating explained beyond their word rating (ridge regression, 5 folds, videos kept together).
- Rivals: previous fast version, larger server model, loudness, length.
- 95% ranges: videos resampled (145), 10,000 draws. Paired for differences.
- Reported apart: by train, valid, test part of the release; clips by source video.

## What each result would mean
- B range above 0.5: the voice reading carries over to speech it was not acted for the model, in another language. It would not show that the app works on English talks.
- B range including 0.5: no evidence that it carries over. The README says so.
- A: how the shipped model ranks on one public set of acted voices. It says nothing about real talks.
## Known weaknesses
Mandarin, and the voice model learned from English. Much of B is acted for television. Blurring the words may also blur the voice.

## Clarified before any score existed (26 December 2026)
- Test B, comparing models: the previous fast version, the server model, loudness and length have no natural zero, so "opposite to the words" cannot be
  read from their sign. They are compared with the current version by ranking inside positive words and inside negative words, averaged. The main measure
  for the current version stays as written above.
- A clip in which the app's speech detector finds no speech is kept, scored whole, and counted.
- Bootstrap: 2,000 draws where each draw ranks thousands of clips, 10,000 elsewhere.
