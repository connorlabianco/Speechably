# Listening study and voice sharing

Two features, both **on** for the live site (`env.production` in `frontend/wrangler.jsonc`): the study starts in its pilot
phase, and voice sharing is offered. Set either to `off` and deploy to stop it. The site works the same without them.

| Setting | Values | Effect |
| --- | --- | --- |
| `STUDY` | `off`, `aa`, `pilot`, `main` | Splits new visitors between two opening pages and collects ratings of clips |
| `SHARING` | `off`, `on` | Offers people the choice to share lines of their own voice that they rate |

## Questions

1. **Do the app's flags match what people hear in everyday speech?** Listeners rate meeting recordings: one line the
   model picked, one random line, without being told which. Measure: share rated "something's off", picks minus random.
2. **Do flags on a person's own talk sound off to them, more than random lines do?** Before the results appear, up to
   four of their lines are replayed in random order: two new flags, one flagged only by the previous version, one that
   neither flagged. Measures: new minus random, then new minus the lines only the previous version flagged. This covers
   only talks that have a flag and a comparable plain line.
3. **Does the listening tutorial lead more visitors to analyze their own recording than the sample review does?** A
   standard A/B test: each new visitor gets one page at random. Measure: share who finish an analysis within a week.

Question 1 is the main one. Offline tests used acted speech, and on spontaneous speech they showed no benefit from
the voice (docs/BENCHMARKS.md), so this is the evidence that is missing.

The coach has its own A/B test, with its own plan: [COACH_TEST.md](COACH_TEST.md). People are split for it separately, so the two
tests do not disturb each other.

## How it stays fair

- The server picks the page and the clips. The page knows which clips have a known answer, because it
  says so to the listener. It is never told which everyday clip the model picked, any score, or an answer before the person
  has given theirs.
- Answers unlock only after the clip has played. The first answer counts.
- The two opening clips have known answers. People who miss both are reported separately, never blocked.
- Random lines are matched to the picks on length and on whether the words are good or bad news.
- The least rated everyday clips go out first, so ratings stay even.
- For question 1 the clips are the sample. Some lines sound odder than others whoever listens, and ignoring that would raise
  false alarms far above 5% (tested by simulation).
- A person's own lines are rated before any label is shown.
- The number of people is fixed in advance for each question, in `reports/study_plan.json`. `scripts/study_report.py` hides
  each result until its own number is reached, and then uses exactly the first that many people, so looking again never
  changes an answer.
- People who took part in an earlier phase are left out of the main results. One model version runs per phase.
- "Can't tell" answers count as not off, and their share is reported.

Planned sizes: the smallest tested number of people with about 80% power, from `scripts/study_power.py`. Ranges cover clips
that differ moderately or a lot.

| Share rated off | Question 1, people who rate both clips | Question 2, people who analyze a talk |
| --- | --- | --- |
| 50% against 20% | 80 (94 to 96%) | 30 (86%) |
| 40% against 20% | 150 (79 to 91%) | 100 (97%) |
| 30% against 20% | Out of reach with 28 clips of each kind: 45 to 72% even at 600. With 120 clips, 600 (87 to 94%) | 200 (80%) |

False alarms were 4 to 6% in every case. Only half of visitors get the tutorial, so double the first column for total
visitors. The page test needs 160 visitors for 40% against 20%, and 600 for 30% against 20%. All these percentages are
guesses until the pilot.

## Reactions in the results

While the study runs, people can react to the label of the line they are looking at in the delivery notes.

| Label | Question | Answers |
| --- | --- | --- |
| Mismatch or matched | Do you agree? | Thumbs up or down. After a thumbs down: it fit, something's off, not sure |
| Neutral voice | Did it sound neutral? | Thumbs up or down |
| Fast stretch, asked next to the tone label | Does this part feel too fast? | Thumbs up or down. Length and word count are those of the stretch |
| Can't tell | How did it sound to you? | It fit, something's off, not sure |

"Can't tell" has no thumbs, because the app claims nothing there to agree with. These lines are never part of the check before
the results, so this is the only place where people say how they sounded.

**This is not a measure of accuracy.** People have already seen the label, which pulls them toward agreeing, and they choose
which lines to react to. The reactions are in their own table (`feedback`), are not read by `scripts/study_report.py`, and are
never training labels on their own. Use them to find lines and labels to look at:

```sh
cd frontend
npx wrangler@4 d1 execute speechably --remote --env production --json --command "SELECT * FROM feedback" > ../feedback.json
cd .. && python scripts/feedback_report.py
```

A person can change a reaction, which updates the same row. Leaving the study deletes all of them.

## Running it

1. Listen to the known clips yourself.
2. Turn on R2 in the Cloudflare dashboard (Storage & databases > R2) if the account has never used it. Create the tables and the bucket, and load the clips' answer key. Keep `clips.sql` out of the site and out of the repository.
   ```sh
   cd frontend
   npx wrangler@4 d1 migrations apply speechably --remote --env production   # also after an update that adds a table
   npx wrangler@4 d1 execute speechably --remote --env production --file ../clips.sql
   npx wrangler@4 r2 bucket create speechably-voices
   npx wrangler@4 r2 bucket lifecycle add speechably-voices expire-clips --expire-days 731
   ```
   Remove any known clip that is unclear: `DELETE FROM clips WHERE id='...'`.
3. Until `clips.sql` is loaded everyone gets the sample page. Unpack the model pack into `frontend/public/models` (it includes `clips/`), check it, build and deploy.
4. The pilot runs first (`STUDY: "pilot"`), with 20 or more people. `python scripts/study_report.py --phase pilot` prints the shares. Use them to
   choose the sizes, write those and the model version in `reports/study_plan.json`, and commit it. Pilot visits are never
   counted in the main result. Also check that the two groups are near equal in size (`split_p` in the report) and that
   ratings spread evenly: `SELECT kind, min(ratings), max(ratings) FROM clips GROUP BY kind`.
5. `STUDY: "main"`. Run `python scripts/study_report.py` for counts, and add `--final` for results.
   The script's header has the commands that save the tables.

`STUDY: "aa"` is an optional extra check of the setup: people are split as usual, but both groups get the same page, so
question 3 should show no difference.

Report the result whichever way it goes.

## Voice sharing

Sharing uses a private storage bucket and a daily clean-up job, both set under `env.production` in `wrangler.jsonc`. Never
give the bucket a public address.

- People are asked once, before their first recording. Nothing is preselected, "no" leads to the same app, and "yes"
  requires confirming they are 18 or older.
- Only lines the person rates are sent: audio, words, rating, score and app version.
- The person's deletion code stays in their browser; the server keeps a hash. Deleting works even after sharing is
  switched off.
- Clips are deleted after 730 days by the daily job, so keep the trigger on while any clip exists.
- To stop sharing, set `SHARING: "off"` and keep the bucket and the trigger until every clip has expired. Without the bucket
  binding nobody can delete their clips.
- Limits: 40 seconds a clip, 200 clips a person, 500 clips a day for the whole site, 8 GB in total.
- Backstop: the bucket has its own 731-day expiry (step 2 above), so audio is removed even if the database and the bucket
  ever disagree.
- If the wording in `src/studio/Listen.js` changes what people agree to, change `CONSENT` in `edge/study.mjs` and
  `src/studio/sharing.js`. Everyone is then asked again, and older clips keep the version they agreed to.
- Use shared lines first as a test set. Split by person before any training, and keep the model's own score out of
  the labels used to test it.

## What is stored

| Table | Contents |
| --- | --- |
| `trials` | Random code, time, phase, page shown, clip ids, whether this browser took part before |
| `answers` | Clip id or a random line code, type, scores, length, position, answer, time taken, app version. For a person's own line also a random code for the recording and twelve numbers: three voice and three word probabilities, the voice's positivity, energy and dominance, its reliability and noise level, and the word count |
| `talks` | One row per recording: random code, seconds, lines, unclear lines, plain lines, and flags by each version |
| `events` | Started, finished or skipped a step |
| `clips` | The tutorial clips' answer key and rating counts |
| `shares` | Hash of the deletion code, dates, size, consent version, and the line's words, rating, score and length |

**Why these numbers.** The score is (voice happy − unhappy) × (words happy − unhappy), with the sign reversed, so the six probabilities show what each
side added to a wrong flag. The others allow a different rule to be tried later and show whether mistakes come from noise or
short lines. Counts over whole recordings show how often each version flags. This is enough to adjust the cutoff and the rule,
not to train the models.

**What is left out.** Weights, because the version says which were used. Tokens, because they turn back into the person's words.
The models' internal features, because a voice's can work like a voiceprint and a text's can reveal words. For people who share a
line, all of these can be computed from the clip.

No names, accounts or network addresses. An address is used for one minute as a rate limit key and is not saved.
People can leave from the notice or in Settings, which deletes their rows. Do Not Track and Global Privacy Control are
respected: those visitors see the sample and are not counted.

## Clips

`scripts/build_study_clips.py` builds them.

The first set has 28 model picks, 28 matched random lines and 16 known lines. More can be added at any time before the main
phase, and that is the only way to detect small differences.

- **Everyday lines:** AMI Meeting Corpus (Carletta et al. 2005), CC BY 4.0. Real meetings, not acted. Only lines the
  transcriber heard correctly are used, because the words are shown on screen. Flags follow the app's own rules, including
  "can't tell" for unclear audio. Not among the listed
  training sources of the voice model.
- **Known lines:** CREMA-ASIS test speakers (Chen et al. 2026), built on CREMA-D, ODbL. Synthetic speech whose tone and
  words are set by design. Only clips the model also reads clearly are used, so they teach the idea and check attention.
  They do not measure the model.

## Labels for the everyday clips

`python scripts/study_labels.py` turns the answers into two files that are kept apart. In the main phase it refuses to run until
the planned number of listeners is in. Add `--phase pilot` to use the pilot's answers.

| File | Holds | Use |
| --- | --- | --- |
| `labels_people.csv` | People's answers only. No model score, and no sign of which clips the model picked | Testing a model |
| `labels_training.csv` | The model's guess, moved up or down by each clear answer | Training a later version, never testing |

- With 28 clips of each kind, five clear answers for every clip takes more than 140 listeners, or about 300 visitors.
- A clip needs five clear answers. It is labeled "off" or "fits" if at least three in four agree. Otherwise it stays
  "people disagree" and is not used for training.
- The model's starting guess is 93% for a strong flag, 47% for a possible one and 3% for no flag. These come from acted speech
  and assume 1 line in 10 is a mismatch. Each listener is assumed to be right 75% of the time. For a possible flag, 4 of 5 people
  saying "off" gives 96%, and 1 of 5 gives 3%.
- `reports/clip_split.json` puts half the clips aside for testing later versions. Whole speakers go to one half, and it was
  fixed before any answer existed. New clips must be assigned the same way.
- Not counted: people who took part before, and those who missed both known clips.

## Changes

- **23 December 2026, during the pilot.** Pace no longer replaces the tone label, and is asked about separately. "Fast" reactions
  given before this change were about single lines above 180 words a minute, so they are not combined with later ones.

## Limits

- Nobody signs in, so a determined person could join many times or send invented ratings of their own lines. Rate limits
  slow this down. Look for bursts in `trials.created` before the final analysis.
- Listeners who come from a portfolio site are not typical audiences.
- People rating their own voice measure "sounds off to me", not how an audience hears it.
- Four clips a person keep the tutorial short, so many people are needed for small differences.
