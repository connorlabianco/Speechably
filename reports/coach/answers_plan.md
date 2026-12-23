# Test plan for the coach's answers

Written on 23 December 2026, after a first run and before the second one.

## First run

52 test questions, `gemini-3.5-flash-lite`, the sample review, instructions as released in 41a6ac7.

| Measure | Result |
| --- | --- |
| Useful note exists: the reply cited a useful one | 24 of 32 |
| No useful note exists: the reply cited something anyway | 20 of 20 |
| Citation numbers that were not supplied | 0 of 52 replies |

The coach cites whatever it is given. Reading all 121 citations also showed that most support a practical tip of ours, not a
finding, because each source listed both under one number. Some sentences said more than the study did. These answers are not
rated, because the instructions are being replaced.

## Changes

- Only the finding is numbered. Our tips are listed apart, without a number.
- Four notes were corrected against their abstracts (rehearsal, practice audience, eye contact, conversational style).
- The coach answers the question first and mentions the speaker's talk only if it helps.

## Second run

**Versions.** `current` (as released), `strict` (the changes above), and `check` (`strict`, and the reply starts with a line
naming the studies that answer the question; the app removes the line and any other citation).

**Choosing.** On questions from the 40% set only: all 22 with a useful note and the first 22 without. Score: the average of
two rates, a useful note cited when one exists and nothing cited when none does. The highest score wins, and a tie goes to
the simpler version.

**Final.** The winner is scored once on the 60% set: the 32 questions with a useful note, and 32 without that the first run
did not use. The 32 were seen in the first run, so they are not fully fresh.

**Rating.** The winner with notes against the same instructions without notes, on the 32 questions. Sides are shuffled and
citation marks are removed. The rater picks A, B or same. Measure: net preference with a 95% bootstrap interval.

**Limits.** One model, one sample review, labels from one pass, and possibly one rater.

## Results, 23 December 2026

`gemini-3.5-flash-lite`. Counts with intervals are in [`answers.json`](answers.json).

| Version, on the 40% | Useful note cited | Nothing cited when none fits | Score |
| --- | --- | --- | --- |
| current | 17 of 22 | 2 of 22 | 0.43 |
| strict | 17 of 22 | 11 of 22 | 0.64 |
| **check** (chosen) | 13 of 22 | 21 of 22 | **0.77** |

On the 60%, `check` cited a useful note for 14 of 32 questions (the search had supplied one for 24) and nothing for 29 of 32
where none fits.

**Changed after seeing the results.** In 28 of all 108 `check` replies, the reply used a study that its first line had ruled
out, and in about 14 of those it stated a finding as fact. Removing the number, as planned, left a finding without its source. The app
therefore keeps the citation. Counted that way, the same final replies cite a useful note for 20 of 32 questions and nothing
for 21 of 32. As first released, the counts were 24 of 32 and 0 of 20. With this counting, `strict` and `check` tie on the 40% (both
0.64), so the choice between them is not settled. `check` was kept because it is the version scored on the 60%.

**Not known.** Whether the notes make the answers better for people (rating not done), and how often a cited sentence goes
further than its study. Some replies talk about "the provided studies", which a visitor would not understand.
