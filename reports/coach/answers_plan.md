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
