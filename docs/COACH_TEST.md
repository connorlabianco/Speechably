# A/B test of the coach

Written on 23 December 2026, before the test collected anything. Changes after that go at the end, with a date.

**Question.** Do published studies make the coach more helpful to the person using it?

| | Group `notes` | Group `plain` |
| --- | --- | --- |
| Instructions, transcript, model, layout | Same | Same |
| The three closest research notes, which the coach may cite | Yes | No |

Blind rating of the same two versions on fixed questions is a separate, offline check: `reports/coach/answers_plan.md`.

## Design

- **Who.** Visitors in the study who open the coach on a review of their own or the sample, with their own Gemini key. People who chose "Don't
  count me", or whose browser asks not to be tracked, get the version with notes and are never counted.
- **Split.** The server picks one of the two groups at random, 50/50, once per person, independently of the opening-page test.
  The person keeps it. They are told that two versions are compared, and that data is stored, but not which one they have.
- **Counted from.** The first question. Both groups look the same until then, so counting from there cannot favor either. Someone
  whose every reply failed has no main measure, but counts in the failure rate.
- **Rating.** Thumbs up or down under each reply, in both groups.

## Measures

**Main measure: net helpful rate.** For each person, (thumbs up − thumbs down) ÷ all replies they were shown. An unrated reply
counts as 0. Dividing by all replies, not only rated ones, means a version cannot look better by getting fewer people to rate it.

**Also reported, not used to decide:** share of rated replies that got a thumbs up, share of replies rated, and share of people
who asked a second question.

**Guardrails.** Share of failed replies and typical waiting time. The notes add a search step, so a gain that comes with clearly
more failures or a much longer wait is reported as a trade-off, not a win.

## Size

People needed in both groups together, simulated (`scripts/coach_power.py`). Without notes, 60% of rated replies are assumed to
get a thumbs up. Numbers are power, the chance of detecting the difference. False alarms were 4 to 5% in every case.

| Replies that get rated | People | 70% with notes | 75% | 80% |
| --- | --- | --- | --- | --- |
| 30% | 400 | 0.32 | 0.63 | 0.86 |
| 30% | 800 | 0.56 | 0.90 | 0.99 |
| 50% | 200 | 0.29 | 0.56 | 0.80 |
| 50% | 400 | 0.50 | 0.84 | 0.98 |
| 70% | 200 | 0.38 | 0.70 | 0.92 |

The share of replies that get rated matters most, so the rating sits directly under each reply.

## Analysis

- One number per person, then the difference between groups with a 95% interval (Welch's t). People are the sample, because
  replies to the same person are alike.
- **Size.** Fixed before the main phase in `reports/coach_test_plan.json`. It comes from `scripts/coach_power.py` and the
  pilot's overall spread. The pilot report shows both groups together, never apart, so the pilot cannot hint at a winner.
- **No peeking.** `scripts/coach_report.py` hides the result until the planned number of people is in, then uses exactly the
  first that many. Looking again later gives the same answer.
- **Split check.** If the groups are too uneven to be chance (p < 0.001), the result is not used until the cause is found.
- **One version at a time.** A change to the instructions, the notes or the model order gets a new coach version, and versions are never mixed.
- Pilot and earlier participants are left out of the main result. The result is reported whichever way it goes.

## Stored

A random code, the group, and for each reply: its position, whether it failed, the wait, how many studies it cited, whether past
talks were used, the model, the coach version and the thumbs. **Never** the question, the reply, the transcript or the Gemini key.
"Don't count me" deletes all of it.

## Running it

`COACH_TEST` in `frontend/wrangler.jsonc` switches it on or off. It follows the study's phase (`STUDY`): `aa` gives both groups
the notes, to check the setup; `pilot`; then `main`.

```sh
cd frontend
npx wrangler@4 d1 migrations apply speechably --remote --env production
for t in trials coach_people coach_replies; do
  npx wrangler@4 d1 execute speechably --remote --env production --json --command "SELECT * FROM $t" > ../$t.json
done
cd .. && python scripts/coach_report.py --phase pilot    # spread, both groups together
python scripts/coach_report.py                           # counts and checks only
python scripts/coach_report.py --final                   # the result, once the planned size is in
```

## Changes

- **23 December 2026, during the pilot, before any reply was stored.** Coach version `coach-2`. Pace moved from single lines to
  stretches of 15 seconds, with a limit measured on TED talks, so the transcript the coach reads names fast stretches and no longer
  gives a words-per-minute figure for every line. Both groups changed alike.
