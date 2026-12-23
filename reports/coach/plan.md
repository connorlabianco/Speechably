# Test plan for the coach's search step

Written on 23 December 2026, before any search method was run on these questions.

**Question.** Given something a speaker asks, does the coach find a research note that helps, and does it stay silent when no note helps?

**Notes.** 56 short notes, one finding each, in `frontend/src/studio/coachNotes.json`. Each finding is based on the paper's abstract. The tip in each note is our own suggestion.

**Questions.** Titles of real questions from five Stack Exchange sites, collected with searches about presentations, talks and speaking. Each question was labelled with the notes that would help, in one pass without a second rater, before any search was run. 15 ambiguous questions were left out.

**Split.** 40% to choose the method and threshold, 60% scored once. Questions are ordered by a hash, separately for those with and without a useful note.

**Methods.** Keyword search (BM25), three small embedding models that run in a browser (all-MiniLM-L6-v2, bge-small-en-v1.5, multi-qa-MiniLM-L6-cos-v1, all 8-bit), and a combination of keyword search and the best embedding model by reciprocal rank.

**Choosing.** Highest mean reciprocal rank (MRR@10) on the 40%. An embedding model costs people an extra download, so it is used only if it beats keyword search by at least 0.05. The combination is used only if it beats the embedding model by at least 0.02.

**Threshold.** Up to three notes are shown, each scoring above a threshold. The threshold maximizes, on the 40%, the average of two rates: answerable questions that get at least one useful note, and other questions that get none.

**Reported on the 60%.** Hit rate at 3, MRR@10, both rates at the threshold, and the share of shown notes that are useful, with 95% bootstrap intervals over questions, and the paired difference from keyword search.

## Changed after seeing the results

- **The threshold is not used.** On the 60%, it hid useful notes too often: 34% of answerable questions still got a useful note, down from 75% without it, while other questions got none 88% of the time. The app now always gives Gemini the three closest notes, tells it to cite one only if it fits, and shows only the notes it cites. The hit rate at 3 describes this setup. How often Gemini cites a note that does not fit has not been measured (`scripts/coach_answers.mjs` does that with a Gemini key).
- **Four notes were corrected** against their abstracts after the first scoring (rehearsal, practice audience, eye contact, conversational style), and the test was run again. The method used found a useful note for 24 of 32 questions both times. Keyword search went from 18 to 17.
