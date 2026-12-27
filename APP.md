# Project status

**Purpose.** Someone rehearsing a talk can record it, find the lines worth another take, and practice them.

**For.** Students and speakers who practice alone, on a laptop.

| In this version | Not yet |
| --- | --- |
| Transcript, pace, pauses and tone, computed in the browser | Phones, measured speed on ordinary laptops |
| Review with player, search, editing, notes and exports | Languages other than English |
| Line-by-line practice | Tone cutoffs fitted on real talks |
| A coach that uses the visitor's own Gemini key | A coach without a key |
| Optional Google sign-in and saved reviews | |
| A listening study and a test of the coach, both collecting | Results from either |

## How it is built

React and Web Workers run the models. Whisper transcribes in its own worker, then the voice and words models load from files checked against SHA-256 hashes. A Cloudflare Worker serves the page,
saved reviews (D1) and shared clips (R2). The Flask server is an optional second way to run the analysis and still uses version 2 of the method. Setup and deployment: [docs/STUDIO.md](docs/STUDIO.md).
Preview without a cloud account: [frontend/LOCAL.md](frontend/LOCAL.md).

## Decisions

| Date | Decision | Reason |
| --- | --- | --- |
| December 2026 | Keep voice and words in separate models | One model that hears both can answer from the words alone |
| December 2026 | Read the voice model's inner layers instead of its score | The score followed the words ([Benchmarks, section 2](docs/BENCHMARKS.md#2-reading-the-voice-without-reading-the-words)) |
| December 2026 | Label the tone feature experimental in the app | It works on acted speech. Two outside tests showed a weak effect and one showed none |
| December 2026 | Quote the version fixed before the final test, not the live one | The live version was chosen after seeing the results |
| December 2026 | Warn about looping transcripts by 30-second piece, and keep the result | One check over the whole text rejected long, normal talks |

## Known problems

- No evidence yet that the tone labels help with everyday talks. The study is the way to find out.
- The tone model says "neutral" too often and misses most angry voices.
- The cutoffs behind the tone labels were set on acted and synthetic voices.
- Speed was measured on a server processor only.
- Google sign-in, real microphones and deployment are not covered by automated tests.
- The build tools (react-scripts) have known vulnerabilities. They are not part of what visitors download.
