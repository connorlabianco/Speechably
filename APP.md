# Speechably Studio

People rehearsing a talk can open a sample or analyze a recording, revisit a specific line and practice delivering it.

## Local release

- Reliability. Flask keeps its Python reference implementation. It preloads configured models, exposes readiness and supports account deletion. Server job polling now stops on persistent errors. The original server requires durable storage and Google configuration for real accounts.
- Review. React provides a synchronized player, searchable transcript, editable text, pace and delivery charts, notes, practice, optional Gemini coaching that cites a short list of studies, a library, exports and a synthesized sample. Files remain on the device for local analysis. Cloud saves are explicit. Lines are labeled match, mismatch (strong or possible), neutral voice or can't tell.
- Study. An optional listening tutorial, blind ratings and an A/B test, plus opt-in voice sharing with deletion. Both are on for the live site and can be switched off with one setting ([docs/STUDY.md](docs/STUDY.md)).
- Inference. Whisper base.en (word timestamps, q8) transcribes in its own worker; the voice and text models then load from the SHA-256 checked pack. Segmentation and prosody are ports of the Python pipeline. The tone model runs only in the browser; the Python server keeps version 2 (docs/BENCHMARKS.md). With cross-origin isolation a 2-minute recording takes 79 s and 1.9 GB of memory on four desktop cores. Phones and hardware WebGPU are still unmeasured.
- Cloudflare. Worker, D1 migration, Google authorization flow, library and deletion run in local development. Provider tests use a generated signing key.

## Run and verify

See [Studio setup](docs/STUDIO.md) for source builds, local database setup, offline models, automated tests, privacy and deployment considerations. For the standalone package see [Local preview](frontend/LOCAL.md).

The default review opens at the first flagged sample sentence. Real uploads open at the beginning. Guest reviews use IndexedDB on a single browser origin. Google accounts can explicitly save a review without audio. Flask history and Worker history remain separate.

## Validation and release gates

The local verification includes 71 Python tests, 26 React tests, 41 Node tests (one more runs with the private fixtures), a production React build, a headless-Chromium check of cross-origin isolation and the inference worker (also in CI), local D1 migration, desktop and mobile-width browser flows, offline transcription and simulated microphone, speech recognition and Gemini tests. Browser-versus-server agreement and speed were measured with the private pack (docs/STUDIO.md). A mobile viewport does not establish mobile hardware performance. Production Google sign-in, real microphone quality and trials with users are pending. Follow [docs/STUDY.md](docs/STUDY.md) before the first deploy.
