# Speechably Studio

People rehearsing a talk can open a sample or analyze a recording, revisit a specific line and practice delivering it.

## Local release

- Reliability. Flask keeps its Python reference implementation. It preloads configured models, exposes readiness and supports account deletion. Server job polling now stops on persistent errors. The original server requires durable storage and Google configuration for real accounts.
- Review. React provides a synchronized player, searchable transcript, editable text, pace and delivery charts, notes, practice, optional Gemini coaching, a library, exports and a synthesized sample. Files remain on the device for local analysis. Cloud saves are explicit.
- Inference. Whisper base.en (word timestamps, q8) transcribes in its own worker; the voice and text models then load from the SHA-256 checked pack. Every step after transcription is a port of the Python pipeline that matches it stage by stage on fixture audio, and the browser agrees with the PyTorch server on 99.1% of utterance statuses on 60 held-out recordings (docs/STUDIO.md, reports/browser_inference.json). With cross-origin isolation a 2-minute recording takes 105 s on four desktop cores at 2.05 GB peak memory. Phones and hardware WebGPU are still unmeasured.
- Cloudflare. Worker, D1 migration, Google authorization flow, library and deletion run in local development. Provider tests use a generated signing key. No real Google or Gemini credentials were used. No deployments, DNS changes or Git pushes were made.

## Run and verify

See [Studio setup](docs/STUDIO.md) for source builds, local database setup, offline models, automated tests, privacy and deployment considerations. For the standalone package see [Local preview](frontend/LOCAL.md).

The default review opens at the first flagged sample sentence. Real uploads open at the beginning. Guest reviews use IndexedDB on a single browser origin. Google accounts can explicitly save a review without audio. Flask history and Worker history remain separate.

## Validation and release gates

The local verification includes 52 Python tests, 2 transcript tests, 10 Node tests (one more runs with the private fixtures), a production React build, a headless-Chromium check of cross-origin isolation and the inference worker (also in CI), local D1 migration, desktop and mobile-width browser flows, offline transcription and simulated microphone, speech recognition and Gemini tests. Browser-versus-server agreement and speed were measured with the private pack (docs/STUDIO.md). A mobile viewport does not establish mobile hardware performance. Production Google and Gemini sign-in or API access, real microphone quality, public rollout, monitoring and user trials are pending. Keep this version local until approved.
