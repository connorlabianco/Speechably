# Speechably Studio

## Local build

Use Node 22.13 or later on the 22.x line. From frontend, run the following.

```sh
npm ci
npm run build
npm run preview
```

Open http://127.0.0.1:8798. The first build downloads two SHA-256 pinned Transformers.js assets. The included Windows preview archive already contains the build. See [the preview guide](../frontend/LOCAL.md). By default the source build retrieves Whisper Base English (the export with word timestamps) from Hugging Face when analysis starts. Set WHISPER_DIR to a local copy of [onnx-community/whisper-base.en_timestamped](https://huggingface.co/onnx-community/whisper-base.en_timestamped/tree/fa239a41836c3305f6beec180e5940f3823ff5b8) to keep inference offline. Include tokenizer.json, tokenizer_config.json, generation_config.json, preprocessor_config.json, config.json and the two quantized graphs under onnx/ named encoder_model_quantized.onnx and decoder_model_merged_quantized.onnx. The local server reads these files without copying them into the build.

The React entry point is src/studio/Studio.js. Cloudflare and Flask use the same bundle. Each host has its own identity and data store.

## Cloudflare local development

The project uses Workers Static Assets with a D1 binding. This keeps the SPA and the OAuth endpoints on the same origin. No paid plan, domain assignment, Cloudflare login or external database is needed for these tests.

Run from frontend after building.

```sh
npx wrangler@4.59.2 d1 migrations apply speechably-local --local
npx wrangler@4.59.2 dev --local --ip 127.0.0.1 --port 8797
```

The all-zero D1 ID is a local placeholder. Guest mode requires no configuration. For testing the real provider, copy .dev.vars.example to .dev.vars and use a Google Web client with the exact matching redirect URI http://127.0.0.1:8797/api/authorize. APP_ORIGIN has no trailing slash. OAuth uses state, nonce, PKCE, a signed Google ID token verified with jose, secure HttpOnly cookies, and random session tokens stored as hashes. Google sign-in is only shown when secrets, origin and DB binding are configured. Use HTTPS for real sign-in. Never put the client secret into a React environment variable.

For a future production deployment, configure the D1 binding with a separate production database and apply the migration there. Set APP_ORIGIN to the approved HTTPS origin and store GOOGLE_CLIENT_SECRET in Worker secrets. Configure GOOGLE_CLIENT_ID in Worker settings. Register the exact corresponding /api/authorize URI in Google Cloud. Do not publish the private browser model pack. Inspect build/ before deploying since every static file becomes public. Keep assets under the [Cloudflare limit](https://developers.cloudflare.com/workers/platform/limits/). Test the callback and sign-out with a real account on an approved preview first. No production routes are set here.

Cloud saves are explicit copies, limited to 100 per account and 1 MB per request. D1 stores the subject identifier, display name, session digests and selected review text and scores. Audio, coach messages and Gemini keys are excluded from the Worker save format. The listening study and voice sharing have their own tables and can each be switched off in wrangler.jsonc; [STUDY.md](STUDY.md) lists what they store. Deleting an account cascades to reviews and sessions, leaving device-only data untouched. Cloud copies have no audio player. To restore a local database, stop Wrangler and restore a private backup of .wrangler/state. Take a database backup before changing schemas. Code rollback uses a previous local Git revision. No production backup or monitoring is provisioned.

## Flask reference

Build the frontend first. The existing Docker and Flask entry points remain usable. Use the backend environment example and set TEXT_AFFECT_MODEL to the trained directory with vad_head.pt. Set ACOUSTIC_MODEL_REVISION to the trusted pinned revision from the example. The model endpoint at /api/models shows cold, ready, unconfigured or failed states. A missing head prevents full local comparison. For persistent history, mount a durable /data directory and set a stable SECRET_KEY. On HTTPS set HTTPS=true. Enable AUTH_MODE=both with Google credentials and /api/authorize as the callback. The server option uploads recordings and may use Gemini when a key is set. Keep the Python server available until the browser model pack has been validated.

## Verification

```sh
# From the repository root, in a Python environment with the test dependencies
python -m pytest -q backend/tests
python scripts/fusion_fixture.py
cd frontend
npm test -- --watchAll=false --runInBand
npm run test:edge
```

For browser tests, install playwright@1.56.1 in a parent test workspace or with npm install --no-save --package-lock=false playwright@1.56.1. Start the preview and set STUDIO_URL to its loopback origin. Use STUDIO_BROWSER=msedge or another installed Chromium channel. Set WHISPER_DIR in the test shell to include real model inference. Run npm run test:browser. The tests use a simulated microphone, synthetic speech, a local browser profile and mock coach responses. `e2e/rag.cjs` covers the coach's sources and past talks; set SEARCH_MODEL=real to include the 23 MB search model. `npm run test:study` runs the listening study and voice sharing against a local Worker, database and bucket with stand-in model scores. The Worker tests use in-memory SQLite and a locally generated provider signing key.

## Deploy to Cloudflare

The production environment in frontend/wrangler.jsonc serves the build as Workers static assets with the D1 database `speechably` (schema from `migrations/`; apply new migrations before deploying) and the private bucket `speechably-voices`. Follow `docs/STUDY.md` before the first deploy, because the study and voice sharing are on. Unpack the model pack into frontend/public/models and check it with `npm run models:check`, then run `npm run build` and `npx wrangler@4 deploy --env production`. Without Google credentials the site runs in guest mode: everything works and history stays in the browser. To enable sign-in, set APP_ORIGIN as a variable and GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET with `wrangler secret put --env production`, and register APP_ORIGIN + /api/authorize as the OAuth callback. Whisper downloads from Hugging Face on first use; the voice and text packs are served from the site and cached by the browser.

## Model files

Run node check-pack.cjs <folder> from frontend on a dedicated, unpacked model directory. Set STUDIO_MODELS to that folder when running local.cjs. Each graph is reconstructed from the manifest order and checked one chunk at a time. Keep checkpoints and private packs outside version control. The pack holds the voice model (WavLM-base-plus with its tone output, 4-bit weights, 113 MiB, 8 parts), RoBERTa with int8 weights (120 MiB, 8 parts) and, for the listening study, a `clips/` folder. The checker refuses a pack that contains the study's answer key. Once the page has loaded, the app downloads Whisper and the pack in the background (skipped when Save-Data is on), and the pack download continues while Whisper transcribes. `browser_export/` rebuilds it from the trained models (`export_text.py`, `quantize_q4_all.py`, `text_quant_study.py`, `build_browser_pack.py`, and `training/distill/export_tone.py` for the voice) and measures it (`parity_eval.py`, `make_fixtures.py`, `agreement.py`). Agreement figures below come from the version 2 pack and are in `reports/browser_inference.json`; speed and the tone model's figures are in `reports/tone_model.json`.

After transcription the browser runs the same steps as the Python pipeline: the energy VAD, transcript rows snapped to pauses and merged (public/audio.mjs), acoustic windows of at most 10 s with per-window clipping and duration weighting, prosody for voice reliability, text scoring with Python-identical truncation (public/scoring.mjs), and fusion.py ported line for line (public/fusion.mjs). The label a person sees comes from public/tone.mjs and its cutoffs in public/tone.json; the ported fusion still supplies voice reliability, the energy and assurance bars and the earlier version's status, which the listening study compares against. With the fp32 graphs every stage matches Python on the fixture clips and all 17 hand-built fusion cases match; with the version 2 pack all 8 speech utterances keep their status and conflict type. Silence, hum, clipped tones and white noise are rejected as "no speech" by both (contrast under 3 dB or loudness under -60 dBFS; no speech clip among 7,514 CREMA-D and LibriSpeech recordings falls below either, see `scripts/vad_study.py`). Run `SPEECHABLY_FIXTURES=<fixtures> npm run test:edge` for the fusion cases and `scripts/pipeline_trace.py` with `frontend/e2e/parity_browser.mjs` for the stage-by-stage check.

Transcription uses Whisper base.en with word timestamps (`onnx-community/whisper-base.en_timestamped`, q8); words are grouped into sentence rows. Its segment-timestamp decoding returned no text for 26 of 60 test recordings, word timing comes from cross-attention alignment instead. Transcription runs in its own worker that exits before the voice and text models load, which lowers peak memory by about 0.5 GB. All three models run on WASM. The 8-bit Whisper graphs produced a looping string of tokens on WebGPU on a desktop GPU, so WebGPU is off; each 30 s of transcript is checked for a repetition loop with the limit faster-whisper uses (a zlib ratio above 2.4). If one is found, the recording is decoded once more in 20 s chunks, the version that repeats less is kept, and the page warns where to check. The review plays a 16 kHz WAV made from the decoded audio rather than the uploaded file, so seeking never depends on the original container. The site is cross-origin isolated (`public/_headers` on Cloudflare, local.cjs locally), which gives WebAssembly threads.

Measured in headless Chromium on 4 cores of a server processor (Xeon Gold 6148), one run each, with the shipped pack (`browser_export/bench/`):

| Recording | Total | Transcribe | Voice model | Peak memory |
| --- | --- | --- | --- | --- |
| 29 s | 30.1 s | 11.6 s | 10.6 s | 1.80 GB |
| 60 s | 47.4 s | 21.6 s | 17.4 s | 1.90 GB |
| 120 s | 79.4 s | 38.7 s | 31.7 s | 1.91 GB |

Cross-origin isolation matters: with one thread the 120 s recording took 161 s. The earlier version's measurements, with the larger voice model, are in `reports/browser_inference.json`.

Phones, hardware WebGPU (the V100 nodes only expose Chrome's software adapter) and natural speech remain unmeasured. Any change in thresholds requires a separate calibration set. Browser storage is subject to eviction. The optional Gemini integration uses a user-supplied key and can incur provider charges.
