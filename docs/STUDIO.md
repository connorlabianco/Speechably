# Speechably Studio

## Local build

Use Node 22.13 or later on the 22.x line. From frontend, run the following.

```sh
npm ci
npm run build
npm run preview
```

Open http://127.0.0.1:8798. The first build downloads two SHA-256 pinned Transformers.js assets. The included Windows preview archive already contains the build. See [the preview guide](../frontend/LOCAL.md). By default the source build retrieves Whisper Base English (the export with word timestamps) from Hugging Face when analysis starts. Set WHISPER_DIR to a local copy of [onnx-community/whisper-base.en_timestamped](https://huggingface.co/onnx-community/whisper-base.en_timestamped/tree/fa239a41836c3305f6beec180e5940f3823ff5b8) to keep inference offline. Include tokenizer.json, tokenizer_config.json, generation_config.json, preprocessor_config.json, config.json and the two quantized graphs under onnx/ named encoder_model_quantized.onnx and decoder_model_merged_quantized.onnx. The local server reads these files without copying them into the build.

The current React entry point is src/studio/Studio.js. The previous pages and components remain in the repository as reference. Cloudflare and Flask use the same bundle. Each host has its own identity and data store.

## Cloudflare local development

The project uses Workers Static Assets with a D1 binding. This keeps the SPA and the OAuth endpoints on the same origin. No paid plan, domain assignment, Cloudflare login or external database is needed for these tests.

Run from frontend after building.

```sh
npx wrangler@4.59.2 d1 migrations apply speechably-local --local
npx wrangler@4.59.2 dev --local --ip 127.0.0.1 --port 8797
```

The all-zero D1 ID is a local placeholder. Guest mode requires no configuration. For testing the real provider, copy .dev.vars.example to .dev.vars and use a Google Web client with the exact matching redirect URI http://127.0.0.1:8797/api/authorize. APP_ORIGIN has no trailing slash. OAuth uses state, nonce, PKCE, a signed Google ID token verified with jose, secure HttpOnly cookies, and random session tokens stored as hashes. Google sign-in is only shown when secrets, origin and DB binding are configured. Use HTTPS for real sign-in. Never put the client secret into a React environment variable.

For a future production deployment, configure the D1 binding with a separate production database and apply the migration there. Set APP_ORIGIN to the approved HTTPS origin and store GOOGLE_CLIENT_SECRET in Worker secrets. Configure GOOGLE_CLIENT_ID in Worker settings. Register the exact corresponding /api/authorize URI in Google Cloud. Do not publish the private browser model pack. Inspect build/ before deploying since every static file becomes public. Keep assets under the [Cloudflare limit](https://developers.cloudflare.com/workers/platform/limits/). Test the callback and sign-out with a real account on an approved preview first. No production routes are set here.

Cloud saves are explicit copies, limited to 100 per account and 1 MB per request. D1 stores the subject identifier, display name, session digests and selected review text and scores. Audio, coach messages and Gemini keys are excluded from the Worker save format. Deleting an account cascades to reviews and sessions, leaving device-only data untouched. Cloud copies have no audio player. To restore a local database, stop Wrangler and restore a private backup of .wrangler/state. Take a database backup before changing schemas. Code rollback uses a previous local Git revision. No production backup or monitoring is provisioned.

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

For browser tests, install playwright@1.56.1 in a parent test workspace or with npm install --no-save --package-lock=false playwright@1.56.1. Start the preview and set STUDIO_URL to its loopback origin. Use STUDIO_BROWSER=msedge or another installed Chromium channel. Set WHISPER_DIR in the test shell to include real model inference. Run npm run test:browser. The tests use a simulated microphone, synthetic speech, a local browser profile and mock coach responses. The Worker tests use in-memory SQLite and a locally generated provider signing key.

## Deploy to Cloudflare

The production environment in frontend/wrangler.jsonc serves the build as Workers static assets with the D1 database `speechably` (schema from migrations/0001_studio.sql). Unpack the model pack into frontend/public/models and check it with `npm run models:check`, then run `npm run build` and `npx wrangler@4 deploy --env production`. Without Google credentials the site runs in guest mode: everything works and history stays in the browser. To enable sign-in, set APP_ORIGIN as a variable and GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET with `wrangler secret put --env production`, and register APP_ORIGIN + /api/authorize as the OAuth callback. Whisper downloads from Hugging Face on first use; the voice and text packs are served from the site and cached by the browser.

## Model handoff

Run node check-pack.cjs <folder> from frontend on a dedicated, unpacked model directory. Set STUDIO_MODELS to that folder when running local.cjs. Each graph is reconstructed from the manifest order and checked one chunk at a time. Keep checkpoints and private packs outside version control. The pack holds WavLM with 4-bit weights (239 MiB, 15 parts) and RoBERTa with int8 weights (120 MiB, 8 parts). It may also hold a distilled voice model (`voice-fast.json`, 106 MiB, 7 parts), which the app offers as the fast choice and picks automatically on devices with 4 GB of memory or 4 cores or fewer. On a 120 s talk it took the whole analysis from 111.9 s to 75.9 s and gave the same status on all 22 lines. Once the page has loaded, the app downloads Whisper and the pack in the background (skipped when Save-Data is on), and the pack download continues while Whisper transcribes. `browser_export/` rebuilds it from the trained models (`export_voice.py`, `export_text.py`, `quantize_q4_all.py`, `text_quant_study.py`, `build_browser_pack.py`) and measures it (`parity_eval.py`, `make_fixtures.py`, `agreement.py`). Numbers below are in `reports/browser_inference.json`.

After transcription the browser runs the same steps as the Python pipeline: the energy VAD, transcript rows snapped to pauses and merged (public/audio.mjs), acoustic windows of at most 10 s with per-window clipping and duration weighting, prosody for voice reliability, text scoring with Python-identical truncation (public/scoring.mjs), and fusion.py ported line for line (public/fusion.mjs). With the fp32 graphs every stage matches Python on the fixture clips and all 17 hand-built fusion cases match; with the shipped pack all 8 speech utterances keep their status and conflict type. Silence, hum, clipped tones and white noise are rejected as "no speech" by both (contrast under 3 dB or loudness under -60 dBFS; no speech clip among 7,514 CREMA-D and LibriSpeech recordings falls below either, see `scripts/vad_study.py`). Run `SPEECHABLY_FIXTURES=<fixtures> npm run test:edge` for the fusion cases and `scripts/pipeline_trace.py` with `frontend/e2e/parity_browser.mjs` for the stage-by-stage check.

Transcription uses Whisper base.en with word timestamps (`onnx-community/whisper-base.en_timestamped`, q8); words are grouped into sentence rows. Its segment-timestamp decoding returned no text for 26 of 60 test recordings, word timing comes from cross-attention alignment instead. Transcription runs in its own worker that exits before the voice and text models load, which lowers peak memory by about 0.5 GB. All three models run on WASM. The 8-bit Whisper graphs produced a looping string of tokens on WebGPU on a desktop GPU, so WebGPU is off; a transcript that compresses more than 2.4× under gzip (a repetition loop) is decoded once more in 20 s chunks and fails with an error if it still loops. The review plays a 16 kHz WAV made from the decoded audio rather than the uploaded file, so seeking never depends on the original container. The site is cross-origin isolated (`public/_headers` on Cloudflare, local.cjs locally), which gives WebAssembly threads.

Measured in headless Chromium on a 4-core Xeon Gold 6148 with the shipped pack (`browser_export/bench/`):

| Recording | Total | Transcribe | Voice model | Peak memory |
| --- | --- | --- | --- | --- |
| 29 s | 35.7 s | 8.5 s | 17.1 s | 2.05 GB |
| 60 s | 60.7 s | 17.8 s | 32.5 s | 2.05 GB |
| 120 s | 105.4 s | 32.4 s | 62.1 s | 2.05 GB |

Cross-origin isolation matters: with one thread the voice stage alone took 244 s for the 120 s recording, against 77 s with four (earlier single-worker build). On 60 recordings of held-out CREMA-D speakers (325 utterances), the browser given the server's transcript agrees with the PyTorch server on 99.1% of statuses (Cohen's kappa 0.94) and flags the same 6 contradictions; with its own transcript (2.2% word difference from the server's Whisper) statuses agree on 93.5% of paired utterances, and one recording returned no transcript. On the 6,340 held-out voice-text pairs the pack keeps contradiction AUROC at 0.927 (fp32 0.926) and 99.3% status agreement; the conflict type changes on 7.5% of flagged pairs.

Two alternatives were measured and not shipped. Keeping the 4 most quantisation-sensitive WavLM layers at int8 (`voice_mixed.py`, +12 MiB) raises conflict-type agreement from 92.5% to 94.7%. A WavLM-base-plus student distilled from the voice model on one V100 (`training/distill/`, 106 MiB at 4 bits) runs the voice stage 2.7x faster (120 s recording: 62 s total, 1.9 GB) with the same held-out AUROC (0.927) and listener-rated voice AUROC (0.868 / 0.884 / 0.863 vs 0.877 / 0.864 / 0.863), but lower precision (0.898 vs 0.910) and 96.3% status agreement with the server; it suits a fast mode for low-end devices. Build either pack with `build_browser_pack.py --voice <model>`; the app needs no change.

Phones, hardware WebGPU (the V100 nodes only expose Chrome's software adapter) and natural speech remain unmeasured. Any change in thresholds requires a separate calibration set. Browser storage is subject to eviction. The optional Gemini integration uses a user-supplied key and can incur provider charges.
