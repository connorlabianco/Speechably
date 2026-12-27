# Speechably on this computer

With Node.js 22 installed, run `node local.cjs` from this folder. The default address is http://127.0.0.1:8798. On Windows, double-click **Start Speechably.cmd** to use http://127.0.0.1:8799. Leave that window open while reviewing recordings. If the port is already in use by Speechably, open the existing preview. Use the same browser and address to see the same library.

1. Start with **Replay line**. The sample is a synthetic voice, with the scores this app gave it.
2. Select **New recording** to load a file or record from your microphone. The preview package includes a local copy of the public onnx-community/whisper-base.en_timestamped checkpoint at revision fa239a41836c3305f6beec180e5940f3823ff5b8. No API key is required. The first CPU run may take a minute or more.
3. Choose a timestamp to hear a phrase. Edit transcription errors with the pencil. Use **Export** for TXT, SRT or a PDF through your browser’s print dialog.
4. Open **Practice** to record another take. **Library** contains reviews on this browser profile. Remove a review with its trash button.
5. For private offline use, leave Gemini unset. Optional chat sends your messages and review text to Google. Browser dictation can use an external speech service. Account sign-in is disabled in this offline preview.

Without the separately supplied voice and text models, uploads provide transcript and pace only. To add both, point STUDIO_MODELS at a dedicated, unpacked browser-pack folder containing text.json, voice.json, tokenizer/ and the verified binary chunks. Packs built before the tone output was added are refused by the checker; rebuild them. Run `node check-pack.cjs "<path to browser-pack>"` first. Do not put secrets or other files in that folder. Restart the preview and analyze the recording again.

Browser storage can be cleared or evicted. Export anything important. Keep this private development build on this machine.
