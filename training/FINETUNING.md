# Evaluating and tuning on your own audio

The benchmarks in `docs/BENCHMARKS.md` use public, acted speech. Before changing any model, measure
what the app gets on audio that looks like real uploads.

## 1. Build a held-out test set

- 10+ speakers (with consent), 3–5 minutes each, laptop or phone mics, presentation-style speech.
- Cut into utterances: run the app once per talk, or
  `python training/calibrate_fusion.py dump --audio_dir data/talks --out data/utts.jsonl`.
- Rate each clip for arousal, valence and dominance on 1–7, with **at least 3 raters**, averaged.
- **Voice labels must judge tone, not words.** Give raters low-pass-filtered audio, which keeps
  pitch and rhythm but removes the words:
  `ffmpeg -i clip.wav -af lowpass=f=400 clip_tone_only.wav`
- For conflict labels, have 8–10 people read each line of `incongruence_prompts.csv` twice, once
  in a matching tone and once in a clashing tone ("I'm thrilled to show you this", read flat).

Save a CSV with columns `path,speaker,arousal,valence,dominance,split` (split = `test`), then:

```bash
pip install -r training/requirements-train.txt
python training/prepare_manifest.py --own_csv data/my_test.csv --own_scale 1-7 --out data/own_test.csv
python training/evaluate_ser.py --manifest data/own_test.csv --split test
```

Report CCC per dimension **and** per speaker. Published natural-speech baselines (MSP-Podcast) sit
around 0.4–0.7 depending on the dimension, with valence weakest from audio alone.

## 2. Refit the fusion

`training/bench_incongruence.py` fits every fusion parameter (acoustic calibration, per-channel
polarity models, residual model, threshold) on a calibration split and writes
`fusion_config.json`. The shipped file was fitted with the local RoBERTa words model. If Gemini
rates the words instead, its scores sit on a different scale, so refit before trusting conflict
flags.

## 3. Fine-tune the voice model (only if step 1 shows it is weak)

The CREMA-D results do not justify this yet: the voice channel already separates emotions well. If
your own audio says otherwise, train in two stages:

```bash
# Stage 1: natural speech (MSP-Podcast needs an institution-signed licence from UT Dallas)
python training/prepare_manifest.py --msp_labels MSP/Labels/labels_consensus.csv --msp_audio MSP/Audios \
    --crema_dir CREMA-D/AudioWAV --out data/manifest.csv
python training/finetune_ser.py --manifest data/manifest.csv --backbone microsoft/wavlm-base-plus \
    --labels angry,happy,neutral,sad --epochs 8 --batch 8 --grad_accum 4 --fp16 --out runs/stage1

# Stage 2: adapt to your recordings (low LR, frozen lower layers, early stopping)
python training/finetune_ser.py --manifest data/own_manifest.csv --init_from runs/stage1/best \
    --lr 1e-5 --head_lr 2e-4 --epochs 5 --freeze_layers 8 --patience 2 --out runs/stage2
python training/evaluate_ser.py --manifest data/own_test.csv --split test --model runs/stage2/best
```

Point the app at the result with `ACOUSTIC_MODEL=<folder or Hub repo>`, then refit the fusion
(step 2), because the new model's output distribution is different.

## Rules that keep the numbers honest

- Speaker-independent splits: no speaker in both train and test.
- The test set never picks an epoch, a threshold or a method.
- Report per dimension and per speaker, with bootstrap confidence intervals.
- Don't evaluate on RAVDESS, TESS or SAVEE: the v1 model was trained on them.
