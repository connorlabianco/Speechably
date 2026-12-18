"""
Acoustic (voice-only) emotion model.

Default: 3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes (MIT licence).
It is a WavLM model trained on MSP-Podcast, which is natural podcast speech
from many speakers, and it predicts arousal, dominance and valence on
roughly a 0-1 scale.

It replaces r-f/wav2vec-english-speech-emotion-recognition. That model was
fine-tuned on about 30 actors reading scripted lines (SAVEE, RAVDESS, TESS),
so it does not transfer to people speaking naturally into a laptop mic.

Arousal, dominance and valence are also a better fit for coaching than
seven acted emotion categories. They map directly to "energy",
"assurance" and "positivity", and they live in the same space as the text
ratings, which is what the incongruence check needs (services/fusion.py).

Set ACOUSTIC_MODEL to a model you fine-tuned with training/finetune_ser.py
(a local path or a Hub repo containing speechably_ser.json) to use your own.
"""
import os
import sys
import threading
from typing import Dict, List, Optional

import numpy as np

DEFAULT_MODEL = "3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes"
SR = 16000


class AcousticModel:
    def __init__(self, model_id: Optional[str] = None, revision: Optional[str] = None,
                 categorical_id: Optional[str] = None):
        self.model_id = model_id or os.environ.get("ACOUSTIC_MODEL", DEFAULT_MODEL)
        # Pin a commit when the model needs trust_remote_code (ACOUSTIC_MODEL_REVISION),
        # so a change on the Hub can't silently change the code that runs here.
        self.revision = revision or os.environ.get("ACOUSTIC_MODEL_REVISION") or None
        self.categorical_id = categorical_id if categorical_id is not None else \
            os.environ.get("ACOUSTIC_CATEGORICAL_MODEL", "")
        self.device = os.environ.get("ACOUSTIC_DEVICE", "cpu")   # "cuda" for batch evaluation
        self._lock = threading.Lock()
        self._loaded = False
        self.backend = None
        self.error: Optional[str] = None

    # ------------------------------------------------------------------ load
    def load(self):
        with self._lock:
            if self._loaded:
                return
            import torch
            torch.set_num_threads(max(1, int(os.environ.get("TORCH_THREADS", "4"))))
            try:
                self._load_main()
                self._load_categorical()
                self.model.to(self.device)
                if getattr(self, "cat_model", None) is not None:
                    self.cat_model.to(self.device)
                self._loaded = True
                print(f"Acoustic model ready: {self.model_id} ({self.backend})", file=sys.stderr)
            except Exception as e:  # noqa: BLE001 - surface any load failure to the API
                self.error = f"{type(e).__name__}: {e}"
                print(f"Acoustic model failed to load: {self.error}", file=sys.stderr)
                raise

    def _resolve_dir(self, model_id: str) -> Optional[str]:
        """Return a local dir if this is a Speechably-format model, else None."""
        from services.ser_model import CONFIG_NAME
        if os.path.isdir(model_id):
            return model_id if os.path.exists(os.path.join(model_id, CONFIG_NAME)) else None
        try:
            from huggingface_hub import hf_hub_download, snapshot_download
            hf_hub_download(model_id, CONFIG_NAME, revision=self.revision)
            return snapshot_download(model_id, revision=self.revision)
        except Exception:
            return None

    def _load_main(self):
        local = self._resolve_dir(self.model_id)
        if local:
            from services.ser_model import load_ser
            self.model = load_ser(local)
            self.dims = self.model.dims
            self.backend = "speechably"
            return
        from transformers import AutoModelForAudioClassification
        self.model = AutoModelForAudioClassification.from_pretrained(
            self.model_id, trust_remote_code=True, revision=self.revision)
        self.model.eval()
        cfg = self.model.config
        self.mean = float(getattr(cfg, "mean", 0.0))
        self.std = float(getattr(cfg, "std", 1.0))
        self.model_sr = int(getattr(cfg, "sampling_rate", SR))
        id2label = {int(k): v.lower() for k, v in cfg.id2label.items()}
        self.dims = [id2label[i] for i in range(len(id2label))]
        self.backend = "odyssey"

    def _load_categorical(self):
        self.cat_model = None
        if not self.categorical_id:
            return
        from transformers import AutoModelForAudioClassification
        self.cat_model = AutoModelForAudioClassification.from_pretrained(
            self.categorical_id, trust_remote_code=True,
            revision=os.environ.get("ACOUSTIC_CATEGORICAL_REVISION") or None)
        self.cat_model.eval()
        cfg = self.cat_model.config
        self.cat_mean = float(getattr(cfg, "mean", 0.0))
        self.cat_std = float(getattr(cfg, "std", 1.0))
        self.cat_labels = [cfg.id2label[i] if i in cfg.id2label else cfg.id2label[str(i)]
                           for i in range(len(cfg.id2label))]

    # --------------------------------------------------------------- predict
    @staticmethod
    def _as_tensor(out):
        if isinstance(out, dict):
            out = out.get("logits", next(iter(out.values())))
        elif hasattr(out, "logits"):
            out = out.logits
        elif isinstance(out, (tuple, list)):
            out = out[0]
        return out

    def _resample(self, x: np.ndarray, target_sr: int) -> np.ndarray:
        if target_sr == SR:
            return x
        n = int(round(len(x) * target_sr / SR))
        return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)

    def predict(self, clip: np.ndarray) -> Dict[str, float]:
        """Return {'arousal','dominance','valence'} (0-1) for one audio clip."""
        import torch
        self.load()
        clip = clip.astype(np.float32)
        if len(clip) < int(0.5 * SR):
            clip = np.pad(clip, (0, int(0.5 * SR) - len(clip)))
        result: Dict[str, float] = {}
        with torch.no_grad():
            if self.backend == "speechably":
                x = (clip - clip.mean()) / (clip.std() + 1e-7)
                out = self.model(torch.from_numpy(x)[None, :].to(self.device),
                                 attention_mask=torch.ones(1, len(x), dtype=torch.long, device=self.device))
                vals = out["vad"][0].float().cpu().tolist()
                result.update({d: float(v) for d, v in zip(self.dims, vals)})
                if "logits" in out and self.model.labels:
                    probs = torch.softmax(out["logits"][0].float().cpu(), -1).tolist()
                    result["category_probs"] = dict(zip(self.model.labels, probs))
            else:
                x = self._resample(clip, self.model_sr)
                x = (x - self.mean) / (self.std + 1e-6)
                wav = torch.from_numpy(x)[None, :].to(self.device)
                mask = torch.ones(1, wav.shape[1], device=self.device)
                vals = self._as_tensor(self.model(wav, mask))[0].float().cpu().tolist()
                result.update({d: float(v) for d, v in zip(self.dims, vals)})
            if self.cat_model is not None:
                x = (clip - self.cat_mean) / (self.cat_std + 1e-6)
                wav = torch.from_numpy(x)[None, :].to(self.device)
                logits = self._as_tensor(self.cat_model(wav, torch.ones(1, wav.shape[1], device=self.device)))[0].cpu()
                probs = torch.softmax(logits, -1).tolist()
                result["category_probs"] = dict(zip(self.cat_labels, probs))
        for d in ("arousal", "dominance", "valence"):
            result[d] = float(np.clip(result.get(d, 0.5), 0.0, 1.0))
        return result

    def predict_windows(self, audio: np.ndarray, windows: List[tuple]) -> Dict[str, float]:
        """Duration-weighted average over the pause-aligned windows of one utterance."""
        preds, weights = [], []
        for s, e in windows:
            clip = audio[int(s * SR):int(e * SR)]
            if len(clip) < int(0.3 * SR):
                continue
            preds.append(self.predict(clip))
            weights.append(e - s)
        if not preds:
            return {}
        w = np.array(weights) / np.sum(weights)
        out = {d: float(sum(wi * p[d] for wi, p in zip(w, preds)))
               for d in ("arousal", "dominance", "valence")}
        if "category_probs" in preds[0]:
            labels = preds[0]["category_probs"].keys()
            out["category_probs"] = {
                k: float(sum(wi * p["category_probs"][k] for wi, p in zip(w, preds))) for k in labels}
        return out


_instance: Optional[AcousticModel] = None


def get_acoustic_model() -> AcousticModel:
    global _instance
    if _instance is None:
        _instance = AcousticModel()
    return _instance
