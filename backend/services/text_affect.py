"""
Local text-only affect rater (the "words" channel without an API key).

Loads a model trained by training/finetune_text_vad.py (RoBERTa on EmoBank).
It reads the transcript only, never the audio, exactly like the Gemini rater,
and returns the same fields so services/fusion.py can't tell them apart.

Scale: the model predicts z-scores of EmoBank ratings. They are mapped to the
app's 0-1 scale with the same convention as the voice channel,
    score = 0.5 + SPREAD * z     (SPREAD = 0.18, clipped to 0-1)
so 0.5 means "as neutral as a typical sentence", for both channels.

Set TEXT_AFFECT_MODEL to a local folder or a Hub repo id. If it is unset or
fails to load, the app falls back to Gemini for the words.
"""
import json
import os
import sys
import threading
from typing import Dict, List, Optional

import numpy as np

SPREAD = 0.18
META_NAME = "speechably_text_vad.json"


class TextAffectModel:
    def __init__(self, model_id: Optional[str] = None, revision: Optional[str] = None):
        self.model_id = model_id or os.environ.get("TEXT_AFFECT_MODEL", "")
        self.revision = revision or os.environ.get("TEXT_AFFECT_REVISION") or None
        self._lock = threading.Lock()
        self._loaded = False
        self.error: Optional[str] = None

    @property
    def configured(self) -> bool:
        return bool(self.model_id)

    def _local_dir(self) -> str:
        if os.path.isdir(self.model_id):
            return self.model_id
        from huggingface_hub import snapshot_download
        return snapshot_download(self.model_id, revision=self.revision)

    def load(self):
        with self._lock:
            if self._loaded:
                return
            import torch
            from torch import nn
            from transformers import AutoModel, AutoTokenizer
            path = self._local_dir()
            with open(os.path.join(path, META_NAME)) as f:
                self.meta = json.load(f)
            self.tok = AutoTokenizer.from_pretrained(path)
            self.enc = AutoModel.from_pretrained(path).eval()
            self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(self.enc.config.hidden_size, 3))
            self.head.load_state_dict(torch.load(os.path.join(path, "vad_head.pt"), map_location="cpu"))
            self.head.eval()
            self.dims = self.meta["dims"]
            self._loaded = True
            print(f"Text affect model ready: {self.model_id}", file=sys.stderr)

    def predict_z(self, texts: List[str]) -> np.ndarray:
        import torch
        self.load()
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), 32):
                enc = self.tok(texts[i:i + 32], padding=True, truncation=True,
                               max_length=self.meta.get("max_len", 128), return_tensors="pt")
                x = self.enc(**enc).last_hidden_state
                m = enc["attention_mask"].unsqueeze(-1).float()
                out.append(self.head((x * m).sum(1) / m.sum(1).clamp(min=1)).numpy())
        return np.concatenate(out) if out else np.zeros((0, 3))

    def rate(self, texts: List[str]) -> List[Dict]:
        """Same shape as GeminiService.rate_text_affect."""
        clean = [t if t and t.strip() else "." for t in texts]
        z = self.predict_z(clean)
        rows = []
        for t, zz in zip(texts, z):
            vals = {d: float(np.clip(0.5 + SPREAD * zz[k], 0, 1)) for k, d in enumerate(self.dims)}
            n = len((t or "").split())
            intensity = float(np.clip(max(abs(zz[0]), abs(zz[1])) / 2.0, 0, 1))   # 2 SD from neutral = 1
            rows.append({**{d: round(v, 3) for d, v in vals.items()},
                         "confidence": round(0.85 if n >= 4 else 0.6, 2),
                         "lexical_intensity": round(intensity, 3),
                         "sarcasm_possible": False,
                         "emotion": None,
                         "rater": "local"})
        return rows


_instance: Optional[TextAffectModel] = None


def get_text_affect_model() -> TextAffectModel:
    global _instance
    if _instance is None:
        _instance = TextAffectModel()
    return _instance
