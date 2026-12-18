"""
Speechably's own speech-emotion model format, shared by inference
(services/acoustic_model.py) and fine-tuning (training/finetune_ser.py).

Architecture: a WavLM / wav2vec2 / HuBERT encoder, a learned weighted sum of
all hidden layers (emotion cues sit in the middle layers more than the last
one), attentive statistics pooling, then:
  - a regression head for arousal, dominance and valence in [0, 1], and
  - an optional classification head for categorical labels.

On-disk layout, which `save_pretrained_ser` writes and `load_ser` reads:
  speechably_ser.json   - head config (dims, labels, backbone name, sr)
  backbone/config.json - encoder config, so no extra download is needed
  model.safetensors    - all weights
"""
import json
import os
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel

CONFIG_NAME = "speechably_ser.json"
DIMS = ["arousal", "dominance", "valence"]


class AttentiveStatsPool(nn.Module):
    def __init__(self, hidden: int, bottleneck: int = 128):
        super().__init__()
        self.att = nn.Sequential(nn.Linear(hidden, bottleneck), nn.Tanh(), nn.Linear(bottleneck, 1))

    def forward(self, h: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        scores = self.att(h).squeeze(-1)                       # B, T
        if mask is not None:
            scores = scores.masked_fill(~mask.bool(), torch.finfo(scores.dtype).min)
        w = torch.softmax(scores, dim=-1).unsqueeze(-1)        # B, T, 1
        mean = (w * h).sum(1)
        var = (w * (h - mean.unsqueeze(1)) ** 2).sum(1).clamp_min(1e-6)
        return torch.cat([mean, var.sqrt()], dim=-1)


class SpeechablySER(nn.Module):
    def __init__(self, backbone, dims: List[str] = DIMS, labels: Optional[List[str]] = None,
                 dropout: float = 0.1):
        super().__init__()
        self.backbone = backbone
        cfg = backbone.config
        n_layers = cfg.num_hidden_layers + 1
        self.layer_weights = nn.Parameter(torch.zeros(n_layers))
        hidden = cfg.hidden_size
        self.pool = AttentiveStatsPool(hidden)
        self.proj = nn.Sequential(nn.Linear(2 * hidden, 256), nn.GELU(), nn.Dropout(dropout))
        self.dims = list(dims)
        self.labels = list(labels) if labels else []
        self.reg_head = nn.Linear(256, len(self.dims))
        self.cls_head = nn.Linear(256, len(self.labels)) if self.labels else None

    def freeze_feature_encoder(self):
        if hasattr(self.backbone, "freeze_feature_encoder"):
            self.backbone.freeze_feature_encoder()

    def forward(self, input_values: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        out = self.backbone(input_values, attention_mask=attention_mask,
                            output_hidden_states=True)
        hs = torch.stack(out.hidden_states, dim=0)             # L, B, T, H
        w = torch.softmax(self.layer_weights, dim=0)
        h = (w[:, None, None, None] * hs).sum(0)               # B, T, H
        frame_mask = None
        if attention_mask is not None and hasattr(self.backbone, "_get_feature_vector_attention_mask"):
            frame_mask = self.backbone._get_feature_vector_attention_mask(h.shape[1], attention_mask)
        z = self.proj(self.pool(h, frame_mask))
        result = {"vad": torch.sigmoid(self.reg_head(z))}
        if self.cls_head is not None:
            result["logits"] = self.cls_head(z)
        return result


def build_ser(backbone_name: str, dims: List[str] = DIMS,
              labels: Optional[List[str]] = None) -> SpeechablySER:
    backbone = AutoModel.from_pretrained(backbone_name)
    model = SpeechablySER(backbone, dims, labels)
    model._backbone_name = backbone_name
    return model


def save_pretrained_ser(model: SpeechablySER, out_dir: str, extra: Optional[dict] = None):
    from safetensors.torch import save_file
    os.makedirs(out_dir, exist_ok=True)
    model.backbone.config.save_pretrained(os.path.join(out_dir, "backbone"))
    cfg = {
        "format": "speechably-ser-v1",
        "backbone": getattr(model, "_backbone_name", model.backbone.config._name_or_path),
        "dims": model.dims,
        "labels": model.labels,
        "sampling_rate": 16000,
        "normalize": "per_utterance_zero_mean_unit_var",
    }
    cfg.update(extra or {})
    with open(os.path.join(out_dir, CONFIG_NAME), "w") as f:
        json.dump(cfg, f, indent=2)
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(state, os.path.join(out_dir, "model.safetensors"))


def load_ser(model_dir: str, device: str = "cpu") -> SpeechablySER:
    from safetensors.torch import load_file
    with open(os.path.join(model_dir, CONFIG_NAME)) as f:
        cfg = json.load(f)
    bcfg = AutoConfig.from_pretrained(os.path.join(model_dir, "backbone"))
    backbone = AutoModel.from_config(bcfg)
    model = SpeechablySER(backbone, cfg["dims"], cfg.get("labels") or None)
    state = load_file(os.path.join(model_dir, "model.safetensors"))
    model.load_state_dict(state)
    model.ser_config = cfg
    return model.to(device).eval()
