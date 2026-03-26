"""
WaveAI Pro — Wave Transformer Model
=====================================
A Transformer encoder that treats OHLCV feature sequences like
tokens in NLP — using self-attention to learn relationships between
distant candles (e.g. Wave 1 start ↔ Wave 3 peak).

Architecture:
  Positional Encoding → Transformer Encoder (4 layers, 8 heads)
  → CLS token pooling → Wave class + Direction + Confidence heads

Input:  (batch, seq_len=60, n_features)
Output: wave_logits[9], direction, confidence
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional
from loguru import logger
import torch as _torch_check

def _safe_device(device: str) -> str:
    if device == "cuda" and not _torch_check.cuda.is_available():
        return "cpu"
    if device == "mps" and not (hasattr(_torch_check.backends, "mps") and _torch_check.backends.mps.is_available()):
        return "cpu"
    return device

from models.cnn_lstm import WAVE_CLASSES, N_WAVES, N_FEATURES


# ─── POSITIONAL ENCODING ──────────────────────────────────────────────────────

class SinusoidalPositionalEncoding(nn.Module):
    """
    Classic sinusoidal encoding from "Attention Is All You Need".
    Gives the model awareness of candle position in the sequence.
    """

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        pe = pe.unsqueeze(0)               # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


# ─── WAVE TRANSFORMER ─────────────────────────────────────────────────────────

class WaveTransformerModel(nn.Module):
    """
    Transformer Encoder for Elliott Wave classification.

    Key design choices:
    - CLS token prepended to the sequence (like BERT) — its final
      hidden state is used for classification.
    - Pre-norm (LayerNorm before attention) for stable training.
    - Learned input projection from n_features → d_model.
    """

    def __init__(
        self,
        n_features:  int   = N_FEATURES,
        seq_len:     int   = 60,
        d_model:     int   = 128,
        nhead:       int   = 8,
        num_layers:  int   = 4,
        dim_ff:      int   = 512,
        dropout:     float = 0.1,
    ):
        super().__init__()
        assert d_model % nhead == 0, "d_model must be divisible by nhead"

        self.d_model = d_model

        # ── Input projection ──────────────────────────────────────────────────
        self.input_proj = nn.Sequential(
            nn.Linear(n_features, d_model),
            nn.LayerNorm(d_model),
        )

        # ── CLS token ────────────────────────────────────────────────────────
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))

        # ── Positional encoding ───────────────────────────────────────────────
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=seq_len + 1, dropout=dropout)

        # ── Transformer Encoder ───────────────────────────────────────────────
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,      # Pre-norm for stability
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model),
        )

        # ── Classification heads ──────────────────────────────────────────────
        self.wave_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, N_WAVES),
        )
        self.direction_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )
        self.confidence_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(
        self,
        x: torch.Tensor,               # (batch, seq_len, n_features)
        src_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:

        B, T, _ = x.shape

        # Project features to model dimension
        x = self.input_proj(x)                              # (B, T, d_model)

        # Prepend CLS token
        cls = self.cls_token.expand(B, -1, -1)              # (B, 1, d_model)
        x   = torch.cat([cls, x], dim=1)                    # (B, T+1, d_model)

        # Positional encoding
        x = self.pos_enc(x)

        # Adjust mask for CLS token
        if src_key_padding_mask is not None:
            cls_mask = torch.zeros(B, 1, dtype=torch.bool, device=x.device)
            src_key_padding_mask = torch.cat([cls_mask, src_key_padding_mask], dim=1)

        # Transformer encoding
        encoded = self.transformer(x, src_key_padding_mask=src_key_padding_mask)
        # (B, T+1, d_model)

        # Use CLS token output for classification
        cls_out = encoded[:, 0, :]                          # (B, d_model)

        return {
            "wave_logits": self.wave_head(cls_out),         # (B, N_WAVES)
            "direction":   self.direction_head(cls_out),    # (B, 1)
            "confidence":  self.confidence_head(cls_out),   # (B, 1)
            "cls_embedding": cls_out,                       # (B, d_model) for analysis
        }


# ─── INFERENCE WRAPPER ────────────────────────────────────────────────────────

class WaveTransformerPredictor:
    """
    Inference wrapper for the Wave Transformer model.
    """

    def __init__(self, model_path: Optional[str] = None, device: str = "cpu"):
        self.device = torch.device(_safe_device(device))
        self.model  = None
        if model_path:
            self.load(model_path)
        else:
            self.model = WaveTransformerModel().to(self.device)
        self.model.eval()

    def load(self, path: str):
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            cfg        = checkpoint.get("config", {})
            n_features = checkpoint.get("n_features", N_FEATURES)
            self.model = WaveTransformerModel(
                n_features = n_features,
                d_model    = cfg.get("d_model",    128),
                nhead      = cfg.get("nhead",        8),
                num_layers = cfg.get("num_layers",   4),
                dropout    = cfg.get("dropout",    0.1),
            ).to(self.device)
            self.model.load_state_dict(checkpoint["state_dict"])
        else:
            # Legacy bare state_dict — infer n_features from input_proj weight
            n_features = list(checkpoint.values())[0].shape[1]
            self.model = WaveTransformerModel(n_features=n_features).to(self.device)
            self.model.load_state_dict(checkpoint)
        logger.info(f"Wave Transformer loaded from {path} (n_features={n_features})")

    @torch.no_grad()
    def predict(self, x: np.ndarray) -> Dict:
        """
        Args:
            x: (seq_len, n_features)
        """
        tensor = torch.tensor(x[np.newaxis], dtype=torch.float32).to(self.device)
        out    = self.model(tensor)

        wave_probs = F.softmax(out["wave_logits"], dim=1).cpu().numpy()[0]
        wave_idx   = int(np.argmax(wave_probs))
        direction  = float(out["direction"].cpu().numpy()[0, 0])
        confidence = float(out["confidence"].cpu().numpy()[0, 0])

        return {
            "wave":           WAVE_CLASSES[wave_idx],
            "wave_idx":       wave_idx,
            "wave_probs":     wave_probs.tolist(),
            "direction":      "LONG" if direction > 0.5 else "SHORT",
            "direction_prob": direction,
            "confidence":     confidence,
        }