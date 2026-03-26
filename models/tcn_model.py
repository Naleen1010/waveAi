"""
WaveAI Pro — Temporal Convolutional Network (TCN)
==================================================
Upgrade 3 new model: TCN with dilated causal convolutions.

Why TCN outperforms plain CNN+LSTM on financial time series:
  - Dilated convolutions give exponentially large receptive field (2^L)
  - Causal padding prevents look-ahead (no future data leakage)
  - Residual connections stabilise gradient flow in deep networks
  - Parallelisable over the sequence (faster than LSTM)
  - Receptive field: with dilation [1,2,4,8,16,32], kernel=3 → 189 bars
    This lets the model see ~3x the 60-bar input context at the deepest layer

Architecture:
  Input (batch, seq, features) → TCN Stack → Global avg pool → 3 heads
  Each TCN block: Causal dilated conv → Weight Norm → GELU → Dropout → Residual
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional
from loguru import logger
import torch as _torch_check

def _safe_device(device: str) -> str:
    if device == "cuda" and not _torch_check.cuda.is_available():
        return "cpu"
    if device == "mps" and not (hasattr(_torch_check.backends, "mps") and _torch_check.backends.mps.is_available()):
        return "cpu"
    return device

from models.cnn_lstm import WAVE_CLASSES, N_WAVES


# ─── CAUSAL DILATED CONV BLOCK ────────────────────────────────────────────────

class TCNBlock(nn.Module):
    """
    Single TCN residual block with causal (left-padded) dilated convolution.
    Input and output have identical shape → residual addition is clean.
    """
    def __init__(self, n_inputs: int, n_outputs: int, kernel_size: int,
                 dilation: int, dropout: float = 0.2):
        super().__init__()
        # Causal padding: pad only on the left so future info never leaks
        pad = (kernel_size - 1) * dilation

        self.conv1 = nn.utils.parametrize.register_parametrization if False else \
            nn.utils.weight_norm(nn.Conv1d(
                n_inputs, n_outputs, kernel_size,
                padding=pad, dilation=dilation,
            ))
        self.conv2 = nn.utils.weight_norm(nn.Conv1d(
            n_outputs, n_outputs, kernel_size,
            padding=pad, dilation=dilation,
        ))
        self.pad   = pad
        self.act   = nn.GELU()
        self.drop  = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(n_outputs)
        self.norm2 = nn.LayerNorm(n_outputs)

        # 1×1 projection for residual when dimensions differ
        self.downsample = (
            nn.Conv1d(n_inputs, n_outputs, 1)
            if n_inputs != n_outputs else None
        )
        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.conv1.weight, 0, 0.01)
        nn.init.normal_(self.conv2.weight, 0, 0.01)

    def _causal_trim(self, x: torch.Tensor, pad: int) -> torch.Tensor:
        """Remove the right-side padding to maintain causal property."""
        return x[:, :, :-pad] if pad > 0 else x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, channels, seq)
        residual = x

        out = self.conv1(x)
        out = self._causal_trim(out, self.pad)
        # LayerNorm expects (batch, seq, channels)
        out = self.norm1(out.transpose(1, 2)).transpose(1, 2)
        out = self.act(out)
        out = self.drop(out)

        out = self.conv2(out)
        out = self._causal_trim(out, self.pad)
        out = self.norm2(out.transpose(1, 2)).transpose(1, 2)
        out = self.act(out)
        out = self.drop(out)

        if self.downsample is not None:
            residual = self.downsample(residual)
        return self.act(out + residual)


# ─── TCN MODEL ────────────────────────────────────────────────────────────────

class TCNWaveModel(nn.Module):
    """
    Full TCN for Elliott Wave classification.
    Uses exponentially increasing dilations so deep layers see the entire
    60-bar input window and beyond.

    Dilations: [1, 2, 4, 8, 16, 32]  → receptive field = 189 bars at kernel=3
    """
    def __init__(
        self,
        n_features:  int   = 87,
        n_channels:  int   = 64,   # Channels per TCN block
        n_levels:    int   = 6,    # Number of dilation levels
        kernel_size: int   = 3,
        dropout:     float = 0.2,
    ):
        super().__init__()
        # Input projection to n_channels
        self.input_proj = nn.Sequential(
            nn.Linear(n_features, n_channels),
            nn.LayerNorm(n_channels),
        )
        # TCN stack with exponential dilations
        blocks = []
        in_ch  = n_channels
        for i in range(n_levels):
            dilation = 2 ** i
            blocks.append(TCNBlock(in_ch, n_channels, kernel_size, dilation, dropout))
            in_ch = n_channels
        self.tcn = nn.Sequential(*blocks)

        # Multi-scale global pooling (avg + max) → 2×n_channels
        pool_out = n_channels * 2

        # Classification heads
        self.wave_head = nn.Sequential(
            nn.Linear(pool_out, pool_out // 2),
            nn.GELU(), nn.Dropout(dropout),
            nn.Linear(pool_out // 2, N_WAVES),
        )
        self.direction_head = nn.Sequential(
            nn.Linear(pool_out, pool_out // 4),
            nn.GELU(), nn.Dropout(dropout),
            nn.Linear(pool_out // 4, 1),
            nn.Sigmoid(),
        )
        self.confidence_head = nn.Sequential(
            nn.Linear(pool_out, pool_out // 4),
            nn.GELU(), nn.Dropout(dropout),
            nn.Linear(pool_out // 4, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        # x: (batch, seq, features)
        out = self.input_proj(x)         # (batch, seq, n_channels)
        out = out.transpose(1, 2)        # (batch, n_channels, seq) for Conv1d
        out = self.tcn(out)              # (batch, n_channels, seq)

        # Multi-scale pooling
        avg_pool = out.mean(dim=2)       # (batch, n_channels)
        max_pool = out.max(dim=2).values # (batch, n_channels)
        pooled   = torch.cat([avg_pool, max_pool], dim=1)  # (batch, 2*n_channels)

        return {
            "wave_logits": self.wave_head(pooled),
            "direction":   self.direction_head(pooled),
            "confidence":  self.confidence_head(pooled),
        }


# ─── PREDICTOR ────────────────────────────────────────────────────────────────

class TCNPredictor:
    def __init__(self, model_path: Optional[str] = None, device: str = "cpu"):
        self.device = torch.device(_safe_device(device))
        self.model  = None
        if model_path:
            self.load(model_path)
        else:
            self.model = TCNWaveModel().to(self.device)
        self.model.eval()

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            cfg        = ckpt.get("config", {})
            n_features = ckpt.get("n_features", 87)
            self.model = TCNWaveModel(
                n_features  = n_features,
                n_channels  = cfg.get("n_channels",  64),
                n_levels    = cfg.get("n_levels",     6),
                kernel_size = cfg.get("kernel_size",  3),
                dropout     = cfg.get("dropout",      0.2),
            ).to(self.device)
            self.model.load_state_dict(ckpt["state_dict"])
        else:
            self.model = TCNWaveModel().to(self.device)
            self.model.load_state_dict(ckpt)
        logger.info(f"TCN model loaded from {path}")

    @torch.no_grad()
    def predict(self, x: np.ndarray) -> Dict:
        tensor = torch.tensor(x[np.newaxis], dtype=torch.float32).to(self.device)
        out    = self.model(tensor)
        wp     = F.softmax(out["wave_logits"], dim=1).cpu().numpy()[0]
        wi     = int(np.argmax(wp))
        dp     = float(out["direction"].cpu().numpy()[0, 0])
        cp     = float(out["confidence"].cpu().numpy()[0, 0])
        return {
            "wave":           WAVE_CLASSES[wi],
            "wave_idx":       wi,
            "wave_probs":     wp.tolist(),
            "direction":      "LONG" if dp > 0.5 else "SHORT",
            "direction_prob": dp,
            "confidence":     cp,
        }

    def save(self, path: str):
        cfg = {"n_channels": 64, "n_levels": 6, "kernel_size": 3, "dropout": 0.2}
        ckpt = {
            "state_dict": self.model.state_dict(),
            "n_features": self.model.input_proj[0].in_features,
            "config":     cfg,
        }
        torch.save(ckpt, path)
        logger.info(f"TCN model saved to {path}")