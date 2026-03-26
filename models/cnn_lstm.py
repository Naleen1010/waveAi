"""
WaveAI Pro — CNN + LSTM Model
==============================
Architecture:
  1. 1D CNN layers extract local price patterns (Elliott wave shapes)
  2. LSTM layers capture sequential dependencies across the wave structure
  3. Attention mechanism highlights the most important timesteps
  4. Dense head outputs: wave_class (0-8) + direction (LONG/SHORT) + confidence

Input:  (batch, seq_len=60, n_features)
Output: (wave_logits[9], direction_prob, confidence)

Training labels come from the Elliott Wave Engine's rule-based output.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple
from loguru import logger


# ─── WAVE CLASSES ─────────────────────────────────────────────────────────────

WAVE_CLASSES = ["W1", "W2", "W3", "W4", "W5", "WA", "WB", "WC", "UNKNOWN"]
N_WAVES      = len(WAVE_CLASSES)          # 9
N_FEATURES   = 42                         # Must match IndicatorEngine output


# ─── ATTENTION BLOCK ──────────────────────────────────────────────────────────

class TemporalAttention(nn.Module):
    """
    Soft attention over LSTM hidden states.
    Assigns importance weights to each timestep so the model can
    'focus' on key turning points in the wave structure.
    """
    def __init__(self, hidden_size: int):
        super().__init__()
        self.attn = nn.Linear(hidden_size, 1)

    def forward(self, lstm_out: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # lstm_out: (batch, seq, hidden)
        scores  = self.attn(lstm_out).squeeze(-1)            # (batch, seq)
        weights = F.softmax(scores, dim=1).unsqueeze(-1)     # (batch, seq, 1)
        context = (lstm_out * weights).sum(dim=1)            # (batch, hidden)
        return context, weights.squeeze(-1)


# ─── CNN + LSTM MODEL ─────────────────────────────────────────────────────────

class CNNLSTMWaveModel(nn.Module):
    """
    Multi-task model that predicts:
      1. Current Elliott Wave class (9-way classification)
      2. Trading direction (binary: 0=SHORT, 1=LONG)
      3. Confidence score (regression 0-1)
    """

    def __init__(
        self,
        n_features:   int   = N_FEATURES,
        seq_len:      int   = 60,
        cnn_filters:  list  = None,
        lstm_units:   list  = None,
        dropout:      float = 0.3,
    ):
        super().__init__()
        cnn_filters = cnn_filters or [32, 64, 128]
        lstm_units  = lstm_units  or [128, 64]

        # ── CNN feature extractor ─────────────────────────────────────────────
        cnn_layers = []
        in_ch = n_features
        for out_ch in cnn_filters:
            cnn_layers += [
                nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1),
                nn.BatchNorm1d(out_ch),
                nn.GELU(),
                nn.Dropout(dropout * 0.5),
            ]
            in_ch = out_ch
        self.cnn = nn.Sequential(*cnn_layers)
        # After CNN, shape: (batch, cnn_filters[-1], seq_len)

        # ── Stacked LSTM ──────────────────────────────────────────────────────
        lstm_in = cnn_filters[-1]
        self.lstms = nn.ModuleList()
        for i, units in enumerate(lstm_units):
            self.lstms.append(nn.LSTM(
                lstm_in, units,
                batch_first=True,
                bidirectional=(i == 0),   # First LSTM is bidirectional
            ))
            lstm_in = units * 2 if i == 0 else units
        self.lstm_dropout = nn.Dropout(dropout)

        # ── Attention ─────────────────────────────────────────────────────────
        self.attention = TemporalAttention(lstm_in)

        # ── Classification heads ──────────────────────────────────────────────
        hidden = lstm_in
        self.wave_head = nn.Sequential(
            nn.Linear(hidden, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, N_WAVES),
        )
        self.direction_head = nn.Sequential(
            nn.Linear(hidden, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )
        self.confidence_head = nn.Sequential(
            nn.Linear(hidden, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        x: torch.Tensor,       # (batch, seq_len, n_features)
    ) -> Dict[str, torch.Tensor]:

        # CNN expects (batch, channels, seq)
        out = self.cnn(x.permute(0, 2, 1))  # → (batch, filters[-1], seq)
        out = out.permute(0, 2, 1)           # → (batch, seq, filters[-1])

        # LSTM stack
        for lstm in self.lstms:
            out, _ = lstm(out)
            out = self.lstm_dropout(out)

        # Attention context
        context, attn_weights = self.attention(out)

        return {
            "wave_logits": self.wave_head(context),         # (batch, 9)
            "direction":   self.direction_head(context),    # (batch, 1)
            "confidence":  self.confidence_head(context),   # (batch, 1)
            "attn_weights": attn_weights,                   # (batch, seq)
        }


# ─── LOSS FUNCTION ────────────────────────────────────────────────────────────

class WaveModelLoss(nn.Module):
    """
    Combined loss:
      L = λ₁·CrossEntropy(wave) + λ₂·BCE(direction) + λ₃·MSE(confidence)
    """
    def __init__(self, w_wave: float = 1.0, w_dir: float = 1.5, w_conf: float = 0.5):
        super().__init__()
        self.w_wave = w_wave
        self.w_dir  = w_dir
        self.w_conf = w_conf
        self.ce  = nn.CrossEntropyLoss(label_smoothing=0.1)
        self.bce = nn.BCELoss()
        self.mse = nn.MSELoss()

    def forward(
        self,
        preds: Dict[str, torch.Tensor],
        wave_labels:      torch.Tensor,   # (batch,) long
        direction_labels: torch.Tensor,   # (batch, 1) float
        confidence_labels: torch.Tensor,  # (batch, 1) float
    ) -> torch.Tensor:
        l_wave = self.ce(preds["wave_logits"], wave_labels)
        l_dir  = self.bce(preds["direction"],  direction_labels)
        l_conf = self.mse(preds["confidence"], confidence_labels)
        return self.w_wave * l_wave + self.w_dir * l_dir + self.w_conf * l_conf


# ─── INFERENCE WRAPPER ────────────────────────────────────────────────────────

class CNNLSTMPredictor:
    """
    Wraps the trained model for single-sample inference.
    Returns a dict with wave, direction, confidence, and attention weights.
    """

    def __init__(self, model_path: Optional[str] = None, device: str = "cpu"):
        self.device = torch.device(device)
        self.model  = None   # Built from checkpoint on load
        if model_path:
            self.load(model_path)
        else:
            # Default uninitialised model (needed before training)
            self.model = CNNLSTMWaveModel().to(self.device)
        self.model.eval()

    def load(self, path: str):
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        # Support both old bare state_dict and new checkpoint dict
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            cfg          = checkpoint.get("config", {})
            n_features   = checkpoint.get("n_features", N_FEATURES)
            self.model   = CNNLSTMWaveModel(
                n_features  = n_features,
                cnn_filters = cfg.get("cnn_filters", [32, 64, 128]),
                lstm_units  = cfg.get("lstm_units",  [128, 64]),
                dropout     = cfg.get("dropout",     0.3),
            ).to(self.device)
            self.model.load_state_dict(checkpoint["state_dict"])
        else:
            # Legacy: bare state_dict — infer n_features from first conv weight
            n_features = list(checkpoint.values())[0].shape[1]
            self.model = CNNLSTMWaveModel(n_features=n_features).to(self.device)
            self.model.load_state_dict(checkpoint)
        logger.info(f"CNN+LSTM model loaded from {path} (n_features={n_features})")

    @torch.no_grad()
    def predict(self, x: np.ndarray) -> Dict:
        """
        Args:
            x: numpy array of shape (seq_len, n_features) — one sample
        Returns:
            dict with keys: wave, direction, confidence, attn_weights
        """
        tensor = torch.tensor(x[np.newaxis], dtype=torch.float32).to(self.device)
        out    = self.model(tensor)

        wave_probs  = F.softmax(out["wave_logits"], dim=1).cpu().numpy()[0]
        wave_idx    = int(np.argmax(wave_probs))
        direction   = float(out["direction"].cpu().numpy()[0, 0])
        confidence  = float(out["confidence"].cpu().numpy()[0, 0])
        attn        = out["attn_weights"].cpu().numpy()[0]

        return {
            "wave":         WAVE_CLASSES[wave_idx],
            "wave_idx":     wave_idx,
            "wave_probs":   wave_probs.tolist(),
            "direction":    "LONG" if direction > 0.5 else "SHORT",
            "direction_prob": direction,
            "confidence":   confidence,
            "attn_weights": attn.tolist(),
        }


# ─── TRAINER ──────────────────────────────────────────────────────────────────

class CNNLSTMTrainer:
    """
    Training loop for the CNN+LSTM model.
    Expects pre-processed dataset from DatasetBuilder.
    """

    def __init__(
        self,
        model:     CNNLSTMWaveModel,
        lr:        float = 0.001,
        device:    str   = "cpu",
    ):
        # Auto-fallback: if CUDA requested but unavailable, use CPU silently
        import torch as _torch
        if device == "cuda" and not _torch.cuda.is_available():
            device = "cpu"
        elif device == "mps" and not (hasattr(_torch.backends, "mps") and _torch.backends.mps.is_available()):
            device = "cpu"
        self.device    = device
        self.model     = model.to(device)
        self.criterion = WaveModelLoss()
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=50, eta_min=1e-5
        )

    def train_epoch(self, dataloader) -> float:
        self.model.train()
        total_loss = 0.0
        for batch in dataloader:
            x, w_lbl, d_lbl, c_lbl = [b.to(self.device) for b in batch]
            self.optimizer.zero_grad()
            preds = self.model(x)
            loss  = self.criterion(preds, w_lbl, d_lbl, c_lbl)
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            total_loss += loss.item()
        self.scheduler.step()
        return total_loss / max(len(dataloader), 1)

    @torch.no_grad()
    def evaluate(self, dataloader) -> Dict:
        self.model.eval()
        correct_wave = 0
        correct_dir  = 0
        total        = 0
        for batch in dataloader:
            x, w_lbl, d_lbl, _ = [b.to(self.device) for b in batch]
            out   = self.model(x)
            pred_w = out["wave_logits"].argmax(dim=1)
            pred_d = (out["direction"] > 0.5).float().squeeze()
            correct_wave += (pred_w == w_lbl).sum().item()
            correct_dir  += (pred_d == d_lbl.squeeze()).sum().item()
            total        += w_lbl.size(0)
        return {
            "wave_accuracy": correct_wave / max(total, 1),
            "dir_accuracy":  correct_dir  / max(total, 1),
        }

    def save(self, path: str):
        # Store n_features + config so Predictor can rebuild exact architecture
        cnn_filters = [layer.out_channels
                       for layer in self.model.cnn
                       if isinstance(layer, torch.nn.Conv1d)]
        lstm_units  = [lstm.hidden_size for lstm in self.model.lstms]
        checkpoint  = {
            "state_dict": self.model.state_dict(),
            "n_features": self.model.cnn[0].weight.shape[1],
            "config": {"cnn_filters": cnn_filters, "lstm_units": lstm_units, "dropout": 0.3},
        }
        torch.save(checkpoint, path)
        logger.info(f"CNN+LSTM model saved to {path}")