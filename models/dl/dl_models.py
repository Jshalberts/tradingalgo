"""
Deep Learning Models: LSTM, CNN, Temporal Fusion Transformer.
Built with PyTorch for flexibility and GPU support.
"""

import numpy as np
import pandas as pd
from typing import Union, Optional, Tuple, List
from loguru import logger

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from models.base_model import BaseModel


# ─────────────────────────────────────────────────────────────────────────────
# Utility: sequence builder
# ─────────────────────────────────────────────────────────────────────────────

def build_sequences(X: np.ndarray, y: np.ndarray,
                    seq_len: int) -> Tuple[np.ndarray, np.ndarray]:
    """Create rolling window sequences for sequential models.

    Args:
        X: Feature matrix (n_samples × n_features).
        y: Target array (n_samples,).
        seq_len: Window length.

    Returns:
        Tuple (X_seq, y_seq) with shapes (N, seq_len, n_features) and (N,).
    """
    Xs, ys = [], []
    for i in range(seq_len, len(X)):
        Xs.append(X[i - seq_len:i])
        ys.append(y[i])
    return np.array(Xs, dtype=np.float32), np.array(ys, dtype=np.float32)


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ─────────────────────────────────────────────────────────────────────────────
# LSTM Architecture
# ─────────────────────────────────────────────────────────────────────────────

class _LSTMNet(nn.Module):
    def __init__(self, input_size, hidden_sizes, dropout):
        super().__init__()
        layers = []
        prev = input_size
        for i, h in enumerate(hidden_sizes):
            layers.append(nn.LSTM(prev, h, batch_first=True,
                                  dropout=dropout if i < len(hidden_sizes) - 1 else 0))
            prev = h
        self.lstm_layers = nn.ModuleList([l for l in layers])
        self.fc = nn.Linear(prev, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        for lstm in self.lstm_layers:
            x, _ = lstm(x)
            x = self.dropout(x)
        out = self.fc(x[:, -1, :])
        return out.squeeze(-1)


class LSTMModel(BaseModel):
    """Multi-layer LSTM for sequential return forecasting.

    Args:
        hidden_sizes (list): Hidden units per LSTM layer e.g. [128, 64, 32].
        dropout (float): Dropout probability between layers.
        sequence_length (int): Look-back window.
        batch_size (int): Training batch size.
        epochs (int): Maximum training epochs.
        patience (int): Early stopping patience.
        learning_rate (float): Adam optimizer learning rate.
    """

    def __init__(self,
                 hidden_sizes: List[int] = None,
                 dropout: float = 0.3,
                 sequence_length: int = 20,
                 batch_size: int = 32,
                 epochs: int = 100,
                 patience: int = 15,
                 learning_rate: float = 0.001):
        super().__init__("LSTM")
        self.hidden_sizes = hidden_sizes or [128, 64, 32]
        self.dropout = dropout
        self.sequence_length = sequence_length
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.learning_rate = learning_rate
        self._net: Optional[_LSTMNet] = None
        self._scaler_X = None
        self._scaler_y = None

    def _scale(self, X_train, y_train, X_val=None, y_val=None):
        from sklearn.preprocessing import StandardScaler
        sx = StandardScaler()
        sy = StandardScaler()
        shape = X_train.shape
        X_tr = sx.fit_transform(X_train.reshape(-1, shape[-1])).reshape(shape)
        y_tr = sy.fit_transform(y_train.reshape(-1, 1)).ravel()
        self._scaler_X = sx
        self._scaler_y = sy
        if X_val is not None:
            vs = X_val.shape
            X_v = sx.transform(X_val.reshape(-1, vs[-1])).reshape(vs)
            y_v = sy.transform(y_val.reshape(-1, 1)).ravel()
            return X_tr, y_tr, X_v, y_v
        return X_tr, y_tr

    def fit(self, X: Union[pd.DataFrame, np.ndarray],
            y: Union[pd.Series, np.ndarray],
            X_val=None, y_val=None, **kwargs) -> "LSTMModel":
        if isinstance(X, pd.DataFrame):
            self.feature_names = X.columns.tolist()
            X_arr = X.values.astype(np.float32)
        else:
            X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32).ravel()

        # Build sequences
        X_seq, y_seq = build_sequences(X_arr, y_arr, self.sequence_length)

        if X_val is not None and y_val is not None:
            X_val_arr = (X_val.values if isinstance(X_val, pd.DataFrame)
                         else np.asarray(X_val, dtype=np.float32))
            y_val_arr = np.asarray(y_val, dtype=np.float32).ravel()
            X_seq, y_seq, X_val_seq, y_val_seq = self._scale(
                X_seq, y_seq,
                *build_sequences(X_val_arr, y_val_arr, self.sequence_length)
            )
        else:
            # Split off last 10% for validation
            n_val = max(1, int(0.1 * len(X_seq)))
            X_seq, y_seq = self._scale(X_seq, y_seq)
            X_val_seq = X_seq[-n_val:]
            y_val_seq = y_seq[-n_val:]
            X_seq = X_seq[:-n_val]
            y_seq = y_seq[:-n_val]

        device = _device()
        n_features = X_seq.shape[2]
        self._net = _LSTMNet(n_features, self.hidden_sizes, self.dropout).to(device)
        optimizer = optim.Adam(self._net.parameters(), lr=self.learning_rate)
        criterion = nn.MSELoss()
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

        train_ds = TensorDataset(
            torch.tensor(X_seq, dtype=torch.float32),
            torch.tensor(y_seq, dtype=torch.float32)
        )
        train_dl = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True)

        best_val = np.inf
        patience_count = 0
        best_state = None

        for epoch in range(self.epochs):
            self._net.train()
            for xb, yb in train_dl:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                pred = self._net(xb)
                loss = criterion(pred, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(self._net.parameters(), 1.0)
                optimizer.step()

            # Validation
            self._net.eval()
            with torch.no_grad():
                xv = torch.tensor(X_val_seq, dtype=torch.float32).to(device)
                yv = torch.tensor(y_val_seq, dtype=torch.float32).to(device)
                val_loss = criterion(self._net(xv), yv).item()

            scheduler.step(val_loss)
            if val_loss < best_val:
                best_val = val_loss
                best_state = {k: v.cpu().clone() for k, v in self._net.state_dict().items()}
                patience_count = 0
            else:
                patience_count += 1
                if patience_count >= self.patience:
                    logger.info(f"LSTM early stopping at epoch {epoch+1}")
                    break

        if best_state:
            self._net.load_state_dict(best_state)
        self.model = self._net
        self.is_fitted = True
        self.training_history["best_val_loss"] = best_val
        logger.info(f"LSTM fitted — best val loss: {best_val:.6f}")
        return self

    def predict(self, X: Union[pd.DataFrame, np.ndarray], **kwargs) -> np.ndarray:
        self._check_fitted()
        X_arr = (X.values if isinstance(X, pd.DataFrame) else np.asarray(X)).astype(np.float32)

        if len(X_arr) < self.sequence_length:
            raise ValueError(f"Need at least {self.sequence_length} samples to predict.")

        if self._scaler_X:
            shape = X_arr.shape
            X_arr = self._scaler_X.transform(X_arr.reshape(-1, shape[-1])).reshape(shape)

        # Build sequences from last sequence_length observations
        X_seq = np.array([X_arr[i - self.sequence_length:i]
                          for i in range(self.sequence_length, len(X_arr) + 1)], dtype=np.float32)

        device = _device()
        self._net.eval()
        with torch.no_grad():
            preds = self._net(torch.tensor(X_seq).to(device)).cpu().numpy()

        if self._scaler_y:
            preds = self._scaler_y.inverse_transform(preds.reshape(-1, 1)).ravel()
        return preds


# ─────────────────────────────────────────────────────────────────────────────
# 1D CNN Architecture
# ─────────────────────────────────────────────────────────────────────────────

class _CNNNet(nn.Module):
    def __init__(self, in_channels, filters, kernels, pool_size, dense_units, dropout):
        super().__init__()
        conv_layers = []
        ch = in_channels
        for f, k in zip(filters, kernels):
            conv_layers += [
                nn.Conv1d(ch, f, kernel_size=k, padding=k // 2),
                nn.ReLU(),
                nn.MaxPool1d(pool_size),
                nn.Dropout(dropout),
            ]
            ch = f
        self.conv = nn.Sequential(*conv_layers)
        self.flatten = nn.Flatten()
        self.fc_layers = nn.ModuleList()
        self.dropouts = nn.ModuleList()
        prev = None
        for du in dense_units:
            self.fc_layers.append(nn.LazyLinear(du))
            self.dropouts.append(nn.Dropout(dropout))
        self.out = nn.LazyLinear(1)

    def forward(self, x):
        # x: (B, seq_len, features) → Conv expects (B, features, seq_len)
        x = x.permute(0, 2, 1)
        x = self.conv(x)
        x = self.flatten(x)
        for fc, dr in zip(self.fc_layers, self.dropouts):
            x = torch.relu(fc(x))
            x = dr(x)
        return self.out(x).squeeze(-1)


class CNNModel(BaseModel):
    """1D Convolutional Neural Network for financial time-series.

    Detects local patterns (momentum spikes, reversals) via learned filters.

    Args:
        filters (list): Convolutional filter counts per layer.
        kernel_sizes (list): Kernel width per conv layer.
        pool_size (int): Max-pooling size.
        dense_units (list): Fully-connected layer sizes.
        dropout (float): Dropout probability.
        sequence_length (int): Input window.
        epochs (int): Training epochs.
        patience (int): Early stopping patience.
        learning_rate (float): Adam LR.
    """

    def __init__(self,
                 filters: List[int] = None,
                 kernel_sizes: List[int] = None,
                 pool_size: int = 2,
                 dense_units: List[int] = None,
                 dropout: float = 0.3,
                 sequence_length: int = 20,
                 batch_size: int = 32,
                 epochs: int = 100,
                 patience: int = 15,
                 learning_rate: float = 0.001):
        super().__init__("CNN")
        self.filters = filters or [64, 32, 16]
        self.kernel_sizes = kernel_sizes or [3, 3, 3]
        self.pool_size = pool_size
        self.dense_units = dense_units or [64, 32]
        self.dropout = dropout
        self.sequence_length = sequence_length
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.learning_rate = learning_rate
        self._net = None
        self._scaler_X = None
        self._scaler_y = None

    def fit(self, X, y, **kwargs) -> "CNNModel":
        from sklearn.preprocessing import StandardScaler
        X_arr = (X.values if isinstance(X, pd.DataFrame) else np.asarray(X)).astype(np.float32)
        y_arr = np.asarray(y, dtype=np.float32).ravel()
        if isinstance(X, pd.DataFrame):
            self.feature_names = X.columns.tolist()

        X_seq, y_seq = build_sequences(X_arr, y_arr, self.sequence_length)

        # Scale
        sx, sy = StandardScaler(), StandardScaler()
        shape = X_seq.shape
        X_seq = sx.fit_transform(X_seq.reshape(-1, shape[-1])).reshape(shape)
        y_seq = sy.fit_transform(y_seq.reshape(-1, 1)).ravel()
        self._scaler_X, self._scaler_y = sx, sy

        n_val = max(1, int(0.1 * len(X_seq)))
        X_tr, y_tr = X_seq[:-n_val], y_seq[:-n_val]
        X_vl, y_vl = X_seq[-n_val:], y_seq[-n_val:]

        device = _device()
        n_features = X_seq.shape[2]
        self._net = _CNNNet(n_features, self.filters, self.kernel_sizes,
                            self.pool_size, self.dense_units, self.dropout).to(device)

        # Forward pass to initialise LazyLinear layers
        dummy = torch.zeros(1, self.sequence_length, n_features).to(device)
        _ = self._net(dummy)

        optimizer = optim.Adam(self._net.parameters(), lr=self.learning_rate)
        criterion = nn.MSELoss()

        train_dl = DataLoader(
            TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr)),
            batch_size=self.batch_size, shuffle=True
        )

        best_val, patience_count, best_state = np.inf, 0, None
        for epoch in range(self.epochs):
            self._net.train()
            for xb, yb in train_dl:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                loss = criterion(self._net(xb), yb)
                loss.backward()
                optimizer.step()

            self._net.eval()
            with torch.no_grad():
                val_loss = criterion(
                    self._net(torch.tensor(X_vl).to(device)),
                    torch.tensor(y_vl).to(device)
                ).item()

            if val_loss < best_val:
                best_val = val_loss
                best_state = {k: v.cpu().clone() for k, v in self._net.state_dict().items()}
                patience_count = 0
            else:
                patience_count += 1
                if patience_count >= self.patience:
                    break

        if best_state:
            self._net.load_state_dict(best_state)
        self.model = self._net
        self.is_fitted = True
        logger.info(f"CNN fitted — best val loss: {best_val:.6f}")
        return self

    def predict(self, X, **kwargs) -> np.ndarray:
        self._check_fitted()
        X_arr = (X.values if isinstance(X, pd.DataFrame) else np.asarray(X)).astype(np.float32)
        if self._scaler_X:
            shape = X_arr.shape
            X_arr = self._scaler_X.transform(X_arr.reshape(-1, shape[-1])).reshape(shape)
        X_seq = np.array([X_arr[i - self.sequence_length:i]
                          for i in range(self.sequence_length, len(X_arr) + 1)], dtype=np.float32)
        device = _device()
        self._net.eval()
        with torch.no_grad():
            preds = self._net(torch.tensor(X_seq).to(device)).cpu().numpy()
        if self._scaler_y:
            preds = self._scaler_y.inverse_transform(preds.reshape(-1, 1)).ravel()
        return preds


# ─────────────────────────────────────────────────────────────────────────────
# Simple Transformer
# ─────────────────────────────────────────────────────────────────────────────

class _TransformerNet(nn.Module):
    def __init__(self, n_features, d_model, nhead, num_layers, dim_ff, dropout, seq_len):
        super().__init__()
        self.input_proj = nn.Linear(n_features, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=dim_ff, dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.fc = nn.Linear(d_model * seq_len, 1)
        self.flatten = nn.Flatten()

    def forward(self, x):
        x = self.input_proj(x)
        x = self.transformer(x)
        x = self.flatten(x)
        return self.fc(x).squeeze(-1)


class TransformerModel(BaseModel):
    """Transformer encoder model for multi-step attention over time series.

    Uses multi-head self-attention to weigh the importance of each time step,
    capturing both short-term and long-range dependencies.

    Args:
        d_model (int): Embedding dimension.
        nhead (int): Number of attention heads.
        num_encoder_layers (int): Stacked encoder layers.
        dim_feedforward (int): FFN intermediate dimension.
        dropout (float): Dropout probability.
        sequence_length (int): Look-back window.
    """

    def __init__(self,
                 d_model: int = 64,
                 nhead: int = 8,
                 num_encoder_layers: int = 3,
                 dim_feedforward: int = 256,
                 dropout: float = 0.1,
                 sequence_length: int = 30,
                 batch_size: int = 32,
                 epochs: int = 100,
                 patience: int = 20,
                 learning_rate: float = 0.0001):
        super().__init__("Transformer")
        self.d_model = d_model
        self.nhead = nhead
        self.num_encoder_layers = num_encoder_layers
        self.dim_feedforward = dim_feedforward
        self.dropout = dropout
        self.sequence_length = sequence_length
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.learning_rate = learning_rate
        self._net = None
        self._scaler_X = None
        self._scaler_y = None

    def fit(self, X, y, **kwargs) -> "TransformerModel":
        from sklearn.preprocessing import StandardScaler
        X_arr = (X.values if isinstance(X, pd.DataFrame) else np.asarray(X)).astype(np.float32)
        y_arr = np.asarray(y, dtype=np.float32).ravel()

        X_seq, y_seq = build_sequences(X_arr, y_arr, self.sequence_length)
        sx, sy = StandardScaler(), StandardScaler()
        shape = X_seq.shape
        X_seq = sx.fit_transform(X_seq.reshape(-1, shape[-1])).reshape(shape)
        y_seq = sy.fit_transform(y_seq.reshape(-1, 1)).ravel()
        self._scaler_X, self._scaler_y = sx, sy

        n_val = max(1, int(0.1 * len(X_seq)))
        X_tr, y_tr = X_seq[:-n_val], y_seq[:-n_val]
        X_vl, y_vl = X_seq[-n_val:], y_seq[-n_val:]

        n_features = X_seq.shape[2]
        device = _device()
        self._net = _TransformerNet(
            n_features, self.d_model, self.nhead,
            self.num_encoder_layers, self.dim_feedforward,
            self.dropout, self.sequence_length
        ).to(device)

        optimizer = optim.AdamW(self._net.parameters(), lr=self.learning_rate, weight_decay=1e-4)
        criterion = nn.HuberLoss()
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs)

        train_dl = DataLoader(
            TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr)),
            batch_size=self.batch_size, shuffle=True
        )

        best_val, patience_count, best_state = np.inf, 0, None
        for epoch in range(self.epochs):
            self._net.train()
            for xb, yb in train_dl:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                loss = criterion(self._net(xb), yb)
                loss.backward()
                nn.utils.clip_grad_norm_(self._net.parameters(), 0.5)
                optimizer.step()
            scheduler.step()

            self._net.eval()
            with torch.no_grad():
                vl = criterion(
                    self._net(torch.tensor(X_vl).to(device)),
                    torch.tensor(y_vl).to(device)
                ).item()

            if vl < best_val:
                best_val = vl
                best_state = {k: v.cpu().clone() for k, v in self._net.state_dict().items()}
                patience_count = 0
            else:
                patience_count += 1
                if patience_count >= self.patience:
                    break

        if best_state:
            self._net.load_state_dict(best_state)
        self.model = self._net
        self.is_fitted = True
        logger.info(f"Transformer fitted — best val loss: {best_val:.6f}")
        return self

    def predict(self, X, **kwargs) -> np.ndarray:
        self._check_fitted()
        X_arr = (X.values if isinstance(X, pd.DataFrame) else np.asarray(X)).astype(np.float32)
        if self._scaler_X:
            shape = X_arr.shape
            X_arr = self._scaler_X.transform(X_arr.reshape(-1, shape[-1])).reshape(shape)
        X_seq = np.array([X_arr[i - self.sequence_length:i]
                          for i in range(self.sequence_length, len(X_arr) + 1)], dtype=np.float32)
        device = _device()
        self._net.eval()
        with torch.no_grad():
            preds = self._net(torch.tensor(X_seq).to(device)).cpu().numpy()
        if self._scaler_y:
            preds = self._scaler_y.inverse_transform(preds.reshape(-1, 1)).ravel()
        return preds
