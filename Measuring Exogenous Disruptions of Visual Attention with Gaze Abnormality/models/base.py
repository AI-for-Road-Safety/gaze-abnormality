"""
Shared model base: BaseDeepAD, network blocks, and train/test helpers
for Anomaly Transformer, NCAD, and DIF.
"""

from __future__ import annotations

import importlib
import time
import warnings
from abc import ABC

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.utils import weight_norm
from torch.utils.data import DataLoader, TensorDataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_sub_seqs(x_arr, seq_len, stride=1):
    """Sliding windows from (n_samples, n_features) -> (n_subseqs, seq_len, n_features)."""
    if len(x_arr.shape) == 1:
        x_arr = x_arr.reshape(-1, 1)

    n_samples, n_features = x_arr.shape
    if n_samples == 0:
        return np.zeros((1, max(seq_len, 1), n_features))

    if n_samples < seq_len:
        seq_len = n_samples

    n_subseqs = max(1, (n_samples - seq_len) // stride + 1)
    sub_seqs = np.zeros((n_subseqs, seq_len, n_features))
    for i in range(n_subseqs):
        start_idx = min(i * stride, n_samples - seq_len)
        end_idx = start_idx + seq_len
        sub_seqs[i] = x_arr[start_idx:end_idx]
    return sub_seqs

class BaseDeepAD(ABC):
    def __init__(
        self,
        model_name="BaseModel",
        data_type="ts",
        epochs=100,
        batch_size=64,
        lr=1e-3,
        network="MLP",
        seq_len=100,
        stride=1,
        device=None,
        verbose=0,
        random_state=42,
        **kwargs,
    ):
        self.model_name = model_name
        self.data_type = data_type
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.network = network
        self.seq_len = seq_len
        self.stride = stride
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.verbose = verbose
        self.random_state = random_state
        self.patience = int(kwargs.pop("patience", 0) or 0)
        self.min_delta = float(kwargs.pop("min_delta", 1e-4))
        for key, value in kwargs.items():
            setattr(self, key, value)
        self.net = None
        self.criterion = None
        self.training_history = []
        self.train_data = None
        self.train_label = None

    def fit(self, X, y=None):
        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        self.n_features = X.shape[1]
        self.train_data = X
        self.train_label = np.zeros(len(X), dtype=int) if y is None else np.asarray(y)
        train_loader, net, criterion = self.training_prepare(X, self.train_label)
        self.net = net
        self.criterion = criterion
        history = []
        for epoch in range(self.epochs):
            epoch_loss = 0.0
            n_batches = 0
            for batch_idx, batch in enumerate(train_loader):
                loss = self.training_forward(batch, net, criterion)
                if hasattr(self, "training_backward"):
                    self.training_backward(loss, getattr(self, "optimizer", None))
                epoch_loss += float(loss.item() if hasattr(loss, "item") else loss)
                n_batches += 1
            avg = epoch_loss / max(n_batches, 1)
            history.append(avg)
            if self.verbose:
                print(f"[{self.model_name}] epoch {epoch + 1}/{self.epochs} loss={avg:.4f}")
        self.training_history = history
        return self

    def decision_function(self, X):
        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        test_loader = self.inference_prepare(X)
        scores = []
        self.net.eval()
        with torch.no_grad():
            for batch in test_loader:
                batch_scores = self.inference_forward(batch, self.net)
                scores.append(np.asarray(batch_scores).reshape(-1))
        if not scores:
            return np.zeros(len(X), dtype=float)
        return np.concatenate(scores)[: len(X)]

    def training_prepare(self, X, y):
        raise NotImplementedError

    def training_forward(self, batch, net, criterion):
        raise NotImplementedError

    def inference_prepare(self, X):
        raise NotImplementedError

    def inference_forward(self, batch, net):
        raise NotImplementedError

    def _set_threshold(self, scores, contamination=0.1):
        scores = np.asarray(scores, dtype=float)
        if scores.size == 0:
            return 0.0
        try:
            threshold = float(np.quantile(scores, 1.0 - contamination))
        except Exception:
            med = float(np.median(scores))
            mad = float(np.median(np.abs(scores - med)))
            sigma = 1.4826 * mad if (1.4826 * mad) > 1e-12 else 1e-6
            threshold = med + 3.0 * sigma
        return threshold

    def predict(self, X, contamination=0.1):
        scores = self.decision_function(X)
        threshold = self._set_threshold(scores, contamination=contamination)
        return (scores > threshold).astype(int)

# --- network blocks (NCAD / DIF) ---

def _instantiate_class(module_name: str, class_name: str):
    module = importlib.import_module(module_name)
    return getattr(module, class_name)()

def _handle_n_hidden(n_hidden):
    if isinstance(n_hidden, int):
        return n_hidden, 1
    if isinstance(n_hidden, str):
        hidden = [int(a) for a in n_hidden.split(",")]
        if np.std(hidden) != 0:
            warnings.warn(
                "use the first hidden num, the rest hidden numbers are deprecated",
                UserWarning,
                stacklevel=2,
            )
        return int(hidden[0]), len(hidden)
    raise TypeError("n_hidden should be a string or a int.")

def cal_score(x_reduced, forest):
    """IsolationForest: invert so larger values are more anomalous."""
    return -np.asarray(forest.decision_function(x_reduced), dtype=float)

class Chomp1d(torch.nn.Module):
    def __init__(self, chomp_size):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, : -self.chomp_size].contiguous() if self.chomp_size else x

class TcnResidualBlock(torch.nn.Module):
    def __init__(
        self,
        n_inputs,
        n_outputs,
        kernel_size,
        stride,
        dilation,
        padding,
        dropout=0.2,
        activation="ReLU",
        bias=True,
    ):
        super().__init__()
        self.conv1 = weight_norm(
            torch.nn.Conv1d(
                n_inputs, n_outputs, kernel_size, stride=stride, padding=padding, bias=bias, dilation=dilation
            )
        )
        self.chomp1 = Chomp1d(padding)
        self.act1 = _instantiate_class("torch.nn.modules.activation", activation)
        self.dropout1 = torch.nn.Dropout(dropout)
        self.conv2 = weight_norm(
            torch.nn.Conv1d(
                n_outputs, n_outputs, kernel_size, stride=stride, padding=padding, bias=bias, dilation=dilation
            )
        )
        self.chomp2 = Chomp1d(padding)
        self.act2 = _instantiate_class("torch.nn.modules.activation", activation)
        self.dropout2 = torch.nn.Dropout(dropout)
        self.net = torch.nn.Sequential(
            self.conv1, self.chomp1, self.act1, self.dropout1,
            self.conv2, self.chomp2, self.act2, self.dropout2,
        )
        self.downsample = torch.nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.act = _instantiate_class("torch.nn.modules.activation", activation)
        self.init_weights()

    def init_weights(self):
        self.conv1.weight.data.normal_(0, 0.01)
        self.conv2.weight.data.normal_(0, 0.01)
        if self.downsample is not None:
            self.downsample.weight.data.normal_(0, 0.01)

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.act(out + res)

class TCNnet(torch.nn.Module):
    def __init__(
        self,
        n_features,
        n_hidden="8",
        n_output=20,
        kernel_size=2,
        bias=False,
        dropout=0.2,
        activation="ReLU",
        **_kwargs,
    ):
        super().__init__()
        if isinstance(n_hidden, int):
            n_hidden = [n_hidden]
        elif isinstance(n_hidden, str):
            n_hidden = [int(a) for a in n_hidden.split(",")]
        layers = []
        dropout = 0.0 if dropout is None else dropout
        for i, hidden in enumerate(n_hidden):
            dilation = 2 ** i
            padding = (kernel_size - 1) * dilation
            in_ch = n_features if i == 0 else n_hidden[i - 1]
            layers.append(
                TcnResidualBlock(
                    in_ch, hidden, kernel_size, stride=1, dilation=dilation,
                    padding=padding, dropout=dropout, bias=bias, activation=activation,
                )
            )
        self.network = torch.nn.Sequential(*layers)
        self.l1 = torch.nn.Linear(n_hidden[-1], n_output, bias=bias)

    def forward(self, x):
        out = self.network(x.transpose(2, 1)).transpose(2, 1)[:, -1]
        return self.l1(out)

class SamePadConv(torch.nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1, groups=1):
        super().__init__()
        self.receptive_field = (kernel_size - 1) * dilation + 1
        padding = self.receptive_field // 2
        self.conv = torch.nn.Conv1d(
            in_channels, out_channels, kernel_size, padding=padding, dilation=dilation, groups=groups
        )
        self.remove = 1 if self.receptive_field % 2 == 0 else 0

    def forward(self, x):
        out = self.conv(x)
        return out[:, :, : -self.remove] if self.remove else out

class ConvBlock(torch.nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation, final=False):
        super().__init__()
        self.conv1 = SamePadConv(in_channels, out_channels, kernel_size, dilation=dilation)
        self.conv2 = SamePadConv(out_channels, out_channels, kernel_size, dilation=dilation)
        self.projector = (
            torch.nn.Conv1d(in_channels, out_channels, 1)
            if in_channels != out_channels or final
            else None
        )

    def forward(self, x):
        residual = x if self.projector is None else self.projector(x)
        x = torch.nn.functional.gelu(x)
        x = self.conv1(x)
        x = torch.nn.functional.gelu(x)
        x = self.conv2(x)
        return x + residual

class DilatedConvEncoder(torch.nn.Module):
    def __init__(self, n_features, n_hidden="20", n_output=20, bias=False, kernel_size=3, **_kwargs):
        super().__init__()
        hidden_dim, n_layers = _handle_n_hidden(n_hidden)
        self.input_fc = torch.nn.Linear(n_features, hidden_dim, bias=bias)
        channels = [hidden_dim] * n_layers + [n_output]
        self.net = torch.nn.Sequential(
            *[
                ConvBlock(
                    channels[i - 1] if i > 0 else hidden_dim,
                    channels[i],
                    kernel_size=kernel_size,
                    dilation=2 ** i,
                    final=(i == len(channels) - 1),
                )
                for i in range(len(channels))
            ]
        )

    def forward(self, x):
        x = self.input_fc(x).transpose(1, 2)
        x = self.net(x).transpose(1, 2)
        return torch.nn.functional.max_pool1d(x.transpose(1, 2), kernel_size=x.size(1)).transpose(1, 2).squeeze(1)

# --- train / test helpers ---

def my_kl_loss(p, q):
    res = p * (torch.log(p + 0.0001) - torch.log(q + 0.0001))
    return torch.mean(torch.sum(torch.sum(res, dim=-1), dim=1))

def train_anomaly_transformer(X_gaze_train, num_epochs):
    """Train Anomaly Transformer on windows shaped (N, T, C)."""
    from .anomalytransformer import AnomalyTransformer

    X_gaze_train = torch.FloatTensor(X_gaze_train).to(device)
    train_loader = DataLoader(
        TensorDataset(X_gaze_train),
        batch_size=4 if device.type == "cpu" else 16,
        shuffle=True,
    )

    win_size = X_gaze_train.size(1)
    enc_in = X_gaze_train.size(2)
    net = AnomalyTransformer(
        win_size=win_size,
        enc_in=enc_in,
        c_out=enc_in,
        d_model=64,
        n_heads=2,
        e_layers=1,
        d_ff=128,
        dropout=0.1,
        device=device,
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(net.parameters(), lr=0.0005)
    print(
        f"Training anomaly_transformer on {device} (win={win_size}, C={enc_in})",
        flush=True,
    )

    train_losses = []
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        for batch in train_loader:
            inputs = batch[0].to(device)
            outputs, series, prior, _sigmas = net(inputs)
            recon_loss = criterion(outputs, inputs)
            series_loss = torch.tensor(0.0, device=device)
            prior_loss = torch.tensor(0.0, device=device)
            for i in range(len(series)):
                series_loss = series_loss + my_kl_loss(series[i], prior[i])
                prior_loss = prior_loss + my_kl_loss(prior[i], series[i])
            loss = recon_loss + 0.1 * (series_loss + prior_loss)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        avg = epoch_loss / max(len(train_loader), 1)
        train_losses.append(avg)
        print(f"Epoch [{epoch + 1}/{num_epochs}], Loss: {avg:.4f}", flush=True)
    return net, train_losses

def test_anomaly_transformer(net, X_gaze_test, detect_anomalies, timestamp):
    """Per-window reconstruction MSE; return errors, anomaly flags, threshold."""
    X_gaze_test = torch.FloatTensor(X_gaze_test).to(device)
    test_loader = DataLoader(TensorDataset(X_gaze_test), batch_size=32, shuffle=False)

    test_errors = []
    with torch.no_grad():
        for batch in test_loader:
            inputs = batch[0].to(device)
            outputs, *_ = net(inputs)
            for i in range(inputs.size(0)):
                loss = nn.MSELoss()(outputs[i : i + 1], inputs[i : i + 1])
                test_errors.append(loss.item())

    test_errors = np.asarray(test_errors, dtype=float)
    med = float(np.median(test_errors))
    mad = float(np.median(np.abs(test_errors - med)))
    sigma = 1.4826 * mad if (1.4826 * mad) > 1e-12 else 1e-6
    threshold = med + 3.0 * sigma
    anomalies = detect_anomalies(test_errors, threshold)
    return test_errors, anomalies, threshold

def _flatten_windows(X):
    if X is None or np.asarray(X).size == 0:
        raise ValueError("input windows are empty")
    X = np.asarray(X)
    if X.ndim == 3:
        return X.reshape(X.shape[0], -1)
    if X.ndim == 1:
        return X.reshape(-1, 1)
    return X

def _seq_len_from_windows(X, cap: int = 10) -> int:
    X = np.asarray(X)
    if X.ndim == 3:
        return max(1, min(int(X.shape[1]), cap))
    return max(1, min(5, cap))

def _pad_min_rows(X, min_rows: int = 10):
    if X.shape[0] >= min_rows:
        return X
    pad_n = min_rows - X.shape[0]
    pad_idx = np.random.choice(X.shape[0], pad_n, replace=True)
    return np.vstack([X, X[pad_idx]])

def _batch_size(n: int, default: int = 32) -> int:
    return max(1, min(default, max(1, n // 2)))

def _threshold_errors(test_errors, detect_anomalies):
    test_errors = np.asarray(test_errors, dtype=float)
    med = float(np.median(test_errors)) if test_errors.size else 0.0
    mad = float(np.median(np.abs(test_errors - med))) if test_errors.size else 0.0
    sigma = 1.4826 * mad if (1.4826 * mad) > 1e-12 else 1e-6
    threshold = med + 3.0 * sigma
    anomalies = detect_anomalies(test_errors, threshold)
    return test_errors, anomalies, threshold

def _fit_deepad(cls, X_gaze_train, num_epochs, *, name, extra=None, patience=0, min_delta=1e-4):
    X = _pad_min_rows(_flatten_windows(X_gaze_train))
    seq_len = _seq_len_from_windows(X_gaze_train)
    kwargs = dict(
        seq_len=seq_len,
        stride=1,
        epochs=num_epochs,
        batch_size=_batch_size(X.shape[0]),
        device=device,
        verbose=1,
        random_state=42,
    )
    extra = dict(extra or {})
    y = extra.pop("_y", None)
    kwargs.update(extra)
    print(
        f"Training {name} on {device} "
        f"(n={X.shape[0]}, seq_len={seq_len}, patience={patience})",
        flush=True,
    )
    t0 = time.time()
    net = cls(**kwargs)
    net.patience = int(patience)
    net.min_delta = float(min_delta)
    if y is not None:
        net.fit(X, y)
    else:
        net.fit(X)
    print(f"{name} training completed in {time.time() - t0:.2f}s", flush=True)
    train_losses = getattr(net, "training_history", [0.0] * num_epochs)
    return net, train_losses

def _test_deepad(net, X_gaze_test, detect_anomalies, _timestamp):
    X = _flatten_windows(X_gaze_test)
    n_orig = X.shape[0]
    min_rows = max(int(getattr(net, "seq_len", 10) or 10), 10)
    X = _pad_min_rows(X, min_rows)
    test_errors = np.asarray(net.decision_function(X), dtype=float)
    if test_errors.size == 0:
        test_errors = np.zeros(n_orig, dtype=float)
    elif test_errors.size >= n_orig:
        test_errors = test_errors[:n_orig]
    return _threshold_errors(test_errors, detect_anomalies)

def train_dif(X_gaze_train, num_epochs, patience=1, min_delta=1e-4):
    from .dif import DeepIsolationForestTS

    return _fit_deepad(
        DeepIsolationForestTS,
        X_gaze_train,
        num_epochs,
        name="DIF",
        patience=patience,
        min_delta=min_delta,
        extra={
            "n_ensemble": 8,
            "n_estimators": 6,
            "rep_dim": 32,
            "hidden_dims": 32,
            "max_samples": 64,
        },
    )

def test_dif(net, X_gaze_test, detect_anomalies, timestamp):
    return _test_deepad(net, X_gaze_test, detect_anomalies, timestamp)

def train_ncad(X_gaze_train, num_epochs, patience=1, min_delta=1e-4):
    from .ncad import NCAD

    return _fit_deepad(
        NCAD,
        X_gaze_train,
        num_epochs,
        name="NCAD",
        patience=patience,
        min_delta=min_delta,
        extra={"hidden_dims": "16,16", "rep_dim": 32, "kernel_size": 3, "suspect_win_len": 4},
    )

def test_ncad(net, X_gaze_test, detect_anomalies, timestamp):
    return _test_deepad(net, X_gaze_test, detect_anomalies, timestamp)

