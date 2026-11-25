from __future__ import annotations

import argparse
import json
import os
import random
import sys
import traceback
from datetime import datetime
from pathlib import Path

# Conda NumPy/MKL and PyTorch both ship Intel OpenMP on Windows.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np

from preprocess import (
    EVENT_MAT_LEFT,
    EVENT_MAT_RIGHT,
    EVENT_UNKNOWN,
    OUTPUT_DIR,
    list_available_subject_runs,
    load_segments,
    resolve_subject_run,
    segment_gaze_xy,
)

N_BASELINE = 6
N_DISRUPTION = 1
CONTRAST_DIR = OUTPUT_DIR / "contrast"
PRIMARY_MODEL = "Anomaly Transformer"
# (label, train function, test function). The primary model uses the
# early-stopping trainer in this file. Every model is written under
# output/contrast/<slug>/.
MODEL_SPECS = (
    (PRIMARY_MODEL, "", ""),
    ("NCAD", "train_ncad", "test_ncad"),
    ("DIF", "train_dif", "test_dif"),
)
DEFAULT_MODELS = tuple(spec[0] for spec in MODEL_SPECS)
MAT_EVENT = {
    "left": EVENT_MAT_LEFT,
    "right": EVENT_MAT_RIGHT,
}
ROLE_BASELINE = "baseline"
ROLE_DISRUPTION = "disruption"
ROLE_DISRUPTION_LEFT = "disruption_left"
ROLE_DISRUPTION_RIGHT = "disruption_right"
COMPARISON_LEFT_RIGHT = "left_right"
JOINT_EVENTS = (EVENT_UNKNOWN, EVENT_MAT_LEFT, EVENT_MAT_RIGHT)


class _Tee:
    """Write to the console and a log file at the same time."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


def _start_run_log(root: str | Path | None = None) -> Path:
    base = Path(root) if root is not None else CONTRAST_DIR
    base.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    path = base / f"{stamp}.log"
    log_file = path.open("w", encoding="utf-8", buffering=1)
    sys.stdout = _Tee(sys.__stdout__, log_file)
    sys.stderr = _Tee(sys.__stderr__, log_file)
    print(f"Logging to {path}")
    return path


def _set_all_seeds(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _detect_anomalies(errors, threshold):
    return errors > threshold


def _normalize_gaze(gaze: np.ndarray, x_max: float, y_max: float) -> np.ndarray:
    out = gaze.astype(np.float64, copy=True)
    out[:, 0] /= max(x_max, 1e-8)
    out[:, 1] /= max(y_max, 1e-8)
    return out


def _windows(gaze: np.ndarray, w: int, stride: int) -> np.ndarray:
    """Slice (N, 2) gaze into (M, w, 2) overlapping windows."""
    n = len(gaze)
    if n < w:
        pad = np.repeat(gaze[-1:], w - n, axis=0)
        gaze = np.vstack([gaze, pad])
        n = len(gaze)
    starts = list(range(0, n - w + 1, stride))
    if not starts:
        starts = [0]
    return np.stack([gaze[s : s + w] for s in starts], axis=0)


def _model_slug(model_name: str) -> str:
    slug = "".join(ch.lower() if ch.isalnum() else "_" for ch in str(model_name).strip())
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug.strip("_")


def _is_primary(model_name: str) -> bool:
    return _model_slug(model_name) == _model_slug(PRIMARY_MODEL)


def _resolve_models(names: list[str] | None) -> list[str]:
    known = {spec[0]: spec for spec in MODEL_SPECS}
    if not names:
        return list(DEFAULT_MODELS)
    resolved: list[str] = []
    for name in names:
        if name not in known:
            raise ValueError(
                f"Unknown model {name!r}. Choose from {tuple(known)}."
            )
        if name not in resolved:
            resolved.append(name)
    return resolved


def _output_root(model_name: str | None, root: str | Path | None = None) -> Path:
    """Every model writes under output/contrast/<model slug>/."""
    base = Path(root) if root is not None else CONTRAST_DIR
    name = model_name or PRIMARY_MODEL
    return base / _model_slug(name)


def _contrast_subject_dir(
    subject: int,
    run: int,
    vru_side: str,
    root: str | Path | None = None,
    model_name: str | None = None,
) -> Path:
    base = _output_root(model_name, root)
    return base / f"S{int(subject)}_R{int(run)}_{vru_side}"


def _contrast_all_dir(
    vru_side: str,
    root: str | Path | None = None,
    model_name: str | None = None,
) -> Path:
    base = _output_root(model_name, root)
    return base / f"all_subjects_{vru_side}"


def _segment_record(seg, role: str) -> dict:
    gaze = segment_gaze_xy(seg)
    segment_id = int(seg["segment_id"].iloc[0])
    event_type = str(seg["eventType"].iloc[0])
    if gaze.size == 0:
        raise ValueError(f"Segment {segment_id} ({event_type}) has no gaze points.")
    action = str(seg["action"].iloc[0]) if "action" in seg.columns else ""
    return {
        "segment_id": segment_id,
        "eventType": event_type,
        "role": role,
        "action": action,
        "roadID_major": int(seg["roadID_major"].iloc[0]),
        "roadID_minor": int(seg["roadID_minor"].iloc[0]),
        "gaze_xy": gaze,
    }


def select_contrast_segments(segments, *, vru_side: str) -> list[dict]:
    """First 6 baseline segments plus the single disruption segment.

    Baseline segments are EVENT_UNKNOWN, ordered by segment_id. Extra
    unknowns (a known data issue that can yield 7) are dropped.
    """
    side = str(vru_side).strip().lower()
    if side not in MAT_EVENT:
        raise ValueError(f"side must be one of {tuple(MAT_EVENT)}, got {vru_side!r}.")
    mat_event = MAT_EVENT[side]
    grouped = {ROLE_BASELINE: [], ROLE_DISRUPTION: []}
    for seg in segments:
        event_type = str(seg["eventType"].iloc[0])
        if event_type == EVENT_UNKNOWN:
            grouped[ROLE_BASELINE].append(_segment_record(seg, ROLE_BASELINE))
        elif event_type == mat_event:
            grouped[ROLE_DISRUPTION].append(_segment_record(seg, ROLE_DISRUPTION))

    for role in grouped:
        grouped[role].sort(key=lambda item: item["segment_id"])

    n_base = len(grouped[ROLE_BASELINE])
    n_mat = len(grouped[ROLE_DISRUPTION])
    if n_base < N_BASELINE or n_mat != N_DISRUPTION:
        raise ValueError(
            f"Need at least {N_BASELINE} baseline ({EVENT_UNKNOWN}) and "
            f"{N_DISRUPTION} disruption ({mat_event}); "
            f"found {n_base} baseline and {n_mat} disruption."
        )
    if n_base > N_BASELINE:
        dropped = [item["segment_id"] for item in grouped[ROLE_BASELINE][N_BASELINE:]]
        grouped[ROLE_BASELINE] = grouped[ROLE_BASELINE][:N_BASELINE]
        print(
            f"Found {n_base} {EVENT_UNKNOWN}; keeping the first {N_BASELINE} "
            f"by segment_id and dropping {dropped}"
        )
    return grouped[ROLE_BASELINE] + grouped[ROLE_DISRUPTION]


def select_left_right_segments(segments) -> list[dict]:
    """First 6 baseline segments plus exogenous left and exogenous right.

    Both disruptions are in the same working set, so a held-out disruption
    is scored after the model has also seen the other disruption.
    """
    wanted = {
        EVENT_UNKNOWN: ROLE_BASELINE,
        EVENT_MAT_LEFT: ROLE_DISRUPTION_LEFT,
        EVENT_MAT_RIGHT: ROLE_DISRUPTION_RIGHT,
    }
    grouped: dict[str, list[dict]] = {role: [] for role in wanted.values()}
    for seg in segments:
        event_type = str(seg["eventType"].iloc[0])
        role = wanted.get(event_type)
        if role is None:
            continue
        grouped[role].append(_segment_record(seg, role))

    for role in grouped:
        grouped[role].sort(key=lambda item: item["segment_id"])

    baseline = grouped[ROLE_BASELINE]
    n_base = len(baseline)
    if n_base < N_BASELINE:
        raise ValueError(
            f"Need at least {N_BASELINE} baseline ({EVENT_UNKNOWN}); found {n_base}."
        )
    if n_base > N_BASELINE:
        dropped = [item["segment_id"] for item in baseline[N_BASELINE:]]
        baseline = baseline[:N_BASELINE]
        print(
            f"Found {n_base} {EVENT_UNKNOWN}; keeping the first {N_BASELINE} "
            f"by segment_id and dropping {dropped}"
        )

    chosen = list(baseline)
    for event_type, role in (
        (EVENT_MAT_LEFT, ROLE_DISRUPTION_LEFT),
        (EVENT_MAT_RIGHT, ROLE_DISRUPTION_RIGHT),
    ):
        items = grouped[role]
        if len(items) != N_DISRUPTION:
            raise ValueError(
                f"Need {N_DISRUPTION} {role} ({event_type}); found {len(items)}."
            )
        chosen.extend(items)
    return chosen


def _anomaly_loss(net, inputs, criterion):
    """Same objective as models.base.train_anomaly_transformer."""
    from models.base import my_kl_loss

    outputs, series, prior, _sigmas = net(inputs)
    recon_loss = criterion(outputs, inputs)
    series_loss = inputs.new_zeros(())
    prior_loss = inputs.new_zeros(())
    for i in range(len(series)):
        series_loss = series_loss + my_kl_loss(series[i], prior[i])
        prior_loss = prior_loss + my_kl_loss(prior[i], series[i])
    return recon_loss + 0.1 * (series_loss + prior_loss)


def _run_epoch(net, loader, criterion, optimizer) -> float:
    net.train()
    total = 0.0
    n_batches = 0
    for batch in loader:
        inputs = batch[0]
        loss = _anomaly_loss(net, inputs, criterion)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += float(loss.item())
        n_batches += 1
    return total / max(n_batches, 1)


def train_anomaly_transformer_early_stop(
    X_gaze_train: np.ndarray,
    num_epochs: int,
    *,
    patience: int = 1,
    min_delta: float = 1e-4,
):
    """
    Train the Anomaly Transformer on every training window.

    When patience > 0, stop after `patience` epochs without a training-loss
    improvement larger than min_delta, and restore the best weights.
    patience <= 0 trains for every epoch and keeps the final weights.
    """
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset

    from models.anomalytransformer import AnomalyTransformer
    from models.base import device

    batch_size = 4 if device.type == "cpu" else 16
    tensor = torch.FloatTensor(np.asarray(X_gaze_train, dtype=np.float32)).to(device)
    train_loader = DataLoader(
        TensorDataset(tensor), batch_size=batch_size, shuffle=True
    )
    win_size = int(tensor.size(1))
    enc_in = int(tensor.size(2))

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
        f"Training anomaly_transformer on {device} "
        f"(win={win_size}, C={enc_in}, train={len(X_gaze_train)}, patience={patience})",
        flush=True,
    )

    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    wait = 0
    stopped_early = False
    epochs_ran = 0

    for epoch in range(num_epochs):
        train_loss = _run_epoch(net, train_loader, criterion, optimizer)
        epochs_ran = epoch + 1
        print(
            f"Epoch [{epochs_ran}/{num_epochs}], train: {train_loss:.4f}",
            flush=True,
        )

        if best_loss - train_loss > min_delta:
            best_loss = train_loss
            best_epoch = epochs_ran
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            wait = 0
        else:
            wait += 1

        if patience > 0 and wait >= patience:
            stopped_early = True
            break

    if patience > 0 and best_state is not None:
        net.load_state_dict(best_state)
        print(
            f"{'Early stop' if stopped_early else 'Finished'} at epoch {epochs_ran}; "
            f"restored best epoch {best_epoch} (train {best_loss:.4f})",
            flush=True,
        )
    else:
        print(f"Finished {epochs_ran} epochs (early stopping off)", flush=True)

    net.eval()
    info = {
        "epochs_ran": epochs_ran,
        "best_epoch": best_epoch if best_epoch else epochs_ran,
        "best_loss": None if best_loss == float("inf") else float(best_loss),
        "stopped_early": stopped_early,
    }
    return net, info


def _mean_and_windows(test_errors) -> tuple[float, list[float]]:
    """Segment score is the mean. The list is one Gaze Abnormality score per window, in order."""
    errors = np.asarray(test_errors, dtype=float).reshape(-1)
    finite = errors[np.isfinite(errors)]
    score = float(np.mean(finite)) if finite.size else float("nan")
    return score, [round(float(v), 8) for v in errors]


def _contrast_score(model, X_test) -> tuple[float, list[float]]:
    from models.base import test_anomaly_transformer

    test_errors, _, _ = test_anomaly_transformer(
        model, X_test, _detect_anomalies, np.arange(len(X_test))
    )
    return _mean_and_windows(test_errors)


def _last_loss(history) -> float | None:
    if history is None:
        return None
    try:
        value = float(history[-1])
    except (TypeError, ValueError, IndexError):
        return None
    if not np.isfinite(value):
        return None
    return value


def _fit_and_score(
    model_name: str,
    X_train: np.ndarray,
    X_test: np.ndarray,
    epochs: int,
    *,
    patience: int,
    min_delta: float,
) -> tuple[float, dict, list[float]]:
    """Train one held-out fold and return the mean score plus each window."""
    if _is_primary(model_name):
        net, info = train_anomaly_transformer_early_stop(
            X_train,
            epochs,
            patience=patience,
            min_delta=min_delta,
        )
        score, window_scores = _contrast_score(net, X_test)
        return score, info, window_scores

    train_name, test_name = next(
        (train_fn, test_fn)
        for label, train_fn, test_fn in MODEL_SPECS
        if label == model_name
    )
    import models.base as tgo

    net, history = getattr(tgo, train_name)(
        X_train,
        epochs,
        patience=patience,
        min_delta=min_delta,
    )
    test_errors, _, _ = getattr(tgo, test_name)(
        net, X_test, _detect_anomalies, np.arange(len(X_test))
    )
    score, window_scores = _mean_and_windows(test_errors)
    best_loss = getattr(net, "best_loss", None)
    if best_loss is None:
        best_loss = _last_loss(history)
    info = {
        "epochs_ran": int(getattr(net, "epochs_ran", epochs) or 0),
        "best_epoch": int(getattr(net, "best_epoch", 0) or 0),
        "best_loss": None if best_loss is None else float(best_loss),
        "stopped_early": bool(getattr(net, "stopped_early", False)),
    }
    return score, info, window_scores


def _summary(iterations: list[dict]) -> dict:
    def _mean(role: str) -> float:
        scores = [
            float(it["score"])
            for it in iterations
            if it["deviated_role"] == role and np.isfinite(it["score"])
        ]
        if not scores:
            return float("nan")
        return float(np.mean(scores))

    baseline_mean = _mean(ROLE_BASELINE)
    disruption_mean = _mean(ROLE_DISRUPTION)
    contrast = disruption_mean - baseline_mean
    summary = {
        "baseline_mean": baseline_mean,
        "disruption_mean": disruption_mean,
        "contrast": float(contrast),
    }
    left_mean = _mean(ROLE_DISRUPTION_LEFT)
    right_mean = _mean(ROLE_DISRUPTION_RIGHT)
    if np.isfinite(left_mean) and np.isfinite(right_mean):
        summary["disruption_left_mean"] = left_mean
        summary["disruption_right_mean"] = right_mean
        summary["contrast_left"] = float(left_mean - baseline_mean)
        summary["contrast_right"] = float(right_mean - baseline_mean)
    return summary


def train_contrast(
    *,
    epochs: int = 10,
    window: int = 10,
    stride: int = 2,
    seed: int = 40,
    subject: int | None = None,
    run: int | None = None,
    vru_side: str = "left",
    patience: int = 1,
    min_delta: float = 1e-4,
    model_name: str = PRIMARY_MODEL,
) -> dict:
    subject, run = resolve_subject_run(subject, run)
    _set_all_seeds(seed)
    if vru_side == COMPARISON_LEFT_RIGHT:
        _events, _gaze, segments = load_segments(
            subject=subject,
            run=run,
            event_types=JOINT_EVENTS,
        )
        sampled = select_left_right_segments(segments)
        mix = (
            f"{N_BASELINE} baseline + {N_DISRUPTION} exogenous left "
            f"+ {N_DISRUPTION} exogenous right"
        )
    else:
        _events, _gaze, segments = load_segments(
            subject=subject, run=run, vru_side=vru_side
        )
        sampled = select_contrast_segments(segments, vru_side=vru_side)
        mix = f"{N_BASELINE} baseline + {N_DISRUPTION} disruption"

    all_xy = np.vstack([s["gaze_xy"] for s in sampled])
    x_max = float(all_xy[:, 0].max())
    y_max = float(all_xy[:, 1].max())

    normed = [_normalize_gaze(s["gaze_xy"], x_max, y_max) for s in sampled]
    win = [_windows(gz, window, stride) for gz in normed]
    n = len(sampled)
    seg_ids = [int(s["segment_id"]) for s in sampled]

    results: dict = {
        "window": window,
        "stride": stride,
        "epochs": epochs,
        "patience": patience,
        "min_delta": min_delta,
        "seed": seed,
        "subject": subject,
        "run": run,
        "side": vru_side,
        "vru_side": vru_side,  # legacy alias of side
        "model": model_name,
        "x_max": x_max,
        "y_max": y_max,
        "n_baseline": N_BASELINE,
        "n_disruption": 2 if vru_side == COMPARISON_LEFT_RIGHT else N_DISRUPTION,
        "segments": [
            {
                "segment_id": s["segment_id"],
                "eventType": s["eventType"],
                "role": s["role"],
                "action": s["action"],
                "roadID_major": s["roadID_major"],
                "roadID_minor": s["roadID_minor"],
                "n_gaze": int(len(s["gaze_xy"])),
                "n_windows": int(len(win[i])),
            }
            for i, s in enumerate(sampled)
        ],
        "iterations": [],
    }

    print(
        f"Contrast set {n} segments "
        f"({mix}, sub={subject}, run={run}, side={vru_side}, model={model_name})"
    )
    for s in results["segments"]:
        print(
            f"  seg={s['segment_id']} "
            f"s{s['roadID_major']}t{s['roadID_minor']} "
            f"n_gaze={s['n_gaze']} wins={s['n_windows']} | {s['role']}"
        )

    for k in range(n):
        _set_all_seeds(seed)
        included = [i for i in range(n) if i != k]
        X_train = np.concatenate([win[i] for i in included], axis=0)
        X_test = win[k]
        try:
            score, info, window_scores = _fit_and_score(
                model_name,
                X_train,
                X_test,
                epochs,
                patience=patience,
                min_delta=min_delta,
            )
        except Exception as e:
            print(f"  [{model_name}] iter {k + 1}: FAILED ({e})")
            traceback.print_exc()
            info = {
                "epochs_ran": 0,
                "best_epoch": 0,
                "best_loss": None,
                "stopped_early": False,
            }
            score = float("nan")
            window_scores = []

        peak_at = None
        peak_score = None
        if window_scores and np.isfinite(window_scores).any():
            peak_at = int(np.nanargmax(window_scores))
            peak_score = float(window_scores[peak_at])

        results["iterations"].append(
            {
                "iteration": k + 1,
                "expected_segments": [seg_ids[i] for i in included],
                "deviated_segment": seg_ids[k],
                "deviated_role": sampled[k]["role"],
                "deviated_eventType": sampled[k]["eventType"],
                "score": score,
                "window_scores": window_scores,
                "peak_window": peak_at,
                "peak_window_score": peak_score,
                **info,
            }
        )
        peak_txt = (
            f"  peak_window={peak_at} peak={peak_score:.6f}"
            if peak_at is not None and peak_score is not None
            else ""
        )
        print(
            f"  [{model_name}] E={[seg_ids[i] for i in included]} "
            f"D={seg_ids[k]} ({sampled[k]['role']})  score={score:.6f}  "
            f"windows={len(window_scores)}{peak_txt}  "
            f"epochs={info['epochs_ran']}/{epochs} best={info['best_epoch']}"
        )

    results["summary"] = _summary(results["iterations"])
    summary = results["summary"]
    print(
        f"  baseline mean={summary['baseline_mean']:.6f}  "
        f"disruption={summary['disruption_mean']:.6f}  "
        f"contrast (disruption - baseline)={summary['contrast']:.6f}"
    )

    out_dir = _contrast_subject_dir(subject, run, vru_side, model_name=model_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "contrast_results.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {out_json}")
    return results


def _scores_by_role(results_list: list[dict]) -> dict[str, list[float]]:
    grouped = {ROLE_BASELINE: [], ROLE_DISRUPTION: []}
    for results in results_list:
        for it in results["iterations"]:
            score = it["score"]
            if score is None or not np.isfinite(score):
                continue
            grouped[it["deviated_role"]].append(float(score))
    return grouped


def _plot_box(results_list: list[dict], out_path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grouped = _scores_by_role(results_list)
    series = [grouped[ROLE_BASELINE], grouped[ROLE_DISRUPTION]]
    if not series[0] or not series[1]:
        print(f"Skip plot {out_path}: missing baseline or disruption scores")
        return

    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.boxplot(series, positions=[0, 1], widths=0.55, showfliers=False)
    rng = np.random.default_rng(0)
    colors = {0: "#5B9BD5", 1: "#C45656"}
    for i, vals in enumerate(series):
        x = np.full(len(vals), i, dtype=float)
        if len(vals) > 1:
            x = x + rng.uniform(-0.08, 0.08, len(vals))
        ax.scatter(x, vals, s=28, color=colors[i], zorder=3, alpha=0.9)
    ax.set_xticks([0, 1], [ROLE_BASELINE, ROLE_DISRUPTION])
    ax.set_ylabel("Anomaly score")
    ax.set_title(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def _plot_subject(results: dict) -> None:
    out_dir = _contrast_subject_dir(
        int(results["subject"]),
        int(results["run"]),
        results["vru_side"],
        model_name=results.get("model"),
    )
    contrast = results["summary"]["contrast"]
    title = (
        f"S{results['subject']} R{results['run']} {results['vru_side']}\n"
        f"contrast (disruption - baseline) = {contrast:.4f}"
    )
    _plot_box([results], out_dir / "contrast_boxplot.png", title)


def _plot_all(results_list: list[dict], vru_side: str) -> None:
    contrasts = [
        float(r["summary"]["contrast"])
        for r in results_list
        if np.isfinite(r["summary"]["contrast"])
    ]
    mean_c = float(np.mean(contrasts)) if contrasts else float("nan")
    title = (
        f"All subjects — {vru_side}\n"
        f"mean contrast (disruption - baseline) = {mean_c:.4f}"
    )
    model_name = str(results_list[0].get("model") or PRIMARY_MODEL)
    _plot_box(
        results_list,
        _contrast_all_dir(vru_side, model_name=model_name) / "contrast_boxplot.png",
        title,
    )


def _subject_pairs(subject: int | None, run: int | None) -> list[tuple[int, int]]:
    if subject is not None and run is not None:
        return [(int(subject), int(run))]
    pairs = list_available_subject_runs(subject, run)
    if not pairs:
        raise FileNotFoundError(
            "No subject/run with both vehicle and eye-tracking files "
            "for day=1, auto=1"
            + (f", sub={subject}" if subject is not None else "")
            + (f", run={run}" if run is not None else "")
        )
    return pairs


def train_all(
    *,
    epochs: int = 10,
    window: int = 10,
    stride: int = 2,
    seed: int = 40,
    subject: int | None = None,
    run: int | None = None,
    vru_side: str = "both",
    patience: int = 1,
    min_delta: float = 1e-4,
    plot: bool = True,
    models: list[str] | None = None,
) -> list[dict]:
    """Train every available (sub, run) for the requested disruption side(s)."""
    sides = ("left", "right", COMPARISON_LEFT_RIGHT) if vru_side == "both" else (vru_side,)
    model_names = _resolve_models(models)
    pairs = _subject_pairs(subject, run)
    labels = ", ".join(f"S{s}_R{r}" for s, r in pairs)
    print(
        f"Training {len(pairs)} subject(s) on {', '.join(sides)} "
        f"with {', '.join(model_names)}: {labels}"
    )

    completed: list[dict] = []
    failed: list[dict] = []
    for model_name in model_names:
        folder = _output_root(model_name)
        print(f"\n##### model: {model_name} -> {folder} #####")
        if model_name == "DIF":
            print(
                "DIF uses a randomly initialized encoder, so there is no "
                "epoch loss to early-stop."
            )
        elif not _is_primary(model_name):
            print(
                f"{model_name} stops after {patience} epoch(s) without a "
                f"training-loss improvement larger than {min_delta}."
            )
        for side in sides:
            side_done: list[dict] = []
            if side == COMPARISON_LEFT_RIGHT:
                mix = (
                    f"{N_BASELINE} baseline + {N_DISRUPTION} exogenous left "
                    f"+ {N_DISRUPTION} exogenous right"
                )
            else:
                mix = f"{N_BASELINE} baseline + {N_DISRUPTION} disruption"
            print(f"\n##### {model_name} {side}: {mix} #####")
            for sub, run_id in pairs:
                print(f"\n======== {model_name} S{sub}_R{run_id} {side} ========")
                try:
                    results = train_contrast(
                        epochs=epochs,
                        window=window,
                        stride=stride,
                        seed=seed,
                        subject=sub,
                        run=run_id,
                        vru_side=side,
                        patience=patience,
                        min_delta=min_delta,
                        model_name=model_name,
                    )
                except Exception as e:
                    err_dir = _contrast_subject_dir(
                        sub, run_id, side, model_name=model_name
                    )
                    err_dir.mkdir(parents=True, exist_ok=True)
                    (err_dir / "error.txt").write_text(
                        f"{type(e).__name__}: {e}\n", encoding="utf-8"
                    )
                    print(f"FAILED {model_name} S{sub}_R{run_id} {side}: {e}")
                    failed.append(
                        {
                            "model": model_name,
                            "subject": sub,
                            "run": run_id,
                            "vru_side": side,
                            "error": str(e),
                        }
                    )
                    continue

                if plot:
                    try:
                        _plot_subject(results)
                    except Exception as e:
                        print(f"  Plotting {model_name} S{sub}_R{run_id} {side} failed: {e}")
                side_done.append(results)
                completed.append(results)

            if plot and side_done:
                try:
                    _plot_all(side_done, side)
                except Exception as e:
                    print(f"  All-subjects plot ({model_name}, {side}) failed: {e}")

    if failed:
        print(f"\nFailed {len(failed)} run(s): {failed}")
    print(f"Finished {len(completed)} run(s)")
    return completed


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Contrast leave-one-segment-out training: "
            "6 baseline + 1 disruption. Anomaly Transformer, NCAD, and DIF "
            "each write under their own folder in output/contrast."
        )
    )
    parser.add_argument("--epochs", type=int, default=10, help="Maximum epochs")
    parser.add_argument("--window", type=int, default=10)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--seed", type=int, default=40)
    parser.add_argument(
        "--subject",
        type=int,
        default=None,
        help="Subject ID (default: all available day=1, auto=1 subjects)",
    )
    parser.add_argument(
        "--run",
        type=int,
        default=None,
        help="Run ID (default: all matching runs for the selected subject(s))",
    )
    parser.add_argument(
        "--side",
        choices=("left", "right", "left_right", "both"),
        default="both",
        help=(
            "left = 6 baseline + exogenous disruption left; "
            "right = 6 baseline + exogenous disruption right; "
            "left_right = 6 baseline + both disruptions together; "
            "both = run all three"
        ),
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=1,
        help="Epochs without training-loss improvement before stopping (0 disables)",
    )
    parser.add_argument(
        "--min-delta",
        type=float,
        default=1e-4,
        help="Minimum training-loss decrease that counts as improvement",
    )
    parser.add_argument(
        "--model",
        action="append",
        choices=tuple(spec[0] for spec in MODEL_SPECS),
        default=None,
        help=(
            "Model to train. Repeat for a subset. "
            "Default: Anomaly Transformer, NCAD, and DIF."
        ),
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip writing PNG figures after training",
    )
    args = parser.parse_args()
    _start_run_log()
    try:
        train_all(
            epochs=args.epochs,
            window=args.window,
            stride=args.stride,
            seed=args.seed,
            subject=args.subject,
            run=args.run,
            vru_side=args.side,
            patience=args.patience,
            min_delta=args.min_delta,
            plot=not args.no_plot,
            models=args.model,
        )
    except Exception:
        traceback.print_exc()
        raise
    finally:
        sys.stdout = sys.__stdout__
        sys.stderr = sys.__stderr__


if __name__ == "__main__":
    main()
