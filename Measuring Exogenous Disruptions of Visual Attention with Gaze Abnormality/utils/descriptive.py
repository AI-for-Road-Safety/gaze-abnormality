from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from preprocess import (
    EYE_INDEX_COL,
    EYE_TYPE_COL,
    EVENT_MAT_LEFT,
    EVENT_MAT_RIGHT,
    EVENT_UNKNOWN,
    GAZE_DURATION_COL,
    GAZE_X_COL,
    GAZE_Y_COL,
    OUTPUT_DIR,
    list_available_subject_runs,
    load_labelled_gaze,
    resolve_subject_run,
)

# Tobii Pro Glasses 2 scene camera, and a 50-cell grid matched to its accuracy.
GRID_LEN = 50
PIXEL_WIDTH = 1920
PIXEL_HEIGHT = 1080

CONDITIONS = (
    (EVENT_UNKNOWN, "baseline", "Baseline", "#2F6FAD"),
    (EVENT_MAT_LEFT, "left", "Left-side exogenous disruption", "#C45656"),
    (EVENT_MAT_RIGHT, "right", "Right-side exogenous disruption", "#2E8B6A"),
)


def valid_gaze(df: pd.DataFrame) -> pd.DataFrame:
    """Raw gaze with a real position. Zeros are missing samples, not the origin."""
    if df.empty or GAZE_X_COL not in df.columns or GAZE_Y_COL not in df.columns:
        return df.iloc[0:0].copy()
    pts = df.dropna(subset=[GAZE_X_COL, GAZE_Y_COL])
    if EYE_TYPE_COL in pts.columns:
        pts = pts[pts[EYE_TYPE_COL].astype(str).str.strip().str.lower() != "eyesnotfound"]
    x = pd.to_numeric(pts[GAZE_X_COL], errors="coerce")
    y = pd.to_numeric(pts[GAZE_Y_COL], errors="coerce")
    keep = x.notna() & y.notna() & (x != 0) & (y != 0)
    return pts.loc[keep].copy()


def get_mode(fixations: pd.DataFrame) -> tuple[float, float]:
    """Mode of gaze as the mean position inside the busiest grid cell.

    Ties go to the cell closest to the centre of the frame.
    """
    if fixations.empty:
        return (float("nan"), float("nan"))

    x = pd.to_numeric(fixations[GAZE_X_COL], errors="coerce").to_numpy(dtype=np.float64)
    y = pd.to_numeric(fixations[GAZE_Y_COL], errors="coerce").to_numpy(dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    x = x[ok]
    y = y[ok]
    if x.size == 0:
        return (float("nan"), float("nan"))

    x_idx = np.clip(np.floor(x / PIXEL_WIDTH * GRID_LEN).astype(int), 0, GRID_LEN - 1)
    y_idx = np.clip(np.floor(y / PIXEL_HEIGHT * GRID_LEN).astype(int), 0, GRID_LEN - 1)
    grid = np.zeros((GRID_LEN, GRID_LEN), dtype=np.int64)
    np.add.at(grid, (y_idx, x_idx), 1)

    max_val = int(grid.max())
    if max_val <= 0:
        return (float("nan"), float("nan"))
    max_indices = np.argwhere(grid == max_val)
    centre = np.asarray(grid.shape, dtype=np.float64) / 2.0
    distances = np.linalg.norm(max_indices - centre, axis=1)
    y_cell, x_cell = (int(v) for v in max_indices[int(np.argmin(distances))])
    chosen = (x_idx == x_cell) & (y_idx == y_cell)
    return (float(np.mean(x[chosen])), float(np.mean(y[chosen])))


def gaze_dispersion(fixations: pd.DataFrame, mode_x: float, mode_y: float) -> float:
    """Mean Euclidean distance from the mode, in pixels."""
    if fixations.empty or not np.isfinite(mode_x) or not np.isfinite(mode_y):
        return float("nan")
    x = pd.to_numeric(fixations[GAZE_X_COL], errors="coerce").to_numpy(dtype=np.float64)
    y = pd.to_numeric(fixations[GAZE_Y_COL], errors="coerce").to_numpy(dtype=np.float64)
    distance = np.hypot(x - mode_x, y - mode_y)
    distance = distance[np.isfinite(distance)]
    if distance.size == 0:
        return float("nan")
    return float(np.mean(distance))


def axis_dispersion(fixations: pd.DataFrame) -> tuple[float, float]:
    """Standard deviation of horizontal and vertical gaze, ignoring zeros."""
    if fixations.empty:
        return (float("nan"), float("nan"))
    x = pd.to_numeric(fixations[GAZE_X_COL], errors="coerce").to_numpy(dtype=np.float64)
    y = pd.to_numeric(fixations[GAZE_Y_COL], errors="coerce").to_numpy(dtype=np.float64)
    x = x[np.isfinite(x) & (x != 0)]
    y = y[np.isfinite(y) & (y != 0)]
    horizontal = float(np.std(x)) if x.size else float("nan")
    vertical = float(np.std(y)) if y.size else float("nan")
    return horizontal, vertical


def average_fixation_duration_ms(df: pd.DataFrame) -> tuple[float, int]:
    """Mean fixation duration in milliseconds, one value per Tobii fixation."""
    if df.empty or EYE_TYPE_COL not in df.columns or EYE_INDEX_COL not in df.columns:
        return (float("nan"), 0)
    fix = df[df[EYE_TYPE_COL].astype(str).str.strip().str.lower() == "fixation"].copy()
    if fix.empty:
        return (float("nan"), 0)
    fix[EYE_INDEX_COL] = pd.to_numeric(fix[EYE_INDEX_COL], errors="coerce")
    durations: list[float] = []
    for _, group in fix.groupby(EYE_INDEX_COL, dropna=True):
        if GAZE_DURATION_COL in group.columns:
            dur = pd.to_numeric(group[GAZE_DURATION_COL], errors="coerce").dropna()
            if not dur.empty and float(dur.iloc[0]) > 0:
                durations.append(float(dur.iloc[0]))
                continue
        if "gaze_absTime" not in group.columns:
            continue
        times = pd.to_numeric(group["gaze_absTime"], errors="coerce").dropna()
        if len(times) < 2:
            continue
        span_ms = (float(times.max()) - float(times.min())) * 1000.0
        if span_ms > 0:
            durations.append(span_ms)
    if not durations:
        return (float("nan"), 0)
    return (float(np.mean(durations)), len(durations))


def average_saccade_speed(df: pd.DataFrame) -> tuple[float, int]:
    """Mean saccade velocity. Displacement is start-to-end, divided by duration.

    ``gaze_absTime`` is already in seconds, so the speed is pixels per second.
    """
    if df.empty or EYE_TYPE_COL not in df.columns or EYE_INDEX_COL not in df.columns:
        return (float("nan"), 0)
    needed = [EYE_INDEX_COL, "gaze_absTime", GAZE_X_COL, GAZE_Y_COL]
    if any(col not in df.columns for col in needed):
        return (float("nan"), 0)

    sac = df[df[EYE_TYPE_COL].astype(str).str.strip().str.lower() == "saccade"].copy()
    if sac.empty:
        return (float("nan"), 0)
    for col in needed:
        sac[col] = pd.to_numeric(sac[col], errors="coerce")

    speeds: list[float] = []
    for _, group in sac.groupby(EYE_INDEX_COL, dropna=True):
        group = group.dropna(subset=["gaze_absTime", GAZE_X_COL, GAZE_Y_COL])
        group = group.sort_values("gaze_absTime")
        if len(group) < 2:
            continue
        x0 = float(group[GAZE_X_COL].iloc[0])
        y0 = float(group[GAZE_Y_COL].iloc[0])
        x1 = float(group[GAZE_X_COL].iloc[-1])
        y1 = float(group[GAZE_Y_COL].iloc[-1])
        displacement = float(np.hypot(x1 - x0, y1 - y0))
        duration_s = float(group["gaze_absTime"].iloc[-1] - group["gaze_absTime"].iloc[0])
        if duration_s <= 0:
            continue
        speeds.append(displacement / duration_s)
    if not speeds:
        return (float("nan"), 0)
    return (float(np.mean(speeds)), len(speeds))


def metrics_for_gaze(df: pd.DataFrame) -> dict[str, float]:
    """Mode, dispersion, fixation duration, and saccade speed for one gaze table."""
    pts = valid_gaze(df)
    mode_x, mode_y = get_mode(pts)
    horizontal, vertical = axis_dispersion(pts)
    fixation_ms, n_fix = average_fixation_duration_ms(df)
    saccade_px_s, n_sac = average_saccade_speed(df)
    return {
        "n_gaze": int(len(pts)),
        "mode_x_px": mode_x,
        "mode_y_px": mode_y,
        "gaze_dispersion_px": gaze_dispersion(pts, mode_x, mode_y),
        "horizontal_dispersion_px": horizontal,
        "vertical_dispersion_px": vertical,
        "fixation_duration_ms": fixation_ms,
        "saccade_speed_px_s": saccade_px_s,
        "n_fixations": int(n_fix),
        "n_saccades": int(n_sac),
    }


def collect_metrics(
    pairs: list[tuple[int, int]],
) -> pd.DataFrame:
    """One row per recording and condition."""
    rows: list[dict] = []
    for i, (subject, run) in enumerate(pairs, start=1):
        print(f"[{i}/{len(pairs)}] Loading S{subject}_R{run} ...")
        try:
            labelled = load_labelled_gaze(subject, run)
        except Exception as exc:
            print(f"  skip S{subject}_R{run}: {exc}")
            continue
        if labelled.empty or "eventType" not in labelled.columns:
            print(f"  skip S{subject}_R{run}: no labelled gaze")
            continue
        for event_type, key, _title, _color in CONDITIONS:
            part = labelled.loc[labelled["eventType"] == event_type]
            stats = metrics_for_gaze(part)
            rows.append(
                {
                    "subject": int(subject),
                    "run": int(run),
                    "condition": key,
                    "event_type": event_type,
                    **stats,
                }
            )
            if stats["n_gaze"]:
                print(
                    f"  {key}: n={stats['n_gaze']}  "
                    f"mode=({stats['mode_x_px']:.0f}, {stats['mode_y_px']:.0f})  "
                    f"dispersion={stats['gaze_dispersion_px']:.0f} px  "
                    f"fixation={stats['fixation_duration_ms']:.0f} ms  "
                    f"saccade={stats['saccade_speed_px_s']:.0f} px/s"
                )
            else:
                print(f"  {key}: no gaze")
    if not rows:
        raise RuntimeError("No labelled gaze found for any recording.")
    return pd.DataFrame(rows)


def summarise(metrics: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation of each metric across recordings."""
    value_cols = (
        "mode_x_px",
        "mode_y_px",
        "gaze_dispersion_px",
        "horizontal_dispersion_px",
        "vertical_dispersion_px",
        "fixation_duration_ms",
        "saccade_speed_px_s",
    )
    rows: list[dict] = []
    for _event, key, title, _color in CONDITIONS:
        part = metrics.loc[metrics["condition"] == key]
        used = part.loc[part["n_gaze"] > 0]
        row: dict[str, object] = {
            "condition": key,
            "title": title,
            "n_recordings": int(len(used)),
        }
        for col in value_cols:
            values = pd.to_numeric(used[col], errors="coerce").to_numpy(dtype=np.float64)
            values = values[np.isfinite(values)]
            row[f"{col}_mean"] = float(np.mean(values)) if values.size else float("nan")
            row[f"{col}_std"] = (
                float(np.std(values, ddof=1)) if values.size > 1 else float("nan")
            )
        rows.append(row)
    return pd.DataFrame(rows)


def _point_panel(
    ax,
    metrics: pd.DataFrame,
    column: str,
    ylabel: str,
    title: str,
) -> None:
    """One point per recording, with the mean and ±1 standard deviation."""
    rng = np.random.default_rng(0)
    for i, (_event, key, label, color) in enumerate(CONDITIONS):
        values = pd.to_numeric(
            metrics.loc[metrics["condition"] == key, column], errors="coerce"
        ).to_numpy(dtype=np.float64)
        values = values[np.isfinite(values)]
        if values.size == 0:
            continue
        jitter = rng.uniform(-0.14, 0.14, size=values.size)
        ax.scatter(
            np.full(values.size, i) + jitter,
            values,
            s=22,
            color=color,
            alpha=0.75,
            linewidths=0,
            zorder=3,
            label=label,
        )
        mean = float(np.mean(values))
        std = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
        ax.errorbar(
            i,
            mean,
            yerr=std,
            fmt="D",
            color="#1A1A1A",
            markersize=5,
            markerfacecolor="white",
            markeredgewidth=1.0,
            capsize=4,
            elinewidth=1.1,
            zorder=4,
        )
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["Baseline", "Disruption\nLeft", "Disruption\nRight"], fontsize=8)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_title(title, fontsize=10, pad=6, color="#222222")
    ax.tick_params(labelsize=8)
    ax.set_xlim(-0.55, 2.55)
    for spine in ax.spines.values():
        spine.set_color("black")
        spine.set_linewidth(0.7)


def plot_metrics(metrics: pd.DataFrame, summary: pd.DataFrame, output_png: Path) -> Path:
    """Mode cloud, plus dispersion, fixation duration, and saccade speed."""
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2), facecolor="white")
    fig.subplots_adjust(left=0.08, right=0.98, top=0.90, bottom=0.12, hspace=0.38, wspace=0.32)

    ax = axes[0, 0]
    ax.set_facecolor("white")
    for _event, key, label, color in CONDITIONS:
        part = metrics.loc[(metrics["condition"] == key) & (metrics["n_gaze"] > 0)]
        ax.scatter(
            part["mode_x_px"],
            part["mode_y_px"],
            s=28,
            color=color,
            alpha=0.8,
            linewidths=0,
            zorder=3,
            label=label,
        )
        row = summary.loc[summary["condition"] == key]
        if row.empty:
            continue
        mx = float(row["mode_x_px_mean"].iloc[0])
        my = float(row["mode_y_px_mean"].iloc[0])
        if np.isfinite(mx) and np.isfinite(my):
            ax.scatter(
                [mx],
                [my],
                s=160,
                marker="*",
                color=color,
                edgecolors="#1A1A1A",
                linewidths=0.6,
                zorder=5,
            )
    ax.set_xlabel("Horizontal (px)", fontsize=9)
    ax.set_ylabel("Vertical (px)", fontsize=9)
    ax.set_title("Mode of gaze location", fontsize=10, pad=6, color="#222222")
    ax.tick_params(labelsize=8)
    ax.set_aspect("equal", adjustable="datalim")
    for spine in ax.spines.values():
        spine.set_color("black")
        spine.set_linewidth(0.7)

    _point_panel(
        axes[0, 1],
        metrics,
        "gaze_dispersion_px",
        "Mean distance from mode (px)",
        "Gaze dispersion",
    )
    _point_panel(
        axes[1, 0],
        metrics,
        "fixation_duration_ms",
        "Duration (ms)",
        "Fixation duration",
    )
    _point_panel(
        axes[1, 1],
        metrics,
        "saccade_speed_px_s",
        "Speed (px/s)",
        "Saccade speed",
    )

    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=color,
            markersize=7,
            label=title,
        )
        for _event, _key, title, color in CONDITIONS
    ]
    handles.append(
        Line2D(
            [0],
            [0],
            marker="*",
            color="none",
            markerfacecolor="#666666",
            markeredgecolor="#1A1A1A",
            markersize=12,
            label="Mean mode",
        )
    )
    handles.append(
        Line2D(
            [0],
            [0],
            marker="D",
            color="#1A1A1A",
            markerfacecolor="white",
            markersize=5,
            label="Mean ± 1σ",
        )
    )
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=5,
        frameon=False,
        fontsize=8,
        bbox_to_anchor=(0.5, 0.01),
    )
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=180, facecolor="white")
    plt.close(fig)
    print(f"Saved {output_png}")
    return output_png


def _print_summary(summary: pd.DataFrame) -> None:
    print()
    for _, row in summary.iterrows():
        print(
            f"{row['title']} (N={int(row['n_recordings'])})\n"
            f"  mode        ({row['mode_x_px_mean']:.1f} ± {row['mode_x_px_std']:.1f}, "
            f"{row['mode_y_px_mean']:.1f} ± {row['mode_y_px_std']:.1f}) px\n"
            f"  dispersion  {row['gaze_dispersion_px_mean']:.1f} ± {row['gaze_dispersion_px_std']:.1f} px"
            f"   horizontal {row['horizontal_dispersion_px_mean']:.1f} ± {row['horizontal_dispersion_px_std']:.1f}"
            f"   vertical {row['vertical_dispersion_px_mean']:.1f} ± {row['vertical_dispersion_px_std']:.1f}\n"
            f"  fixation    {row['fixation_duration_ms_mean']:.1f} ± {row['fixation_duration_ms_std']:.1f} ms\n"
            f"  saccade     {row['saccade_speed_px_s_mean']:.1f} ± {row['saccade_speed_px_s_std']:.1f} px/s"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Mode, dispersion, fixation duration, and saccade speed "
        "for baseline, left disruption, and right disruption"
    )
    parser.add_argument("--subject", type=int, default=None)
    parser.add_argument("--run", type=int, default=None)
    parser.add_argument(
        "--out",
        type=Path,
        default=OUTPUT_DIR / "descriptive",
        help="Folder for metrics.csv, summary.csv, and metrics.png",
    )
    args = parser.parse_args()

    if args.subject is not None and args.run is not None:
        pairs = [(int(args.subject), int(args.run))]
    elif args.subject is not None or args.run is not None:
        pairs = [resolve_subject_run(args.subject, args.run)]
    else:
        pairs = list_available_subject_runs()
        if not pairs:
            raise FileNotFoundError("No subject/run with both vehicle and eye-tracking files.")

    metrics = collect_metrics(pairs)
    summary = summarise(metrics)
    args.out.mkdir(parents=True, exist_ok=True)
    metrics_path = args.out / "metrics.csv"
    summary_path = args.out / "summary.csv"
    metrics.to_csv(metrics_path, index=False)
    summary.to_csv(summary_path, index=False)
    print(f"Saved {metrics_path}")
    print(f"Saved {summary_path}")
    _print_summary(summary)
    plot_metrics(metrics, summary, args.out / "metrics.png")


if __name__ == "__main__":
    main()
