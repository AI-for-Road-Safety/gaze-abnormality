from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from preprocess import (
    OUTPUT_DIR,
    jaywalk_values,
    list_available_subject_runs,
)

GAZE_HZ = 50.0
GA_THRESHOLD = 0.012
MEAN_COLOR = "#2F6FAD"
BAND_COLOR = "#A9CDEA"
RANGE_COLOR = "#5C5C5C"
RED_COLOR = "#D62728"
GUIDE_COLOR = "#222222"


def _load_results(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _subject_paths(folder: Path) -> dict[int, dict[str, Path]]:
    """Anomaly Transformer result files keyed by subject, then left/right."""
    found: dict[int, dict[str, Path]] = {}
    for side in ("left", "right"):
        for path in sorted(folder.glob(f"S*_R*_{side}/contrast_results.json")):
            results = _load_results(path)
            if str(results.get("model") or "Anomaly Transformer") != "Anomaly Transformer":
                continue
            if str(results.get("side") or results.get("vru_side") or "").strip().lower() != side:
                continue
            subject = int(results["subject"])
            found.setdefault(subject, {})[side] = path
    return found


def _role_aliases(role: str) -> tuple[str, ...]:
    """Accept paper role names and legacy materialised* names from older JSON."""
    mapping = {
        "baseline": ("baseline",),
        "disruption": ("disruption", "materialised"),
        "disruption_left": ("disruption_left", "materialised_left"),
        "disruption_right": ("disruption_right", "materialised_right"),
    }
    return mapping.get(role, (role,))


def _role_segments(results: dict, role: str) -> tuple[int, int, list[dict]]:
    """Window scores for one role, in drive order (segment_id)."""
    window = int(results.get("window") or 10)
    stride = int(results.get("stride") or 2)
    wanted = _role_aliases(role)
    by_segment = {
        int(item["deviated_segment"]): item
        for item in results.get("iterations") or []
    }
    rows: list[dict] = []
    for segment in results.get("segments") or []:
        if str(segment.get("role")) not in wanted:
            continue
        item = by_segment.get(int(segment["segment_id"]))
        raw = item.get("window_scores") if item else None
        if not isinstance(raw, list) or not raw:
            continue
        scores = np.asarray(raw, dtype=np.float64)
        scores = np.where(np.isfinite(scores), scores, np.nan)
        if not np.isfinite(scores).any():
            continue
        rows.append(
            {
                "segment_id": int(segment["segment_id"]),
                "road": (int(segment["roadID_major"]), int(segment["roadID_minor"])),
                "n_gaze": int(segment["n_gaze"]),
                "scores": scores,
            }
        )
    rows.sort(key=lambda row: row["segment_id"])
    return window, stride, rows


def _max_scores(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Element-wise max, keeping the tail when the two series differ in length."""
    n = max(int(left.size), int(right.size))
    out = np.full(n, np.nan, dtype=np.float64)
    if left.size:
        out[: left.size] = left
    if right.size:
        out[: right.size] = np.fmax(out[: right.size], right)
    return out


def _series_time(
    rows: list[dict],
    window: int,
    stride: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Place segments end to end. Each window is timed at its centre.

    The third array is the time where one segment ends and the next begins.
    """
    times: list[np.ndarray] = []
    scores: list[np.ndarray] = []
    joins: list[float] = []
    origin = 0.0
    for row in rows:
        values = row["scores"]
        index = np.arange(values.size, dtype=np.float64)
        times.append(origin + (index * stride + 0.5 * window) / GAZE_HZ)
        scores.append(values)
        origin += float(row["n_gaze"]) / GAZE_HZ
        joins.append(origin)
    if not times:
        empty = np.array([], dtype=np.float64)
        return empty, empty, empty
    return np.concatenate(times), np.concatenate(scores), np.asarray(joins[:-1], dtype=np.float64)


def _from_zero(scores: np.ndarray, window: int, stride: int) -> np.ndarray:
    """Window centres in seconds, starting at the first window of this segment."""
    index = np.arange(scores.size, dtype=np.float64)
    return (index * stride + 0.5 * window) / GAZE_HZ


def baseline_series(
    left: dict, right: dict | None
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Six baseline segments, each starting at 0. Shared roads keep the higher score."""
    window, stride, left_rows = _role_segments(left, "baseline")
    rows = left_rows
    if right is not None:
        _window_r, _stride_r, right_rows = _role_segments(right, "baseline")
        by_road = {row["road"]: row for row in right_rows}
        rows = []
        for row in left_rows:
            other = by_road.get(row["road"])
            scores = row["scores"] if other is None else _max_scores(row["scores"], other["scores"])
            rows.append({**row, "scores": scores})
    series: list[tuple[np.ndarray, np.ndarray]] = []
    for row in rows:
        values = row["scores"]
        if values.size == 0:
            continue
        series.append((_from_zero(values, window, stride), values))
    return series


def disruption_series(results: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    window, stride, rows = _role_segments(results, "disruption")
    return _series_time(rows, window, stride)


def _gather_jaywalk(
    pairs: list[tuple[int, int]] | None = None,
    *,
    root: Path | None = None,
) -> tuple[
    dict[str, list[tuple[int, float]]],
    dict[tuple[int, str], float],
    dict[str, list[tuple[int, float]]],
]:
    """Per-subject jaywalk seconds and metres from the aggregate CSV.

    Absolute crossing times are no longer stored; the empty cuts dict is kept
    so callers that unpack three values keep working.
    """
    del root  # jaywalk timing no longer depends on contrast JSON folders
    if pairs is None:
        pairs = list_available_subject_runs()
    found: dict[str, list[tuple[int, float]]] = {"left": [], "right": []}
    distances: dict[str, list[tuple[int, float]]] = {"left": [], "right": []}
    cuts: dict[tuple[int, str], float] = {}
    for subject, run in pairs:
        for side in ("left", "right"):
            seconds, metres = jaywalk_values(subject, run, side)
            if seconds is None or metres is None:
                print(f"S{subject} R{run} {side}: jaywalk skipped (missing in CSV)")
                continue
            found[side].append((int(subject), float(seconds)))
            distances[side].append((int(subject), float(metres)))
            print(f"S{subject} R{run} {side}: jaywalk {seconds:.2f} s, {metres:.1f} m")
    return found, cuts, distances


def collect_jaywalk(
    pairs: list[tuple[int, int]] | None = None,
    *,
    root: Path | None = None,
) -> dict[str, list[tuple[int, float]]]:
    """Jaywalk time for each plotted subject, on the left and the right.

    The clock matches the disruption panels: 0 is the start of that side's
    disruption segment.
    """
    times, _cuts, _distances = _gather_jaywalk(pairs, root=root)
    return times


def collect_jaywalk_cuts(
    pairs: list[tuple[int, int]] | None = None,
    *,
    root: Path | None = None,
) -> dict[tuple[int, str], float]:
    """Absolute crossing time for each subject and side.

    A gaze sample is after that driver's jaywalk when its gaze_absTime is
    at or after this value. Drivers are not cut at the mean.
    """
    _times, cuts, _distances = _gather_jaywalk(pairs, root=root)
    return cuts


def collect_jaywalk_distance(
    pairs: list[tuple[int, int]] | None = None,
    *,
    root: Path | None = None,
) -> dict[str, list[tuple[int, float]]]:
    """Metres driven from the tile start to the jaywalk, per subject and side."""
    _times, _cuts, distances = _gather_jaywalk(pairs, root=root)
    return distances


def jaywalk_means(times: dict[str, list[tuple[int, float]]]) -> dict[str, float]:
    """Mean jaywalk time on each side that has at least one subject."""
    means: dict[str, float] = {}
    for side, rows in times.items():
        if rows:
            means[side] = float(np.mean([seconds for _subject, seconds in rows]))
    return means


def collect_lines(
    pairs: list[tuple[int, int]] | None = None,
    *,
    root: Path | None = None,
) -> dict[str, list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]]:
    """Traces as (subject, time, score, segment joins).

    Disruption is one trace per subject. Baseline is one trace per segment,
    and every segment starts at 0.
    """
    folder = (Path(root) if root is not None else OUTPUT_DIR / "contrast") / "anomaly_transformer"
    wanted = None if not pairs else {int(subject) for subject, _run in pairs}
    grouped: dict[str, list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]] = {
        "baseline": [],
        "left": [],
        "right": [],
    }
    for subject, sides in sorted(_subject_paths(folder).items()):
        if wanted is not None and subject not in wanted:
            continue
        left_path = sides.get("left")
        right_path = sides.get("right")
        left = _load_results(left_path) if left_path else None
        right = _load_results(right_path) if right_path else None
        if left is not None and right is not None:
            pieces = baseline_series(left, right)
        elif left is not None or right is not None:
            pieces = baseline_series(left or right, None)
        else:
            pieces = []
        has_baseline = False
        empty_joins = np.array([], dtype=np.float64)
        for time, score in pieces:
            if not time.size:
                continue
            has_baseline = True
            grouped["baseline"].append((subject, time, score, empty_joins))
        if left is not None:
            time, score, joins = disruption_series(left)
            if time.size:
                grouped["left"].append((subject, time, score, joins))
        if right is not None:
            time, score, joins = disruption_series(right)
            if time.size:
                grouped["right"].append((subject, time, score, joins))
        print(
            f"S{subject}: "
            f"baseline={'ok' if has_baseline else 'missing'}  "
            f"left={'ok' if left is not None else 'missing'}  "
            f"right={'ok' if right is not None else 'missing'}"
        )
    if not any(grouped.values()):
        raise FileNotFoundError(f"No Anomaly Transformer contrast files under {folder}")
    return grouped


def _smooth(values: np.ndarray, dt: float, seconds: float = 0.4) -> np.ndarray:
    """Centered moving average. Empty samples stay empty."""
    width = max(1, int(round(seconds / dt)))
    if width <= 1 or values.size < width:
        return values
    kernel = np.ones(width, dtype=np.float64) / width
    valid = np.isfinite(values).astype(np.float64)
    filled = np.where(np.isfinite(values), values, 0.0)
    numer = np.convolve(filled, kernel, mode="same")
    denom = np.convolve(valid, kernel, mode="same")
    out = np.full(values.shape, np.nan, dtype=np.float64)
    ok = denom > 0
    out[ok] = numer[ok] / denom[ok]
    return out


def _subject_means(
    traces: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]],
    dt: float = 0.05,
) -> list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
    """One curve per subject: the mean of all of that subject's segments.

    Baseline has six segments on a shared clock that starts at 0. Every
    segment is included. A subject is never represented by a single window.
    """
    by_subject: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
    for subject, time, score, _joins in traces:
        if time.size < 2:
            continue
        by_subject.setdefault(int(subject), []).append((time, score))
    empty = np.array([], dtype=np.float64)
    curves: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
    for subject, pieces in sorted(by_subject.items()):
        t0 = min(float(time[0]) for time, _score in pieces)
        t_max = max(float(time[-1]) for time, _score in pieces)
        if t_max <= t0:
            continue
        grid = np.arange(t0, t_max + dt * 0.5, dt)
        stacked = np.vstack(
            [
                np.interp(grid, time, score, left=np.nan, right=np.nan)
                for time, score in pieces
            ]
        )
        count = np.sum(np.isfinite(stacked), axis=0)
        mean = np.full(grid.shape, np.nan, dtype=np.float64)
        ok = count > 0
        mean[ok] = np.nanmean(stacked[:, ok], axis=0)
        if not np.isfinite(mean).any():
            continue
        curves.append((int(subject), grid, mean, empty))
    return curves


def _baseline_subjects(
    traces: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]],
    dt: float = 0.05,
) -> list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
    """Subject means, cut where the baseline panel already stopped.

    The cut is the median segment end. A longer segment from one subject
    does not extend the axis.
    """
    usable = [time for _subject, time, _score, _joins in traces if time.size >= 2]
    curves = _subject_means(traces, dt)
    if not usable:
        return curves
    t_cap = float(np.median([float(time[-1]) for time in usable]))
    capped: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
    for subject, time, score, joins in curves:
        keep = time <= t_cap + 1e-9
        if int(np.count_nonzero(keep)) < 2:
            continue
        capped.append((subject, time[keep], score[keep], joins))
    return capped


def _summary_curve(
    traces: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]],
    dt: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Mean, standard deviation, minimum, and maximum across subjects.

    The grid stops where fewer than half the subjects still have a score,
    so the tail of one long drive does not become the mean. The mean and
    the ±1σ band are lightly smoothed. The minimum and maximum are not,
    so a crossing of the 0.012 line stays where a subject actually scored it.
    """
    usable = [(time, score) for _subject, time, score, _joins in traces if time.size >= 2]
    if not usable:
        return None
    t0 = float(np.median([time[0] for time, _score in usable]))
    t_max = float(np.median([time[-1] for time, _score in usable]))
    if t_max <= t0:
        return None
    grid = np.arange(t0, t_max + dt * 0.5, dt)
    stacked = np.vstack(
        [
            np.interp(grid, time, score, left=np.nan, right=np.nan)
            for time, score in usable
        ]
    )
    count = np.sum(np.isfinite(stacked), axis=0)
    keep = count >= max(1, int(np.ceil(0.5 * len(usable))))
    if not np.any(keep):
        return None
    block = stacked[:, keep]
    mean = _smooth(np.nanmean(block, axis=0), dt)
    std = _smooth(np.nanstd(block, axis=0, ddof=1), dt)
    vmin = np.nanmin(block, axis=0)
    vmax = np.nanmax(block, axis=0)
    return grid[keep], mean, std, vmin, vmax


def _positive(values: np.ndarray) -> np.ndarray:
    """Drop non-positive samples so they can sit on a logarithmic axis."""
    out = np.asarray(values, dtype=np.float64).copy()
    out[~(np.isfinite(out) & (out > 0))] = np.nan
    return out


def _split_at_level(
    time: np.ndarray,
    score: np.ndarray,
    level: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split one polyline into the part above `level` and the part at or below.

    A crossing is written into both pieces, so the red segment comes down
    to the line and the dotted segment continues from that same point.
    """
    above_t: list[float] = []
    above_y: list[float] = []
    below_t: list[float] = []
    below_y: list[float] = []
    state: bool | None = None
    prev_t = None
    prev_y = None

    def gap(times: list[float], scores: list[float]) -> None:
        if times and np.isfinite(times[-1]):
            times.append(np.nan)
            scores.append(np.nan)

    def add(times: list[float], scores: list[float], t: float, y: float, *, fresh: bool) -> None:
        if fresh:
            gap(times, scores)
        times.append(float(t))
        scores.append(float(y))

    for t_raw, y_raw in zip(time, score):
        t = float(t_raw)
        y = float(y_raw)
        if not np.isfinite(y):
            state = None
            prev_t = None
            prev_y = None
            continue
        above = y > level
        if state is None or prev_t is None or prev_y is None:
            add(*( (above_t, above_y) if above else (below_t, below_y) ), t, y, fresh=True)
            state = above
            prev_t, prev_y = t, y
            continue
        if above == state:
            add(*( (above_t, above_y) if above else (below_t, below_y) ), t, y, fresh=False)
            prev_t, prev_y = t, y
            continue
        denom = y - prev_y
        frac = 0.0 if denom == 0.0 else (level - prev_y) / denom
        frac = min(1.0, max(0.0, float(frac)))
        t_cross = prev_t + frac * (t - prev_t)
        if state:
            add(above_t, above_y, t_cross, level, fresh=False)
            add(below_t, below_y, t_cross, level, fresh=True)
            add(below_t, below_y, t, y, fresh=False)
        else:
            add(below_t, below_y, t_cross, level, fresh=False)
            add(above_t, above_y, t_cross, level, fresh=True)
            add(above_t, above_y, t, y, fresh=False)
        state = above
        prev_t, prev_y = t, y

    def packed(times: list[float], scores: list[float]) -> tuple[np.ndarray, np.ndarray]:
        if not times:
            empty = np.array([], dtype=np.float64)
            return empty, empty
        return np.asarray(times, dtype=np.float64), np.asarray(scores, dtype=np.float64)

    return (*packed(above_t, above_y), *packed(below_t, below_y))


def _plot_maximum(ax, grid: np.ndarray, vmax: np.ndarray, t_event: float | None) -> None:
    """Dotted maximum. After the jaywalk, samples above 0.012 are a red dashed line."""
    if t_event is None:
        ax.plot(grid, _positive(vmax), color=RANGE_COLOR, linewidth=1.0, linestyle=":", zorder=3)
        return
    y_event = float(np.interp(t_event, grid, vmax))
    before = grid < t_event
    ax.plot(
        np.concatenate([grid[before], [t_event]]),
        _positive(np.concatenate([vmax[before], [y_event]])),
        color=RANGE_COLOR,
        linewidth=1.0,
        linestyle=":",
        zorder=3,
    )
    after = grid > t_event
    above_t, above_y, below_t, below_y = _split_at_level(
        np.concatenate([[t_event], grid[after]]),
        np.concatenate([[y_event], vmax[after]]),
        GA_THRESHOLD,
    )
    if below_t.size:
        ax.plot(
            below_t,
            _positive(below_y),
            color=RANGE_COLOR,
            linewidth=1.0,
            linestyle=":",
            zorder=3,
        )
    if above_t.size:
        ax.plot(
            above_t,
            _positive(above_y),
            color=RED_COLOR,
            linewidth=1.4,
            linestyle="--",
            zorder=6,
        )


def _time_right(grid: np.ndarray) -> float:
    """Right-hand time, with the same 5% pad the panels apply."""
    lo = float(grid[0])
    hi = float(grid[-1])
    span = hi - lo
    if span <= 0.0:
        return hi
    return hi + 0.05 * span


def _panel_inches() -> tuple[float, float]:
    """Width and height of one panel in line.png, in inches."""
    fig_w, fig_h = 13.8, 5.1
    span = 0.98 - 0.06
    width = span / (3.0 + 2.0 * 0.28) * fig_w
    height = (0.90 - 0.16) * fig_h
    return width, height


def plot_lines(
    grouped: dict[str, list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]],
    output_png: Path,
    jaywalk: dict[str, float] | None = None,
) -> Path:
    """Three panels in the mean / ±1σ / min–max style.

    On the disruption panels, the maximum after the mean jaywalk is red
    while it stays above 0.012 and dotted where it drops below.
    """
    fig = plt.figure(figsize=(13.8, 5.1), facecolor="white")
    outer = GridSpec(
        1,
        3,
        figure=fig,
        width_ratios=[1.0, 1.0, 1.0],
        left=0.06,
        right=0.98,
        top=0.90,
        bottom=0.16,
        wspace=0.28,
    )
    slots = (
        (outer[0, 0], "baseline", "Baseline"),
        (outer[0, 1], "left", "Left-side exogenous disruption"),
        (outer[0, 2], "right", "Right-side exogenous disruption"),
    )
    axes = []
    for spec, key, title in slots:
        ax = fig.add_subplot(spec, sharey=axes[0] if axes else None)
        axes.append(ax)
        ax.set_yscale("log")
        ax.set_ylim(1e-4, 1e-1)
        traces = grouped.get(key) or []
        if key == "baseline":
            traces = _baseline_subjects(traces)
        ax.set_facecolor("white")
        summary = _summary_curve(traces)
        t_event = None if jaywalk is None else jaywalk.get(key)
        if summary is not None:
            grid, mean, std, vmin, vmax = summary
            # Linear ±1σ often crosses zero. Crop it to the axis floor so the
            # band stays continuous on the logarithmic scale.
            low = np.maximum(mean - std, 1e-4)
            high = mean + std
            band = np.isfinite(low) & np.isfinite(high) & (high > low)
            ax.fill_between(
                grid,
                low,
                high,
                where=band,
                color=BAND_COLOR,
                alpha=0.45,
                linewidth=0,
                interpolate=False,
                zorder=2,
            )
            ax.plot(grid, _positive(vmin), color=RANGE_COLOR, linewidth=1.0, linestyle=":", zorder=3)
            _plot_maximum(ax, grid, vmax, t_event)
            ax.plot(grid, mean, color=MEAN_COLOR, linewidth=1.8, zorder=4)
        if key != "baseline":
            ax.axhline(GA_THRESHOLD, color=GUIDE_COLOR, linewidth=0.9, linestyle="--", zorder=4)
        if t_event is not None:
            y_bottom, y_top = ax.get_ylim()
            ax.plot(
                [t_event, t_event],
                [y_bottom, y_top],
                color=GUIDE_COLOR,
                linewidth=1.0,
                linestyle="--",
                zorder=7,
                solid_capstyle="butt",
            )
            ax.text(
                t_event + 0.12,
                y_top,
                f"Jaywalk\nmean = {t_event:.2f} s",
                ha="left",
                va="top",
                fontsize=7.5,
                color=GUIDE_COLOR,
            )
        n_sub = len({int(subject) for subject, *_rest in traces})
        ax.set_title(f"{title} (N={n_sub})", fontsize=10, pad=6, color="#222222")
        ax.set_xlabel("Time (s)", fontsize=9)
        ax.set_ylabel("Gaze Abnormality score", fontsize=9)
        if summary is not None:
            ax.set_xlim(0.0, _time_right(summary[0]))
        else:
            ax.set_xlim(left=0.0)
        ax.tick_params(labelsize=8)
        for spine in ax.spines.values():
            spine.set_color("black")
            spine.set_linewidth(0.7)
        if not traces:
            ax.text(0.5, 0.5, "no scores", ha="center", va="center", transform=ax.transAxes)

    fig.legend(
        handles=[
            Patch(facecolor=BAND_COLOR, edgecolor="none", alpha=0.9, label="± 1σ"),
            Line2D([0], [0], color=MEAN_COLOR, linewidth=1.8, label="Mean"),
            Line2D([0], [0], color=RANGE_COLOR, linewidth=1.0, linestyle=":", label="Max & min"),
            Line2D(
                [0],
                [0],
                color=GUIDE_COLOR,
                linewidth=0.9,
                linestyle="--",
                label="Gaze Abnormality score 0.012",
            ),
            Line2D(
                [0],
                [0],
                color=GUIDE_COLOR,
                linewidth=1.0,
                linestyle="--",
                label="Mean jaywalk",
            ),
            Line2D(
                [0],
                [0],
                color=RED_COLOR,
                linewidth=1.4,
                linestyle="--",
                label="Above 0.012 after jaywalk",
            ),
        ],
        loc="upper center",
        ncol=6,
        frameon=False,
        fontsize=8,
        bbox_to_anchor=(0.5, 0.085),
    )
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=180, facecolor="white")
    plt.close(fig)
    print(f"Saved {output_png}")
    return output_png


def _participant_colors(subjects: list[int]) -> dict[int, tuple]:
    """One colour per subject, spaced around the hue wheel."""
    n = len(subjects)
    if n == 0:
        return {}
    hues = (np.linspace(0.0, 1.0, n, endpoint=False) + 0.02) % 1.0
    colors: dict[int, tuple] = {}
    for index, subject in enumerate(subjects):
        saturation = 0.78 if index % 2 == 0 else 0.95
        value = 0.80 if index % 2 == 0 else 0.50
        rgb = mcolors.hsv_to_rgb((float(hues[index]), saturation, value))
        colors[int(subject)] = tuple(float(channel) for channel in rgb)
    return colors


def _subject_baseline(
    traces: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]],
    dt: float = 0.05,
) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """One baseline curve per subject: the mean of all six segments."""
    return [
        (subject, grid, mean)
        for subject, grid, mean, _joins in _subject_means(traces, dt)
    ]


def plot_individual(
    grouped: dict[str, list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]],
    output_png: Path,
) -> Path:
    """Baseline only, one coloured line per participant.

    The axis box matches one panel of line.png, so a second of time and a
    decade of Gaze Abnormality score take the same space. The participant legend sits
    below that panel.
    """
    traces = grouped.get("baseline") or []
    curves = _subject_baseline(traces)
    colors = _participant_colors([subject for subject, _time, _score in curves])
    summary = _summary_curve(_baseline_subjects(traces))
    if summary is not None:
        x_right = _time_right(summary[0])
    elif curves:
        x_right = max(float(time[-1]) for _subject, time, _score in curves)
    else:
        x_right = 1.0
    panel_w, panel_h = _panel_inches()
    ncol = 6
    nrows = max(1, int(np.ceil(len(curves) / ncol))) if curves else 1
    legend_h = 0.26 * nrows
    label_in = 0.85
    side_in = 0.28
    top_in = 0.38
    xlabel_in = 0.42
    foot_in = 0.08
    # Six short labels per row. Keep the plot at the baseline-panel size.
    fig_w = max(label_in + panel_w + side_in, ncol * 0.78 + 0.4)
    axes_left_in = max(label_in, (fig_w - panel_w) / 2.0)
    axes_bottom_in = foot_in + legend_h + xlabel_in
    fig_h = axes_bottom_in + panel_h + top_in
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white")
    ax = fig.add_axes(
        [
            axes_left_in / fig_w,
            axes_bottom_in / fig_h,
            panel_w / fig_w,
            panel_h / fig_h,
        ]
    )
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 1e-1)
    ax.set_yticks([1e-4, 1e-3, 1e-2, 1e-1])
    ax.set_facecolor("white")
    for subject, time, score in curves:
        ax.plot(
            time,
            _positive(score),
            color=colors[subject],
            linewidth=1.15,
            solid_capstyle="round",
            zorder=3,
        )
    ax.set_title(f"Baseline (N={len(curves)})", fontsize=10, pad=6, color="#222222")
    ax.set_xlabel("Time (s)", fontsize=9)
    ax.set_ylabel("Gaze Abnormality score", fontsize=9)
    ax.set_xlim(0.0, x_right)
    ax.tick_params(labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("black")
        spine.set_linewidth(0.7)
    if not curves:
        ax.text(0.5, 0.5, "no scores", ha="center", va="center", transform=ax.transAxes)
    else:
        fig.legend(
            handles=[
                Line2D([0], [0], color=colors[subject], linewidth=1.6, label=f"S{subject}")
                for subject, _time, _score in curves
            ],
            loc="upper center",
            bbox_to_anchor=(0.5, (foot_in + legend_h) / fig_h),
            ncol=ncol,
            frameon=False,
            fontsize=8,
            handlelength=1.4,
            columnspacing=0.8,
            labelspacing=0.45,
        )
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=180, facecolor="white", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print(f"Saved {output_png}")
    return output_png


def plot_jaywalk(
    times: dict[str, list[tuple[int, float]]],
    output_png: Path,
) -> Path:
    """Each subject's jaywalk time, left and right, with the mean and ±1σ."""
    subjects = sorted({subject for rows in times.values() for subject, _seconds in rows})
    colors = _participant_colors(subjects)
    slots = (
        ("left", "Left-side exogenous disruption"),
        ("right", "Right-side exogenous disruption"),
    )
    all_seconds = [seconds for rows in times.values() for _subject, seconds in rows]
    # Room on the right for each subject's time, clear of the dots.
    x_hi = (max(all_seconds) if all_seconds else 1.0) + 1.05
    row_in = 0.22
    panel_h = max(2.4, row_in * max(len(subjects), 1))
    fig_w, top_in, bottom_in, left_in, gap_in, right_in = 11.2, 0.55, 0.72, 0.7, 0.55, 0.35
    panel_w = (fig_w - left_in - gap_in - right_in) / 2.0
    fig_h = bottom_in + panel_h + top_in
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white")
    for index, (side, title) in enumerate(slots):
        rows = sorted(times.get(side) or [])
        ax = fig.add_axes(
            [
                (left_in + index * (panel_w + gap_in)) / fig_w,
                bottom_in / fig_h,
                panel_w / fig_w,
                panel_h / fig_h,
            ]
        )
        ax.set_facecolor("white")
        y = np.arange(len(subjects), dtype=np.float64)
        position = {subject: float(i) for i, subject in enumerate(subjects)}
        seconds = np.array([s for _subject, s in rows], dtype=np.float64)
        if seconds.size:
            mean = float(np.mean(seconds))
            std = float(np.std(seconds, ddof=1)) if seconds.size > 1 else 0.0
            ax.axvspan(
                mean - std,
                mean + std,
                color=BAND_COLOR,
                alpha=0.55,
                linewidth=0,
                zorder=1,
            )
            ax.axvline(mean, color=GUIDE_COLOR, linewidth=1.0, linestyle="--", zorder=2)
            heading = f"{title} (N={len(rows)}, mean {mean:.2f} s)"
        else:
            heading = f"{title} (N=0)"
        for subject, value in rows:
            ax.scatter(
                [value],
                [position[subject]],
                s=22,
                color=colors[subject],
                zorder=4,
                linewidths=0,
            )
            ax.text(
                x_hi - 0.06,
                position[subject],
                f"{value:.2f}",
                ha="right",
                va="center",
                fontsize=7,
                color=colors[subject],
                zorder=5,
            )
        ax.set_yticks(y)
        ax.set_yticklabels([f"S{subject}" for subject in subjects], fontsize=7)
        ax.set_ylim(-0.7, max(len(subjects) - 0.3, 0.7))
        ax.invert_yaxis()
        ax.set_xlim(0.0, x_hi)
        ax.set_title(heading, fontsize=10, pad=6, color="#222222")
        ax.set_xlabel("Time from start of segment (s)", fontsize=9)
        if index == 0:
            ax.set_ylabel("Subject", fontsize=9)
        ax.tick_params(labelsize=8)
        for spine in ax.spines.values():
            spine.set_color("black")
            spine.set_linewidth(0.7)
        if not rows:
            ax.text(0.5, 0.5, "no jaywalk", ha="center", va="center", transform=ax.transAxes)
    fig.legend(
        handles=[
            Patch(facecolor=BAND_COLOR, edgecolor="none", alpha=0.9, label="± 1σ"),
            Line2D([0], [0], color=GUIDE_COLOR, linewidth=1.0, linestyle="--", label="Mean"),
        ],
        loc="lower center",
        ncol=2,
        frameon=False,
        fontsize=8,
        bbox_to_anchor=(0.5, 0.012),
    )
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=180, facecolor="white")
    plt.close(fig)
    print(f"Saved {output_png}")
    return output_png


def _histogram_dots(vals: np.ndarray, center: float, width: float = 0.42) -> np.ndarray:
    """Spread subjects sideways so a crowded distance reads as a histogram."""
    x = np.full(vals.size, center, dtype=np.float64)
    if vals.size <= 1:
        return x
    lo = float(np.min(vals))
    step = 4.0
    bins = np.floor((vals - lo) / step).astype(int)
    for bin_id in sorted(set(bins.tolist())):
        members = np.flatnonzero(bins == bin_id)
        count = int(members.size)
        if count <= 1:
            continue
        members = members[np.argsort(vals[members])]
        offsets = (np.arange(count) - (count - 1) / 2.0) / (count - 1) * width
        x[members] = center + offsets
    return x


def plot_jaywalk_distance(
    distances: dict[str, list[tuple[int, float]]],
    output_png: Path,
) -> Path:
    """Distance driven to the jaywalk. Each dot is one subject; the dash is the mean."""
    groups = (
        ("left", "Left-side exogenous\ndisruption", "#8E3B6A"),
        ("right", "Right-side exogenous\ndisruption", "#C45656"),
    )
    drawn: list[tuple[str, np.ndarray]] = []
    for side, _label, _color in groups:
        rows = distances.get(side) or []
        vals = np.array([metres for _subject, metres in rows], dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        drawn.append((side, vals))
    fig, ax = plt.subplots(figsize=(7.6, 5.6), facecolor="white")
    ax.set_facecolor("white")
    series = [vals for _side, vals in drawn if vals.size]
    positions = [index for index, (_side, vals) in enumerate(drawn) if vals.size]
    if series:
        ax.boxplot(
            series,
            positions=positions,
            widths=0.55,
            patch_artist=True,
            boxprops=dict(
                facecolor="#E8EEF7",
                edgecolor="#555555",
                alpha=0.85,
                linewidth=1.0,
            ),
            medianprops=dict(color="#222222", linewidth=1.4),
            whiskerprops=dict(color="#555555", linewidth=1.0),
            capprops=dict(color="#555555", linewidth=1.0),
            showfliers=False,
            zorder=2,
        )
    for index, ((_side, _label, color), (_side_name, vals)) in enumerate(zip(groups, drawn)):
        if not vals.size:
            continue
        x = _histogram_dots(vals, float(index))
        ax.scatter(
            x,
            vals,
            s=36,
            c=color,
            edgecolors="white",
            linewidths=0.6,
            zorder=4,
        )
        mean = float(np.mean(vals))
        half = 0.22
        label_on_left = index == 0
        ax.plot(
            [index - half, index + half],
            [mean, mean],
            color="#1A237E",
            linestyle=(0, (5, 3)),
            linewidth=1.35,
            zorder=5,
            solid_capstyle="butt",
        )
        ax.annotate(
            f"Mean {mean:.1f} m",
            xy=(index - half, mean) if label_on_left else (index + half, mean),
            xytext=(-6, 0) if label_on_left else (6, 0),
            textcoords="offset points",
            ha="right" if label_on_left else "left",
            va="center",
            fontsize=8,
            fontweight="bold",
            color="#1A237E",
            zorder=6,
            annotation_clip=False,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.92, pad=0.3),
        )
    if series:
        lo = min(float(np.min(vals)) for vals in series)
        hi = max(float(np.max(vals)) for vals in series)
        pad = max((hi - lo) * 0.14, 1.0)
        ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlim(-0.95, len(groups) - 0.05)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(
        [label for _side, label, _color in groups],
        fontsize=8,
        fontweight="bold",
    )
    ax.set_ylabel("Distance from start of segment (m)", fontsize=10)
    ax.set_title(
        "Jaywalk distance",
        loc="left",
        fontsize=12,
        fontweight="bold",
        color="#1A237E",
        pad=8,
    )
    ax.grid(axis="y", alpha=0.25)
    ax.tick_params(labelsize=8)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_png, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {output_png}")
    return output_png


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Gaze Abnormality score through the drive for baseline, left disruption, and right disruption"
    )
    parser.add_argument("--subject", type=int, default=None)
    parser.add_argument("--run", type=int, default=None)
    parser.add_argument(
        "--out",
        type=Path,
        default=OUTPUT_DIR / "lines",
        help="Folder for line.png, individual.png, jaywalk.png, and jaywalk_distance.png",
    )
    args = parser.parse_args()

    pairs = None
    if args.subject is not None or args.run is not None:
        from preprocess import list_available_subject_runs, resolve_subject_run

        if args.subject is not None and args.run is not None:
            pairs = [(int(args.subject), int(args.run))]
        elif args.subject is not None:
            pairs = list_available_subject_runs(args.subject, args.run)
            if not pairs:
                pairs = [resolve_subject_run(args.subject, args.run)]
        else:
            pairs = [resolve_subject_run(args.subject, args.run)]

    grouped = collect_lines(pairs)
    jaywalk, _cuts, distances = _gather_jaywalk(pairs)
    means = jaywalk_means(jaywalk)
    for key, title in (
        ("baseline", "Baseline"),
        ("left", "Left-side exogenous disruption"),
        ("right", "Right-side exogenous disruption"),
    ):
        n_sub = len({int(subject) for subject, *_rest in grouped[key]})
        print(f"  {title}: subjects={n_sub}")
    for side, title in (("left", "Left jaywalk"), ("right", "Right jaywalk")):
        rows = jaywalk.get(side) or []
        if not rows:
            print(f"  {title}: none")
            continue
        values = np.array([seconds for _subject, seconds in rows], dtype=np.float64)
        print(
            f"  {title}: n={values.size} mean={values.mean():.2f} s "
            f"sd={values.std(ddof=1):.2f} s"
        )
    for side, title in (("left", "Left distance"), ("right", "Right distance")):
        rows = distances.get(side) or []
        if not rows:
            print(f"  {title}: none")
            continue
        values = np.array([metres for _subject, metres in rows], dtype=np.float64)
        print(
            f"  {title}: n={values.size} mean={values.mean():.2f} m "
            f"sd={values.std(ddof=1):.2f} m"
        )
    plot_lines(grouped, args.out / "line.png", jaywalk=means)
    plot_individual(grouped, args.out / "individual.png")
    plot_jaywalk(jaywalk, args.out / "jaywalk.png")
    plot_jaywalk_distance(distances, args.out / "jaywalk_distance.png")


if __name__ == "__main__":
    main()
