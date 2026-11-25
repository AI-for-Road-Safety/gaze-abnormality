from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MultipleLocator
from scipy.ndimage import gaussian_filter
from scipy.stats import gaussian_kde

from utils.line import GAZE_HZ, collect_jaywalk, jaywalk_means
from preprocess import (
    EYE_TYPE_COL,
    EVENT_MAT_LEFT,
    EVENT_MAT_RIGHT,
    EVENT_NON_MAT_LEFT,
    EVENT_NON_MAT_RIGHT,
    EVENT_UNKNOWN,
    GAZE_X_COL,
    GAZE_Y_COL,
    OUTPUT_DIR,
    list_available_subject_runs,
    load_labelled_gaze,
    resolve_subject_run,
)

CATEGORIES = (
    (EVENT_UNKNOWN, "Unknown", "Unknown"),
    (EVENT_NON_MAT_LEFT, "NM LEFT", "NM_LEFT"),
    (EVENT_MAT_LEFT, "M LEFT", "M_LEFT"),
    (EVENT_NON_MAT_RIGHT, "NM RIGHT", "NM_RIGHT"),
    (EVENT_MAT_RIGHT, "M RIGHT", "M_RIGHT"),
)

PANEL_FACE = "#F7FBFF"
GAZE_CMAP = "Blues"
GAZE_LINE = "#08306B"
GAZE_HIST = "#2171B5"
SCORE_CMAP = "Reds"
SCORE_LINE = "#99000D"
SCORE_HIST = "#CB181D"
SCORE_FILL_ALPHA = 0.38
SCORE_HIST_ALPHA = 0.5
SCORE_POINT = "#EF3B2C"
KDE_MAX_POINTS = 8000
# Same frame on contour.png and contour_0.012.png. 0 is the top of the screen.
SHARED_YLIM = (0.0, 1125.0)


def load_labelled_five_events(subject: int, run: int) -> pd.DataFrame:
    """Gaze rows labelled with UNKNOWN plus both left and right disruption pairs."""
    return load_labelled_gaze(subject, run)


def _density_field(
    x: np.ndarray,
    y: np.ndarray,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    n: int = 180,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if x.size < 8:
        return None
    xx = np.linspace(xlim[0], xlim[1], n)
    yy = np.linspace(ylim[0], ylim[1], n)
    grid_x, grid_y = np.meshgrid(xx, yy)

    pts = np.vstack([x, y])
    if pts.shape[1] > KDE_MAX_POINTS:
        rng = np.random.default_rng(0)
        pts = pts[:, rng.choice(pts.shape[1], KDE_MAX_POINTS, replace=False)]

    try:
        kde = gaussian_kde(pts, bw_method=0.20)
        z = kde(np.vstack([grid_x.ravel(), grid_y.ravel()])).reshape(grid_x.shape)
        return grid_x, grid_y, z
    except (np.linalg.LinAlgError, ValueError):
        hist, xe, ye = np.histogram2d(
            x, y, bins=n, range=[xlim, ylim], density=True
        )
        z = gaussian_filter(hist.T, sigma=1.6)
        xc = 0.5 * (xe[:-1] + xe[1:])
        yc = 0.5 * (ye[:-1] + ye[1:])
        grid_x, grid_y = np.meshgrid(xc, yc)
        return grid_x, grid_y, z


def _gaze_in_region(
    n_gaze: int,
    window_scores: list,
    window: int,
    stride: int,
    threshold: float,
    t_min: float | None,
) -> np.ndarray:
    """Gaze covered by a window in the top-right of the line plot.

    A window counts when its score is above `threshold`. On a disruption
    segment it must also sit to the right of `t_min`, the all-driver mean
    jaywalk. Time is the window centre, the same clock as line.png.
    """
    keep = np.zeros(n_gaze, dtype=bool)
    for index, value in enumerate(window_scores):
        try:
            score = float(value)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(score) or score <= threshold:
            continue
        centre = (index * stride + 0.5 * window) / GAZE_HZ
        if t_min is not None and centre <= t_min:
            continue
        start = index * stride
        if start >= n_gaze:
            break
        keep[start : min(n_gaze, start + window)] = True
    return keep


# Disruption panels are cut at one shared time, not each driver's own crossing.
_JAYWALK_SIDE = {EVENT_MAT_LEFT: "left", EVENT_MAT_RIGHT: "right"}


def high_gaze_from_contrast(
    subject: int,
    run: int,
    threshold: float,
    *,
    root: Path | None = None,
    jaywalk: dict[str, float] | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Gaze XY whose covering window scored above `threshold`.

    Scores come from the Anomaly Transformer leave-one-out files. A sample is
    highlighted when any window of length `window` that contains it exceeds
    the threshold. Baseline segments are scored in both the left and right
    runs; the higher of those scores is kept.

    On a disruption segment, `jaywalk` is the all-driver mean in seconds
    from the start of that segment, the same vertical line as line.png.
    A window is kept only when its centre is to the right of that line and
    its score is above `threshold`.
    """
    from preprocess import load_segments

    from train import select_contrast_segments

    base = Path(root) if root is not None else OUTPUT_DIR / "contrast"
    folder = base / "anomaly_transformer"
    grouped: dict[str, list[np.ndarray]] = {}
    for side in ("left", "right"):
        path = folder / f"S{int(subject)}_R{int(run)}_{side}" / "contrast_results.json"
        if not path.is_file():
            print(f"No window scores at {path}")
            continue
        with path.open(encoding="utf-8") as handle:
            results = json.load(handle)
        window = int(results.get("window") or 10)
        stride = int(results.get("stride") or 2)
        by_segment = {
            int(item["deviated_segment"]): item.get("window_scores") or []
            for item in results.get("iterations") or []
        }
        _events, _gaze, segments = load_segments(
            subject=subject, run=run, vru_side=side
        )
        sampled = select_contrast_segments(segments, vru_side=side)
        for record in sampled:
            window_scores = by_segment.get(int(record["segment_id"]))
            if not window_scores:
                continue
            gaze = np.asarray(record["gaze_xy"], dtype=np.float64)
            if gaze.ndim != 2 or gaze.shape[0] == 0:
                continue
            event_type = str(record["eventType"])
            cut = _JAYWALK_SIDE.get(event_type)
            t_min = None
            if cut is not None and jaywalk is not None and cut in jaywalk:
                t_min = float(jaywalk[cut])
            keep = _gaze_in_region(
                gaze.shape[0], window_scores, window, stride, threshold, t_min
            )
            if not np.any(keep):
                continue
            grouped.setdefault(event_type, []).append(gaze[keep])
            print(
                f"  S{subject}_R{run} {side} seg={record['segment_id']} "
                f"{event_type}: {int(keep.sum())}/{gaze.shape[0]} gaze > {threshold:g}"
            )

    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for event_type, chunks in grouped.items():
        pts = np.unique(np.vstack(chunks), axis=0)
        out[event_type] = (pts[:, 0], pts[:, 1])
    return out


def collect_high_gaze(
    pairs: list[tuple[int, int]],
    threshold: float,
    jaywalk: dict[str, float] | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Pool above-threshold gaze across every subject run.

    Disruption gaze is limited to samples at or after `jaywalk`, the mean
    crossing time of all drivers on that side.
    """
    grouped: dict[str, list[np.ndarray]] = {}
    for i, (sub, run) in enumerate(pairs, start=1):
        print(f"[{i}/{len(pairs)}] Highlight S{sub}_R{run} ...")
        try:
            one = high_gaze_from_contrast(sub, run, threshold, jaywalk=jaywalk)
        except Exception as exc:
            print(f"  skip S{sub}_R{run}: {exc}")
            continue
        for event_type, (x, y) in one.items():
            grouped.setdefault(event_type, []).append(np.column_stack([x, y]))

    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for event_type, chunks in grouped.items():
        pts = np.vstack(chunks)
        out[event_type] = (pts[:, 0], pts[:, 1])
    return out


def _panel_limits(
    x: np.ndarray,
    y: np.ndarray,
    highlight: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Frame the point cloud, keeping highlighted gaze inside the axes."""
    parts_x = [x] if x.size else []
    parts_y = [y] if y.size else []
    if highlight is not None and highlight[0].size:
        parts_x.append(highlight[0])
        parts_y.append(highlight[1])
    if not parts_x:
        return (-1.0, 1.0), (-1.0, 1.0)
    xx = np.concatenate(parts_x)
    yy = np.concatenate(parts_y)
    x_lo, x_hi = (float(v) for v in np.percentile(xx, [0.5, 99.5]))
    y_lo, y_hi = (float(v) for v in np.percentile(yy, [0.5, 99.5]))
    pad_x = max(30.0, 0.14 * (x_hi - x_lo))
    pad_y = max(30.0, 0.14 * (y_hi - y_lo))
    return (x_lo - pad_x, x_hi + pad_x), (y_lo - pad_y, y_hi + pad_y)


def _draw_joint(
    fig,
    spec,
    x: np.ndarray,
    y: np.ndarray,
    title: str,
    highlight: tuple[np.ndarray, np.ndarray] | None = None,
    xlim: tuple[float, float] | None = None,
) -> None:
    """One blue KDE of gaze, with a translucent red overlay for high Gaze Abnormality scores."""
    from matplotlib.gridspec import GridSpecFromSubplotSpec

    inner = GridSpecFromSubplotSpec(
        2,
        2,
        subplot_spec=spec,
        width_ratios=[4.4, 1.05],
        height_ratios=[1.05, 4.4],
        hspace=0.05,
        wspace=0.05,
    )
    ax = fig.add_subplot(inner[1, 0])
    ax_top = fig.add_subplot(inner[0, 0], sharex=ax)
    ax_right = fig.add_subplot(inner[1, 1], sharey=ax)

    auto_xlim, _auto_ylim = _panel_limits(x, y, highlight)
    if xlim is None:
        xlim = auto_xlim
    # Tobii media coordinates: 0 is the top of the screen and Y grows downward.
    ylim = SHARED_YLIM
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_facecolor(PANEL_FACE)

    field = _density_field(x, y, xlim, ylim) if x.size else None
    if field is not None:
        gx, gy, z = field
        zmax = float(np.nanmax(z))
        if zmax > 0:
            rings = np.linspace(zmax * 0.08, zmax, 7)
            ax.contourf(
                gx,
                gy,
                z,
                levels=np.concatenate([[0.0], rings]),
                cmap=GAZE_CMAP,
                zorder=2,
            )
            ax.contour(
                gx,
                gy,
                z,
                levels=rings,
                colors=GAZE_LINE,
                linewidths=0.6,
                zorder=3,
            )
    elif not x.size:
        ax.text(0.5, 0.5, "no gaze points", ha="center", va="center", transform=ax.transAxes)

    if highlight is not None and highlight[0].size:
        _draw_score_contour(ax, highlight[0], highlight[1], xlim, ylim)

    n_bins = 28
    bins_x = np.linspace(xlim[0], xlim[1], n_bins + 1)
    bins_y = np.linspace(ylim[0], ylim[1], n_bins + 1)
    if x.size:
        ax_top.hist(
            x,
            bins=bins_x,
            color=GAZE_HIST,
            edgecolor=GAZE_LINE,
            linewidth=0.35,
            zorder=2,
        )
        ax_right.hist(
            y,
            bins=bins_y,
            orientation="horizontal",
            color=GAZE_HIST,
            edgecolor=GAZE_LINE,
            linewidth=0.35,
            zorder=2,
        )
    if highlight is not None and highlight[0].size:
        ax_top.hist(
            highlight[0],
            bins=bins_x,
            color=SCORE_HIST,
            edgecolor=SCORE_LINE,
            linewidth=0.35,
            alpha=SCORE_HIST_ALPHA,
            zorder=3,
        )
        ax_right.hist(
            highlight[1],
            bins=bins_y,
            orientation="horizontal",
            color=SCORE_HIST,
            edgecolor=SCORE_LINE,
            linewidth=0.35,
            alpha=SCORE_HIST_ALPHA,
            zorder=3,
        )
    ax_top.set_xlim(*xlim)
    ax_right.set_ylim(*ylim)
    # Tobii media coordinates: (0, 0) is the top-left and Y increases downward.
    ax.invert_yaxis()
    ax_top.set_title(title, fontsize=10, pad=4, color="#222222")
    ax.set_xlabel("Horizontal (px)", fontsize=9)
    ax.set_ylabel("Vertical (px)", fontsize=9)
    ax.xaxis.set_major_locator(plt.MaxNLocator(4))
    ax.yaxis.set_major_locator(MultipleLocator(250))
    ax.tick_params(labelsize=8)
    ax_top.tick_params(labelbottom=False, labelsize=7)
    ax_right.tick_params(labelleft=False, labelsize=7)
    for spine in (*ax.spines.values(), *ax_top.spines.values(), *ax_right.spines.values()):
        spine.set_color("black")
        spine.set_linewidth(0.7)


def _draw_score_contour(
    ax,
    x: np.ndarray,
    y: np.ndarray,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
) -> None:
    """Translucent red density of above-threshold gaze, drawn over the blue contour."""
    if x.size < 8:
        ax.scatter(
            x,
            y,
            s=16,
            c=SCORE_POINT,
            edgecolors=SCORE_LINE,
            linewidths=0.35,
            alpha=SCORE_FILL_ALPHA,
            zorder=5,
        )
        return

    field = _density_field(x, y, xlim, ylim)
    if field is None:
        return
    gx, gy, z = field
    zmax = float(np.nanmax(z))
    if zmax <= 0:
        return
    rings = np.linspace(zmax * 0.12, zmax, 6)
    ax.contourf(
        gx,
        gy,
        z,
        levels=rings,
        cmap=SCORE_CMAP,
        alpha=SCORE_FILL_ALPHA,
        zorder=4,
        antialiased=True,
    )
    ax.contour(
        gx,
        gy,
        z,
        levels=rings,
        colors=SCORE_LINE,
        linewidths=0.9,
        linestyles="dashed",
        zorder=5,
    )


def plot_contour_board(
    xs: dict[str, np.ndarray],
    ys: dict[str, np.ndarray],
    used: dict[str, set[tuple[int, int]]],
    output_png: Path,
    highlights: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    highlight_label: str | None = None,
) -> Path:
    """Three equal panels: baseline, exogenous disruption left, exogenous disruption right."""
    highlights = highlights or {}
    fig = plt.figure(figsize=(13.8, 4.8), facecolor="white")
    outer = GridSpec(
        1,
        3,
        figure=fig,
        width_ratios=[1.0, 1.0, 1.0],
        left=0.05,
        right=0.98,
        top=0.90,
        bottom=0.16 if highlight_label else 0.12,
        wspace=0.32,
    )
    slots = (
        (outer[0, 0], EVENT_UNKNOWN, "Baseline"),
        (outer[0, 1], EVENT_MAT_LEFT, "Left-side exogenous disruption"),
        (outer[0, 2], EVENT_MAT_RIGHT, "Right-side exogenous disruption"),
    )
    # Baseline uses the same horizontal frame as the two disruption panels.
    x_spans: list[tuple[float, float]] = []
    for event_type in (EVENT_MAT_LEFT, EVENT_MAT_RIGHT):
        x = xs.get(event_type, np.array([]))
        y = ys.get(event_type, np.array([]))
        highlight = highlights.get(event_type)
        has_points = bool(x.size) or (highlight is not None and bool(highlight[0].size))
        if not has_points:
            continue
        panel_xlim, _panel_ylim = _panel_limits(x, y, highlight)
        x_spans.append(panel_xlim)
    shared_xlim = None
    if x_spans:
        shared_xlim = (min(lo for lo, _hi in x_spans), max(hi for _lo, hi in x_spans))
    for spec, event_type, title in slots:
        n_sub = len(used.get(event_type) or ())
        _draw_joint(
            fig,
            spec,
            xs.get(event_type, np.array([])),
            ys.get(event_type, np.array([])),
            f"{title} (N={n_sub})",
            highlights.get(event_type),
            xlim=shared_xlim,
        )

    if highlight_label:
        from matplotlib.patches import Patch

        fig.legend(
            handles=[
                Patch(
                    facecolor="#6BAED6",
                    edgecolor=GAZE_LINE,
                    linewidth=0.6,
                    label="Gaze",
                ),
                Patch(
                    facecolor=SCORE_HIST,
                    edgecolor=SCORE_LINE,
                    linewidth=1.0,
                    linestyle="--",
                    alpha=SCORE_FILL_ALPHA,
                    label=highlight_label,
                ),
            ],
            loc="lower center",
            ncol=2,
            frameon=False,
            fontsize=9,
            bbox_to_anchor=(0.5, 0.005),
        )

    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=180, facecolor="white")
    plt.close(fig)
    print(f"Saved {output_png}")
    return output_png


def collect_event_gaze(
    pairs: list[tuple[int, int]],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, set[tuple[int, int]]]]:
    raw_x: dict[str, list[np.ndarray]] = {et: [] for et, _, _ in CATEGORIES}
    raw_y: dict[str, list[np.ndarray]] = {et: [] for et, _, _ in CATEGORIES}
    used: dict[str, set[tuple[int, int]]] = {et: set() for et, _, _ in CATEGORIES}

    for i, (sub, run) in enumerate(pairs, start=1):
        print(f"[{i}/{len(pairs)}] Loading S{sub}_R{run} ...")
        try:
            df = load_labelled_five_events(sub, run)
        except Exception as exc:
            print(f"  skip S{sub}_R{run}: {exc}")
            continue
        pts = df.dropna(subset=[GAZE_X_COL, GAZE_Y_COL])
        if EYE_TYPE_COL in pts.columns:
            pts = pts[pts[EYE_TYPE_COL].astype(str).str.lower() != "eyesnotfound"]
        if pts.empty:
            print(f"  skip S{sub}_R{run}: no gaze points")
            continue
        for et, _, _ in CATEGORIES:
            group = pts.loc[pts["eventType"] == et, [GAZE_X_COL, GAZE_Y_COL]]
            if group.empty:
                continue
            raw_x[et].append(group[GAZE_X_COL].to_numpy(dtype=np.float64))
            raw_y[et].append(group[GAZE_Y_COL].to_numpy(dtype=np.float64))
            used[et].add((int(sub), int(run)))
        print(f"  labelled rows={len(pts)}")

    xs: dict[str, np.ndarray] = {}
    ys: dict[str, np.ndarray] = {}
    for et, _, _ in CATEGORIES:
        if not raw_x[et]:
            xs[et] = np.array([], dtype=np.float64)
            ys[et] = np.array([], dtype=np.float64)
            continue
        xs[et] = np.concatenate(raw_x[et])
        ys[et] = np.concatenate(raw_y[et])

    if not any(v.size for v in xs.values()):
        raise RuntimeError("No labelled gaze points found for any event type.")
    return xs, ys, used


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Joint KDE contours of gaze for Unknown / NM LEFT / M LEFT / NM RIGHT / M RIGHT"
    )
    parser.add_argument("--subject", type=int, default=None)
    parser.add_argument("--run", type=int, default=None)
    parser.add_argument(
        "--out",
        type=Path,
        default=OUTPUT_DIR / "contours",
        help="Folder for contour.png or contour_<cutoff>.png",
    )
    parser.add_argument(
        "--highlight-above",
        type=float,
        default=None,
        help="Overlay a contour of gaze covered by a window whose Gaze Abnormality score exceeds this value",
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

    xs, ys, used = collect_event_gaze(pairs)
    print(f"Recordings={len(pairs)}")

    highlights: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    highlight_label = None
    if args.highlight_above is not None:
        print(
            f"Windows with Gaze Abnormality score > {args.highlight_above:g} "
            f"across {len(pairs)} recording(s)"
        )
        jaywalk = jaywalk_means(collect_jaywalk(None))
        for side in ("left", "right"):
            if side in jaywalk:
                print(
                    f"Jaywalk mean, all drivers, {side}: {jaywalk[side]:.2f} s "
                    "(same vertical line as line.png)"
                )
        highlights = collect_high_gaze(pairs, float(args.highlight_above), jaywalk)
        highlight_label = f"Gaze Abnormality score > {args.highlight_above:g} after jaywalk"

    for et, title, _fname in CATEGORIES:
        n_high = 0 if et not in highlights else int(highlights[et][0].size)
        print(
            f"  {title}: subjects={len(used[et])}  samples={int(xs[et].size)}  "
            f"highlighted={n_high}"
        )
    if args.highlight_above is None:
        output_png = args.out / "contour.png"
    else:
        output_png = args.out / f"contour_{args.highlight_above:g}.png"
    plot_contour_board(
        xs,
        ys,
        used,
        output_png,
        highlights=highlights,
        highlight_label=highlight_label,
    )


if __name__ == "__main__":
    main()
