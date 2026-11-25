from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from preprocess import OUTPUT_DIR
from utils.validation import MODELS, _fmt_p, evaluate_case

CONTRAST_DIR = OUTPUT_DIR / "contrast"
ROLE_BASELINE = "baseline"
ROLE_DISRUPTION = "disruption"
SIDES = ("left", "right")
ROLE_DISRUPTION_LEFT = "disruption_left"
ROLE_DISRUPTION_RIGHT = "disruption_right"
COMPARISON_LEFT_RIGHT = "left_right"
# Older contrast JSON used "materialised*" role names.
_ROLE_ALIASES = {
    ROLE_DISRUPTION: (ROLE_DISRUPTION, "materialised"),
    ROLE_DISRUPTION_LEFT: (ROLE_DISRUPTION_LEFT, "materialised_left"),
    ROLE_DISRUPTION_RIGHT: (ROLE_DISRUPTION_RIGHT, "materialised_right"),
    ROLE_BASELINE: (ROLE_BASELINE,),
}


def _role_match(value: str, role: str) -> bool:
    return str(value) in _ROLE_ALIASES.get(role, (role,))
# (comparison key, (role, axis label, point colour), ...)
PANELS = (
    (
        "left",
        (
            (ROLE_BASELINE, "Baseline", "#5B9BD5"),
            (ROLE_DISRUPTION, "Left-side exogenous disruption", "#8E3B6A"),
        ),
    ),
    (
        "right",
        (
            (ROLE_BASELINE, "Baseline", "#5B9BD5"),
            (ROLE_DISRUPTION, "Right-side exogenous disruption", "#C45656"),
        ),
    ),
    (
        COMPARISON_LEFT_RIGHT,
        (
            (ROLE_BASELINE, "Baseline", "#5B9BD5"),
            (ROLE_DISRUPTION_LEFT, "Left-side exogenous disruption", "#8E3B6A"),
            (ROLE_DISRUPTION_RIGHT, "Right-side exogenous disruption", "#C45656"),
        ),
    ),
)


def _load_results(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def load_comparison(
    comparison: str,
    root: Path | None = None,
    *,
    model_dir: Path | None = None,
) -> list[dict]:
    """Subject runs for one comparison, from one model folder when given."""
    key = str(comparison).strip().lower()
    if model_dir is not None:
        base = Path(model_dir)
        patterns = [f"S*_R*_{key}/contrast_results.json"]
    else:
        base = Path(root) if root is not None else CONTRAST_DIR
        patterns = [f"anomaly_transformer/S*_R*_{key}/contrast_results.json"]
        if key in SIDES:
            patterns.append(f"S*_R*_{key}/contrast_results.json")
    loaded: list[dict] = []
    seen: set[Path] = set()
    for pattern in patterns:
        for path in sorted(base.glob(pattern)):
            key_path = path.resolve()
            if key_path in seen:
                continue
            seen.add(key_path)
            results = _load_results(path)
            recorded = str(results.get("side", results.get("vru_side", key))).strip().lower()
            if recorded != key:
                continue
            if model_dir is None:
                model = str(results.get("model") or "Anomaly Transformer")
                if model != "Anomaly Transformer":
                    continue
            loaded.append(results)
    return loaded


def load_side(vru_side: str, root: Path | None = None) -> list[dict]:
    """Anomaly Transformer subject runs for one disruption side."""
    return load_comparison(vru_side, root)


def _scores_for_role(results_list: list[dict], role: str) -> list[float]:
    vals: list[float] = []
    for results in results_list:
        for it in results.get("iterations") or []:
            if not _role_match(str(it.get("deviated_role") or ""), role):
                continue
            try:
                score = float(it.get("score"))
            except (TypeError, ValueError):
                continue
            if np.isfinite(score):
                vals.append(score)
    return vals


def _count_role(results_list: list[dict], role: str) -> int:
    counts: set[int] = set()
    for results in results_list:
        n = sum(
            1
            for it in results.get("iterations") or []
            if _role_match(str(it.get("deviated_role") or ""), role)
        )
        counts.add(n)
    if len(counts) != 1:
        raise RuntimeError(
            f"Count of {role} is not the same in every run: {sorted(counts)}."
        )
    return counts.pop()


def _group_stats(vals: list[float]) -> tuple[float, float, float, float, float]:
    mu = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan")
    q1, med, q3 = (float(v) for v in np.percentile(vals, [25, 50, 75]))
    return mu, sd, med, q1, q3


MODEL_ORDER = (
    "Anomaly Transformer",
    "NCAD",
    "DIF",
)
GAIN_SERIES = (
    ("left", "Left, baseline vs left", "#B1164F", "-", "o"),
    ("right", "Right, baseline vs right", "#E64A19", "-", "^"),
    ("both_left", "Left, baseline vs left vs right", "#B1164F", "-", "s"),
    ("both_right", "Right, baseline vs left vs right", "#E64A19", "-", "D"),
)
GAIN_SIDES = tuple(side for side, _label, _color, _linestyle, _marker in GAIN_SERIES)
GAIN_INPUTS = ("left", "right", COMPARISON_LEFT_RIGHT)
# Shared x of a pair, so the drop arrow runs through both markers.
GAIN_CHANGES = (
    ("left", "both_left", -0.16),
    ("right", "both_right", 0.16),
)


def _model_name(results: dict) -> str:
    name = str(results.get("model") or "").strip()
    return name or "Anomaly Transformer"


def _pct_from_baseline_median(value: float, baseline_median: float) -> float | None:
    """Percent change of a box median relative to the baseline box median.

    Divide by the absolute baseline so a higher score is a positive gain
    when the score itself is negative, as with DIF.
    """
    if not (np.isfinite(value) and np.isfinite(baseline_median)) or abs(baseline_median) < 1e-12:
        return None
    return (value - baseline_median) / abs(baseline_median) * 100.0


def _gains_vs_box_median(runs: list[dict], role: str | tuple[str, ...]) -> list[float]:
    """Each run's score as a percent of the pooled baseline median.

    The median of these values is the percent gap between the two box medians.
    """
    roles = (role,) if isinstance(role, str) else tuple(role)
    base_vals = _scores_for_role(runs, ROLE_BASELINE)
    if not base_vals:
        return []
    _mu, _sd, base_med, _q1, _q3 = _group_stats(base_vals)
    gains: list[float] = []
    for results in runs:
        vals: list[float] = []
        for one_role in roles:
            vals.extend(_scores_for_role([results], one_role))
        if not vals:
            continue
        _mu, _sd, value, _q1, _q3 = _group_stats(vals)
        gain = _pct_from_baseline_median(value, base_med)
        if gain is not None:
            gains.append(gain)
    return gains


def collect_gains(
    root: Path | None = None,
) -> tuple[list[str], dict[str, dict[str, list[float]]]]:
    """Median percent gains for left, right, and left + right, by model."""
    by_side = {side: load_gain_side(side, root) for side in GAIN_INPUTS}
    grouped: dict[str, dict[str, list[dict]]] = {}
    for side in GAIN_INPUTS:
        for results in by_side.get(side) or []:
            model = _model_name(results)
            grouped.setdefault(model, {name: [] for name in GAIN_INPUTS})
            grouped[model][side].append(results)

    gains: dict[str, dict[str, list[float]]] = {}
    for model, sides in grouped.items():
        gains[model] = {
            "left": _gains_vs_box_median(sides.get("left") or [], ROLE_DISRUPTION),
            "right": _gains_vs_box_median(sides.get("right") or [], ROLE_DISRUPTION),
            "both_left": _gains_vs_box_median(sides.get(COMPARISON_LEFT_RIGHT) or [], ROLE_DISRUPTION_LEFT),
            "both_right": _gains_vs_box_median(sides.get(COMPARISON_LEFT_RIGHT) or [], ROLE_DISRUPTION_RIGHT),
        }
    return _ordered_models(gains), gains


def load_gain_side(vru_side: str, root: Path | None = None) -> list[dict]:
    """Every model folder, one subject run per file."""
    base = Path(root) if root is not None else CONTRAST_DIR
    side = str(vru_side).strip().lower()
    patterns = (
        f"S*_R*_{side}/contrast_results.json",
        f"*/S*_R*_{side}/contrast_results.json",
    )
    loaded: list[dict] = []
    seen: set[Path] = set()
    for pattern in patterns:
        for path in sorted(base.glob(pattern)):
            key = path.resolve()
            if key in seen:
                continue
            seen.add(key)
            results = _load_results(path)
            if str(results.get("side", results.get("vru_side", side))).strip().lower() != side:
                continue
            loaded.append(results)
    return loaded


def _model_slug(model_name: str) -> str:
    known = {name: slug for slug, name in MODELS}
    if model_name in known:
        return known[model_name]
    slug = "".join(ch.lower() if ch.isalnum() else "_" for ch in model_name.strip())
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug.strip("_")


def _ranking_legend(model_name: str, case: str, root: Path | None) -> dict | None:
    """Theta hat, 95% bootstrap CI, and one-sided p from validation.py."""
    result = evaluate_case(_model_slug(model_name), case, root=root)
    theta_hat = result["theta_hat"]
    ci_low = result["ci_low"]
    ci_high = result["ci_high"]
    p_value = result["p_value"]
    if not (np.isfinite(theta_hat) and np.isfinite(ci_low) and np.isfinite(ci_high)):
        return None
    return {
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value": p_value,
    }


def _sig_label(p_value: float) -> str:
    """Bracket label: ** below 0.01, * below 0.05, otherwise NS."""
    if not np.isfinite(p_value):
        return ""
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return "NS"


def _ordered_models(gains: dict[str, dict[str, list[float]]]) -> list[str]:
    ordered = [name for name in MODEL_ORDER if name in gains]
    ordered += [name for name in sorted(gains) if name not in ordered]
    return ordered


def plot_gain(by_side: dict[str, list[dict]], out_path: Path) -> Path | None:
    """Four gain markers per model, with a dashed drop toward the both-sides marker."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grouped: dict[str, dict[str, list[dict]]] = {}
    for side in GAIN_INPUTS:
        for results in by_side.get(side) or []:
            model = _model_name(results)
            grouped.setdefault(model, {name: [] for name in GAIN_INPUTS})
            grouped[model][side].append(results)

    gains: dict[str, dict[str, list[float]]] = {}
    for model, sides in grouped.items():
        left_runs = sides.get("left") or []
        right_runs = sides.get("right") or []
        both_runs = sides.get(COMPARISON_LEFT_RIGHT) or []
        gains[model] = {
            "left": _gains_vs_box_median(left_runs, ROLE_DISRUPTION),
            "right": _gains_vs_box_median(right_runs, ROLE_DISRUPTION),
            "both_left": _gains_vs_box_median(both_runs, ROLE_DISRUPTION_LEFT),
            "both_right": _gains_vs_box_median(both_runs, ROLE_DISRUPTION_RIGHT),
        }

    models = _ordered_models(gains)
    if not models:
        print(f"Skip gain plot {out_path}: no finite baseline-to-disruption gains")
        return None

    for model in models:
        for side, _label, *_style in GAIN_SERIES:
            vals = gains[model][side]
            if not vals:
                print(f"{model} {side}: no gain")
                continue
            print(
                f"{model} {side}: n={len(vals)}  "
                f"median gain={float(np.median(vals)):+.1f}%"
            )

    x = np.arange(len(models), dtype=float)
    fig_w = 9.4 if len(models) <= 3 else 2.2 * len(models) + 3.2
    fig, ax = plt.subplots(figsize=(fig_w, 6.4 * 1.3 * 1.5), facecolor="white")
    ax.axhline(0, color="#1565C0", linewidth=1.6, zorder=1)

    pair_x = {side: dx for src, dst, dx in GAIN_CHANGES for side in (src, dst)}
    median_by_side: dict[str, list[float]] = {}
    color_by_side = {side: color for side, _label, color, _linestyle, _marker in GAIN_SERIES}
    for side, label, color, _linestyle, marker in GAIN_SERIES:
        medians = []
        xs = x + pair_x[side]
        for _i, model in enumerate(models):
            vals = np.asarray(gains[model][side], dtype=float)
            if vals.size == 0:
                medians.append(np.nan)
                continue
            medians.append(float(np.median(vals)))
        median_by_side[side] = medians
        ax.plot(
            xs,
            medians,
            color=color,
            linestyle="none",
            marker=marker,
            markersize=9,
            markerfacecolor="white",
            markeredgecolor=color,
            markeredgewidth=1.8,
            label=label,
            zorder=4,
        )

    finite_meds = [
        med
        for side in GAIN_SIDES
        for med in median_by_side[side]
        if np.isfinite(med)
    ]
    y_lo = min(-12.0, min(finite_meds) - 6.0) if finite_meds else -12.0
    y_hi = max(18.0, max(finite_meds) + 10.0) if finite_meds else 18.0

    for i, xi in enumerate(x):
        for src, dst, dx in GAIN_CHANGES:
            y_from = median_by_side[src][i]
            y_to = median_by_side[dst][i]
            if not (np.isfinite(y_from) and np.isfinite(y_to)):
                continue
            color = color_by_side[dst]
            x_pair = xi + dx
            ax.annotate(
                "",
                xy=(x_pair, y_to),
                xytext=(x_pair, y_from),
                arrowprops=dict(
                    arrowstyle="-|>",
                    color=color,
                    lw=1.6,
                    linestyle=(0, (4, 2)),
                    mutation_scale=12,
                    shrinkA=8,
                    shrinkB=8,
                ),
                zorder=3,
            )
            delta = y_to - y_from
            print(f"{models[i]} {src} -> {dst}: change {delta:+.1f}%")
            ax.annotate(
                f"{delta:+.1f}%",
                xy=(x_pair, (y_from + y_to) / 2),
                xytext=(5 if dx > 0 else -5, 0),
                textcoords="offset points",
                ha="left" if dx > 0 else "right",
                va="center",
                fontsize=8,
                color=color,
                fontweight="bold",
                zorder=6,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.92, pad=0.05),
            )
            for side, med in ((src, y_from), (dst, y_to)):
                ax.annotate(
                    f"{med:+.1f}%",
                    xy=(x_pair, med),
                    xytext=(-6 if dx < 0 else 6, 0),
                    textcoords="offset points",
                    ha="right" if dx < 0 else "left",
                    va="center",
                    fontsize=8,
                    color=color_by_side[side],
                    fontweight="bold",
                    zorder=6,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.04),
                )

    ax.set_xticks(x)
    ax.set_xticklabels([name.replace(" ", "\n") for name in models], fontsize=11)
    ax.set_xlim(-0.7, len(models) - 0.3)
    ax.set_ylim(y_lo, y_hi)
    ax.set_ylabel("Gain from baseline (%)", fontsize=12)
    ax.set_xlabel("Model", fontsize=12)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=True, fontsize=8, loc="upper left")
    for spine in ax.spines.values():
        spine.set_color("#444444")
        spine.set_linewidth(0.8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out_path}")
    return out_path


def _fixed_layout() -> tuple[list[tuple], list[tuple[float, float]]]:
    """Shared x positions so every model row lines up."""
    slots: list[tuple] = []
    spans: list[tuple[float, float]] = []
    pos = 0.0
    for panel_i, (key, boxes) in enumerate(PANELS):
        start = pos
        for role, label, color in boxes:
            slots.append((key, role, label, color, pos))
            pos += 2.05
        spans.append((start, pos - 2.05))
        if panel_i < len(PANELS) - 1:
            pos += 0.7
    return slots, spans


def plot_both(
    models: list[tuple[str, dict[str, list[dict]]]],
    out_path: Path,
    root: Path | None = None,
) -> Path:
    """One figure, one row per model, three comparisons across each row."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    slots, spans = _fixed_layout()
    rows: list[tuple[str, list[dict], dict[str, dict]]] = []
    for model_name, by_side in models:
        drawn: list[dict] = []
        for key, role, label, color, x in slots:
            runs = by_side.get(key) or []
            vals = _scores_for_role(runs, role)
            if not runs or not vals:
                print(f"Skip {model_name} {key} {role}: missing scores")
                continue
            mu, sd, med, q1, q3 = _group_stats(vals)
            n_each = _count_role(runs, role)
            n_on_side = len({int(r["subject"]) for r in runs})
            base_vals = _scores_for_role(runs, ROLE_BASELINE)
            base_med = float(np.median(base_vals)) if base_vals else float("nan")
            gain_median = _pct_from_baseline_median(med, base_med)
            drawn.append(
                {
                    "key": key,
                    "role": role,
                    "label": label,
                    "color": color,
                    "x": x,
                    "vals": vals,
                    "mean": mu,
                    "median": med,
                    "gain_median": gain_median,
                    "prev_x": None,
                }
            )
            print(
                f"{model_name} {key} {label} ({n_each} x {n_on_side}): "
                f"n={len(vals)}  mean±SD={mu:.6f}±{sd:.6f}  "
                f"median[IQR]={med:.6f}[{q1:.6f}, {q3:.6f}]"
            )
        if len(drawn) < 2:
            print(f"Skip {model_name}: not enough scores to plot")
            continue
        by_key: dict[str, list[dict]] = {}
        for item in drawn:
            by_key.setdefault(item["key"], []).append(item)
        for group in by_key.values():
            for prev, item in zip(group, group[1:]):
                item["prev_x"] = prev["x"]
        legends: dict[str, dict] = {}
        for key, _boxes in PANELS:
            legend = _ranking_legend(model_name, key, root)
            if legend:
                legends[key] = legend
                mark = _sig_label(legend["p_value"])
                print(
                    f"{model_name} {key}: {mark} (p = {_fmt_p(legend['p_value'])})"
                    f"  |  95% bootstrap [{legend['ci_low']:.3f}, {legend['ci_high']:.3f}]"
                )
        rows.append((model_name, drawn, legends))

    if not rows:
        raise RuntimeError(
            "Need finished contrast_results.json for at least one model under "
            f"{CONTRAST_DIR}."
        )

    fig_w = max(16.8, 2.7 * len(slots))
    fig_h = 4.8 * len(rows) + 1.4
    fig, axes = plt.subplots(
        len(rows),
        1,
        figsize=(fig_w, fig_h),
        sharex=True,
        facecolor="white",
    )
    if len(rows) == 1:
        axes = [axes]
    rng = np.random.default_rng(0)
    x_right = slots[-1][4]
    for ax, (model_name, drawn, legends) in zip(axes, rows):
        series = [item["vals"] for item in drawn]
        positions = [item["x"] for item in drawn]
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
        for item in drawn:
            vals = item["vals"]
            x = np.full(len(vals), item["x"], dtype=float)
            if len(vals) > 1:
                x = x + rng.uniform(-0.08, 0.08, len(vals))
            ax.scatter(
                x,
                vals,
                s=36,
                c=item["color"],
                edgecolors="white",
                linewidths=0.6,
                zorder=4,
            )
            if item["role"] == ROLE_BASELINE or item["prev_x"] is None:
                continue
            y_ref = item["median"]
            x_edge = item["x"] - 0.55 / 2
            x_tip = item["x"] - 0.42 * (item["x"] - item["prev_x"])
            ax.plot(
                [x_tip, x_edge],
                [y_ref, y_ref],
                color="#1A237E",
                linestyle=(0, (5, 3)),
                linewidth=1.35,
                zorder=5,
                solid_capstyle="butt",
            )
            gain_median = item["gain_median"]
            if gain_median is None or not np.isfinite(gain_median):
                continue
            line = f"Median {gain_median:+.1f}%"
            print(f"{model_name} {item['key']} {item['label']}: {line}")
            ax.annotate(
                line,
                xy=(x_edge, y_ref),
                xytext=(-3, 4),
                textcoords="offset points",
                ha="right",
                va="bottom",
                fontsize=6.5,
                linespacing=0.95,
                fontweight="bold",
                color="#1A237E",
                zorder=6,
                annotation_clip=False,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.92, pad=0.3),
            )
        for span_i in range(len(spans) - 1):
            split_at = (spans[span_i][1] + spans[span_i + 1][0]) / 2
            ax.axvline(
                split_at,
                color="#9AA0A6",
                linewidth=1.1,
                linestyle=(0, (4, 3)),
                zorder=1,
            )
        y0, y1 = ax.get_ylim()
        span = y1 - y0
        drawn_by_key: dict[str, list[dict]] = {}
        for item in drawn:
            drawn_by_key.setdefault(item["key"], []).append(item)
        y_top = y1
        brackets: list[tuple[float, float, float, str, str]] = []
        for key, _boxes in PANELS:
            legend = legends.get(key)
            group = drawn_by_key.get(key) or []
            if not legend or len(group) < 2:
                continue
            label = _sig_label(legend["p_value"])
            if not label:
                continue
            x0 = min(item["x"] for item in group)
            x1 = max(item["x"] for item in group)
            ymax = max(float(np.max(item["vals"])) for item in group)
            y_bar = ymax + span * 0.18
            note = f"{label} (p = {_fmt_p(legend['p_value'])})"
            ci_note = (
                f"95% bootstrap [{legend['ci_low']:.3f}, {legend['ci_high']:.3f}]"
            )
            brackets.append((x0, x1, y_bar, note, ci_note))
            y_top = max(y_top, y_bar + span * 0.14)
        ax.set_ylim(y0, y_top)
        tick = span * 0.028
        for x0, x1, y_bar, note, ci_note in brackets:
            ax.plot(
                [x0, x0, x1, x1],
                [y_bar - tick, y_bar, y_bar, y_bar - tick],
                color="black",
                linewidth=1.45,
                solid_capstyle="butt",
                solid_joinstyle="miter",
                zorder=6,
                clip_on=False,
            )
            ax.annotate(
                note,
                xy=((x0 + x1) / 2, y_bar),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
                color="black",
                zorder=8,
                annotation_clip=False,
            )
            ax.annotate(
                ci_note,
                xy=((x0 + x1) / 2, y_bar),
                xytext=(0, -3),
                textcoords="offset points",
                ha="center",
                va="top",
                fontsize=7,
                color="black",
                zorder=8,
                annotation_clip=False,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.92, pad=0.15),
            )
        ax.set_ylabel("Gaze Abnormality score", fontsize=10)
        ax.set_title(
            model_name,
            loc="left",
            fontsize=12,
            fontweight="bold",
            color="#1A237E",
            pad=2,
        )
        ax.grid(axis="y", alpha=0.25)
        ax.set_xlim(slots[0][4] - 0.9, x_right + 0.9)

    axes[-1].set_xticks([slot[4] for slot in slots])
    axes[-1].set_xticklabels(
        [slot[2].replace(" Disruption ", " Disruption\n") for slot in slots],
        fontsize=8,
        fontweight="bold",
    )
    for ax in axes[:-1]:
        ax.tick_params(axis="x", labelbottom=False)
    fig.tight_layout()
    fig.subplots_adjust(hspace=0.08)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out_path}")
    return out_path


def _runs_with_window_scores(results_list: list[dict]) -> list[dict]:
    kept: list[dict] = []
    for results in results_list:
        has = any(
            isinstance(it.get("window_scores"), list) and it.get("window_scores")
            for it in results.get("iterations") or []
        )
        if has:
            kept.append(results)
    return kept


def _window_scores_for_role(
    results_list: list[dict], role: str
) -> tuple[list[float], int]:
    vals: list[float] = []
    n_runs = 0
    for results in results_list:
        chunk: list[float] = []
        for it in results.get("iterations") or []:
            if not _role_match(str(it.get("deviated_role") or ""), role):
                continue
            raw = it.get("window_scores")
            if not isinstance(raw, list):
                continue
            for value in raw:
                try:
                    score = float(value)
                except (TypeError, ValueError):
                    continue
                if np.isfinite(score):
                    chunk.append(score)
        if chunk:
            n_runs += 1
            vals.extend(chunk)
    return vals, n_runs


def _highest_window(results_list: list[dict], role: str) -> dict | None:
    """Held-out window with the largest Gaze Abnormality score for this role."""
    best: dict | None = None
    for results in results_list:
        window = int(results.get("window") or 10)
        stride = int(results.get("stride") or 2)
        for it in results.get("iterations") or []:
            if not _role_match(str(it.get("deviated_role") or ""), role):
                continue
            raw = it.get("window_scores")
            if not isinstance(raw, list) or not raw:
                continue
            scores = np.asarray(raw, dtype=float)
            if not np.isfinite(scores).any():
                continue
            index = int(np.nanargmax(scores))
            score = float(scores[index])
            if best is not None and score <= best["score"]:
                continue
            best = {
                "score": score,
                "window_index": index,
                "gaze_start": index * stride,
                "gaze_end": index * stride + window,
                "subject": results.get("subject"),
                "run": results.get("run"),
                "segment": it.get("deviated_segment"),
            }
    return best


def _window_layout(
    panels: tuple,
) -> tuple[list[tuple], list[tuple[float, float]]]:
    slots: list[tuple] = []
    spans: list[tuple[float, float]] = []
    pos = 0.0
    for panel_i, (key, boxes) in enumerate(panels):
        start = pos
        for role, label, color in boxes:
            slots.append((key, role, label, color, pos))
            pos += 2.05
        spans.append((start, pos - 2.05))
        if panel_i < len(panels) - 1:
            pos += 0.7
    return slots, spans


def plot_window_boxes(
    models: list[tuple[str, dict[str, list[dict]]]],
    out_path: Path,
) -> Path | None:
    """Same layout as the segment boxplot. Each point is one window score."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    prepared: list[tuple[str, dict[str, list[dict]]]] = []
    for model_name, by_side in models:
        filtered = {
            key: _runs_with_window_scores(runs) for key, runs in by_side.items()
        }
        if any(filtered.values()):
            prepared.append((model_name, filtered))
    if not prepared:
        print(
            "Skip per-window boxplot: no window_scores in contrast_results.json. "
            "Re-run train.py so each held-out segment keeps a score per window."
        )
        return None

    active = tuple(
        (key, boxes)
        for key, boxes in PANELS
        if any(
            _window_scores_for_role(by_side.get(key) or [], role)[0]
            for _model_name, by_side in prepared
            for role, _label, _color in boxes
        )
    )
    if not active:
        print("Skip per-window boxplot: window_scores were empty")
        return None

    slots, spans = _window_layout(active)
    rows: list[tuple[str, list[dict], int]] = []
    for model_name, by_side in prepared:
        drawn: list[dict] = []
        subjects: set[int] = set()
        for key, role, label, color, x in slots:
            runs = by_side.get(key) or []
            vals, n_runs = _window_scores_for_role(runs, role)
            if not vals:
                print(f"Skip {model_name} {key} {role}: no window scores")
                continue
            mu, sd, med, q1, q3 = _group_stats(vals)
            for results in runs:
                if any(
                    _role_match(str(it.get("deviated_role") or ""), role)
                    and it.get("window_scores")
                    for it in results.get("iterations") or []
                ):
                    subjects.add(int(results["subject"]))
            base_vals, _n_base = _window_scores_for_role(runs, ROLE_BASELINE)
            base_med = float(np.median(base_vals)) if base_vals else float("nan")
            drawn.append(
                {
                    "key": key,
                    "role": role,
                    "label": label,
                    "color": color,
                    "x": x,
                    "vals": vals,
                    "median": med,
                    "gain_median": _pct_from_baseline_median(med, base_med),
                    "prev_x": None,
                }
            )
            print(
                f"{model_name} {key} {label} windows "
                f"({n_runs} subject run(s)): n={len(vals)}  "
                f"mean±SD={mu:.6f}±{sd:.6f}  "
                f"median[IQR]={med:.6f}[{q1:.6f}, {q3:.6f}]"
            )
            peak = _highest_window(runs, role)
            if peak is not None:
                print(
                    f"  highest window S{peak['subject']}_R{peak['run']} "
                    f"seg={peak['segment']} index={peak['window_index']} "
                    f"gaze[{peak['gaze_start']}:{peak['gaze_end']}] "
                    f"score={peak['score']:.6f}"
                )
        if len(drawn) < 2:
            print(f"Skip {model_name}: not enough window scores to plot")
            continue
        by_key: dict[str, list[dict]] = {}
        for item in drawn:
            by_key.setdefault(item["key"], []).append(item)
        for group in by_key.values():
            for prev, item in zip(group, group[1:]):
                item["prev_x"] = prev["x"]
        rows.append((model_name, drawn, len(subjects)))

    if not rows:
        print("Skip per-window boxplot: not enough window scores")
        return None

    fig_w = max(7.2, 2.7 * len(slots))
    fig_h = 4.4 * len(rows) + 1.4
    fig, axes = plt.subplots(
        len(rows),
        1,
        figsize=(fig_w, fig_h),
        sharex=True,
        facecolor="white",
    )
    if len(rows) == 1:
        axes = [axes]
    rng = np.random.default_rng(0)
    x_right = slots[-1][4]
    max_points = 500
    for ax, (model_name, drawn, n_subjects) in zip(axes, rows):
        series = [item["vals"] for item in drawn]
        positions = [item["x"] for item in drawn]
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
        for item in drawn:
            vals = np.asarray(item["vals"], dtype=float)
            if vals.size > max_points:
                picked = rng.choice(vals.size, max_points - 1, replace=False)
                peak = int(np.nanargmax(vals))
                picked = np.unique(np.append(picked, peak))
                shown = vals[picked]
                print(
                    f"{model_name} {item['key']} {item['label']}: "
                    f"drawing {shown.size} of {vals.size} windows"
                )
            else:
                shown = vals
            x = np.full(shown.size, item["x"], dtype=float)
            if shown.size > 1:
                x = x + rng.uniform(-0.10, 0.10, shown.size)
            ax.scatter(
                x,
                shown,
                s=16 if vals.size > 300 else 36,
                c=item["color"],
                edgecolors="white",
                linewidths=0.4,
                alpha=0.75,
                zorder=4,
            )
            if item["role"] == ROLE_BASELINE or item["prev_x"] is None:
                continue
            y_ref = item["median"]
            x_edge = item["x"] - 0.55 / 2
            x_tip = item["x"] - 0.42 * (item["x"] - item["prev_x"])
            ax.plot(
                [x_tip, x_edge],
                [y_ref, y_ref],
                color="#1A237E",
                linestyle=(0, (5, 3)),
                linewidth=1.35,
                zorder=5,
                solid_capstyle="butt",
            )
            gain_median = item["gain_median"]
            if gain_median is None or not np.isfinite(gain_median):
                continue
            line = f"Median {gain_median:+.1f}%"
            print(f"{model_name} {item['key']} {item['label']}: {line}")
            ax.annotate(
                line,
                xy=(x_edge, y_ref),
                xytext=(-3, 4),
                textcoords="offset points",
                ha="right",
                va="bottom",
                fontsize=6.5,
                linespacing=0.95,
                fontweight="bold",
                color="#1A237E",
                zorder=6,
                annotation_clip=False,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.92, pad=0.3),
            )
        for span_i in range(len(spans) - 1):
            split_at = (spans[span_i][1] + spans[span_i + 1][0]) / 2
            ax.axvline(
                split_at,
                color="#9AA0A6",
                linewidth=1.1,
                linestyle=(0, (4, 3)),
                zorder=1,
            )
        ax.set_ylabel("Gaze Abnormality score", fontsize=10)
        ax.set_title(
            f"{model_name}    per window    subjects = {n_subjects}",
            loc="left",
            fontsize=12,
            fontweight="bold",
            color="#1A237E",
            pad=2,
        )
        ax.grid(axis="y", alpha=0.25)
        ax.set_xlim(slots[0][4] - 0.9, x_right + 0.9)

    axes[-1].set_xticks([slot[4] for slot in slots])
    axes[-1].set_xticklabels(
        [slot[2].replace(" Disruption ", " Disruption\n") for slot in slots],
        fontsize=8,
        fontweight="bold",
    )
    for ax in axes[:-1]:
        ax.tick_params(axis="x", labelbottom=False)
    fig.tight_layout()
    fig.subplots_adjust(hspace=0.08)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out_path}")
    return out_path


def _model_dirs(root: Path) -> list[Path]:
    """Folders that contain per-subject contrast results."""
    if not root.is_dir():
        return []
    found: list[Path] = []
    for path in sorted(root.iterdir()):
        if path.is_dir() and any(path.glob("S*_R*/contrast_results.json")):
            found.append(path)
    return found


def _model_label(by_side: dict[str, list[dict]], fallback: str) -> str:
    for runs in by_side.values():
        for results in runs:
            name = str(results.get("model") or "").strip()
            if name:
                return name
    return fallback


def _ordered_model_rows(
    rows: list[tuple[str, dict[str, list[dict]]]],
) -> list[tuple[str, dict[str, list[dict]]]]:
    rank = {name: i for i, name in enumerate(MODEL_ORDER)}
    return sorted(rows, key=lambda item: (rank.get(item[0], len(rank)), item[0].lower()))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Plot every model on one boxplot, Anomaly Transformer on top, "
            "then the gain lines"
        )
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Contrast output folder (default: output/contrast)",
    )
    args = parser.parse_args()
    root = Path(args.root) if args.root is not None else CONTRAST_DIR
    keys = tuple(key for key, _boxes in PANELS)
    model_dirs = _model_dirs(root)
    rows: list[tuple[str, dict[str, list[dict]]]] = []
    if not model_dirs:
        by_side = {key: load_comparison(key, root) for key in keys}
        rows.append((_model_label(by_side, "Anomaly Transformer"), by_side))
    else:
        for model_dir in model_dirs:
            by_side = {
                key: load_comparison(key, model_dir=model_dir) for key in keys
            }
            if not any(by_side.values()):
                print(f"Skip {model_dir.name}: no contrast_results.json")
                continue
            label = _model_label(by_side, model_dir.name)
            print(f"\n##### {label} #####")
            for key, results in by_side.items():
                print(f"{key}: {len(results)} subject run(s)")
            rows.append((label, by_side))
    ordered = _ordered_model_rows(rows)
    plot_both(ordered, root / "contrast_boxplot.png", root)
    plot_window_boxes(ordered, root / "contrast_window_boxplot.png")
    gain_by_side = {side: load_gain_side(side, root) for side in GAIN_INPUTS}
    plot_gain(gain_by_side, root / "contrast_gain.png")


if __name__ == "__main__":
    main()
