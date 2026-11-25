from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from preprocess import OUTPUT_DIR

CONTRAST_DIR = OUTPUT_DIR / "contrast"
ROLE_BASELINE = "baseline"

# Same order as MODEL_SPECS / the three cases in train.py.
MODELS = (
    ("anomaly_transformer", "Anomaly Transformer"),
    ("ncad", "NCAD"),
    ("dif", "DIF"),
)
CASES = (
    ("left", "Case 1: left-side exogenous disruption"),
    ("right", "Case 2: right-side exogenous disruption"),
    ("left_right", "Case 3: left- and right-side exogenous disruptions"),
)
CASE_KEYS = tuple(key for key, _label in CASES)


def _case_from_dirname(name: str) -> str | None:
    """Match the longest case suffix so left_right is not read as right."""
    for key in ("left_right", "left", "right"):
        if name.endswith("_" + key):
            return key
    return None


def _load_results(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def win_score(baseline: np.ndarray, disruption: np.ndarray) -> float:
    """Proportion of baseline scores beaten by the disruption score(s)."""
    greater = disruption[:, None] > baseline[None, :]
    equal = disruption[:, None] == baseline[None, :]
    return float(np.mean(greater.astype(float) + 0.5 * equal.astype(float)))


def null_support(n_base: int, n_mat: int) -> np.ndarray:
    """Equally likely values of W when all scores are exchangeable.

    One disruption among n_base baselines is uniform on k/n_base.
    Several disruptions use every way of placing them among the combined
    ranks, so repeated values keep their probability.
    """
    if n_base < 1 or n_mat < 1:
        raise ValueError(f"Need at least one baseline and one disruption, got {n_base}, {n_mat}.")
    total = n_base + n_mat
    denom = float(n_base * n_mat)
    values = []
    for ranks in combinations(range(total), n_mat):
        beaten = 0
        for i, rank in enumerate(ranks):
            beaten += rank - i
        values.append(beaten / denom)
    return np.asarray(values, dtype=float)


def load_participants(model_slug: str, case: str, root: Path | None = None) -> list[dict]:
    """One record per subject run that has baseline and disruption scores."""
    base = Path(root) if root is not None else CONTRAST_DIR
    model_dir = base / model_slug
    if not model_dir.is_dir():
        return []

    participants: list[dict] = []
    for path in sorted(model_dir.glob("S*_R*/contrast_results.json")):
        if _case_from_dirname(path.parent.name) != case:
            continue
        try:
            results = _load_results(path)
        except OSError as exc:
            print(f"Skip {path}: {exc}")
            continue
        recorded = str(results.get("side", results.get("vru_side", case))).strip().lower()
        if recorded != case:
            continue

        baseline: list[float] = []
        disruption: list[float] = []
        for it in results.get("iterations") or []:
            role = str(it.get("deviated_role") or "")
            try:
                score = float(it.get("score"))
            except (TypeError, ValueError):
                continue
            if not np.isfinite(score):
                continue
            if role == ROLE_BASELINE:
                baseline.append(score)
            elif role:
                disruption.append(score)
        if not baseline or not disruption:
            continue

        base_arr = np.asarray(baseline, dtype=float)
        mat_arr = np.asarray(disruption, dtype=float)
        participants.append(
            {
                "subject": int(results["subject"]),
                "run": int(results["run"]),
                "n_baseline": int(base_arr.size),
                "n_disruption": int(mat_arr.size),
                "Wp": win_score(base_arr, mat_arr),
            }
        )

    participants.sort(key=lambda item: (item["subject"], item["run"]))
    return participants


def bootstrap_ci_mean(values, n_boot: int = 5000, ci: float = 95, seed: int = 123):
    """Bootstrap CI for the mean. Same procedure as the notebook."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n == 0:
        nan = float("nan")
        return nan, nan, nan
    draws = rng.choice(values, size=(n_boot, n), replace=True)
    boot_means = draws.mean(axis=1)
    alpha = (100 - ci) / 2
    lower = float(np.percentile(boot_means, alpha))
    upper = float(np.percentile(boot_means, 100 - alpha))
    return float(np.mean(values)), lower, upper


def theta_pvalue(participants: list[dict], theta_hat: float, n_perm: int = 100_000, seed: int = 123) -> float:
    """
    One-sided randomization test.

        H0: theta = 0.5
        H1: theta > 0.5

    Each participant's W is redrawn from the exchangeability null of that
    participant's baseline and disruption counts.
    """
    if not participants or not np.isfinite(theta_hat):
        return float("nan")

    rng = np.random.default_rng(seed)
    n = len(participants)
    supports = [
        null_support(int(item["n_baseline"]), int(item["n_disruption"]))
        for item in participants
    ]
    same = all(supp.shape == supports[0].shape and np.array_equal(supp, supports[0]) for supp in supports)
    if same:
        null_theta = rng.choice(supports[0], size=(n_perm, n), replace=True).mean(axis=1)
    else:
        columns = [rng.choice(supp, size=n_perm, replace=True) for supp in supports]
        null_theta = np.mean(np.column_stack(columns), axis=1)

    return float((1 + np.sum(null_theta >= theta_hat)) / (n_perm + 1))


def evaluate_case(
    model_slug: str,
    case: str,
    *,
    n_boot: int = 5000,
    n_perm: int = 100_000,
    seed: int = 123,
    root: Path | None = None,
) -> dict:
    participants = load_participants(model_slug, case, root)
    wp = np.asarray([item["Wp"] for item in participants], dtype=float)
    theta_hat, ci_low, ci_high = bootstrap_ci_mean(wp, n_boot=n_boot, seed=seed)
    p_value = theta_pvalue(participants, theta_hat, n_perm=n_perm, seed=seed)
    return {
        "participants": participants,
        "theta_hat": theta_hat,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value": p_value,
    }


def _sig_label(p_value: float) -> str:
    """** below 0.01, * below 0.05, otherwise NS."""
    if not np.isfinite(p_value):
        return ""
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return "NS"


def _model_heading(model_name: str, result: dict) -> str:
    """Model (n=...): * / ** / NS from that panel's permutation test."""
    n = len(result["participants"])
    if n == 0:
        return model_name
    mark = _sig_label(result["p_value"])
    if not mark:
        return f"{model_name} (n={n})"
    return f"{model_name} (n={n}): {mark}"


def _fmt_p(p_value: float) -> str:
    if not np.isfinite(p_value):
        return "nan"
    if p_value < 1e-4:
        return f"{p_value:.2e}"
    return f"{p_value:.5f}"


def _panel_stats(result: dict) -> str:
    if not result["participants"]:
        return "No contrast results"
    return (
        f"theta_hat = {result['theta_hat']:.3f}; "
        f"95% bootstrap CI = [{result['ci_low']:.3f}, {result['ci_high']:.3f}]; "
        f"p = {_fmt_p(result['p_value'])}"
    )


# Spacing inside one ranking panel. Each disruption case is its own axes.
_POINT_STEP = 1.5
_ESTIMATE_OFFSET = 1.15
_LEFT_PAD = 2.6
_RIGHT_PAD = 2.4

# One gain panel per case. Left and right are separate bar series.
_GAIN_PANELS = (
    (("left", "Left", "#B1164F", r"$\mathrm{L}$"),),
    (("right", "Right", "#E64A19", r"$\mathrm{R}$"),),
    (
        ("both_left", "Left", "#B1164F", r"$\mathrm{L}$"),
        ("both_right", "Right", "#E64A19", r"$\mathrm{R}$"),
    ),
)
_GAIN_CAPTIONS = (
    "Gain of Left-side exogenous disruption",
    "Gain of Right-side exogenous disruption",
    "Gain of Left-side exogenous disruption + Right",
)


def _case_tick_label(label: str) -> str:
    prefix = "Exogenous disruption "
    if label.lower().startswith(prefix.lower()):
        rest = label[len(prefix):]
        rest = " ".join(part[:1].upper() + part[1:] for part in rest.split(" "))
        body = f"Exogenous Disruption {rest}"
    else:
        body = label
    return f"Ranking of {body}"


def _case_width(n: int) -> float:
    count = max(int(n), 1)
    return _LEFT_PAD + _ESTIMATE_OFFSET + _POINT_STEP * (count - 1) + _RIGHT_PAD


def _origins(counts: list[int], gap: float) -> tuple[list[float], float]:
    origins: list[float] = []
    pos = 0.0
    for index, count in enumerate(counts):
        origins.append(pos)
        pos += _case_width(count)
        if index < len(counts) - 1:
            pos += gap
    return origins, pos


def _draw_case(ax, result: dict, origin: float, slot_n: int) -> None:
    """Subject points and the mean estimate for one case, placed at origin."""
    slot = _case_width(slot_n)
    participants = result["participants"]
    estimate_x = origin + _LEFT_PAD
    x0 = estimate_x + _ESTIMATE_OFFSET
    if not participants:
        ax.text(
            origin + slot / 2.0,
            0.78,
            "No contrast results",
            ha="center",
            va="center",
            fontsize=28,
            color="#444444",
            zorder=5,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "none"},
        )
        return

    wp = np.asarray([item["Wp"] for item in participants], dtype=float)
    x_pos = x0 + np.arange(len(participants)) * _POINT_STEP
    ax.scatter(
        x_pos,
        wp,
        s=36,
        color="tab:blue",
        edgecolors="white",
        linewidths=0.45,
        alpha=0.9,
        zorder=3,
    )
    theta_hat = result["theta_hat"]
    ci_low = result["ci_low"]
    ci_high = result["ci_high"]
    if np.isfinite(theta_hat) and np.isfinite(ci_low) and np.isfinite(ci_high):
        ax.errorbar(
            estimate_x,
            theta_hat,
            yerr=[
                [max(theta_hat - ci_low, 0.0)],
                [max(ci_high - theta_hat, 0.0)],
            ],
            fmt="o",
            color="tab:red",
            ecolor="tab:red",
            markersize=8,
            capsize=5,
            capthick=1.8,
            linewidth=1.8,
            zorder=4,
        )


def _style_ranking(ax, xlim: tuple[float, float], *, ylabel: bool) -> None:
    ax.set_ylim(-0.05, 1.05)
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlim(*xlim)
    ax.set_xticks([])
    ax.axhline(0.5, linestyle="--", linewidth=1.5, color="black", zorder=1)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#444444")
        spine.set_linewidth(2.0)
        spine.set_zorder(10)
    ax.set_frame_on(True)
    if ylabel:
        ax.set_ylabel(
            "P (D > B)",
            fontsize=28,
        )
    ax.tick_params(axis="y", labelleft=True, labelsize=24)


def _case_caption(ax, x: float, text: str) -> None:
    ax.text(
        x,
        -0.12,
        text,
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="top",
        fontsize=28,
        fontweight="bold",
        clip_on=False,
    )


def _gain_models(root: Path | None) -> tuple[list[str], dict]:
    import plot as contrast_plot

    _models, gains = contrast_plot.collect_gains(root)
    names = [name for name in gains if name in {label for _slug, label in MODELS}]
    ordered = [label for _slug, label in MODELS if label in names]
    return ordered, gains


def _draw_gain(ax, models: list[str], gains: dict, series, ylim, caption: str, *, ylabel: bool) -> None:
    from matplotlib.patches import Patch

    x = np.arange(len(models), dtype=float)
    n_series = len(series)
    width = 0.36 if n_series > 1 else 0.55
    offsets = (np.arange(n_series) - (n_series - 1) / 2.0) * (width + 0.08)
    legend_handles = []
    for (side, label, color, _marker), dx in zip(series, offsets):
        medians = []
        for model in models:
            vals = np.asarray(gains.get(model, {}).get(side) or [], dtype=float)
            medians.append(float(np.median(vals)) if vals.size else np.nan)
        ax.bar(
            x + dx,
            medians,
            width=width,
            color=color,
            zorder=3,
        )
        legend_handles.append(Patch(facecolor=color, label=label))
        for xi, med in zip(x + dx, medians):
            if not np.isfinite(med):
                continue
            if med >= 0:
                va, shift = "bottom", (0, 6)
            else:
                va, shift = "top", (0, -6)
            ax.annotate(
                f"{med:+.1f}%",
                xy=(float(xi), med),
                xytext=shift,
                textcoords="offset points",
                ha="center",
                va=va,
                fontsize=22,
                color=color,
                fontweight="bold",
                zorder=6,
            )
    ax.axhline(0, color="#1565C0", linewidth=1.6, zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels([name.replace(" ", "\n") for name in models], fontsize=26)
    ax.tick_params(axis="y", labelsize=24)
    ax.set_xlim(-0.7, max(len(models) - 0.3, 0.7))
    ax.set_ylim(*ylim)
    ax.set_xlabel(caption, fontsize=26, fontweight="bold", labelpad=14)
    if ylabel:
        ax.set_ylabel("Gain from baseline (% Gaze Abnormality score)", fontsize=26)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color("#444444")
        spine.set_linewidth(2.0)
    ax.legend(
        handles=legend_handles,
        frameon=True,
        fontsize=22,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=n_series,
        labelspacing=0.3,
        handletextpad=0.5,
        borderpad=0.4,
        columnspacing=1.0,
    )


def plot_grid(panels: list[dict], out_path: Path, root: Path | None = None) -> None:
    """Left, right, and left + right are separate panels, with a matching gain row."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    n_models = len(MODELS)
    n_cases = len(CASES)
    counts = [
        max(len(panels[row * n_cases + col]["participants"]) for row in range(n_models))
        for col in range(n_cases)
    ]
    origins_by_col: list[list[float]] = []
    xlims: list[tuple[float, float]] = []
    spans: list[float] = []
    for count in counts:
        origins, end = _origins([count], 0.0)
        origins_by_col.append(origins)
        xlims.append((-0.4, end + 0.4))
        spans.append(max(end, 1.0))
    fig_w = max(24.0, sum(spans) / 5.2)
    fig_h = 7.0 * n_models + 9.0
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white")
    # Case headers, ranking plots, ranking-of labels + legend, then the gain row.
    outer = fig.add_gridspec(
        4,
        1,
        height_ratios=[0.38, 3.2, 0.48, 1.85],
        hspace=0.08,
        left=0.08,
        right=0.985,
        top=0.97,
        bottom=0.08,
    )
    case_headers = outer[0].subgridspec(1, n_cases, width_ratios=spans, wspace=0.10)
    top = outer[1].subgridspec(n_models, n_cases, width_ratios=spans, wspace=0.10, hspace=0.58)
    mid = outer[2].subgridspec(2, n_cases, height_ratios=[0.7, 1.6], width_ratios=spans, hspace=0.06, wspace=0.10)
    bottom = outer[3].subgridspec(1, n_cases, width_ratios=spans, wspace=0.10)

    for col in range(n_cases):
        header_ax = fig.add_subplot(case_headers[0, col])
        header_ax.set_axis_off()
        header_ax.patch.set_visible(False)
        header_ax.text(
            0.5,
            0.78,
            f"Case {col + 1}",
            transform=header_ax.transAxes,
            ha="center",
            va="top",
            fontsize=32,
            fontweight="bold",
            color="black",
            clip_on=False,
        )

    rank_axes: list[list] = []
    for row, (_slug, model_name) in enumerate(MODELS):
        row_axes = []
        for col in range(n_cases):
            share = rank_axes[0][0] if rank_axes else (row_axes[0] if row_axes else None)
            ax = fig.add_subplot(top[row, col], sharey=share)
            row_axes.append(ax)
            _style_ranking(ax, xlims[col], ylabel=(col == 0))
            result = panels[row * n_cases + col]
            # Model name, then one-line stats under it (both above the axes).
            ax.set_title("")
            ax.text(
                0.0,
                1.18,
                _model_heading(model_name, result),
                transform=ax.transAxes,
                fontsize=34,
                fontweight="bold",
                color="#1A237E",
                va="bottom",
                ha="left",
                clip_on=False,
            )
            ax.text(
                0.0,
                1.16,
                _panel_stats(result),
                transform=ax.transAxes,
                fontsize=23,
                fontweight="normal",
                va="top",
                ha="left",
                color="#222222",
                clip_on=False,
            )
            origin = origins_by_col[col][0]
            _draw_case(ax, result, origin, counts[col])
        rank_axes.append(row_axes)

    # Case labels live in their own row so they do not cover ranking borders.
    for col in range(n_cases):
        label_ax = fig.add_subplot(mid[0, col])
        label_ax.set_axis_off()
        label_ax.patch.set_visible(False)
        label_ax.text(
            0.5,
            0.95,
            _case_tick_label(CASES[col][1]),
            transform=label_ax.transAxes,
            ha="center",
            va="top",
            fontsize=28,
            fontweight="bold",
            clip_on=False,
        )

    for row_axes in rank_axes:
        for ax in row_axes:
            ax.tick_params(axis="y", labelleft=True)

    gain_models, gains = _gain_models(root)
    gain_axes = []
    for col in range(n_cases):
        share = gain_axes[0] if gain_axes else None
        gain_axes.append(fig.add_subplot(bottom[0, col], sharey=share))
    if gain_models:
        medians = [
            float(np.median(vals))
            for model in gain_models
            for series in _GAIN_PANELS
            for side, *_rest in series
            if (vals := np.asarray(gains.get(model, {}).get(side) or [], dtype=float)).size
        ]
        if medians:
            ylim = (min(-12.0, min(medians) - 14.0), max(20.0, max(medians) + 28.0))
        else:
            ylim = (-12.0, 20.0)
        for col, (ax, series, caption) in enumerate(zip(gain_axes, _GAIN_PANELS, _GAIN_CAPTIONS)):
            _draw_gain(
                ax,
                gain_models,
                gains,
                series,
                ylim,
                caption,
                ylabel=(col == 0),
            )
            ax.tick_params(axis="y", labelleft=True)
    else:
        for ax in gain_axes:
            ax.set_xticks([])
            ax.text(
                0.5,
                0.5,
                "No gain results",
                ha="center",
                va="center",
                fontsize=26,
                transform=ax.transAxes,
            )

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="tab:blue",
            markeredgecolor="white",
            markeredgewidth=0.45,
            markersize=14,
            alpha=0.9,
            label="Subject-level estimations",
        ),
        Line2D(
            [0],
            [0],
            color="black",
            linestyle="--",
            linewidth=2.4,
            label="Null value " + r"($H_0$: $\theta = 0.5$)",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="tab:red",
            markerfacecolor="tab:red",
            markersize=14,
            linewidth=2.4,
            label="Mean " + r"$\hat{\theta}$" + " ± 95% CI",
        ),
    ]
    legend_ax = fig.add_subplot(mid[1, :])
    legend_ax.set_axis_off()
    legend_ax.patch.set_visible(False)
    legend_ax.legend(
        handles=legend_handles,
        frameon=False,
        loc="upper center",
        ncol=3,
        fontsize=26,
        labelspacing=0.4,
        borderpad=0.2,
        borderaxespad=0.6,
        handletextpad=0.6,
        columnspacing=2.2,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _json_ready(panels: list[dict]) -> dict:
    packed = []
    index = 0
    for _slug, model_name in MODELS:
        for case, case_label in CASES:
            result = panels[index]
            index += 1
            packed.append(
                {
                    "model": model_name,
                    "case": case,
                    "case_label": case_label,
                    "n": len(result["participants"]),
                    "theta_hat": result["theta_hat"],
                    "ci_low": result["ci_low"],
                    "ci_high": result["ci_high"],
                    "p_value": result["p_value"],
                    "participants": result["participants"],
                }
            )
    return {"panels": packed}


def run(
    *,
    n_boot: int = 5000,
    n_perm: int = 100_000,
    seed: int = 123,
    root: Path | None = None,
    out_dir: Path | None = None,
) -> dict:
    base = Path(root) if root is not None else CONTRAST_DIR
    dest = Path(out_dir) if out_dir is not None else base
    panels: list[dict] = []
    for slug, model_name in MODELS:
        for case, case_label in CASES:
            print(f"\n===== {model_name} | {case_label} =====")
            result = evaluate_case(
                slug,
                case,
                n_boot=n_boot,
                n_perm=n_perm,
                seed=seed,
                root=base,
            )
            n = len(result["participants"])
            if n == 0:
                print("No contrast results")
            else:
                print(f"n = {n}")
                print(f"theta_hat = {result['theta_hat']:.3f}")
                print(
                    f"95% bootstrap CI = [{result['ci_low']:.3f}, {result['ci_high']:.3f}]"
                )
                print(f"p = {_fmt_p(result['p_value'])}")
            panels.append(result)

    summary = _json_ready(panels)
    summary["n_boot"] = n_boot
    summary["n_perm"] = n_perm
    summary["seed"] = seed

    dest.mkdir(parents=True, exist_ok=True)
    fig_path = dest / "ranking_permutation.png"
    json_path = dest / "ranking_permutation.json"
    plot_grid(panels, fig_path, root=base)
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved {fig_path}")
    print(f"Saved {json_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Ranking-based permutation test for each contrast model and case "
            "(left, right, left_right)."
        )
    )
    parser.add_argument("--n-boot", type=int, default=5000)
    parser.add_argument("--n-perm", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Contrast output folder (default: output/contrast)",
    )
    args = parser.parse_args()
    run(n_boot=args.n_boot, n_perm=args.n_perm, seed=args.seed, root=args.root)


if __name__ == "__main__":
    main()
