from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from preprocess import OUTPUT_DIR

COMMANDS = (
    "descriptive",
    "validation",
    "plot",
    "line",
    "contour",
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Visualise gaze abnormality results. "
            "Run one command or omit the command to run all."
        )
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=COMMANDS,
        default=None,
        help="Step to run (default: all)",
    )
    parser.add_argument("--subject", type=int, default=None)
    parser.add_argument("--run", type=int, default=None)
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output folder for descriptive / line / contour",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Contrast output folder for validation / plot (default: output/contrast)",
    )
    parser.add_argument("--n-boot", type=int, default=5000)
    parser.add_argument("--n-perm", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument(
        "--highlight-above",
        type=float,
        default=None,
        help="For contour: overlay gaze windows whose Gaze Abnormality score exceeds this value",
    )
    return parser


def _run_descriptive(args: argparse.Namespace) -> None:
    from utils import descriptive as mod

    out = args.out if args.out is not None else OUTPUT_DIR / "descriptive"
    if args.subject is not None and args.run is not None:
        pairs = [(int(args.subject), int(args.run))]
    elif args.subject is not None or args.run is not None:
        from preprocess import resolve_subject_run

        pairs = [resolve_subject_run(args.subject, args.run)]
    else:
        from preprocess import list_available_subject_runs

        pairs = list_available_subject_runs()
        if not pairs:
            raise FileNotFoundError(
                "No subject/run with both vehicle and eye-tracking files."
            )

    metrics = mod.collect_metrics(pairs)
    summary = mod.summarise(metrics)
    out.mkdir(parents=True, exist_ok=True)
    metrics_path = out / "metrics.csv"
    summary_path = out / "summary.csv"
    metrics.to_csv(metrics_path, index=False)
    summary.to_csv(summary_path, index=False)
    print(f"Saved {metrics_path}")
    print(f"Saved {summary_path}")
    mod._print_summary(summary)
    mod.plot_metrics(metrics, summary, out / "metrics.png")


def _run_validation(args: argparse.Namespace) -> None:
    from utils import validation as mod

    mod.run(
        n_boot=args.n_boot,
        n_perm=args.n_perm,
        seed=args.seed,
        root=args.root,
    )


def _run_plot(args: argparse.Namespace) -> None:
    from utils import plot as mod

    root = Path(args.root) if args.root is not None else mod.CONTRAST_DIR
    keys = tuple(key for key, _boxes in mod.PANELS)
    model_dirs = mod._model_dirs(root)
    rows: list[tuple[str, dict[str, list[dict]]]] = []
    if not model_dirs:
        by_side = {key: mod.load_comparison(key, root) for key in keys}
        rows.append((mod._model_label(by_side, "Anomaly Transformer"), by_side))
    else:
        for model_dir in model_dirs:
            by_side = {
                key: mod.load_comparison(key, model_dir=model_dir) for key in keys
            }
            if not any(by_side.values()):
                print(f"Skip {model_dir.name}: no contrast_results.json")
                continue
            label = mod._model_label(by_side, model_dir.name)
            print(f"\n##### {label} #####")
            for key, results in by_side.items():
                print(f"{key}: {len(results)} subject run(s)")
            rows.append((label, by_side))
    ordered = mod._ordered_model_rows(rows)
    mod.plot_both(ordered, root / "contrast_boxplot.png", root)
    mod.plot_window_boxes(ordered, root / "contrast_window_boxplot.png")
    gain_by_side = {side: mod.load_gain_side(side, root) for side in mod.GAIN_INPUTS}
    mod.plot_gain(gain_by_side, root / "contrast_gain.png")


def _run_line(args: argparse.Namespace) -> None:
    import numpy as np

    from utils import line as mod

    out = args.out if args.out is not None else OUTPUT_DIR / "lines"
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

    grouped = mod.collect_lines(pairs)
    jaywalk, _cuts, distances = mod._gather_jaywalk(pairs)
    means = mod.jaywalk_means(jaywalk)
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
    mod.plot_lines(grouped, out / "line.png", jaywalk=means)
    mod.plot_individual(grouped, out / "individual.png")
    mod.plot_jaywalk(jaywalk, out / "jaywalk.png")
    mod.plot_jaywalk_distance(distances, out / "jaywalk_distance.png")


def _run_contour(args: argparse.Namespace) -> None:
    from utils import contour as mod
    from utils.line import collect_jaywalk, jaywalk_means

    out = args.out if args.out is not None else OUTPUT_DIR / "contours"
    if args.subject is not None and args.run is not None:
        pairs = [(int(args.subject), int(args.run))]
    elif args.subject is not None or args.run is not None:
        from preprocess import resolve_subject_run

        pairs = [resolve_subject_run(args.subject, args.run)]
    else:
        from preprocess import list_available_subject_runs

        pairs = list_available_subject_runs()
        if not pairs:
            raise FileNotFoundError(
                "No subject/run with both vehicle and eye-tracking files."
            )

    xs, ys, used = mod.collect_event_gaze(pairs)
    print(f"Recordings={len(pairs)}")

    highlights: dict[str, tuple] = {}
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
        highlights = mod.collect_high_gaze(
            pairs, float(args.highlight_above), jaywalk
        )
        highlight_label = f"Gaze Abnormality score > {args.highlight_above:g} after jaywalk"

    for et, title, _fname in mod.CATEGORIES:
        n_high = 0 if et not in highlights else int(highlights[et][0].size)
        print(
            f"  {title}: subjects={len(used[et])}  samples={int(xs[et].size)}  "
            f"highlighted={n_high}"
        )
    if args.highlight_above is None:
        output_png = out / "contour.png"
    else:
        output_png = out / f"contour_{args.highlight_above:g}.png"
    mod.plot_contour_board(
        xs,
        ys,
        used,
        output_png,
        highlights=highlights,
        highlight_label=highlight_label,
    )


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    runners = {
        "descriptive": _run_descriptive,
        "validation": _run_validation,
        "plot": _run_plot,
        "line": _run_line,
        "contour": _run_contour,
    }
    commands = COMMANDS if args.command is None else (args.command,)
    for command in commands:
        print(f"\n=== {command} ===")
        runners[command](args)


if __name__ == "__main__":
    main()
