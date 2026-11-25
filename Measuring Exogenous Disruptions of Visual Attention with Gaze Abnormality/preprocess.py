from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_ROOT = Path("data")
AGGREGATED_CSV = DATA_ROOT / "gaze.csv"
OUTPUT_DIR = Path("output")

GAZE_X_COL = "Gaze point X [MCS px]"
GAZE_Y_COL = "Gaze point Y [MCS px]"
EYE_TYPE_COL = "Eye movement type"
EYE_INDEX_COL = "Eye movement type index"
GAZE_DURATION_COL = "Gaze event duration [ms]"

EVENT_UNKNOWN = "EVENT_UNKNOWN"
EVENT_NON_MAT_LEFT = "EVENT_NON_MAT_LEFT_VRU"
EVENT_MAT_LEFT = "EVENT_MAT_LEFT_VRU"
EVENT_NON_MAT_RIGHT = "EVENT_NON_MAT_RIGHT_VRU"
EVENT_MAT_RIGHT = "EVENT_MAT_RIGHT_VRU"
DISRUPTION_SIDES = {
    "left": (EVENT_NON_MAT_LEFT, EVENT_MAT_LEFT),
    "right": (EVENT_NON_MAT_RIGHT, EVENT_MAT_RIGHT),
}
VRU_SIDES = DISRUPTION_SIDES  # legacy alias
KEEP_EVENT_TYPES = (EVENT_UNKNOWN, EVENT_NON_MAT_LEFT, EVENT_MAT_LEFT)
ALL_EVENT_TYPES = (
    EVENT_UNKNOWN,
    EVENT_NON_MAT_LEFT,
    EVENT_MAT_LEFT,
    EVENT_NON_MAT_RIGHT,
    EVENT_MAT_RIGHT,
)

_CACHE: pd.DataFrame | None = None


def subject_output_dir(
    subject: int,
    run: int,
    root: str | Path | None = None,
    vru_side: str | None = None,
) -> Path:
    """Per-subject folder for ga_results / ga_boxplot / ga_distance / ga_heatmap."""
    base = Path(root) if root is not None else OUTPUT_DIR
    name = f"S{int(subject)}_R{int(run)}"
    if vru_side:
        name = f"{name}_{str(vru_side).strip().lower()}"
    return base / name


def all_subjects_output_dir(
    root: str | Path | None = None,
    vru_side: str | None = None,
) -> Path:
    """Folder for combined GA figures across every processed subject."""
    base = Path(root) if root is not None else OUTPUT_DIR
    if vru_side:
        return base / f"all_subjects_{str(vru_side).strip().lower()}"
    return base / "all_subjects"


def keep_event_types(vru_side: str = "left") -> tuple[str, ...]:
    """EVENT_UNKNOWN plus the NON_MAT / MAT disruption pair for left or right."""
    key = str(vru_side).strip().lower()
    if key not in DISRUPTION_SIDES:
        raise ValueError(f"side must be one of {tuple(DISRUPTION_SIDES)}, got {vru_side!r}.")
    non_mat, mat = DISRUPTION_SIDES[key]
    return (EVENT_UNKNOWN, non_mat, mat)


def load_aggregated(path: str | Path | None = None, *, refresh: bool = False) -> pd.DataFrame:
    """Read the single aggregate CSV (cached after the first load)."""
    global _CACHE
    csv_path = Path(path) if path is not None else AGGREGATED_CSV
    if (
        not refresh
        and _CACHE is not None
        and path is None
    ):
        return _CACHE
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Missing aggregated dataset at {csv_path}. "
            "Expected data/gaze.csv."
        )
    df = pd.read_csv(csv_path)
    required = {"sub", "run", "eventType", "roadID_major", "roadID_minor", GAZE_X_COL, GAZE_Y_COL}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{csv_path} missing columns {missing}")
    df["sub"] = df["sub"].astype(int)
    df["run"] = df["run"].astype(int)
    df["roadID_major"] = df["roadID_major"].astype(int)
    df["roadID_minor"] = df["roadID_minor"].astype(int)
    if path is None:
        _CACHE = df
    return df


def list_available_subject_runs(
    subject: int | None = None,
    run: int | None = None,
    **_ignored,
) -> list[tuple[int, int]]:
    """(sub, run) pairs present in the aggregate CSV."""
    df = load_aggregated()
    pairs = (
        df[["sub", "run"]]
        .drop_duplicates()
        .sort_values(["sub", "run"])
        .itertuples(index=False, name=None)
    )
    out = [(int(sub), int(run_)) for sub, run_ in pairs]
    if subject is not None:
        out = [p for p in out if p[0] == int(subject)]
    if run is not None:
        out = [p for p in out if p[1] == int(run)]
    return out


def resolve_subject_run(
    subject: int | None = None,
    run: int | None = None,
    **_ignored,
) -> tuple[int, int]:
    """Resolve a single (sub, run). If both are given, return them."""
    if subject is not None and run is not None:
        return int(subject), int(run)
    available = list_available_subject_runs(subject, run)
    if not available:
        raise FileNotFoundError(
            "No subject/run in the aggregate CSV"
            + (f", sub={subject}" if subject is not None else "")
            + (f", run={run}" if run is not None else "")
        )
    return available[0]


def _filter_events(
    df: pd.DataFrame,
    *,
    vru_side: str = "left",
    event_types: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    kept = tuple(event_types) if event_types is not None else keep_event_types(vru_side)
    return df[df["eventType"].isin(kept)].copy()


def load_labelled_gaze(
    subject: int,
    run: int,
    *,
    vru_side: str | None = None,
    event_types: tuple[str, ...] | None = None,
    path: str | Path | None = None,
) -> pd.DataFrame:
    """Gaze rows for one drive, optionally restricted to a disruption side or event set.

    When neither filter is given, both disruption sides are kept (with baseline).
    """
    df = load_aggregated(path)
    part = df[(df["sub"] == int(subject)) & (df["run"] == int(run))].copy()
    if part.empty:
        return part
    if event_types is not None:
        part = _filter_events(part, event_types=event_types)
    elif vru_side is not None:
        part = _filter_events(part, vru_side=vru_side)
    return part.reset_index(drop=True)


def load_events(
    subject: int = 11,
    run: int = 1,
    *,
    vru_side: str = "left",
    event_types: tuple[str, ...] | None = None,
    path: str | Path | None = None,
    **_ignored,
) -> pd.DataFrame:
    """Unique event labels for one subject/run from the aggregate CSV."""
    labelled = load_labelled_gaze(
        subject,
        run,
        vru_side=vru_side if event_types is None else None,
        event_types=event_types,
        path=path,
    )
    if labelled.empty:
        return labelled
    cols = [
        c
        for c in ("sub", "run", "roadID_major", "roadID_minor", "eventType", "action")
        if c in labelled.columns
    ]
    events = labelled[cols].drop_duplicates(
        subset=["roadID_major", "roadID_minor", "eventType"],
        keep="first",
    )
    return events.reset_index(drop=True)


def jaywalk_values(
    subject: int,
    run: int,
    side: str,
    *,
    path: str | Path | None = None,
) -> tuple[float | None, float | None]:
    """(seconds, metres) for the disruption jaywalk on one side, if present."""
    key = str(side).strip().lower()
    if key not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")
    part = load_labelled_gaze(subject, run, path=path)
    if part.empty:
        return None, None
    s_col = f"jaywalk_{key}_s"
    m_col = f"jaywalk_{key}_m"
    if s_col not in part.columns or m_col not in part.columns:
        return None, None
    seconds = part[s_col].dropna()
    metres = part[m_col].dropna()
    if seconds.empty or metres.empty:
        return None, None
    s_val = float(seconds.iloc[0])
    m_val = float(metres.iloc[0])
    if not (np.isfinite(s_val) and np.isfinite(m_val)):
        return None, None
    return s_val, m_val


def split_by_road_event(df: pd.DataFrame) -> list[pd.DataFrame]:
    """
    One segment per unique (roadID_major, roadID_minor), in first-appearance order.
    Boundaries come from section/tile changes, not a fixed row/time length.
    """
    if df.empty:
        return []
    time_col = "gaze_absTime" if "gaze_absTime" in df.columns else "%absTime"
    work = df.sort_values(time_col)
    keys = work["roadID_major"].astype(str) + "_" + work["roadID_minor"].astype(str)
    order = pd.unique(keys)
    segments: list[pd.DataFrame] = []
    for i, key in enumerate(order):
        part = work.loc[keys == key].copy()
        part["segment_id"] = i
        segments.append(part.reset_index(drop=True))
    return segments


def load_segments(
    subject: int | None = None,
    run: int | None = None,
    *,
    vru_side: str = "left",
    event_types: tuple[str, ...] | None = None,
    path: str | Path | None = None,
    **_ignored,
) -> tuple[pd.DataFrame, pd.DataFrame, list[pd.DataFrame]]:
    """
    Load one drive from the aggregate CSV and split into road/event segments.

    Returns schedule-like event rows, the matched gaze table, and segments.
    """
    subject, run = resolve_subject_run(subject, run, path=path)
    labelled = load_labelled_gaze(
        subject,
        run,
        vru_side=vru_side if event_types is None else None,
        event_types=event_types,
        path=path,
    )
    if labelled.empty:
        raise FileNotFoundError(f"No aggregate rows for sub={subject}, run={run}")
    events = load_events(
        subject=subject,
        run=run,
        vru_side=vru_side,
        event_types=event_types,
        path=path,
    )
    segments = split_by_road_event(labelled)
    return events, labelled, segments


def segment_gaze_xy(segment: pd.DataFrame) -> np.ndarray:
    """Valid gaze XY for one segment as float64 (N, 2)."""
    pts = segment[[GAZE_X_COL, GAZE_Y_COL]].dropna()
    return pts.to_numpy(dtype=np.float64)


def sample_training_segments(
    segments: list[pd.DataFrame],
    *,
    n_unknown: int = 4,
    seed: int = 40,
    vru_side: str = "left",
) -> list[dict]:
    """
    Sample road/event segments for GA leave-one-out, keyed by segment_id:

        4 × EVENT_UNKNOWN
        1 × EVENT_NON_MAT_{LEFT|RIGHT}_VRU
        1 × EVENT_MAT_{LEFT|RIGHT}_VRU
    """
    rng = np.random.default_rng(seed)
    unknown, non_mat, mat = keep_event_types(vru_side)

    by_type: dict[str, list[tuple[int, pd.DataFrame]]] = {
        unknown: [],
        non_mat: [],
        mat: [],
    }
    for seg in segments:
        et = str(seg["eventType"].iloc[0])
        if et in by_type:
            by_type[et].append((int(seg["segment_id"].iloc[0]), seg))

    if len(by_type[unknown]) < n_unknown:
        raise ValueError(
            f"Need {n_unknown} {unknown}, found {len(by_type[unknown])}."
        )
    if not by_type[non_mat]:
        raise ValueError(f"No {non_mat} segment found.")
    if not by_type[mat]:
        raise ValueError(f"No {mat} segment found.")

    unk_idx = rng.choice(len(by_type[unknown]), size=n_unknown, replace=False)
    chosen: list[tuple[str, int, pd.DataFrame]] = []
    for i in unk_idx:
        sid, seg = by_type[unknown][int(i)]
        chosen.append((unknown, sid, seg))

    nm_sid, nm_seg = by_type[non_mat][
        int(rng.integers(0, len(by_type[non_mat])))
    ]
    m_sid, m_seg = by_type[mat][
        int(rng.integers(0, len(by_type[mat])))
    ]
    chosen.append((non_mat, nm_sid, nm_seg))
    chosen.append((mat, m_sid, m_seg))

    sampled = []
    for event_type, segment_id, seg in chosen:
        gaze = segment_gaze_xy(seg)
        if gaze.size == 0:
            raise ValueError(
                f"Segment {segment_id} ({event_type}) has no gaze points."
            )
        action = str(seg["action"].iloc[0]) if "action" in seg.columns else ""
        sampled.append(
            {
                "segment_id": segment_id,
                "eventType": event_type,
                "action": action,
                "roadID_major": int(seg["roadID_major"].iloc[0]),
                "roadID_minor": int(seg["roadID_minor"].iloc[0]),
                "gaze_xy": gaze,
            }
        )
    return sampled


def segments_to_dataframe(segments: list[pd.DataFrame]) -> pd.DataFrame:
    if not segments:
        return pd.DataFrame()
    return pd.concat(segments, ignore_index=True)


if __name__ == "__main__":
    pairs = list_available_subject_runs()
    print(
        "Aggregate pairs → "
        + (", ".join(f"S{s}_R{r}" for s, r in pairs) if pairs else "none")
    )
    sub, run = resolve_subject_run()
    print(f"Loading first available: sub={sub}, run={run}")
    events, gaze, segments = load_segments(subject=sub, run=run)
    print(f"Schedule events kept: {len(events)}")
    print(f"Matched gaze rows: {len(gaze)}")
    print(f"Event segments (section+tile): {len(segments)}")
    for seg in segments:
        et = seg["eventType"].iloc[0]
        maj = int(seg["roadID_major"].iloc[0])
        minor = int(seg["roadID_minor"].iloc[0])
        print(
            f"  id={int(seg['segment_id'].iloc[0]):02d} | "
            f"section={maj} tile={minor} | n={len(seg):4d} | {et}"
        )
