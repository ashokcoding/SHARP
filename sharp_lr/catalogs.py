"""Parsers for the Huang et al. (2023) and Pecora et al. (2022) switchback catalogs.

Both are converted to a common representation: a DataFrame of (start, end) intervals
that can be used either as training labels (real, non-circular ground truth) or as
evaluation ground truth for the logistic regression model.
"""
import glob
import os
import re

import numpy as np
import pandas as pd


def load_huang_catalog(path: str, quality_max: int = 3) -> pd.DataFrame:
    """Parse a Huang et al. (2023) per-encounter switchback event list CSV.

    Returns intervals for the "spike" (core) region, which is the part of the
    event Huang et al. treat as the switchback itself (LQP/TQP are the leading/
    trailing quiescent periods used to define the local background, not the event).
    """
    df = pd.read_csv(path)
    df["Quality Flag"] = pd.to_numeric(df["Quality Flag"], errors="coerce")
    df = df[df["Quality Flag"] <= quality_max].copy()

    out = pd.DataFrame({
        "start": pd.to_datetime(df["spike Start Time"], format="%Y-%m-%d/%H:%M:%S", errors="coerce"),
        "end": pd.to_datetime(df["spike End Time"], format="%Y-%m-%d/%H:%M:%S", errors="coerce"),
        "quality": df["Quality Flag"].values,
    })
    out = out.dropna(subset=["start", "end"]).sort_values("start").reset_index(drop=True)
    return out


def load_pecora_metric_series(paths, metric_thresh: float = 0.5, gap_tolerance_samples: int = 2) -> pd.DataFrame:
    """Parse the official Pecora et al. (2022) continuous rotation-metric series.

    NOTE: this is NOT what we use for E6-E8 evaluation -- these particular files
    (`Catalogs/Pecora/*.dat.txt`) only span Oct 2018 - Jul 2020, i.e. E1-E5, before
    Encounter 6 even begins. Kept here in case pooled E1-E5 Pecora data is useful
    for something other than the E6-E8 evaluation benchmark (which uses
    `load_pecora_catalog` below instead).

    The published criterion (Pecora et al. 2022, following Dudok de Wit et al. 2020)
    is z = (1/2)(1 - cos(alpha)) >= 0.5, alpha the angle between the pointwise field
    and its local average over the background window (6h in the paper; the 3h files
    here are an alternate window). The files already contain only rows satisfying
    this criterion (verified: min value 0.50001, i.e. 100% >= 0.5) -- they are not
    a continuous background series, so `metric_thresh` is a no-op safety check, not
    a real filter. What actually defines event boundaries is *time gaps* between
    consecutive already-flagged 10s samples: we merge runs of contiguous samples,
    tolerating up to `gap_tolerance_samples` missing samples within a run.
    """
    if isinstance(paths, str):
        paths = sorted(glob.glob(paths)) if any(c in paths for c in "*?[") else [paths]

    frames = []
    for p in paths:
        d = pd.read_csv(p, comment="#", sep=r"\s+", header=None,
                         names=["epoch", "date", "time", "metric"])
        d["dt"] = pd.to_datetime(d["date"] + " " + d["time"])
        frames.append(d[["dt", "metric"]])

    ts = pd.concat(frames, ignore_index=True).sort_values("dt").reset_index(drop=True)
    ts = ts.drop_duplicates(subset="dt")
    ts = ts[ts["metric"] >= metric_thresh].reset_index(drop=True)

    dt = ts["dt"].values
    n = len(dt)
    step = np.timedelta64(10, "s")

    intervals = []
    i = 0
    while i < n:
        j = i
        gap = 0
        while j + 1 < n:
            delta = dt[j + 1] - dt[j]
            steps_missed = int(round(delta / step)) - 1
            if steps_missed <= 0:
                j += 1
                gap = 0
            elif gap + steps_missed <= gap_tolerance_samples:
                gap += steps_missed
                j += 1
            else:
                break
        intervals.append((dt[i], dt[j]))
        i = j + 1

    return pd.DataFrame(intervals, columns=["start", "end"])


def load_pecora_catalog(signalroi_path: str, reference_datetime_path: str,
                         eps_index: float = 15, min_samples: int = 2) -> pd.DataFrame:
    """Parse a Pecora et al. (2022) SignalROI file for one encounter (E6/E7/E8).

    EVALUATION ONLY -- this catalog is never used as a training label source
    (see `load_huang_catalog` for that). It is the out-of-sample benchmark for
    SHARP's predictions on Encounters 6-8, the range Pecora et al. cover.

    `signalroi_path` points to a `SignalROI_E{n}_Pecora_10s_6hr.txt` file, which
    stores only a `ClosestIndex` column -- an index into a 0.8738s-cadence
    per-timestep reference array for that encounter, *not* a timestamp.
    `reference_datetime_path` points to the matching `PSP_E{n}_ForPrediction.txt`
    file, whose `Datetime` column is that reference array, used here purely to
    convert index -> real time.

    Isolated flagged samples (no other flagged sample within `eps_index` steps,
    ~13.1s at 0.8738s cadence) are treated as noise and dropped, and remaining
    samples are grouped into intervals via DBSCAN, matching the convention this
    catalog format was originally distributed under alongside the reference
    `PSP_E{n}_ForPrediction.txt` timestamp arrays.
    """
    from sklearn.cluster import DBSCAN

    pecora = pd.read_csv(signalroi_path, sep="\t")
    ref_dt = pd.read_csv(reference_datetime_path, sep="\t", usecols=["Datetime"])["Datetime"]
    ref_dt = pd.to_datetime(ref_dt)

    start_index = pecora["ClosestIndex"].values.reshape(-1, 1)
    labels = DBSCAN(eps=eps_index, min_samples=min_samples).fit_predict(start_index)

    intervals = []
    for label in np.unique(labels):
        if label == -1:
            continue  # noise: isolated point with no nearby neighbor, dropped
        idx = start_index[labels == label].flatten()
        lo, hi = int(idx.min()), int(idx.max())
        lo = min(lo, len(ref_dt) - 1)
        hi = min(hi, len(ref_dt) - 1)
        intervals.append((ref_dt.iloc[lo], ref_dt.iloc[hi]))

    out = pd.DataFrame(intervals, columns=["start", "end"]).sort_values("start").reset_index(drop=True)
    return out


def label_windows_by_overlap(win_starts, win_ends, intervals: pd.DataFrame, min_overlap_frac: float = 0.1) -> np.ndarray:
    """Binary label per window: 1 if the window overlaps a catalog interval by
    at least `min_overlap_frac` of the window's own duration.

    win_starts, win_ends: array-like of pd.Timestamp
    intervals: DataFrame with 'start','end' columns (catalog events)
    """
    win_starts = pd.to_datetime(win_starts).values
    win_ends = pd.to_datetime(win_ends).values
    n = len(win_starts)
    labels = np.zeros(n, dtype=int)

    if intervals.empty:
        return labels

    ev_start = intervals["start"].values
    ev_end = intervals["end"].values
    win_dur = (win_ends - win_starts).astype("timedelta64[ns]").astype(float)
    win_dur[win_dur <= 0] = 1.0

    for k in range(n):
        ov_start = np.maximum(win_starts[k], ev_start)
        ov_end = np.minimum(win_ends[k], ev_end)
        overlap = np.maximum((ov_end - ov_start).astype("timedelta64[ns]").astype(float), 0.0)
        if overlap.max() / win_dur[k] >= min_overlap_frac:
            labels[k] = 1

    return labels
