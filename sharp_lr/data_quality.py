"""Data-quality utilities for the reused ML-ready input files.

The upstream preprocessing forward-fills Vt/Vn during SPC flow-angle-contamination
gaps rather than dropping them. That's a reasonable choice for a sequence model
that can learn to discount flat, near-zero-gradient stretches -- but our logistic
regression has no such mechanism. Several of our
physics features are built directly on transverse-velocity variability, so a window
overlapping a forward-filled stretch would hand the model a feature vector describing
an instrument artifact, not real plasma.
"""
import numpy as np
import pandas as pd


def detect_forward_filled(series: pd.Series) -> np.ndarray:
    """Flag samples that are exact repeats of the previous sample.

    Real high-cadence plasma measurements essentially never repeat exactly at
    float precision; an exact repeat is the signature of forward-fill imputation
    used upstream to patch flow-angle-contamination gaps in Vt/Vn.
    """
    return (series.diff() == 0).values


def window_forward_fill_fraction(flat_mask: np.ndarray, win_indices) -> np.ndarray:
    """For each (start, end) index pair in `win_indices`, the fraction of samples
    within that window flagged as forward-filled by `detect_forward_filled`.
    """
    frac = np.empty(len(win_indices), dtype=float)
    for k, (s, e) in enumerate(win_indices):
        seg = flat_mask[s:e]
        frac[k] = seg.mean() if len(seg) else 0.0
    return frac


def valid_window_mask(flat_fraction: np.ndarray, max_flat_frac: float = 0.2) -> np.ndarray:
    """True for windows clean enough to trust (forward-filled fraction below threshold)."""
    return flat_fraction < max_flat_frac
