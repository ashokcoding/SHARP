"""Windowing and the 9 locked-in physics features for the SPARK logistic regression model.

Feature list (see Main.tex Appendix A1 for full definitions/citations):
  frac_z        -- fraction of window with strong field rotation (z >= 0.5)
  cv_bmag       -- |B| magnitude variability, sigma(|B|)/mean(|B|)
  corr_vb       -- velocity-magnetic-field correlation coefficient (Alfvenicity; not the
                   Alfven-unit normalized cross-helicity)
  rms_dB        -- RMS magnetic field fluctuation about the window mean
  rms_dV        -- RMS velocity fluctuation about the window mean
  cv_vmag       -- |V| magnitude variability, sigma(|V|)/mean(|V|)
  mean_v_trans  -- mean transverse velocity, sqrt(Vt^2+Vn^2)
  std_v_trans   -- transverse velocity variability
  mean_va       -- mean Alfven speed, sets the physical scale linking rotation to
                   the expected velocity response (Badman et al. 2026, Eq. 1-3)

Background-field fix: z is computed against a *rolling* background field (default
3h, centered), not the whole-day mean used in the original buggy notebook. Without
this fix z is nearly meaningless -- averaging over an entire day gives a background
that barely differs from the instantaneous field on any short timescale.
"""
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

MU0 = 4 * np.pi * 1e-7
PROTON_MASS = 1.67262192369e-27
VA_KM_S_CONST = 21.8  # V_A[km/s] = 21.8 * B[nT] / sqrt(n[cm^-3])


@dataclass
class WindowingConfig:
    win_sec: float = 20.0
    hop_sec: float = 10.0
    group_minutes: float = 30.0
    background_minutes: float = 180.0  # rolling background window for z (3h, cf. Pecora)


def infer_fs_hz(index: pd.DatetimeIndex) -> float:
    """Sampling rate in Hz, robust to the DatetimeIndex's underlying time unit.

    Pandas infers datetime64 resolution (ns/us/s) from the source strings' own
    precision, not a fixed ns unit -- a file with only microsecond-precision
    timestamps gets a datetime64[us] index, not [ns]. Using `.total_seconds()`
    on the diffs (rather than assuming a fixed-unit `.view('i8')`) avoids
    silently picking up a 1000x unit-mismatch bug.
    """
    diffs = index.to_series().diff().dropna().dt.total_seconds()
    return 1.0 / float(diffs.median())


def compute_rolling_background(df: pd.DataFrame, background_minutes: float) -> pd.DataFrame:
    """Adds B0r, B0t, B0n: a centered rolling mean of Br/Bt/Bn over `background_minutes`.

    This replaces the whole-day mean used in the original notebook, which made the
    background field barely distinguishable from the instantaneous field.
    """
    d = df.copy()
    win = f"{background_minutes}min"
    roll = d[["B_r", "B_t", "B_n"]].rolling(win, center=True, min_periods=1).mean()
    d["B0r"], d["B0t"], d["B0n"] = roll["B_r"], roll["B_t"], roll["B_n"]
    return d


def add_z(df: pd.DataFrame) -> pd.DataFrame:
    """Adds column 'z' using the rolling background field (requires B0r/B0t/B0n)."""
    d = df.copy()
    Br, Bt, Bn = d["B_r"].values, d["B_t"].values, d["B_n"].values
    B0r, B0t, B0n = d["B0r"].values, d["B0t"].values, d["B0n"].values

    Bmag = np.sqrt(Br**2 + Bt**2 + Bn**2)
    B0mag = np.sqrt(B0r**2 + B0t**2 + B0n**2)
    denom = Bmag * B0mag
    denom[denom == 0] = np.nan

    cos_alpha = (Br * B0r + Bt * B0t + Bn * B0n) / denom
    cos_alpha = np.clip(cos_alpha, -1.0, 1.0)
    d["z"] = (1.0 - cos_alpha) / 2.0
    return d


def window_indices(n: int, win: int, hop: int) -> List[Tuple[int, int]]:
    starts = np.arange(0, max(1, n - win + 1), hop, dtype=int)
    return [(int(s), int(s + win)) for s in starts]


def features_for_window(d: pd.DataFrame, s: int, e: int) -> Dict[str, float]:
    Br = d["B_r"].values[s:e]
    Bt = d["B_t"].values[s:e]
    Bn = d["B_n"].values[s:e]
    Vr = d["V_r"].values[s:e]
    Vt = d["V_t"].values[s:e]
    Vn = d["V_n"].values[s:e]
    Np = d["ProtonDensity"].values[s:e]
    z = d["z"].values[s:e]

    Bmag = np.sqrt(Br**2 + Bt**2 + Bn**2)
    Vmag = np.sqrt(Vr**2 + Vt**2 + Vn**2)
    Vtrans = np.sqrt(Vt**2 + Vn**2)

    frac_z = float(np.nanmean(z >= 0.5))
    cv_bmag = float(np.nanstd(Bmag, ddof=1) / np.nanmean(Bmag))
    cv_vmag = float(np.nanstd(Vmag, ddof=1) / np.nanmean(Vmag))
    mean_v_trans = float(np.nanmean(Vtrans))
    std_v_trans = float(np.nanstd(Vtrans, ddof=1))

    dBr, dBt, dBn = Br - np.nanmean(Br), Bt - np.nanmean(Bt), Bn - np.nanmean(Bn)
    dVr, dVt, dVn = Vr - np.nanmean(Vr), Vt - np.nanmean(Vt), Vn - np.nanmean(Vn)

    dB_dot_dV = dBr * dVr + dBt * dVt + dBn * dVn
    dB2 = dBr**2 + dBt**2 + dBn**2
    dV2 = dVr**2 + dVt**2 + dVn**2

    rms_dB = float(np.sqrt(np.nanmean(dB2)))
    rms_dV = float(np.sqrt(np.nanmean(dV2)))

    denom = np.sqrt(np.nanmean(dV2) * np.nanmean(dB2))
    corr_vb = float(np.nanmean(dB_dot_dV) / denom) if denom > 0 else np.nan

    mean_bmag = float(np.nanmean(Bmag))
    mean_np = float(np.nanmean(Np))
    mean_va = (VA_KM_S_CONST * mean_bmag / np.sqrt(mean_np)) if mean_np > 0 else np.nan

    return {
        "frac_z": frac_z,
        "cv_bmag": cv_bmag,
        "corr_vb": corr_vb,
        "rms_dB": rms_dB,
        "rms_dV": rms_dV,
        "cv_vmag": cv_vmag,
        "mean_v_trans": mean_v_trans,
        "std_v_trans": std_v_trans,
        "mean_va": mean_va,
    }


FEATURE_COLUMNS = [
    "frac_z", "cv_bmag", "corr_vb", "rms_dB", "rms_dV",
    "cv_vmag", "mean_v_trans", "std_v_trans", "mean_va",
]


def build_feature_table(df: pd.DataFrame, wcfg: WindowingConfig = WindowingConfig()) -> pd.DataFrame:
    """Builds the windowed feature table for one encounter-day.

    `df` must have a DatetimeIndex and columns Br, Bt, Bn, V_r, V_t, V_n, ProtonDensity.
    Returns one row per window: feature columns + win_start/win_end + group id
    (contiguous `group_minutes` blocks, for GroupKFold).
    """
    d = compute_rolling_background(df, wcfg.background_minutes)
    d = add_z(d)

    fs = infer_fs_hz(d.index)
    win = max(1, int(round(wcfg.win_sec * fs)))
    hop = max(1, int(round(wcfg.hop_sec * fs)))
    idxs = window_indices(len(d), win, hop)

    start_time = d.index[0]
    block_seconds = wcfg.group_minutes * 60.0

    rows = []
    win_starts, win_ends, groups = [], [], []
    for (s, e) in idxs:
        rows.append(features_for_window(d, s, e))
        t0, t1 = d.index[s], d.index[e - 1]
        win_starts.append(t0)
        win_ends.append(t1)
        t_mid = t0 + (t1 - t0) / 2
        groups.append(int((t_mid - start_time).total_seconds() // block_seconds))

    X = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
    X = X.replace([np.inf, -np.inf], np.nan)
    X["win_start"] = win_starts
    X["win_end"] = win_ends
    X["group"] = groups
    return X
