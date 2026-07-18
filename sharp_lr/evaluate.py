"""Apply the frozen SHARP model to a new encounter (inference only, no retraining)
and score it against catalog ground truth.
"""
import numpy as np
import pandas as pd

import sharp_lr.features as feat
import sharp_lr.data_quality as dq
import sharp_lr.catalogs as cat


def build_inference_table(raw: pd.DataFrame, wcfg: feat.WindowingConfig = feat.WindowingConfig()) -> pd.DataFrame:
    """raw must have a 'Datetime' column and B_r/B_t/B_n/V_r/V_t/V_n/ProtonDensity.
    Returns the feature table with win_start/win_end/valid (forward-fill mask), no labels.
    """
    df = raw.set_index(pd.to_datetime(raw["Datetime"]))
    X = feat.build_feature_table(df, wcfg)

    flat = dq.detect_forward_filled(raw["V_t"])
    fs = feat.infer_fs_hz(df.index)
    win = max(1, int(round(wcfg.win_sec * fs)))
    hop = max(1, int(round(wcfg.hop_sec * fs)))
    win_idx = feat.window_indices(len(df), win, hop)
    flat_frac = dq.window_forward_fill_fraction(flat, win_idx)
    X["valid"] = dq.valid_window_mask(flat_frac, max_flat_frac=0.2)
    return X


def apply_frozen_model(X: pd.DataFrame, model, feature_columns) -> np.ndarray:
    """Inference only -- the model is used exactly as frozen, no fitting here."""
    return model.predict_proba(X[feature_columns])[:, 1]


def merge_positive_windows(win_start, win_end, yhat, proba, min_duration_s=3.0) -> pd.DataFrame:
    win_start = pd.to_datetime(pd.Series(win_start)).values
    win_end = pd.to_datetime(pd.Series(win_end)).values
    events = []
    i, n = 0, len(yhat)
    while i < n:
        if yhat[i] == 1:
            j = i
            while j + 1 < n and yhat[j + 1] == 1:
                j += 1
            start_t, end_t = win_start[i], win_end[j]
            duration = (end_t - start_t) / np.timedelta64(1, "s")
            if duration >= min_duration_s:
                events.append({
                    "start_time": pd.Timestamp(start_t),
                    "end_time": pd.Timestamp(end_t),
                    "duration_s": duration,
                    "mean_prob": float(np.mean(proba[i:j + 1])),
                })
            i = j + 1
        else:
            i += 1
    return pd.DataFrame(events)
