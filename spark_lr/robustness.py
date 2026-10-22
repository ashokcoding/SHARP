"""Shared helpers for the robustness experiments (window duration, training-set size,
early/late training split, instrument and feature ablations, catalog agreement).

Point DATA_DIR / CATALOG_DIRS at your own local copies of the pre-merged prediction
files and the Huang et al. (2023) event lists. No model class other than the
logistic-regression pipeline of `spark_lr.model` is used anywhere here.
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

sys.path.insert(0, ".")
import spark_lr.catalogs as cat
import spark_lr.data_quality as dq
import spark_lr.features as feat
import spark_lr.load_later_encounters as lle
from spark_lr.model import _make_pipeline

warnings.filterwarnings("ignore", category=RuntimeWarning)

DATA_DIR = os.environ.get("SPARK_DATA_DIR", "data")
PRED_DIR = f"{DATA_DIR}/Prediction Datasets"
GT_DIR = f"{DATA_DIR}/Ground Truth Datasets - Huang et al. (2023) and Pecora et al. (2022) Catalogs"
CACHE_DIR = "spark_lr/cache"
os.makedirs(CACHE_DIR, exist_ok=True)

SPC_ENCS = ["E1", "E2", "E4", "E5", "E6", "E7", "E8"]          # SPC files available
SPANI_EARLY = ["E1", "E2", "E4", "E5", "E6", "E7", "E8"]        # early SPAN-I days (read from CDFs)
LATE = [f"E{n}" for n in range(9, 25)]
TRAIN_ENCS = ["E1", "E2", "E4", "E5"]
PECORA_ENCS = ["E6", "E7", "E8"]
EARLY_DATES = {"E1": "2018-11-09", "E2": "2019-03-31", "E4": "2020-01-24", "E5": "2020-06-02",
               "E6": "2020-09-18", "E7": "2021-01-12", "E8": "2021-04-26"}


def huang_path(enc: str) -> str:
    n = int(enc[1:])
    p = f"Catalogs/E{n:02d}_PSP_switchback_event_list.csv"
    if os.path.exists(p) and n <= 5:
        return p
    for cand in (f"SBs/E{n:02d}_PSP_switchback_event_list.csv",
                 f"SBs/E{n:02d}_PSP_switchback_event_list_v0.csv", p):
        if os.path.exists(cand):
            return cand
    raise FileNotFoundError(enc)


def pecora_path(enc: str):
    name = {"E6": "SignalROI_E6_Pecora_10s_6hr.txt", "E7": "SignalROI_E7_Pecora_10s_6hr.txt",
            "E8": "SignalROI_E8_26and27_Pecora_10s_6hr.txt"}.get(enc)
    return f"{GT_DIR}/{name}" if name else None


def load_raw(enc: str, instrument: str) -> pd.DataFrame:
    """Return the merged MAG+plasma table for one encounter-day.

    instrument = 'SPC'   : pre-merged 0.8738 s files (E1,2,4,5,6,7,8)
    instrument = 'SPANI' : SPAN-I moments at their native cadence, read from the CDFs
                           (the pre-merged SPAN-I files are interpolated onto the
                           0.8738 s grid and are not used here).
    """
    if instrument == "SPC":
        raw = pd.read_csv(f"{PRED_DIR}/PSP_{enc}_ForPrediction.txt", sep="\t")
        raw["Datetime"] = pd.to_datetime(raw["Datetime"])
        return raw
    dates = {**EARLY_DATES, **lle.ENCOUNTER_DATES}
    return lle.load_encounter_day(dates[enc])


def feature_table(enc: str, instrument: str = "SPC", win_sec: float = 20.0) -> pd.DataFrame:
    """Windowed features + validity mask (+ Huang/Pecora overlap labels) for one encounter-day."""
    tag = f"{enc}_{instrument}_w{int(win_sec)}"
    path = f"{CACHE_DIR}/{tag}.parquet"
    if os.path.exists(path):
        return pd.read_parquet(path)

    raw = load_raw(enc, instrument)
    wcfg = feat.WindowingConfig(win_sec=win_sec, hop_sec=win_sec / 2.0)
    df = raw.set_index(pd.to_datetime(raw["Datetime"]))
    X = feat.build_feature_table(df, wcfg)

    fs = feat.infer_fs_hz(df.index)
    win = max(1, int(round(wcfg.win_sec * fs)))
    hop = max(1, int(round(wcfg.hop_sec * fs)))
    idx = feat.window_indices(len(df), win, hop)
    if instrument == "SPC":
        flat = dq.detect_forward_filled(raw["V_t"])
        X["valid"] = dq.valid_window_mask(dq.window_forward_fill_fraction(flat, idx), 0.2)
    else:
        X["valid"] = True
    X["n_samples"] = win
    X["encounter"] = enc
    X["instrument"] = instrument

    # Huang labels at three quality levels, Pecora where it exists
    for q in (1, 2, 3):
        h = cat.load_huang_catalog(huang_path(enc), quality_max=q)
        X[f"y_h{q}"] = cat.label_windows_by_overlap(X["win_start"], X["win_end"], h, 0.1)
    pp = pecora_path(enc)
    if pp and instrument == "SPC":
        pec = cat.load_pecora_catalog(pp, f"{PRED_DIR}/PSP_{enc}_ForPrediction.txt")
        X["y_p"] = cat.label_windows_by_overlap(X["win_start"], X["win_end"], pec, 0.1)
    else:
        X["y_p"] = -1
    X.to_parquet(path)
    return X


def pr_auc(y, score):
    y = np.asarray(y)
    if y.sum() == 0 or y.sum() == len(y):
        return np.nan
    return float(average_precision_score(y, score))


def best_f1(y, score):
    y = np.asarray(y)
    if y.sum() == 0:
        return np.nan, np.nan, np.nan, np.nan
    p, r, t = precision_recall_curve(y, score)
    f = 2 * p[:-1] * r[:-1] / (p[:-1] + r[:-1] + 1e-12)
    k = int(np.nanargmax(f))
    return float(f[k]), float(p[k]), float(r[k]), float(t[k])


def fit(tables, label="y_h1", features=feat.FEATURE_COLUMNS):
    D = pd.concat([t[t["valid"]] for t in tables], ignore_index=True)
    m = _make_pipeline()
    m.fit(D[features], D[label].values)
    return m


def score(model, table, features=feat.FEATURE_COLUMNS):
    v = table[table["valid"]]
    return v, model.predict_proba(v[features])[:, 1]
