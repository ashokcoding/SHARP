import sys
sys.path.insert(0, ".")
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import classification_report, average_precision_score, precision_recall_curve

import sharp_lr.features as feat
import sharp_lr.data_quality as dq
import sharp_lr.catalogs as cat
import sharp_lr.load_later_encounters as lle

blob = joblib.load("sharp_lr/sharp_model_v1.joblib")
model, feature_columns = blob["model"], blob["feature_columns"]

rows = []
for enc, date_str in lle.ENCOUNTER_DATES.items():
    catpath = f"SBs/{enc}_PSP_switchback_event_list_v0.csv"
    try:
        raw = lle.load_encounter_day(date_str)
        raw = raw.rename(columns={"Datetime": "Datetime"})
        df = raw.set_index(pd.to_datetime(raw["Datetime"]))
        X = feat.build_feature_table(df)

        flat = dq.detect_forward_filled(raw["V_t"])
        fs = feat.infer_fs_hz(df.index)
        win = max(1, int(round(feat.WindowingConfig().win_sec * fs)))
        hop = max(1, int(round(feat.WindowingConfig().hop_sec * fs)))
        win_idx = feat.window_indices(len(df), win, hop)
        flat_frac = dq.window_forward_fill_fraction(flat, win_idx)
        X["valid"] = dq.valid_window_mask(flat_frac, max_flat_frac=0.2)

        clean = X[X["valid"]].copy()
        proba = model.predict_proba(clean[feature_columns])[:, 1]
        clean["proba"] = proba

        huang = cat.load_huang_catalog(catpath, quality_max=3)
        y = cat.label_windows_by_overlap(clean["win_start"], clean["win_end"], huang, min_overlap_frac=0.1)

        if y.sum() == 0:
            rows.append({"encounter": enc, "date": date_str, "precision": np.nan, "recall": np.nan,
                         "f1": np.nan, "support": 0, "pr_auc": np.nan, "tau": np.nan, "note": "no positive windows"})
            print(f"{enc}: no positive Huang windows")
            continue

        prec, rec, thr = precision_recall_curve(y, clean["proba"].values)
        f1s = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
        best = int(np.nanargmax(f1s))
        tau = float(thr[best])
        pr_auc = float(average_precision_score(y, clean["proba"].values))

        rows.append({"encounter": enc, "date": date_str, "precision": prec[best], "recall": rec[best],
                     "f1": f1s[best], "support": int(y.sum()), "pr_auc": pr_auc, "tau": tau, "note": ""})
        print(f"{enc}: N={len(clean)} support={int(y.sum())} PR-AUC={pr_auc:.3f} "
              f"tau={tau:.3f} P={prec[best]:.3f} R={rec[best]:.3f} F1={f1s[best]:.3f}")

    except Exception as e:
        rows.append({"encounter": enc, "date": date_str, "precision": np.nan, "recall": np.nan,
                     "f1": np.nan, "support": np.nan, "pr_auc": np.nan, "tau": np.nan, "note": str(e)})
        print(f"{enc}: FAILED - {e}")

result = pd.DataFrame(rows)
result.to_csv("sharp_lr/encounter_table_E9_E24.csv", index=False)
print()
print(result)
