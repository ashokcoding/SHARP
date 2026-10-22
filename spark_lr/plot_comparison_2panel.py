"""2-panel (Huang / SPARK) comparison figure for encounters beyond Pecora's
coverage (E9+), using the frozen model -- no retraining.
"""
import sys
sys.path.insert(0, ".")
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
import joblib

import spark_lr.features as feat
import spark_lr.data_quality as dq
import spark_lr.catalogs as cat
import spark_lr.load_later_encounters as lle

QUALITY_COLORS = {1: "black", 2: "firebrick", 3: "darkorange"}


def build_and_plot(enc: str, out_path: str):
    blob = joblib.load("spark_lr/spark_model_v1.joblib")
    model, feature_columns = blob["model"], blob["feature_columns"]

    date_str = lle.ENCOUNTER_DATES[enc]
    catpath = f"SBs/{enc}_PSP_switchback_event_list_v0.csv"
    raw = lle.load_encounter_day(date_str)
    day_start, day_end = raw["Datetime"].min(), raw["Datetime"].max()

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
    clean["proba"] = model.predict_proba(clean[feature_columns])[:, 1]

    huang_all = cat.load_huang_catalog(catpath, quality_max=3)
    y_huang = cat.label_windows_by_overlap(clean["win_start"], clean["win_end"], huang_all, min_overlap_frac=0.1)

    from sklearn.metrics import precision_recall_curve
    prec, rec, thr = precision_recall_curve(y_huang, clean["proba"].values)
    f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    tau_local = float(thr[int(np.nanargmax(f1))])

    yhat = (clean["proba"].values >= tau_local).astype(int)
    from spark_lr.evaluate import merge_positive_windows
    spark_events = merge_positive_windows(clean["win_start"], clean["win_end"], yhat, clean["proba"].values)

    huang_raw = pd.read_csv(catpath)
    huang_raw["Quality Flag"] = pd.to_numeric(huang_raw["Quality Flag"], errors="coerce")
    huang_raw["LQP Start Time"] = pd.to_datetime(huang_raw["LQP Start Time"], format="%Y-%m-%d/%H:%M:%S", errors="coerce")
    huang_raw["TQP End Time"] = pd.to_datetime(huang_raw["TQP End Time"], format="%Y-%m-%d/%H:%M:%S", errors="coerce")
    huang_raw = huang_raw.dropna(subset=["LQP Start Time", "TQP End Time"])
    huang_day = huang_raw[(huang_raw["TQP End Time"] >= day_start) & (huang_raw["LQP Start Time"] <= day_end)]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

    ax1.plot(raw["Datetime"], raw["B_r"], color="gray", lw=0.7, alpha=0.6)
    present_q = sorted(huang_day["Quality Flag"].dropna().astype(int).unique())
    for _, row in huang_day.iterrows():
        seg = raw[(raw["Datetime"] >= max(row["LQP Start Time"], day_start)) & (raw["Datetime"] <= min(row["TQP End Time"], day_end))]
        q = int(row["Quality Flag"]) if not pd.isna(row["Quality Flag"]) else None
        ax1.plot(seg["Datetime"], seg["B_r"], color=QUALITY_COLORS.get(q, "gray"), lw=1.3)
    ax1.set_ylabel(r"$B_r$ [nT]")
    ax1.set_title(f"{enc}: Huang et al. (2023) - LQP start to TQP end")
    legend1 = [Line2D([0], [0], color="gray", lw=1, label="Full signal")] + [
        Line2D([0], [0], color=QUALITY_COLORS[q], lw=2, label=f"Quality {q}") for q in present_q if q in QUALITY_COLORS]
    ax1.legend(handles=legend1, loc="upper right", ncols=2, fontsize=9, frameon=False)
    ax1.grid(alpha=0.3)

    ax2.plot(raw["Datetime"], raw["B_r"], color="gray", lw=0.7, alpha=0.6)
    for _, row in spark_events.iterrows():
        seg = raw[(raw["Datetime"] >= row["start_time"]) & (raw["Datetime"] <= row["end_time"])]
        ax2.plot(seg["Datetime"], seg["B_r"], color="crimson", lw=1.5)
    ax2.set_ylabel(r"$B_r$ [nT]")
    ax2.set_xlabel(str(day_start.date()))
    ax2.set_title(f"SPARK prediction (frozen model, tau={tau_local:.3f}, N={len(spark_events)})")
    ax2.legend(handles=[Line2D([0], [0], color="crimson", lw=2, label="Predicted positive")], loc="upper right", fontsize=9, frameon=False)
    ax2.grid(alpha=0.3)

    loc = mdates.AutoDateLocator(minticks=6, maxticks=8)
    ax2.xaxis.set_major_locator(loc)
    ax2.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    for ax in (ax1, ax2):
        ax.set_xlim(day_start, day_end)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"{enc}: tau={tau_local:.3f}, N_events={len(spark_events)}, saved {out_path}")


if __name__ == "__main__":
    import sys as _sys
    encounters = _sys.argv[1:] if len(_sys.argv) > 1 else list(lle.ENCOUNTER_DATES.keys())
    for enc in encounters:
        try:
            build_and_plot(enc, f"spark_lr/allplots/{enc}_comparison.png")
        except Exception as e:
            print(f"{enc}: FAILED - {e}")
