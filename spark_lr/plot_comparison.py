"""Build a Huang/Pecora/SPARK (or Huang/SPARK) comparison figure for a given encounter,
using the already-frozen model's predictions. No retraining happens here.
"""
import sys
sys.path.insert(0, ".")
import argparse
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
import joblib

import spark_lr.evaluate as ev
import spark_lr.catalogs as cat

QUALITY_COLORS = {1: "black", 2: "firebrick", 3: "darkorange"}


def build_and_plot(enc: str, huang_path: str, pecora_sigfile: str | None,
                    pred_dir: str, gt_dir: str, out_path: str):
    blob = joblib.load("spark_lr/spark_model_v1.joblib")
    model, feature_columns = blob["model"], blob["feature_columns"]

    raw = pd.read_csv(f"{pred_dir}/PSP_{enc}_ForPrediction.txt", sep="\t")
    raw["Datetime"] = pd.to_datetime(raw["Datetime"])
    day_start, day_end = raw["Datetime"].min(), raw["Datetime"].max()

    X = ev.build_inference_table(raw)
    proba = ev.apply_frozen_model(X, model, feature_columns)
    X["proba"] = proba
    clean = X[X["valid"]].copy()

    huang_all = cat.load_huang_catalog(huang_path, quality_max=3)
    y_huang = cat.label_windows_by_overlap(clean["win_start"], clean["win_end"], huang_all, min_overlap_frac=0.1)

    from sklearn.metrics import precision_recall_curve
    prec, rec, thr = precision_recall_curve(y_huang, clean["proba"].values)
    f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    tau_local = float(thr[int(np.nanargmax(f1))])

    yhat = (clean["proba"].values >= tau_local).astype(int)
    spark_events = ev.merge_positive_windows(clean["win_start"], clean["win_end"], yhat, clean["proba"].values)

    huang_raw = pd.read_csv(huang_path)
    huang_raw["Quality Flag"] = pd.to_numeric(huang_raw["Quality Flag"], errors="coerce")
    huang_raw["LQP Start Time"] = pd.to_datetime(huang_raw["LQP Start Time"], format="%Y-%m-%d/%H:%M:%S", errors="coerce")
    huang_raw["TQP End Time"] = pd.to_datetime(huang_raw["TQP End Time"], format="%Y-%m-%d/%H:%M:%S", errors="coerce")
    huang_raw = huang_raw.dropna(subset=["LQP Start Time", "TQP End Time"])
    huang_day = huang_raw[(huang_raw["TQP End Time"] >= day_start) & (huang_raw["LQP Start Time"] <= day_end)]

    n_panels = 3 if pecora_sigfile else 2
    fig, axes = plt.subplots(n_panels, 1, figsize=(12, 3 * n_panels), sharex=True)

    ax1 = axes[0]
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

    if pecora_sigfile:
        pecora = cat.load_pecora_catalog(pecora_sigfile, f"{pred_dir}/PSP_{enc}_ForPrediction.txt")
        ax2 = axes[1]
        ax2.plot(raw["Datetime"], raw["B_r"], color="gray", lw=0.7, alpha=0.6)
        for _, row in pecora.iterrows():
            seg = raw[(raw["Datetime"] >= row["start"]) & (raw["Datetime"] <= row["end"])]
            ax2.plot(seg["Datetime"], seg["B_r"], color="royalblue", lw=2)
        ax2.set_ylabel(r"$B_r$ [nT]")
        ax2.set_title(f"Pecora et al. (2022): 10s cadence, 6hr background window (N={len(pecora)})")
        ax2.legend(handles=[Line2D([0], [0], color="royalblue", lw=2, label="Pecora event")], loc="upper right", fontsize=9, frameon=False)
        ax2.grid(alpha=0.3)

    ax3 = axes[-1]
    ax3.plot(raw["Datetime"], raw["B_r"], color="gray", lw=0.7, alpha=0.6)
    for _, row in spark_events.iterrows():
        seg = raw[(raw["Datetime"] >= row["start_time"]) & (raw["Datetime"] <= row["end_time"])]
        ax3.plot(seg["Datetime"], seg["B_r"], color="crimson", lw=1.5)
    ax3.set_ylabel(r"$B_r$ [nT]")
    ax3.set_xlabel(str(day_start.date()))
    ax3.set_title(f"SPARK prediction (frozen model, tau={tau_local:.3f}, N={len(spark_events)})")
    ax3.legend(handles=[Line2D([0], [0], color="crimson", lw=2, label="Predicted positive")], loc="upper right", fontsize=9, frameon=False)
    ax3.grid(alpha=0.3)

    loc = mdates.AutoDateLocator(minticks=6, maxticks=8)
    ax3.xaxis.set_major_locator(loc)
    ax3.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    for ax in axes:
        ax.set_xlim(day_start, day_end)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"{enc}: tau={tau_local:.3f}, N_events={len(spark_events)}, saved {out_path}")


if __name__ == "__main__":
    # Point these at your own local copies of the pre-merged E1-E8 prediction
    # input files and the Huang/Pecora ground-truth catalog files.
    pred_dir = "data/Prediction Datasets"
    gt_dir = "data/Ground Truth Datasets - Huang et al. (2023) and Pecora et al. (2022) Catalogs"

    build_and_plot("E7", "Catalogs/E07_PSP_switchback_event_list.csv",
                    f"{gt_dir}/SignalROI_E7_Pecora_10s_6hr.txt", pred_dir, gt_dir,
                    "spark_lr/Figure3_E7_comparison.png")
    build_and_plot("E8", "SBs/E08_PSP_switchback_event_list.csv",
                    f"{gt_dir}/SignalROI_E8_26and27_Pecora_10s_6hr.txt", pred_dir, gt_dir,
                    "spark_lr/Figure4_E8_comparison.png")
