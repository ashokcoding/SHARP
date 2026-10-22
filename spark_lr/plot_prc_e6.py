import sys
sys.path.insert(0, ".")
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, average_precision_score
import spark_lr.catalogs as cat

X = pd.read_parquet("spark_lr/E6_predictions.parquet")
huang_all = cat.load_huang_catalog("Catalogs/E06_PSP_switchback_event_list.csv", quality_max=3)
y = cat.label_windows_by_overlap(X["win_start"], X["win_end"], huang_all, min_overlap_frac=0.1)

prec, rec, thr = precision_recall_curve(y, X["proba"].values)
pr_auc = average_precision_score(y, X["proba"].values)

fig, ax = plt.subplots(figsize=(6.5, 5.5))
ax.plot(rec, prec, lw=2, color="blue", zorder=2)
ax.set_xlabel("Recall", fontsize=14)
ax.set_ylabel("Precision", fontsize=14)
ax.set_title(f"Precision-Recall Curve (AUC = {pr_auc:.2f})", fontsize=14)

annotations = [
    (0.5,   (30, 25)),
    (0.3,   (40, 5)),
    (0.164, (40, -35)),
    (0.1,   (-15, -45)),
]
for t, offset in annotations:
    idx = np.argmin(np.abs(thr - t))
    ax.scatter(rec[idx], prec[idx], color="red", zorder=5, s=40, edgecolor="black", linewidth=0.5)
    ax.annotate(r"$\tau$=" + f"{t:.3f}", (rec[idx], prec[idx]), textcoords="offset points",
                xytext=offset, fontsize=10,
                arrowprops=dict(arrowstyle="-", color="gray", lw=0.8))

ax.grid(True, alpha=0.3)
ax.set_xlim(-0.02, 1.02)
ax.set_ylim(-0.02, 1.05)
plt.tight_layout()
plt.savefig("spark_lr/PRC_E6.png", dpi=300, bbox_inches="tight")
plt.savefig("SPARK/PRC_E6.png", dpi=300, bbox_inches="tight")
print("Saved, PR-AUC:", pr_auc)
