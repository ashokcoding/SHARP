"""Robustness to window duration (R4a) and to training-set size (R4a), SPC encounters only."""
import itertools, random
from spark_lr.robustness import *
from spark_lr.model import _make_pipeline
from sklearn.model_selection import GroupKFold

OUT = "spark_lr/results"

# ---------------- A. window duration ----------------
rows = []
for W in (10, 20, 40, 60, 120):
    tabs = {e: feature_table(e, "SPC", W) for e in SPC_ENCS}
    pooled = pd.concat([tabs[e][tabs[e].valid] for e in TRAIN_ENCS], ignore_index=True)
    pooled["g"] = pooled["encounter"] + "_" + pooled["group"].astype(str)
    X, y, g = pooled[feat.FEATURE_COLUMNS], pooled["y_h1"].values, pooled["g"].values
    oof = np.zeros(len(pooled))
    for tr, te in GroupKFold(5).split(X, y, g):
        m = _make_pipeline(); m.fit(X.iloc[tr], y[tr]); oof[te] = m.predict_proba(X.iloc[te])[:, 1]
    cv_ap, prev = pr_auc(y, oof), y.mean()
    m = fit([tabs[e] for e in TRAIN_ENCS])
    r = {"win_s": W, "n_train_windows": len(pooled), "cv_prev": prev, "cv_prauc": cv_ap, "cv_lift": cv_ap / prev}
    for e in PECORA_ENCS:
        v, s = score(m, tabs[e])
        r[f"{e}_prev_h"] = v.y_h3.mean(); r[f"{e}_ap_h"] = pr_auc(v.y_h3, s)
        r[f"{e}_ap_h1"] = pr_auc(v.y_h1, s)
        r[f"{e}_prev_p"] = v.y_p.mean(); r[f"{e}_ap_p"] = pr_auc(v.y_p, s)
        r[f"{e}_f1_h"] = best_f1(v.y_h3, s)[0]
    rows.append(r); print(W, {k: round(v, 3) for k, v in r.items()}, flush=True)
pd.DataFrame(rows).to_csv(f"{OUT}/window_sweep.csv", index=False)

# ---------------- B. training-set size (SPC, leave-one-encounter-out learning curve) ----------------
tabs = {e: feature_table(e, "SPC", 20) for e in SPC_ENCS}
rng = random.Random(0)
rows = []
for hold in SPC_ENCS:
    others = [e for e in SPC_ENCS if e != hold]
    for k in range(1, len(others) + 1):
        subsets = list(itertools.combinations(others, k))
        rng.shuffle(subsets)
        for sub in subsets[:15]:
            m = fit([tabs[e] for e in sub])
            v, s = score(m, tabs[hold])
            ap, prev = pr_auc(v.y_h3, s), v.y_h3.mean()
            rows.append({"hold": hold, "k": k, "train": "+".join(sub), "prev": prev, "ap": ap, "lift": ap / prev,
                         "f1": best_f1(v.y_h3, s)[0],
                         "ap_p": pr_auc(v.y_p, s) if hold in PECORA_ENCS else np.nan})
R = pd.DataFrame(rows); R.to_csv(f"{OUT}/train_size_curve.csv", index=False)
print(R.groupby("k")[["ap", "lift", "f1"]].agg(["mean", "std"]).round(3))
print(R.groupby(["hold", "k"])["lift"].mean().unstack().round(2))
# 4-encounter versus 6-encounter training on E6-E8 only (the Pecora-evaluable ones)
print(R[R.hold.isin(PECORA_ENCS)].groupby(["hold", "k"])[["ap", "ap_p"]].mean().round(3))
