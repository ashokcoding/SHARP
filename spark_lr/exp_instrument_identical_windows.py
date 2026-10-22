"""SPC vs SPAN-I feature agreement on *identical* 60 s windows (Encounters 6-8).

For each valid SPC window, the SPAN-I features are computed from the SPAN-I samples whose
timestamps fall inside the same [win_start, win_end] interval, with the same feature code.
Also reports the fitted sign of the single-feature (rotation fraction) logistic model.
"""
from spark_lr.robustness import *
import spark_lr.features as feat

W = 60
rows, out = [], []
for e in ["E6", "E7", "E8"]:
    spc = feature_table(e, "SPC", W); spc = spc[spc.valid].reset_index(drop=True)
    raw = load_raw(e, "SPANI")
    df = raw.set_index(pd.to_datetime(raw["Datetime"]))
    d = feat.add_z(feat.compute_rolling_background(df, 180.0))
    idx = d.index.values.astype("datetime64[ns]")
    ws = spc.win_start.values.astype("datetime64[ns]"); we = spc.win_end.values.astype("datetime64[ns]")
    s0 = np.searchsorted(idx, ws, "left"); e0 = np.searchsorted(idx, we, "right")
    recs = []
    for k, (a, b) in enumerate(zip(s0, e0)):
        if b - a >= 5:
            r = feat.features_for_window(d, a, b); r["k"] = k; recs.append(r)
    R = pd.DataFrame(recs).set_index("k")
    S = spc.loc[R.index]
    for c in feat.FEATURE_COLUMNS:
        out.append({"enc": e, "feature": c, "spearman": S[c].corr(R[c], method="spearman"),
                    "n_windows": len(R)})
    print(e, "identical windows:", len(R), "of", len(spc), "| frac_z==0 SPC %.3f SPAN-I %.3f" % ((S.frac_z == 0).mean(), (R.frac_z == 0).mean()))
O = pd.DataFrame(out); O.to_csv("spark_lr/results/instrument_feature_agreement_identical_windows.csv", index=False)
print(O.pivot(index="feature", columns="enc", values="spearman").round(2))

# sign of the single-feature fit
tabs = [feature_table(e, "SPC", 20) for e in TRAIN_ENCS]
m = fit(tabs, "y_h1", ["frac_z"])
print("single-feature logistic coefficient (standardized):", m.named_steps["logisticregression"].coef_[0])
