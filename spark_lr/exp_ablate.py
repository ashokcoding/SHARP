"""Instrument comparison (R3), feature ablations / simple baselines (R3, R10), catalog agreement and label quality (R7)."""
import itertools, random
from spark_lr.robustness import *
from sklearn.metrics import cohen_kappa_score
OUT = "spark_lr/results"
FC = feat.FEATURE_COLUMNS
FOV = ["mean_v_trans", "std_v_trans", "mean_va"]          # features carried by SPAN-I bulk velocity / density
SUBSETS = {
    "full (9)": FC,
    "no FoV-sensitive (6)": [c for c in FC if c not in FOV],
    "B-field only (3)": ["frac_z", "cv_bmag", "rms_dB"],
    "frac_z only (1)": ["frac_z"],
}

# ---------- D. SPC vs SPAN-I on the same days (W = 60 s) ----------
W = 60
spc = {e: feature_table(e, "SPC", W) for e in SPC_ENCS}
spi = {e: feature_table(e, "SPANI", W) for e in ["E2", "E4", "E5", "E6", "E7", "E8"]}
print("== D1. feature agreement SPC vs SPAN-I (aligned 60 s windows)")
rows = []
for e in ["E6", "E7", "E8"]:
    a = spc[e][spc[e].valid].sort_values("win_start").copy(); b = spi[e].sort_values("win_start").copy()
    a["win_start"] = a["win_start"].astype("datetime64[ns]"); b["win_start"] = b["win_start"].astype("datetime64[ns]")
    m = pd.merge_asof(a, b, on="win_start", suffixes=("_spc", "_spi"), direction="nearest", tolerance=pd.Timedelta("10s"))
    m = m.dropna(subset=["frac_z_spi"])
    for c in FC:
        x, y = m[f"{c}_spc"], m[f"{c}_spi"]
        rows.append({"enc": e, "feature": c, "spearman": x.corr(y, method="spearman"), "median_ratio_spi_over_spc": float(np.nanmedian(y / x.replace(0, np.nan)))})
Dd = pd.DataFrame(rows); Dd.to_csv(f"{OUT}/instrument_feature_agreement.csv", index=False)
print(Dd.pivot(index="feature", columns="enc", values="spearman").round(2))
print(Dd.pivot(index="feature", columns="enc", values="median_ratio_spi_over_spc").round(2))

print("== D2. model PR-AUC vs Huang(all Q): SPC-trained on SPC test, SPC-trained on SPAN-I test, SPAN-I-trained on SPAN-I test (W=60)")
mS = fit([spc[e] for e in TRAIN_ENCS]); mI = fit([spi[e] for e in ["E2", "E4", "E5"]])
rows = []
for e in ["E6", "E7", "E8"]:
    v1, s1 = score(mS, spc[e]); v2, s2 = score(mS, spi[e]); v3, s3 = score(mI, spi[e])
    rows.append({"enc": e, "prev_spc": v1.y_h3.mean(), "ap_spcmodel_spc": pr_auc(v1.y_h3, s1),
                 "prev_spi": v2.y_h3.mean(), "ap_spcmodel_spi": pr_auc(v2.y_h3, s2), "ap_spimodel_spi": pr_auc(v3.y_h3, s3)})
Dm = pd.DataFrame(rows); Dm.to_csv(f"{OUT}/instrument_model.csv", index=False); print(Dm.round(3))

# ---------- E. feature ablations and the z baseline ----------
W = 20
tabs = {e: feature_table(e, "SPC", W) for e in SPC_ENCS}
print("== E1. SPC, train E1,2,4,5 (20 s), test E6-8; PR-AUC vs Huang(all Q) | vs Pecora")
rows = []
for name, cols in SUBSETS.items():
    m = fit([tabs[e] for e in TRAIN_ENCS], "y_h1", cols)
    r = {"model": name}
    for e in PECORA_ENCS:
        v, s = score(m, tabs[e], cols)
        r[f"{e}_ap_h"] = pr_auc(v.y_h3, s); r[f"{e}_ap_p"] = pr_auc(v.y_p, s); r[f"{e}_f1_h"] = best_f1(v.y_h3, s)[0]
    rows.append(r)
# raw z-fraction score (no fitting at all)
r = {"model": "frac_z raw score (no fit)"}
for e in PECORA_ENCS:
    v = tabs[e][tabs[e].valid]
    r[f"{e}_ap_h"] = pr_auc(v.y_h3, v.frac_z); r[f"{e}_ap_p"] = pr_auc(v.y_p, v.frac_z); r[f"{e}_f1_h"] = best_f1(v.y_h3, v.frac_z)[0]
rows.append(r)
prev = {"model": "prevalence"}
for e in PECORA_ENCS:
    v = tabs[e][tabs[e].valid]; prev[f"{e}_ap_h"] = v.y_h3.mean(); prev[f"{e}_ap_p"] = v.y_p.mean()
rows.append(prev)
Ea = pd.DataFrame(rows); Ea.to_csv(f"{OUT}/ablation_spc.csv", index=False); print(Ea.round(3).to_string())

print("== E2. SPAN-I (60 s): train E2,4,5,6,7,8, test late E9-E24 (>=10 pos windows); mean PR-AUC / mean best-F1")
spi_all = {e: feature_table(e, "SPANI", 60) for e in ["E2", "E4", "E5", "E6", "E7", "E8"] + LATE}
rows = []
for name, cols in SUBSETS.items():
    m = fit([spi_all[e] for e in ["E2", "E4", "E5", "E6", "E7", "E8"]], "y_h1", cols)
    aps, f1s = [], []
    for e in LATE:
        v, s = score(m, spi_all[e], cols)
        if v.y_h3.sum() >= 10: aps.append(pr_auc(v.y_h3, s)); f1s.append(best_f1(v.y_h3, s)[0])
    rows.append({"model": name, "mean_ap_late": np.mean(aps), "mean_f1_late": np.mean(f1s), "n_enc": len(aps)})
aps, f1s = [], []
for e in LATE:
    v = spi_all[e][spi_all[e].valid]
    if v.y_h3.sum() >= 10: aps.append(pr_auc(v.y_h3, v.frac_z)); f1s.append(best_f1(v.y_h3, v.frac_z)[0])
rows.append({"model": "frac_z raw score (no fit)", "mean_ap_late": np.mean(aps), "mean_f1_late": np.mean(f1s), "n_enc": len(aps)})
Eb = pd.DataFrame(rows); Eb.to_csv(f"{OUT}/ablation_spani_late.csv", index=False); print(Eb.round(3).to_string())

# ---------- F. catalog agreement and label quality ----------
print("== F1. window-level agreement between catalogs (SPC grid, valid windows)")
rows = []
for e in PECORA_ENCS:
    v = tabs[e][tabs[e].valid]; h, p = v.y_h3.values, v.y_p.values
    rows.append({"enc": e, "n": len(v), "huang_pos": int(h.sum()), "pecora_pos": int(p.sum()), "both": int((h & p).sum()),
                 "P(Pecora|Huang)": (h & p).sum() / max(h.sum(), 1), "P(Huang|Pecora)": (h & p).sum() / max(p.sum(), 1),
                 "kappa": cohen_kappa_score(h, p),
                 "frac_z>0 | Huang": (v.frac_z[h == 1] > 0).mean(), "frac_z>0 | not Huang": (v.frac_z[h == 0] > 0).mean(),
                 "frac_z>0 | Pecora": (v.frac_z[p == 1] > 0).mean()})
Fa = pd.DataFrame(rows); Fa.to_csv(f"{OUT}/catalog_agreement.csv", index=False); print(Fa.round(3).T.to_string())

print("== F2. effect of the training-label quality cut (SPC, W=20); eval vs Huang Q<=3 / Q1 / Pecora")
rows = []
for lab in ("y_h1", "y_h2", "y_h3"):
    m = fit([tabs[e] for e in TRAIN_ENCS], lab)
    r = {"train_labels": lab}
    for e in PECORA_ENCS:
        v, s = score(m, tabs[e])
        r[f"{e}_Q3"] = pr_auc(v.y_h3, s); r[f"{e}_Q1"] = pr_auc(v.y_h1, s); r[f"{e}_Pec"] = pr_auc(v.y_p, s)
    r["train_prev"] = pd.concat([tabs[e][tabs[e].valid] for e in TRAIN_ENCS])[lab].mean()
    rows.append(r)
Fb = pd.DataFrame(rows); Fb.to_csv(f"{OUT}/label_quality.csv", index=False); print(Fb.round(3).T.to_string())
