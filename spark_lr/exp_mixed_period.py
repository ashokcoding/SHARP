"""SPAN-I-only early/late experiments (R3, R4a, R4b).

Early = E2,E4,E5,E6,E7,E8 ; Late = E9..E24 (E1 SPAN-I has no usable coverage).
All windows use native-cadence SPAN-I moments. Train labels: Huang Quality-1 events (paper default).
Score: window-level PR-AUC against Huang (all quality) on each test encounter, reported as lift over prevalence.
"""
import random, sys
from spark_lr.robustness import *

W = int(sys.argv[1]) if len(sys.argv) > 1 else 60
EARLY = ["E2", "E4", "E5", "E6", "E7", "E8"]
LATE_ = LATE
ALL = EARLY + LATE_
tabs = {e: feature_table(e, "SPANI", W) for e in ALL}
MINPOS = 10   # skip test encounters with fewer than this many positive windows


def evaluate(train, tests, feats=feat.FEATURE_COLUMNS):
    m = fit([tabs[e] for e in train], "y_h1", feats)
    out = {}
    for e in tests:
        v, s = score(m, tabs[e], feats)
        if v.y_h3.sum() < MINPOS:
            continue
        ap, prev = pr_auc(v.y_h3, s), v.y_h3.mean()
        out[e] = (ap, prev, ap / prev, best_f1(v.y_h3, s)[0])
    return out


def summarize(res_list, tests_sets):
    """mean (over draws and test encounters) lift for each test set"""
    rows = {}
    for name, es in tests_sets.items():
        L, A, F = [], [], []
        for r in res_list:
            vals = [r[e] for e in es if e in r]
            if vals:
                L.append(np.mean([v[2] for v in vals])); A.append(np.mean([v[0] for v in vals])); F.append(np.mean([v[3] for v in vals]))
        rows[name] = (np.mean(L), np.std(L), np.mean(A), np.mean(F), len(L), np.std(A), np.std(F))
    return rows


rng = random.Random(1)
designs = {}

# (i) Early-only training (the paper's Sec. 4.4 design): train E4,E5,E6,E7 -> test everything else
res = [evaluate(["E4", "E5", "E6", "E7"], [e for e in ALL if e not in ("E4", "E5", "E6", "E7")])]
designs["early(E4,5,6,7)->rest"] = (res, {"early_test": ["E2", "E8"], "late_test": LATE_})

# (ii) k early + k late, random draws, test = all remaining
for k_e, k_l, label in [(2, 2, "2e+2l (4 enc)"), (4, 4, "4e+4l (8 enc)"), (3, 3, "3e+3l (6 enc)")]:
    R = []
    for _ in range(25):
        tr = rng.sample(EARLY, k_e) + rng.sample(LATE_, k_l)
        R.append(evaluate(tr, [e for e in ALL if e not in tr]))
    designs[label] = (R, {"early_test": EARLY, "late_test": LATE_})

# (iii) late-only training: 4 and 8 late encounters
for k, label in [(4, "4 late (4 enc)"), (8, "8 late (8 enc)")]:
    R = []
    for _ in range(25):
        tr = rng.sample(LATE_, k)
        R.append(evaluate(tr, [e for e in ALL if e not in tr]))
    designs[label] = (R, {"early_test": EARLY, "late_test": LATE_})

# (iv) early-only training, random 4 of the 6 early (matched count to the mixed 4-encounter case)
R = []
import itertools
for tr in itertools.combinations(EARLY, 4):
    R.append(evaluate(list(tr), [e for e in ALL if e not in tr]))
designs["4 early (4 enc)"] = (R, {"early_test": EARLY, "late_test": LATE_})

# (v) leave-one-encounter-out, train on all other 20
R = []
for h in ALL:
    R.append(evaluate([e for e in ALL if e != h], [h]))
designs["LOEO (all others)"] = (R, {"early_test": EARLY, "late_test": LATE_})

rows = []
for name, (res_list, tsets) in designs.items():
    s = summarize(res_list, tsets)
    for ts, (ml, sl, ma, mf, n, sa, sf) in s.items():
        rows.append({"design": name, "test": ts, "lift": ml, "lift_sd_over_draws": sl, "prauc": ma, "bestF1": mf, "n_draws": n, "prauc_sd": sa, "bestF1_sd": sf})
        print(f"{name:24s} {ts:11s} lift={ml:5.2f} (sd {sl:4.2f})  PR-AUC={ma:5.3f}+-{sa:4.3f}  F1={mf:5.3f}+-{sf:4.3f}  n={n}", flush=True)
pd.DataFrame(rows).to_csv(f"spark_lr/results/mixed_period_spani_w{W}.csv", index=False)

# per-encounter table for the early-only vs mixed (4e+4l) designs, to show which late encounters improve
per = {}
for name in ("early(E4,5,6,7)->rest", "2e+2l (4 enc)", "4e+4l (8 enc)", "LOEO (all others)"):
    R = designs[name][0]
    d = {}
    for e in ALL:
        v = [r[e][2] for r in R if e in r]
        d[e] = np.mean(v) if v else np.nan
    per[name] = d
P = pd.DataFrame(per); P["prev"] = [tabs[e][tabs[e].valid].y_h3.mean() for e in P.index]
print(P.round(2).to_string()); P.to_csv(f"spark_lr/results/mixed_period_spani_w{W}_per_enc.csv")
