"""Build and cache SPAN-I feature tables (E4-E8 from pre-merged files, E9-E24 from CDFs) at 20 s and 60 s."""
import sys
from spark_lr.robustness import *
for W in (20, 60):
    for e in SPANI_EARLY + LATE:
        try:
            t = feature_table(e, "SPANI", W)
            print(W, e, len(t), int(t.valid.sum()), "nsamp/win", int(t.n_samples.iloc[0]), "Q3 prev", round(t.y_h3.mean(), 3), "Q1 prev", round(t.y_h1.mean(), 3), flush=True)
        except Exception as ex:
            print(W, e, "FAILED", ex, flush=True)
