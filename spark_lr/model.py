"""Train SPARK once on the pooled E1/E2/E4/E5 table, freeze it.

Fixes vs. the original notebook:
  - one model fit on the full pooled set, not one model retrained per encounter
  - threshold tuned on out-of-fold (OOF) predictions across all 5 CV folds,
    not on a single ad hoc validation split
  - PR-AUC computed from OOF predictions, so it is a genuine cross-validated
    estimate rather than an in-sample number
"""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, classification_report, precision_recall_curve
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from spark_lr.features import FEATURE_COLUMNS


def _make_pipeline():
    # solver='liblinear' explicitly: sklearn 1.9.0's default lbfgs/newton-cg solvers
    # throw spurious RuntimeWarnings (divide by zero / overflow in their newer
    # array-API matmul path) on this data, though the fitted coefficients end up
    # identical either way. liblinear converges cleanly with no such warnings.
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0, solver="liblinear"),
    )


def train_once(pooled: pd.DataFrame, n_splits: int = 5):
    """Trains SPARK once on all valid pooled windows, with grouped CV for an
    honest performance estimate and threshold tuning. Returns the final frozen
    model (refit on all valid data), the feature column order, the tuned
    threshold, and a dict of diagnostics (fold reports, OOF probabilities, PR-AUC).
    """
    df = pooled[pooled["valid"]].reset_index(drop=True)
    X = df[FEATURE_COLUMNS]
    y = df["label"].values
    groups = df["group"].values

    cv = GroupKFold(n_splits=n_splits)
    oof_proba = np.zeros(len(df))
    fold_reports = []

    for fold, (tr, te) in enumerate(cv.split(X, y, groups), 1):
        model = _make_pipeline()
        model.fit(X.iloc[tr], y[tr])
        proba = model.predict_proba(X.iloc[te])[:, 1]
        oof_proba[te] = proba

        yhat = (proba >= 0.5).astype(int)
        rep_text = classification_report(y[te], yhat, digits=3, zero_division=0)
        rep_dict = classification_report(y[te], yhat, digits=3, output_dict=True, zero_division=0)
        fold_reports.append({"fold": fold, "text": rep_text, "dict": rep_dict})
        print(f"--- Fold {fold} ---")
        print(rep_text)

    prec, rec, thr = precision_recall_curve(y, oof_proba)
    f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    best_idx = int(np.nanargmax(f1))
    tau = float(thr[best_idx])
    pr_auc = float(average_precision_score(y, oof_proba))

    print(f"\nOut-of-fold PR-AUC: {pr_auc:.3f}")
    print(f"Chosen threshold (max F1 on OOF): tau = {tau:.3f}")

    final_model = _make_pipeline()
    final_model.fit(X, y)

    lr = final_model.named_steps["logisticregression"]
    coefs = dict(zip(FEATURE_COLUMNS, lr.coef_[0]))
    print("\n--- Feature Coefficients (final model, standardized inputs) ---")
    for name, c in sorted(coefs.items(), key=lambda kv: abs(kv[1]), reverse=True):
        print(f"{name:15s}: {c:+.4f}")

    artifacts = {
        "fold_reports": fold_reports,
        "oof_proba": oof_proba,
        "y": y,
        "groups": groups,
        "pr_auc": pr_auc,
        "coefficients": coefs,
    }
    return final_model, FEATURE_COLUMNS, tau, artifacts
