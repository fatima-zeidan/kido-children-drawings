"""
Trains the models used by the app (app.py) and saves them to models/app_model.joblib.

Run once, after notebooks 01, 02 and 04:
    python train_app_model.py

Everything is fitted on the official training split only. The test split is used
once at the end to report how well the app's model works, and those numbers are
shown on the app's "How to use this responsibly" page.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, recall_score, precision_score
from sklearn.model_selection import StratifiedGroupKFold

import kido_models as km

SEED = 42
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
DATA, MODELS = ROOT / "data", ROOT / "models"


def main():
    sfx = "" if (DATA / "features_clean.csv").exists() else "_mock"
    if sfx:
        print("WARNING: data/features_clean.csv not found, using the mock data. The app will work, "
              "but its results mean nothing.")
    df = pd.read_csv(DATA / f"features_clean{sfx}.csv")
    decisions = json.loads((DATA / f"selected_features{sfx}.json").read_text())
    feats, transform = decisions["features"], decisions["transformation"]
    tuned = km.load_tuning(DATA, sfx)

    train = df[df.split == "train"].reset_index(drop=True)
    test = df[df.split == "test"].reset_index(drop=True)
    X_tr, y_tr, g_tr = train[feats], (train.emotion == "Sadness").astype(int).values, train.student.values
    X_te, y_te = test[feats], (test.emotion == "Sadness").astype(int).values
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X_tr, y_tr, g_tr))

    # main model: the final SVM of notebook 04, with isotonic calibration (as in notebook 05)
    def calibrated():
        return CalibratedClassifierCV(km.build("SVM (RBF)", tuned, transform), method="isotonic", cv=folds)

    print("fitting the calibrated SVM ...")
    oof = np.zeros(len(train))
    for tr, va in folds:   # out-of-fold probabilities for choosing the thresholds
        inner = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X_tr.iloc[tr], y_tr[tr], g_tr[tr]))
        m = CalibratedClassifierCV(km.build("SVM (RBF)", tuned, transform), method="isotonic", cv=inner)
        oof[va] = m.fit(X_tr.iloc[tr], y_tr[tr]).predict_proba(X_tr.iloc[va])[:, 1]
    svm = calibrated().fit(X_tr, y_tr)

    # screening threshold: the highest threshold that still catches >= 85 % of sad drawings (training OOF)
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    recalls = np.array([recall_score(y_tr, (oof >= t).astype(int)) for t in grid])
    screen_thr = float(grid[recalls >= 0.85].max()) if (recalls >= 0.85).any() else 0.5
    # "not sure" band: the model decides only the more confident half of the training drawings
    unsure_margin = float(np.quantile(np.abs(oof - 0.5), 0.5))

    # explainer: logistic regression, whose score is an exact sum of feature contributions
    print("fitting the logistic regression used for explanations ...")
    lr = km.build("Logistic regression", tuned, transform).fit(X_tr, y_tr)

    # reference values from the training drawings, for the scan check and the comparisons
    ref = {
        "brightness_p01": float(train["col_v_mean_all"].quantile(0.01)),
        "brightness_p99": float(train["col_v_mean_all"].quantile(0.99)),
        "coverage_p01": float(train["cmp_ink_coverage"].quantile(0.01)),
        "medians": train[feats].median().to_dict(),
    }

    # report how the app's model does on the test set (used once, nothing is tuned on it)
    p_te = svm.predict_proba(X_te)[:, 1]
    decided = np.abs(p_te - 0.5) >= unsure_margin
    perf = {
        "balanced_accuracy": balanced_accuracy_score(y_te, (p_te >= 0.5).astype(int)),
        "roc_auc": roc_auc_score(y_te, p_te),
        "screen_recall": recall_score(y_te, (p_te >= screen_thr).astype(int)),
        "screen_precision": precision_score(y_te, (p_te >= screen_thr).astype(int), zero_division=0),
        "screen_flagged": float((p_te >= screen_thr).mean()),
        "decided_share": float(decided.mean()),
        "decided_accuracy": float(((p_te >= 0.5).astype(int) == y_te)[decided].mean()) if decided.any() else float("nan"),
        "n_train": int(len(train)), "n_test": int(len(test)),
    }
    # how often the concern lists fire on the KIDO reflections (English translations)
    texts_file = DATA / f"texts_clean{sfx}.csv"
    if texts_file.exists():
        import kido_text as kt
        tx = pd.read_csv(texts_file)
        levels = tx.text_en.fillna("").map(lambda t: {h["level"] for h in kt.concerns(t, "en")})
        perf["kido_reflections"] = int(len(tx))
        perf["kido_flag_today"] = float(levels.map(lambda s: "today" in s).mean())
        perf["kido_flag_soon"] = float(levels.map(lambda s: "soon" in s and "today" not in s).mean())
        tx["flag"] = levels.map(lambda s: "today" if "today" in s else ("soon" if "soon" in s else ""))
        tx[tx.flag != ""][["file", "emotion", "flag", "text_en"]].to_csv(DATA / f"app_flag_examples{sfx}.csv", index=False)

    for k, v in perf.items():
        print(f"  {k:20s} {v:.3f}" if isinstance(v, float) else f"  {k:20s} {v}")

    MODELS.mkdir(exist_ok=True)
    out = MODELS / "app_model.joblib"
    joblib.dump({"svm": svm, "lr": lr, "features": feats, "transformation": transform,
                 "screen_threshold": screen_thr, "unsure_margin": unsure_margin,
                 "reference": ref, "performance": perf, "mock": bool(sfx)}, out)
    print(f"saved {out}  (screening threshold {screen_thr:.2f}, 'not sure' when |P(sad) - 0.5| < {unsure_margin:.2f})")


if __name__ == "__main__":
    sys.exit(main())
