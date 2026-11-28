"""Models with and without the Henry constants (Table S8).

Nested cross-validation on the 2,579 MOSAEC-DB MOFs for each gas and pressure:
  outer loop: 5 folds, stratified on 10 equal-frequency bins of the target,
              used only to estimate the error
  inner loop: 5-fold randomised search over XGBoost hyperparameters,
              run inside each outer training fold

Two feature sets go through the same protocol:
  FULL      structural and chemical descriptors plus both Henry constants (15)
  NO_HENRY  structural and chemical descriptors only (13)

Run from the repository root:
    python supporting_analyses/henry_constant_ablation/ablation_nested_cv.py
About an hour on a laptop. Seeds are fixed at 42.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, StratifiedKFold
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)

SEED, N_OUTER, N_INNER, N_ITER = 42, 5, 5, 20

STRUCTURAL = ["ASA_A^2", "LCD", "PLD", "LCD/PLD_ratio", "PV_cm3g", "Porosity"]
CHEMICAL = ["C%", "H%", "N%", "O%", "Metal%", "Halogen%", "TDU"]
HENRY = ["CO2-HK (mol/kg/pa)", "H2-HK (mol/kg/pa)"]

TARGETS = [
    ("CO2", "0.1 bar", "CO2_01bar (mol/kg)"),
    ("CO2", "1 bar", "CO2_1bar (mol/kg)"),
    ("CO2", "10 bar", "CO2_10bar (mol/kg)"),
    ("H2", "0.1 bar", "H2_01bar (mol/kg)"),
    ("H2", "1 bar", "H2_1bar (mol/kg)"),
    ("H2", "10 bar", "H2_10bar (mol/kg)"),
]

PARAM_SPACE = {
    "n_estimators": [200, 300, 500, 800],
    "max_depth": [3, 4, 5, 6, 8],
    "learning_rate": [0.01, 0.03, 0.05, 0.1],
    "subsample": [0.6, 0.8, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "min_child_weight": [1, 3, 5, 10],
    "reg_lambda": [0.1, 1.0, 5.0, 10.0],
}


def quantile_bins(y, n_bins=10):
    """Equal-frequency bins of a continuous target, used to balance the outer folds."""
    ranks = pd.Series(y).rank(method="first")
    return pd.qcut(ranks, q=n_bins, labels=False).to_numpy()


def nested_cv(X, y, tag):
    outer = StratifiedKFold(n_splits=N_OUTER, shuffle=True, random_state=SEED)
    rows = []
    for fold, (tr, te) in enumerate(outer.split(X, quantile_bins(y)), start=1):
        search = RandomizedSearchCV(
            XGBRegressor(tree_method="hist", random_state=SEED, n_jobs=1),
            PARAM_SPACE, n_iter=N_ITER,
            cv=KFold(n_splits=N_INNER, shuffle=True, random_state=SEED),
            scoring="r2", random_state=SEED, n_jobs=-1, refit=True,
        )
        search.fit(X[tr], y[tr])
        pred = search.best_estimator_.predict(X[te])
        rows.append({
            "fold": fold,
            "r2": r2_score(y[te], pred),
            "mae": mean_absolute_error(y[te], pred),
            "rmse": float(np.sqrt(mean_squared_error(y[te], pred))),
            "inner_best_r2": search.best_score_,
            "best_params": json.dumps(search.best_params_),
        })
        print(f"  [{tag}] fold {fold}/{N_OUTER}  R2 = {rows[-1]['r2']:.4f}", flush=True)
    return pd.DataFrame(rows)


def main():
    df = pd.read_csv(ROOT / "data" / "mosaec_2579.csv")
    sets = {"FULL": STRUCTURAL + CHEMICAL + HENRY, "NO_HENRY": STRUCTURAL + CHEMICAL}
    summary, per_fold = [], []
    for gas, press, col in TARGETS:
        for name, feats in sets.items():
            sub = df[feats + [col]].dropna()
            X, y = sub[feats].to_numpy(float), sub[col].to_numpy(float)
            tag = f"{gas} {press} {name}"
            print(f"\n{tag}  (n = {len(sub)}, features = {len(feats)})", flush=True)
            t0 = time.time()
            res = nested_cv(X, y, tag)
            res.insert(0, "feature_set", name)
            res.insert(0, "pressure", press)
            res.insert(0, "gas", gas)
            per_fold.append(res)
            summary.append({
                "gas": gas, "pressure": press, "feature_set": name,
                "n_mofs": len(sub), "n_features": len(feats),
                "nested_r2_mean": res["r2"].mean(), "nested_r2_sd": res["r2"].std(ddof=1),
                "nested_mae_mean": res["mae"].mean(), "nested_rmse_mean": res["rmse"].mean(),
                "runtime_s": round(time.time() - t0, 1),
            })

    s = pd.DataFrame(summary)
    s.to_csv(OUT / "nested_cv_results.csv", index=False)
    pd.concat(per_fold).to_csv(OUT / "nested_cv_per_fold.csv", index=False)
    piv = s.pivot_table(index=["gas", "pressure"], columns="feature_set", values="nested_r2_mean")
    piv["drop_in_R2"] = piv["FULL"] - piv["NO_HENRY"]
    piv.to_csv(OUT / "ablation_summary.csv")
    print("\n" + piv.round(4).to_string())


if __name__ == "__main__":
    main()
