"""Structure-only model tested on unseen hypothetical MOFs from MOFX-DB (Figure S9).

A model with no Henry constants (13 structural and chemical descriptors) is trained on the
2,579 MOSAEC-DB MOFs and used to predict CO2 uptake at 0.1 bar and 298 K for 169 hMOF
structures from MOFX-DB that are not in our own 351-structure hMOF set.

The MOFX-DB uptakes were simulated with a different force field and charge scheme from ours,
so this is a check of how well the model transfers, not a validation against our own GCMC.

Run from the repository root:
    python supporting_analyses/external_test_mofxdb/external_test.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV
from xgboost import XGBRegressor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RES = HERE / "results"
RES.mkdir(exist_ok=True)
SEED = 42

FEATS = ["ASA_A^2", "LCD", "PLD", "LCD/PLD_ratio", "PV_cm3g", "Porosity",
         "C%", "H%", "N%", "O%", "Metal%", "Halogen%", "TDU"]
TARGET = "CO2_01bar (mol/kg)"
EXT_TARGET = "CO2_01bar_MOFXDB (mol/kg)"

ext = pd.read_csv(HERE / "data" / "external_set_169.csv")
tr = pd.read_csv(ROOT / "data" / "mosaec_2579.csv")[FEATS + [TARGET]].dropna()
print(f"training set: {len(tr)} MOFs | external set: {len(ext)} hMOFs")

PARAM = {"n_estimators": [200, 300, 500, 800], "max_depth": [3, 4, 5, 6, 8],
         "learning_rate": [0.01, 0.03, 0.05, 0.1], "subsample": [0.6, 0.8, 1.0],
         "colsample_bytree": [0.6, 0.8, 1.0], "min_child_weight": [1, 3, 5, 10],
         "reg_lambda": [0.1, 1.0, 5.0, 10.0]}
search = RandomizedSearchCV(
    XGBRegressor(tree_method="hist", random_state=SEED, n_jobs=1),
    PARAM, n_iter=20, cv=KFold(5, shuffle=True, random_state=SEED),
    scoring="r2", random_state=SEED, n_jobs=-1, refit=True)
search.fit(tr[FEATS].to_numpy(float), tr[TARGET].to_numpy(float))

ext["y_true"] = ext[EXT_TARGET]
ext["y_pred"] = search.best_estimator_.predict(ext[FEATS].to_numpy(float))
r2 = r2_score(ext["y_true"], ext["y_pred"])
mae = mean_absolute_error(ext["y_true"], ext["y_pred"])
rmse = float(np.sqrt(mean_squared_error(ext["y_true"], ext["y_pred"])))
spear = ext[["y_true", "y_pred"]].corr(method="spearman").iloc[0, 1]

ext[["mof_id", "y_true", "y_pred"]].to_csv(RES / "external_test_predictions.csv", index=False)
txt = (f"Structure-only model, CO2 at 0.1 bar and 298 K\n"
       f"  training set        : {len(tr)} MOFs (MOSAEC-DB), inner CV R2 {search.best_score_:.4f}\n"
       f"  external set        : {len(ext)} hMOFs (MOFX-DB)\n"
       f"  R2                  : {r2:.4f}\n"
       f"  MAE (mol/kg)        : {mae:.4f}\n"
       f"  RMSE (mol/kg)       : {rmse:.4f}\n"
       f"  Spearman rank corr. : {spear:.4f}\n"
       f"  mean uptake, external : {ext['y_true'].mean():.3f} mol/kg\n"
       f"  mean uptake, training : {tr[TARGET].mean():.3f} mol/kg\n")
(RES / "external_test_summary.txt").write_text(txt)
print(txt)

fig, ax = plt.subplots(figsize=(4.2, 4.0))
lim = max(ext["y_true"].max(), ext["y_pred"].max()) * 1.08
ax.plot([0, lim], [0, lim], color="#333333", lw=1.1, ls="--", zorder=1)
ax.scatter(ext["y_true"], ext["y_pred"], s=34, color="#14607A", edgecolor="#0F2A44", alpha=0.8, zorder=2)
ax.set_xlim(0, lim); ax.set_ylim(0, lim)
ax.set_xlabel("GCMC CO$_2$ uptake, MOFX-DB (mol/kg)", fontsize=10)
ax.set_ylabel("Predicted CO$_2$ uptake (mol/kg)", fontsize=10)
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(labelsize=9, width=0.9)
fig.tight_layout()
fig.savefig(RES / "FigureS9_parity.png", dpi=300, bbox_inches="tight", facecolor="white")
