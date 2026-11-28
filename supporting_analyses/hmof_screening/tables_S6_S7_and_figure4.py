"""Separation performance of the 351 hMOFs from the ML-predicted uptakes.

Builds Table S6 (VSA), Table S7 (PSA) and Figure 4 from the six hMOF prediction files that
the training notebooks write to outputs/hmof_predictions/, and the hMOF pore geometry in
data/hmof_351.csv. Predictions below 0.0001 mol/kg are raised to 0.0001, as in the
screening notebook. The metrics are

  selectivity      S = (q_CO2 / q_H2) / (y_CO2 / y_H2), with y_CO2 = 0.2 and y_H2 = 0.8
  working capacity dN = q_CO2(P_ads) - q_CO2(P_des)
  R%               dN / q_CO2(P_ads) x 100
  APS              S x dN
  VSA: adsorption 1 bar, desorption 0.1 bar.  PSA: adsorption 10 bar, desorption 1 bar.

The script checks every metric against its definition and stops if one disagrees.
Tables S6 and S7 keep the MOFs with R% > 80 and list the 50 with the highest APS.

Run the six training notebooks first, then from the repository root:
    python supporting_analyses/hmof_screening/tables_S6_S7_and_figure4.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
RES.mkdir(exist_ok=True)
ROOT = HERE.parents[1]
PRED = ROOT / "outputs" / "hmof_predictions"
FEED = 0.20 / 0.80

files = {
    "CO2_10bar": "Final_evaluation_dataset_10bar_CO2/CO2_10Bar_unseen_predictions.csv",
    "CO2_1bar": "Final_evaluation_dataset_1bar_CO2/CO2_1Bar_unseen_predictions.csv",
    "CO2_01bar": "Final_evaluation_dataset_01bar_CO2/CO2_0.1Bar_unseen_predictions.csv",
    "H2_10bar": "Final_evaluation_dataset_10bar_H2/H2_10Bar_unseen_predictions.csv",
    "H2_1bar": "Final_evaluation_dataset_1bar_H2/H2_1Bar_unseen_predictions.csv",
    "H2_01bar": "Final_evaluation_dataset_01bar_H2/H2_0.1Bar_unseen_predictions.csv",
}
ev = None
for key, rel in files.items():
    path = PRED / rel
    assert path.exists(), f"missing {path}; run the training notebooks first"
    p = pd.read_csv(path)[["mof_id", "y_pred"]].rename(columns={"y_pred": key})
    p[key] = p[key].clip(lower=0.0001)
    ev = p if ev is None else ev.merge(p, on="mof_id", how="outer")

ev["PSA_Working_Cap_CO2"] = ev.CO2_10bar - ev.CO2_1bar
ev["PSA_Selectivity"] = (ev.CO2_10bar / ev.H2_10bar) / FEED
ev["PSA_APS"] = ev.PSA_Working_Cap_CO2 * ev.PSA_Selectivity
ev["PSA_R_Percent"] = ev.PSA_Working_Cap_CO2 / ev.CO2_10bar * 100
ev["VSA_Working_Cap_CO2"] = ev.CO2_1bar - ev.CO2_01bar
ev["VSA_Selectivity"] = (ev.CO2_1bar / ev.H2_1bar) / FEED
ev["VSA_APS"] = ev.VSA_Working_Cap_CO2 * ev.VSA_Selectivity
ev["VSA_R_Percent"] = ev.VSA_Working_Cap_CO2 / ev.CO2_1bar * 100

hmof = pd.read_csv(ROOT / "data" / "hmof_351.csv")
assert set(ev.mof_id) <= set(hmof.mof_id), "predictions for MOFs that are not in data/hmof_351.csv"
geo = hmof.set_index("mof_id").rename(columns={"Porosity": "porosity"})

checks = {
    "VSA_Selectivity": (ev.CO2_1bar / ev.H2_1bar) / FEED,
    "PSA_Selectivity": (ev.CO2_10bar / ev.H2_10bar) / FEED,
    "VSA_Working_Cap_CO2": ev.CO2_1bar - ev.CO2_01bar,
    "PSA_Working_Cap_CO2": ev.CO2_10bar - ev.CO2_1bar,
}
checks["VSA_R_Percent"] = checks["VSA_Working_Cap_CO2"] / ev.CO2_1bar * 100
checks["PSA_R_Percent"] = checks["PSA_Working_Cap_CO2"] / ev.CO2_10bar * 100
checks["VSA_APS"] = checks["VSA_Selectivity"] * checks["VSA_Working_Cap_CO2"]
checks["PSA_APS"] = checks["PSA_Selectivity"] * checks["PSA_Working_Cap_CO2"]
for col, val in checks.items():
    assert np.allclose(ev[col], val, rtol=1e-6, equal_nan=True), f"{col} does not match its definition"
print(f"{len(ev)} hMOFs, every metric matches its definition")

for cycle, num in (("VSA", "S6"), ("PSA", "S7")):
    a, s, w, r = f"{cycle}_APS", f"{cycle}_Selectivity", f"{cycle}_Working_Cap_CO2", f"{cycle}_R_Percent"
    top = ev[ev[r] > 80].nlargest(50, a)
    t = top[["mof_id", a, s, w, r]].rename(
        columns={a: "APS (Mol/kg)", s: "Sads,mix", w: "WC", r: "R%"})
    t = t.join(geo[["PLD", "LCD", "ASA_A^2", "porosity"]], on="mof_id").round(3)
    assert t.notna().all().all(), f"geometry missing for some {cycle} MOFs"
    t.to_csv(RES / f"Table{num}_{cycle}.csv", index=False)
    print(f"Table {num} ({cycle}): {len(t)} rows, top APS {t.iloc[0, 1]:.3f} ({t.iloc[0, 0]})")

style = {"c": "#006400", "s": 35, "edgecolors": "black", "linewidths": 0.8, "alpha": 0.9}
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
panels = [
    (axes[0, 0], "VSA_Working_Cap_CO2", "VSA_Selectivity", r"$\Delta N_{CO_{2}}$ (mol/kg)", r"$S_{CO_{2}/H_{2}}$", "(a) VSA"),
    (axes[0, 1], "PSA_Working_Cap_CO2", "PSA_Selectivity", r"$\Delta N_{CO_{2}}$ (mol/kg)", r"$S_{CO_{2}/H_{2}}$", "(b) PSA"),
    (axes[1, 0], "VSA_APS", "VSA_R_Percent", "APS (mol/kg)", "R%", "(c) VSA"),
    (axes[1, 1], "PSA_APS", "PSA_R_Percent", "APS (mol/kg)", "R%", "(d) PSA"),
]
for i, (ax, x, y, xl, yl, tag) in enumerate(panels):
    ax.scatter(ev[x], ev[y], label="ML for hMOFs" if i == 0 else None, **style)
    ax.set_xlabel(xl, fontsize=20); ax.set_ylabel(yl, fontsize=20)
    ax.set_xlim(left=0)
    ax.set_ylim(0, 105) if y.endswith("R_Percent") else ax.set_ylim(bottom=0)
    ax.text(0.03, 0.95, tag, transform=ax.transAxes, fontsize=20, verticalalignment="top")
    ax.tick_params(axis="both", labelsize=12, width=1.5)
    for sp in ax.spines.values():
        sp.set_linewidth(1.5)
plt.tight_layout(pad=3.0)
fig.legend(loc="upper center", bbox_to_anchor=(0.5, 1.05), ncol=1, fontsize=14, frameon=False)
fig.savefig(RES / "Figure4.png", dpi=300, bbox_inches="tight")
