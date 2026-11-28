"""Write every intermediate table the notebooks read into data/generated/.

The repository ships three data files:
  data/mosaec_2579.csv     descriptors, Henry constants and GCMC results of the MOSAEC-DB MOFs
  data/zeopp_all_4545.csv  raw Zeo++ geometry of every MOSAEC-DB structure before the geometric filter
  data/hmof_351.csv        descriptors, Henry constants and GCMC results of the hMOFs

This script cuts them into the tables the notebooks expect, with the column names and
column order the notebooks use. Derived columns are recomputed from their definitions:
  LCD/PLD_ratio   LCD / PLD
  Wcap_1bar_CO2   CO2 uptake at 1 bar minus CO2 uptake at 0.1 bar (VSA working capacity)
  Wcap_10bar_CO2  CO2 uptake at 10 bar minus CO2 uptake at 1 bar (PSA working capacity)
  R%_1bar_CO2     Wcap_1bar_CO2 / CO2 uptake at 1 bar x 100
  R%_10bar_CO2    Wcap_10bar_CO2 / CO2 uptake at 10 bar x 100
  APS_1bar_CO2    Wcap_1bar_CO2 x sel_1bar
  APS_10bar_CO2   Wcap_10bar_CO2 x sel_10bar

It also creates the empty outputs/ folders the notebooks write into.

Run from anywhere:
    python scripts/make_model_inputs.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
GEN = DATA / "generated"

STRUCT = ["ASA_A^2", "LCD", "PLD", "LCD/PLD_ratio"]
CHEM = ["C%", "H%", "N%", "O%", "Metal%", "Halogen%", "TDU"]
HENRY = {"CO2": "CO2-HK (mol/kg/pa)", "H2": "H2-HK (mol/kg/pa)"}
PORE = ["PV_cm3g", "Porosity"]
DESCRIPTORS = STRUCT + CHEM + [HENRY["CO2"], HENRY["H2"]] + PORE
PRESSURES = [("0.1", "01bar"), ("1", "1bar"), ("10", "10bar")]
LIS_PATH = "Largest included sphere along free sphere path"


def save(df, rel):
    path = GEN / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"  {rel}  ({df.shape[0]} rows, {df.shape[1]} columns)")


def main():
    mos = pd.read_csv(DATA / "mosaec_2579.csv")
    zeo = pd.read_csv(DATA / "zeopp_all_4545.csv")
    hmof = pd.read_csv(DATA / "hmof_351.csv")
    assert mos["mof_id"].is_unique and hmof["mof_id"].is_unique
    print(f"Writing to {GEN}")

    # Zeo++ geometry of all structures, with the column names used by the structural notebook
    zeo_named = zeo.rename(columns={"mof_id": "mof_name",
                                    "Largest included sphere": "LCD",
                                    "Largest free sphere": "PLD"})
    save(zeo_named, "MOFs_Structural_Features.csv")

    # Zeo++ geometry of the MOSAEC-DB set, keyed by the GCMC identifiers (name + "_repeat")
    geo = zeo_named.rename(columns={"mof_name": "zeopp_name"})
    geo["mof_id"] = geo["zeopp_name"] + "_repeat"
    geo = geo[geo["mof_id"].isin(mos["mof_id"])].sort_values("mof_id").reset_index(drop=True)
    assert len(geo) == len(mos), "every MOSAEC-DB MOF must have Zeo++ geometry"
    geo["LCD/PLD_ratio"] = geo["LCD"] / geo["PLD"]
    save(geo[["mof_id", "ASA_A^2", "LCD", "PLD", LIS_PATH, "AV_A^3", "LCD/PLD_ratio"]],
         "Structural_features_clean.csv")

    save(mos[["mof_id"] + CHEM], "crafted_compositional_features_clean.csv")
    save(mos[["mof_id"] + PORE].rename(columns={"mof_id": "MOF_Name"}), "PV_Porevolume_results.csv")
    save(mos[["mof_id"] + DESCRIPTORS], "Final_Model_Features.csv")

    # GCMC targets and the separation metrics derived from them
    y = mos[["mof_id"]].copy()
    for _, tag in PRESSURES:
        y[f"sel_{tag}"] = mos[f"sel_{tag}"]
        y[f"CO2_{tag} (mol/kg)"] = mos[f"CO2_{tag} (mol/kg)"]
        y[f"H2_{tag} (mol/kg)"] = mos[f"H2_{tag} (mol/kg)"]
    y["CO2_HK (mol/kg/pa)"] = mos[HENRY["CO2"]]
    y["H2_HK (mol/kg/pa)"] = mos[HENRY["H2"]]
    y["Wcap_1bar_CO2"] = mos["CO2_1bar (mol/kg)"] - mos["CO2_01bar (mol/kg)"]
    y["Wcap_10bar_CO2"] = mos["CO2_10bar (mol/kg)"] - mos["CO2_1bar (mol/kg)"]
    y["R%_1bar_CO2"] = y["Wcap_1bar_CO2"] / mos["CO2_1bar (mol/kg)"] * 100
    y["R%_10bar_CO2"] = y["Wcap_10bar_CO2"] / mos["CO2_10bar (mol/kg)"] * 100
    y["APS_1bar_CO2"] = y["Wcap_1bar_CO2"] * mos["sel_1bar"]
    y["APS_10bar_CO2"] = y["Wcap_10bar_CO2"] * mos["sel_10bar"]
    save(y, "combined_clean.csv")
    unified = y.copy()
    for _, tag in PRESSURES:
        unified[f"{tag}_CO2 (mol/kg)"] = mos[f"CO2_{tag} (mol/kg)"]
        unified[f"{tag}_H2 (mol/kg)"] = mos[f"H2_{tag} (mol/kg)"]
    save(unified, "Final_Unified_Dataset.csv")

    complete = mos[["mof_id"] + DESCRIPTORS].merge(
        y[["mof_id"] + [c for c in y.columns if c.startswith(("sel_", "CO2_", "H2_")) and "HK" not in c]
          + ["Wcap_1bar_CO2", "Wcap_10bar_CO2"]], on="mof_id")
    save(complete, "Complete_ML_Dataset.csv")

    # One training table per gas and pressure: 14 descriptors, then the uptake
    for gas in ["CO2", "H2"]:
        for p, tag in PRESSURES:
            cols = STRUCT + CHEM + [HENRY[gas]] + PORE + [f"{gas}_{tag} (mol/kg)"]
            save(mos[cols], f"{gas.lower()}_dataset/{p}bar/ML_Training_Data_For_{gas}_Uptake_at_{p}Bar.csv")

    # hMOF descriptor table in the layout of the hMOF descriptor notebook
    save(hmof[["mof_id"] + CHEM + ["ASA_A^2"]].assign(Pv=hmof["PV_cm3g"], porosity=hmof["Porosity"])
         .join(hmof[["LCD", "PLD", "LCD/PLD_ratio"]]), "all_features_descriptors.csv")

    for sub in ["01_structural_features", "02_compositional_features", "03_gcmc_results",
                "04_descriptor_matrix", "05_model_ready_dataset", "06_hmof_descriptors",
                "07_hmof_gcmc_results", "hmof_predictions", "hmof_screening", "metric_models"] + \
               [f"train_{g}_{p}bar" for g in ["co2", "h2"] for p, _ in PRESSURES] + \
               [f"hmof_predictions/Final_evaluation_dataset_{t}_{g}" for g in ["CO2", "H2"] for _, t in PRESSURES]:
        (ROOT / "outputs" / sub).mkdir(parents=True, exist_ok=True)
    print("Done.")


if __name__ == "__main__":
    main()
