# Supporting analyses

Analyses added during peer review. Each folder makes the Supporting Information items listed below. Run every script from the repository root; each writes its tables and figures to a `results/` folder next to it (not tracked).

| Folder | Makes | What it does |
|---|---|---|
| `henry_constant_ablation/` | Table S8 | Nested cross validation of XGBoost models with and without the two Henry constants, for CO2 and H2 uptake at 0.1, 1 and 10 bar |
| `external_test_mofxdb/` | Figure S9 | A structure only model (no Henry constants) trained on the MOSAEC-DB MOFs and tested on unseen hMOFs from MOFX-DB |
| `hmof_screening/` | Tables S6, S7 and Figure 4 | Selectivity, working capacity, R% and APS of the hMOFs from the ML predicted uptakes, and the top MOFs under VSA and PSA |

## henry_constant_ablation

`ablation_nested_cv.py` reads `data/mosaec_2579.csv`. The outer loop (stratified on equal frequency bins of the target) estimates the error; the inner loop (randomised search) tunes XGBoost inside each outer training fold. It takes about an hour and writes the mean R2, MAE and RMSE for each target and feature set, the values per fold with the chosen hyperparameters, and the drop in R2 when the Henry constants are left out.

## external_test_mofxdb

`external_test.py` trains the structure only model on `data/mosaec_2579.csv` and predicts the structures in `data/external_set_169.csv`. That file holds the 13 descriptors we computed for each structure and the CO2 uptake at 0.1 bar and 298 K reported by MOFX-DB. The script writes the predictions, a summary of the scores and the Figure S9 parity plot. MOFX-DB simulated these structures with a different force field and charge scheme, so the comparison tests how well the ranking transfers more than the absolute uptake.

`build_external_set/` shows how the set was made: `1_fetch_mofxdb.py` queries the MOFX-DB API for every structure in the paper's pore window, and `2_zeopp_descriptors.py` computes the descriptors with Zeo++ and pymatgen from the CIF files in `build_external_set/cifs/`. The CIF files and raw API pages are not included; they can be downloaded from MOFX-DB (https://mof.tech.northwestern.edu). Structures already in our hMOF set, outside the pore window after recomputing the pore sizes, without accessible surface at the probe size, or without a reported CO2 point at 0.1 bar were left out.

## hmof_screening

`tables_S6_S7_and_figure4.py` reads the six hMOF prediction files that the training notebooks (08 to 13) write to `outputs/hmof_predictions/`, and the hMOF pore geometry in `data/hmof_351.csv`. It computes the separation metrics from the predicted uptakes, checks each one against its definition and stops if one disagrees, then writes Tables S6 and S7 (MOFs with R% above the regenerability cut, ranked by APS) and Figure 4. hMOFs without a 10 bar prediction are left out of the PSA results.
