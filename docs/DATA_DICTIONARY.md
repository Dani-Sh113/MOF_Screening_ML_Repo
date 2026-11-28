# Data dictionary

All uptakes are in mol/kg. Simulations: 20:80 CO2/H2 mixture, 298 K, RASPA 2.0, frozen framework. Henry constants: Widom insertion at infinite dilution, 298 K. Geometry: Zeo++ 0.3 with a 1.45 Å probe.

## `data/mosaec_2579.csv` and `data/hmof_351.csv`

One row per MOF, the same columns in both files. `mosaec_2579.csv` holds the 2,579 MOSAEC-DB MOFs used for training, `hmof_351.csv` the 351 hMOFs used for the transfer test. Empty cells in `hmof_351.csv` are hMOFs without a GCMC result at that pressure.

| Column | Meaning |
|---|---|
| `mof_id` | structure name (MOSAEC-DB name with the suffix of the GCMC run, or the hMOF number) |
| `ASA_A^2` | accessible surface area in Å² per unit cell, as Zeo++ reports it (not per gram) |
| `LCD` | largest cavity diameter (largest included sphere), Å |
| `PLD` | pore limiting diameter (largest free sphere), Å |
| `LCD/PLD_ratio` | LCD divided by PLD |
| `C%`, `H%`, `N%`, `O%` | percentage of all atoms in the unit cell that are C, H, N or O |
| `Metal%`, `Halogen%` | percentage of all atoms in the unit cell that are metal or halogen atoms |
| `TDU` | total degree of unsaturation, 1 + C - H/2 - X/2 + N/2 from the unit cell atom counts (X = halogens) |
| `CO2-HK (mol/kg/pa)`, `H2-HK (mol/kg/pa)` | Henry constant of each gas, mol/kg/Pa |
| `PV_cm3g` | geometric pore volume, cm³/g |
| `Porosity` | void fraction |
| `sel_01bar`, `sel_1bar`, `sel_10bar` | GCMC CO2/H2 selectivity of the mixture, (N_CO2 / N_H2) / (y_CO2 / y_H2) with y_CO2 = 0.2 and y_H2 = 0.8, at 0.1, 1 and 10 bar |
| `CO2_01bar (mol/kg)`, `CO2_1bar (mol/kg)`, `CO2_10bar (mol/kg)` | GCMC CO2 uptake from the mixture at each pressure |
| `H2_01bar (mol/kg)`, `H2_1bar (mol/kg)`, `H2_10bar (mol/kg)` | GCMC H2 uptake from the mixture at each pressure |

The 14 model inputs for a gas are the 13 geometric and chemical columns plus the Henry constant of that gas. The elemental percentages were computed with https://github.com/ibarisorhan/MOF-Features.


## `data/hmof_eval/`

The six hMOF tables the models were tested on, one per gas and pressure, with the 14 descriptors in the column order of the training tables and the GCMC uptake as the last column. Henry constants are stored at the precision used in the test. hMOFs without a GCMC result at a pressure are left out of that table.

## `data/zeopp_all_4545.csv`

Zeo++ output for all 4,545 MOSAEC-DB structures before the geometric filter, with the Zeo++ names.

| Column | Meaning |
|---|---|
| `mof_id` | structure name as given to Zeo++; for the MOFs with GCMC results, `mof_id` in `mosaec_2579.csv` is this name followed by `_repeat` |
| `ASA_A^2` | accessible surface area, Å² per unit cell |
| `Largest included sphere` | LCD, Å |
| `Largest free sphere` | PLD, Å |
| `Largest included sphere along free sphere path` | Å |
| `AV_A^3` | accessible volume, Å³ per unit cell |

The last two columns were dropped from the model inputs because each is highly correlated with another descriptor (notebook 04).

## Tables written by `scripts/make_model_inputs.py` (`data/generated/`)

| File | Content |
|---|---|
| `<gas>_dataset/<p>bar/ML_Training_Data_For_<gas>_Uptake_at_<p>Bar.csv` | the 14 inputs of that gas, last column its uptake at that pressure; one file per gas and pressure |
| `Complete_ML_Dataset.csv` | the 15 descriptors (both Henry constants), selectivity and uptakes at each pressure, `Wcap_1bar_CO2` and `Wcap_10bar_CO2` |
| `Final_Unified_Dataset.csv`, `combined_clean.csv` | GCMC targets and derived metrics in the layout of notebook 03 |
| `Final_Model_Features.csv` | `mof_id` and the 15 descriptors |
| `Structural_features_clean.csv`, `crafted_compositional_features_clean.csv`, `PV_Porevolume_results.csv` | the descriptor groups merged in notebook 04 |
| `MOFs_Structural_Features.csv` | `zeopp_all_4545.csv` with the column names used in notebook 01 |
| `all_features_descriptors.csv` | hMOF descriptors in the layout of notebook 06 (pore volume and porosity named `Pv` and `porosity`) |

Derived columns:

| Column | Definition |
|---|---|
| `Wcap_1bar_CO2` | CO2 working capacity for VSA: N(1 bar) minus N(0.1 bar) |
| `Wcap_10bar_CO2` | CO2 working capacity for PSA: N(10 bar) minus N(1 bar) |
| `R%_1bar_CO2`, `R%_10bar_CO2` | regenerability: working capacity / uptake at the adsorption pressure x 100 |
| `APS_1bar_CO2`, `APS_10bar_CO2` | adsorption performance score: working capacity x selectivity at the adsorption pressure |
