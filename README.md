# MOF screening for CO2/H2 separation with GCMC and machine learning

Data, trained models and code for:

> Danish Ilyas, Hasnain Sajid, Ronald E. Miller and Khurshid Ayub. *High-throughput screening of a novel experimental MOF database assisted by machine learning for CO2/H2 separation.* *International Journal of Hydrogen Energy* 297 (2027) 158939. https://doi.org/10.1016/j.ijhydene.2026.158939

Please cite the article if you use anything in this repository (see `CITATION.cff`).

## What the study did

1. Took experimental metal organic frameworks from MOSAEC-DB and kept the 2,579 that passed the geometric filter (Zeo++).
2. Ran GCMC simulations (RASPA 2.0, frozen framework) of a 20:80 CO2/H2 mixture at 298 K and 0.1, 1 and 10 bar, plus single component Henry constants at infinite dilution.
3. Computed 14 descriptors per MOF: geometric (PLD, LCD, the LCD/PLD ratio, porosity, pore volume, accessible surface area), elemental percentages (C, H, N, O, metal, halogen), the total degree of unsaturation (TDU), and the Henry constant of the gas being predicted.
4. Used TPOT to choose and tune one regression pipeline for each gas and pressure (six models), with an 80/20 train/test split and five fold cross validation on the training set.
5. Transferred the six models to 351 hypothetical MOFs (hMOF, from MOFX-DB) and compared the predictions with GCMC values for those structures.
6. Ranked MOFs by the adsorption performance score (APS = CO2 working capacity x CO2/H2 selectivity) under VSA (adsorption 1 bar, desorption 0.1 bar) and PSA (adsorption 10 bar, desorption 1 bar) conditions.

## Repository layout

```
data/
  mosaec_2579.csv           descriptors, Henry constants and GCMC results of the 2,579 MOSAEC-DB MOFs
  zeopp_all_4545.csv        raw Zeo++ geometry of all 4,545 MOSAEC-DB structures before the filter
  hmof_351.csv              descriptors, Henry constants and GCMC results of the 351 hMOFs
  hmof_eval/                the six hMOF tables the models were tested on, one per gas and pressure
  generated/                tables cut from the files above by scripts/make_model_inputs.py (not tracked)
models/                     the six TPOT pipelines used in the paper (joblib)
scripts/
  make_model_inputs.py      writes every table the notebooks read into data/generated/
  model_training/           the six pipelines exported by TPOT as Python code
notebooks/                  the analysis notebooks, numbered in run order
supporting_analyses/        Henry constant ablation, external MOFX-DB test, hMOF screening tables
docs/DATA_DICTIONARY.md     every column of the data files
```

The notebooks write their results to `outputs/` and the supporting scripts to `results/` inside their own folder. Neither folder is tracked. No result files (predictions, metrics, rankings, figures) are included; the code makes them.

## How to run

```bash
python -m venv venv
source venv/bin/activate          # on Windows: venv\Scripts\activate
pip install -r requirements.txt jupyter
python scripts/make_model_inputs.py
```

Then open the notebooks from the `notebooks/` folder (they use paths relative to it) and run them in order:

| Notebook | Step |
|---|---|
| `01_structural_features` | LCD/PLD ratio, name mapping, pore volume and porosity (MOSAEC-DB) |
| `02_compositional_features` | chemical descriptors from the CIF files |
| `03_gcmc_results` | GCMC results joined into one master table |
| `04_descriptor_matrix` | descriptor matrix, correlation filter, Figure S1 |
| `05_model_ready_dataset` | descriptors and GCMC targets in one table |
| `06_hmof_descriptors` | hMOF descriptors from Zeo++ output |
| `07_hmof_gcmc_results` | hMOF GCMC results and Henry constants |
| `08` to `13` `_train_<gas>_<pressure>` | TPOT search, parity and SHAP plots, and the hMOF test, one notebook per gas and pressure |
| `14_hmof_screening_and_metric_figures` | hMOF separation metrics and rankings, Figures 3, 4 and S5 |
| `15_metric_models_top20` | Figures S6 and S7 |

Notebooks 01, 02, 03, 06 and 07 start from raw simulation and Zeo++ output, and notebook 04 reads the Henry constant summary that notebook 03 writes. These raw files are large and are not in the repository; the notebooks expect them under a top level `raw/` folder (each notebook says which files). Their results are already in the three data files, so notebook 05 onward runs from `data/` alone. The TPOT search in notebooks 08 to 13 takes hours; the plotting and hMOF steps of those notebooks use the saved models in `models/` and can be run without it.


## Models used in the paper

| Target | Pipeline chosen by TPOT (final estimator) | File |
|---|---|---|
| CO2 uptake, 0.1 bar | XGBoost regressor | `models/tpot_best_model_for_CO2_0.1Bar.joblib` |
| CO2 uptake, 1 bar | MLP regressor | `models/tpot_best_model_for_CO2_1Bar.joblib` |
| CO2 uptake, 10 bar | MLP regressor | `models/tpot_best_model_for_CO2_10Bar.joblib` |
| H2 uptake, 0.1 bar | Random forest (bagging) | `models/tpot_best_model_for_H2_0.1Bar.joblib` |
| H2 uptake, 1 bar | Random forest (bagging) | `models/tpot_best_model_for_H2_1Bar.joblib` |
| H2 uptake, 10 bar | Extra trees (bagging) | `models/tpot_best_model_for_H2_10Bar.joblib` |

The hyperparameters are listed in Table S3 of the Supporting Information and in the exported code under `scripts/model_training/`. Those exported files define the pipeline object only; they do not load data.

## Loading a saved model

The pipelines contain TPOT building blocks, so TPOT must be installed to unpickle them (`requirements.txt` pins the versions the models were saved with).

```python
import joblib, pandas as pd

model = joblib.load("models/tpot_best_model_for_CO2_1Bar.joblib")
df = pd.read_csv("data/generated/co2_dataset/1bar/ML_Training_Data_For_CO2_Uptake_at_1Bar.csv")
X, y = df.iloc[:, :-1], df.iloc[:, -1]   # 14 descriptors, last column is the uptake in mol/kg
print(model.predict(X.iloc[:5]))
```

## Data sources

- MOSAEC-DB: Gibaldi et al., *Chem. Sci.* 2025, 16, 4085. https://doi.org/10.1039/d4sc07438f
- hMOF structures: Wilmer et al., *Energy Environ. Sci.* 2012, 5, 9849. https://doi.org/10.1039/c2ee23201d
- MOFX-DB: Bobbitt et al., *J. Chem. Eng. Data* 2023, 68, 483. https://doi.org/10.1021/acs.jced.2c00583
- Elemental percentages were computed with https://github.com/ibarisorhan/MOF-Features

No crystal structure (CIF) files are included; the structures are available from the databases above.

## Acknowledgement

The authors thank the Digital Research Alliance of Canada for providing high performance computing resources.

## License

MIT, see `LICENSE`.

## Contact

Danish Ilyas, ORCID [0009-0009-6997-2370](https://orcid.org/0009-0009-6997-2370). Questions are welcome as GitHub issues.
