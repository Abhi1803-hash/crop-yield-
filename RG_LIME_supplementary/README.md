# Supplementary material: A Reliability-Gated LIME Framework for Crop Yield Prediction in India

Contents
- `RG_LIME_Supplementary.pdf`: supplementary document (data processing, full feature audit, settings, per-crop results, full threshold grid, ablation statistics, robustness checks, external-validation details, reproducibility).
- `code/`: all scripts and a Colab notebook that reproduce the paper and this supplement.
- `supplementary_latex/`: LaTeX source of the supplementary document.

Data (in `data/`, see `data/README.md` for sources)
- `crop_yield.csv`: Crop Yield in Indian States, Mendeley Data V2, DOI 10.17632/ncw2vbcgnk.2
- `allcrops.csv`: DES "Crop Profile: State-wise Area, Production & Yield of All Crops 2021-22 to 2025-26"
- `ext_train.csv`, `ext_test.csv`: harmonised external-validation sets (output of step 5)
Before running, copy them next to the scripts: `cd code && cp ../data/*.csv .`

Run order (Python 3.10+; pip install xgboost lime scikit-learn shap pandas matplotlib scipy joblib)
1. `python experiment.py`            model benchmark (Table III)
2. `python run_framework.py`         RG-LIME results (Table II, Fig. 3, Figs. S3-S5)
3. `python ablation.py`              ablation and global deletion test (Table IV)
4. `python shap_check.py`            TreeSHAP agreement
5. `python harmonise.py`             external training/test sets
6. `python external_validation.py`   external accuracy
7. `python external_v2.py`           external explanations (Table VI)
8. `python robustness.py samples|rf|grid`  robustness checks (Table V); then `python stats_ci.py` (bootstrap CIs, gate components)
9. `mkdir supp && python make_supp_tables.py`  supplementary tables (run from the folder holding the outputs; the script imports harmonise.py)
All seeds are fixed (42 for models and sampling, 0-9 for LIME).
