# withy-forecast

Code for the study of 1–120 h forecasts of volumetric water content (VWC) and matric suction at the Withy Beds railway embankment (Surrey, UK). The workflow separates the skill that comes from model structure from the skill that comes from future meteorological information, using a six-level forcing ladder (F0–F3) and a rolling-origin evaluation with a 120 h embargo.

> **Data.** This repository contains code only. The site monitoring data are not yet released and are not included. ERA5-Land and GEFSv12 inputs are public and can be downloaded with the scripts below.

## Layout

```
environment.yml                  conda environment used for all experiments
paper_v2/reproduce.py            one-command driver; runs every stage in order (resumable)
paper_v2/scripts/                experiment, evaluation and figure scripts
paper_v2/runs/*_selected*.json   hyper-parameters selected on 2021 data only (LightGBM, LSTM, TiDE-MLP)
paper_v2/manuscript/tools/       table generator and Fig. 1 (Visio) generator
```

## Setup

```
conda env create -f environment.yml
conda activate wbforecast
```

GEFSv12 decoding (`gefs_fetch*.py`) needs ecCodes. On Windows, run those scripts under WSL or Linux. LightGBM is pinned to 4.5.0.

## Inputs expected (not included)

| Path (relative to repository root) | Content |
|---|---|
| `processed/withy_202012_202303.parquet` | hourly site record: VWC, suction, soil temperature, EC, rain gauges |
| `data/era5_raw/` | ERA5-Land hourly NetCDF for the site (3×3 grid cells) |

GEFSv12 forecasts are fetched automatically from the NOAA Open Data archive on AWS by the `gefs` stages.

## Running

```
python paper_v2/reproduce.py            # all stages
python paper_v2/reproduce.py ladder     # one stage
```

Stages, in order: `data tune audit ladder degrade wp3 baselines gefs gefs_ens dl prob warn robust shap extras gefs_long evaluate`. Set `N_JOBS` to control LightGBM threads. Finished cells are skipped, so a stage can be restarted after an interruption.

| Stage | Scripts | Purpose |
|---|---|---|
| data | `build_dataset_v2/v3/v5.py`, `fig_data_overview.py` | unified hourly dataset in UTC; real-time-causal past rainfall |
| tune | `tune_optuna_2021.py` | LightGBM hyper-parameters, 2021 data only |
| audit | `audit_gate.py` | leakage audit checks A1–A6; stops on failure |
| ladder | `run_leaky_vs_strict.py`, `run_ladder_v2.py` | relaxed vs strict protocols; forcing ladder F0–F3 |
| degrade | `run_ladder_v2.py` | perturbed future rainfall (shift, noise, bias, missed days) |
| wp3 | `run_wp3.py` | persistence-anchored structural variants |
| baselines | `run_baselines.py` | damped persistence, climatology, Ridge ARX, bucket model |
| gefs, gefs_ens | `gefs_fetch*.py`, `gefs_*features.py` | operational levels F2b (ensemble mean) and F2e (31 members) |
| dl | `tune_dl_2021.py`, `run_dl.py` | seq2seq LSTM and TiDE-MLP |
| prob, warn | `run_prob.py`, `run_warn_clf.py` | quantile/CQR/ACI intervals; binary warning classifiers |
| robust, shap | `run_robust.py`, `run_shap*.py` | robustness checks; TreeSHAP attribution |
| extras, gefs_long | `run_learning_curve.py`, `run_lgbm_seeds.py`, `run_ladder_long.py` | training length, seeds, 7–14 day horizons |
| evaluate | `evaluate_*.py`, `old_vs_new.py` | scores, bootstrap confidence intervals, figures, CSV summaries |

Shared code lives in `ladder_core.py` (folds, embargo, features, LightGBM training) and `metrics.py` (skill vs persistence, block bootstrap, Diebold–Mariano test). Results are written to `paper_v2/results/`; `paper_v2/manuscript/tools/make_tables.py` turns them into the LaTeX tables of the paper.

## Licence

MIT. See `LICENSE`.
