# Archive — original project code (2025)

This branch preserves the project **as it was written before the refactor** that
produced `main`. It is kept for provenance, not for use: `main` supersedes most
of it.

It exists on this branch because none of these files were ever committed. Only
`cbm_anomaly_detection_mlflow.py` made it into the repository's first commit, so
until now the code below lived in exactly one place — a working directory on a
single machine.

## What is here

| File | Lines | Status |
|---|---|---|
| `cbm_preprocessing.py` | 412 | **Not superseded.** The only real-data ingestion path: `ijson` streaming, IQR outlier detection, rolling-window features, FFT/frequency-domain features, sequence building. `main` has no real-data ingestion and no frequency features. |
| `cbm_predictive_maintenance.py`, `cbm_predictive_maintenance_mlflow.py` | 1,116 | **Not superseded.** Health-index estimation, RUL (remaining-useful-life) prediction, failure classification — absent from `main` entirely. |
| `cbm_anomaly_detection.py`, `cbm_anomaly_detection_mlflow.py` | 1,220 | Superseded by `training/train_models_mlflow.py` and `utils/model_utils.py`. |
| `cbm_dashboard.py` | 548 | Superseded by `app.py` + `pages/`, except for its health-index and RUL views. |
| `quick_test.py`, `run_quick_test.py`, `quick_start_mlflow.py` | 311 | Scratch runners. |
| `README.md`, `README_MLflow.md`, `MLflow_실행가이드.md`, `실행가이드.md`, `프로젝트_완성_보고서.md` | 2,209 | Overlapping Korean docs, consolidated on `main`. |

## Known issue worth recording

`cbm_preprocessing.py` streams correctly, but `main()` caps the load:

```python
load_data_streaming(json_path, chunk_size=100000, max_records=1000000)
```

The shipped `preprocessed_shaft_data.parquet` therefore covers ~100k records of
a single day, roughly 0.04% of the ~264 M records in the export — a
development-time sample that became the artifact. Removing the cap is the
starting point for real-data reprocessing.

## Deliberately excluded

No data or model artifacts are on this branch: the JSON exports, the parquet,
`mlruns/`, `*.pkl`, `*.npy` and the result PNGs are omitted. The source
measurements are proprietary (KMOU training ship *Hanbada*) and cannot be
redistributed; the dataset definition document from the data provider is
excluded for the same reason.
