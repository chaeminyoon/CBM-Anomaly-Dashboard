<p align="center">
  <a href="README.md">English</a> | <a href="README.ko.md">한국어</a>
</p>

<h1 align="center">Ship Shaft CBM Anomaly Detection</h1>

<p align="center">Condition-based maintenance for a ship propulsion shaft: three unsupervised detectors tracked in MLflow, a Streamlit monitoring dashboard, and a labeled synthetic-fault benchmark (best F1 0.93).</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/MLflow-Tracking-0194E2?logo=mlflow&logoColor=white" alt="MLflow">
  <img src="https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/Benchmark-F1%200.93-green.svg" alt="F1 0.93">
  <a href="https://github.com/chaeminyoon/CBM-Anomaly-Dashboard/actions/workflows/ci.yml"><img src="https://github.com/chaeminyoon/CBM-Anomaly-Dashboard/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
</p>

Vibration and RPM sensors on a ship's propulsion shaft emit continuous unlabeled streams. This project learns healthy operating baselines using three unsupervised models (**Isolation Forest**, **Dense Autoencoder**, and **LSTM Autoencoder**), tracks runs in MLflow, and serves anomaly detection with per-sensor $\sigma$-deviation attribution in a Streamlit dashboard.

Because field data is unlabeled, reporting *"X% of windows flagged"* cannot verify whether actual faults were caught. The repository pairs the dashboard with a **physics-informed synthetic fault benchmark**: four rotating-machinery faults are injected with known labels, and thresholds are calibrated strictly on healthy training data without tuning on test labels.

## Data

Original measurements come from proprietary propulsion-shaft sensors on the Korea Maritime & Ocean University training ship *Hanbada*: a tachometer (`RTTN_SPDMTR`) and four vibration channels summarized per 1-second window as `mean`, `std`, `RMS`, `peak-to-peak`, `kurtosis`, and `skewness`.

Because raw ship data cannot be redistributed, `evaluation/synthetic_data_generator.py` provides a drop-in substitute matching the exact schema (`1x`/`2x`/`3x` RPM harmonics, centrifugal scaling, and sensor noise) with four progressive fault profiles ramping severity from `0.15` to `1.0`:

| Fault | Physical signature | Feature response |
|---|---|---|
| Unbalance | `1x`-RPM amplitude rise, radial-dominant | RMS / p2p ↑ |
| Misalignment | `2x` (and `3x`) harmonics, axial/horizontal | RMS ↑, waveform shift |
| Bearing wear | Periodic impulses at defect frequency | Kurtosis ↑↑ |
| Mechanical looseness | `0.5x` sub-harmonic + broadband bursts | Std / skewness ↑ |

## Benchmark Results

Evaluated on `2,000` healthy training windows and `2,900` test windows (`1,440` fault windows across `4` fault types x `3` voyages) using the 95th percentile of healthy training scores (`python evaluation/synthetic_fault_eval.py`):

| Model | PR-AUC | Precision | Recall | F1 | Unbalance | Misalign | Bearing | Looseness |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Isolation Forest | 0.845 | 0.91 | 0.75 | 0.82 | 89% | 90% | 41% | 78% |
| **Dense Autoencoder** | **0.975** | **0.96** | **0.91** | **0.93** | **100%** | **100%** | **72%** | **91%** |
| LSTM-AE (`t=10`) | 0.846 | 0.88 | 0.73 | 0.80 | 87% | 95% | 39% | 72% |

![Synthetic fault benchmark](docs/analysis/synthetic_fault_eval.png)

- **Dense Autoencoder leads (`F1 0.93`)**: Reconstructing the joint healthy feature space detects all unbalance and misalignment faults (`100%`).
- **Bearing wear is the shared bottleneck (`39–72%` recall)**: At low initial ramp severity, periodic impulses drown in broadband noise, motivating envelope-spectrum features as the next improvement.
- **LSTM-AE underperforms under slow cruise RPM changes**: Temporal sequence windows add variance rather than signal (highest false-alarm rate at `10.9%`).

### Why the Dashboard Defaults to Isolation Forest

The Streamlit operations dashboard defaults to **Isolation Forest** (`params.model_type = 'IsolationForest'`) rather than the top-scoring Dense Autoencoder (`F1 0.93`). The serving app was originally built around CPU-lightweight scikit-learn serialization (zero deep-learning inference dependency at serving time, fast per-window scoring), which exposed how static thresholds fail under RPM regime shifts on real shafts. Rather than masking that failure by swapping models silently, this project first fixed the threshold calibration layer (`RPM-conditional` lifted Isolation Forest `PR-AUC` from `0.845` to `0.905`); migrating dashboard serving to Dense Autoencoder (`PR-AUC 0.975`, self-conditioning via RPM input) is the logical production upgrade.

## Threshold Calibration Across Operating Regimes

Shaft vibration scales with $\text{RPM}^2$, so a single global `q95` cutoff produces uneven false-alarm rates across throttle settings. Splitting healthy test windows by RPM quartile reveals that `97.6%` of windows outside the trained RPM range (`90–140` test vs. `105–150` train) are flagged under static `q95`, compared to `4.7%` inside it.

![How the threshold rule was chosen](docs/analysis/threshold_method.png)

| Threshold rule | PR-AUC | F1 | False-alarm rate by RPM quartile (low -> high) | Spread |
|---|---:|---:|---|---:|
| Static `q95` (baseline) | 0.845 | 0.82 | 27.8% · 0.0% · 0.2% · 5.9% | 27.8 pt |
| POT / EVT (`q=0.05`) | 0.845 | 0.82 | 27.4% · 0.0% · 0.2% · 5.7% | 27.4 pt |
| **Conditional on RPM** | **0.905** | 0.78 | 18.5% · 3.2% · 0.7% · 4.4% | **17.8 pt** |
| Rolling `q95` (streaming) | 0.792 | 0.62 | 21.0% · 0.0% · 0.7% · 14.8% | 21.0 pt |

![Dynamic threshold evaluation](docs/analysis/dynamic_threshold_eval.png)

Scoring `s - threshold` threshold-free confirms RPM conditioning improves ranking (`PR-AUC 0.845 -> 0.905`), with gains concentrated under tight alarm budgets:

| Alarms allowed (of 1,460 healthy windows) | 10 | 20 | 30 | 50 | 106 | 200 |
|---|---:|---:|---:|---:|---:|---:|
| Static `q95` F1 | **0.00** | 0.08 | 0.30 | 0.51 | **0.82** | 0.83 |
| Conditional F1 | **0.45** | 0.65 | 0.70 | 0.76 | 0.80 | 0.82 |

At a 10-alarm budget, static `q95` catches zero faults because unfamiliar-RPM windows consume the entire budget. At looser budgets (`106` alarms), conditional thresholding trades slightly lower F1 (`0.80` vs `0.82`) and still clamps outside the calibrated RPM range (surfaced as a UI warning rather than silent extrapolation). POT/EVT leaves ranking unchanged (`0.845`), and rolling quantiles mask slow-ramping faults (`PR-AUC 0.792`).

Notably, Dense Autoencoder barely shifts under RPM conditioning (`PR-AUC 0.975 -> 0.977`) because RPM is an input feature, meaning regime dependence is best handled inside the score itself when available.

### Label-Free Field Audit

Because operating-point false-alarm balance depends only on healthy baseline data and RPM, `evaluation/threshold_field_audit.py` audits deployed MLflow models on unlabeled field parquet files (reproducing the `18.9%` spread and `29x` out-of-range alarm ratio on held-out synthetic periods without labels; auditing the training calibration set itself masks the gap at `6.0%` spread).

```bash
python evaluation/dynamic_threshold_eval.py
python evaluation/threshold_field_audit.py --calibration data/field_healthy.parquet --audit data/field_recent.parquet
```

## Dashboard & Quick Start

```bash
pip install -r requirements.txt

python evaluation/synthetic_data_generator.py  # writes preprocessed_shaft_data.parquet
python training/train_models_mlflow.py         # trains 3 models & logs to MLflow
streamlit run app.py                           # launches 4-page dashboard (latest Isolation Forest run)

# Standalone benchmark & unit tests (no MLflow required)
python evaluation/synthetic_fault_eval.py
pytest -q tests/
```

The Streamlit UI (`app.py`, `pages/`) includes Real-time Detection, Batch Analysis, Statistics & Trends, and Settings, with container deployment notes in [docs/AWS_DEPLOYMENT.md](docs/AWS_DEPLOYMENT.md).

![Main dashboard](docs/screenshots/dashboard_main.png)

| Real-time detection with live verdict | Daily anomaly trend analysis |
|---|---|
| ![Real-time detection](docs/screenshots/realtime_detection.png) | ![Statistics & trends](docs/screenshots/statistics_trends.png) |

## Repository Layout

| Path | Contents |
|---|---|
| `training/train_models_mlflow.py`, `anomaly_cause_analysis.py` | MLflow training runs and top-deviating sensor attribution |
| `evaluation/synthetic_data_generator.py`, `synthetic_fault_eval.py` | Physics-informed 4-fault simulator and labeled benchmark |
| `evaluation/dynamic_threshold_eval.py`, `threshold_method_figure.py`, `threshold_field_audit.py` | Threshold comparison, operating-budget curves, and unlabeled field audit |
| `app.py`, `pages/`, `utils/model_utils.py`, `utils/threshold_utils.py` | 4-page Streamlit app, MLflow model loader, static/conditional/POT threshold rules |
| `tests/`, `docs/` | Offline unit tests (CI verified), guides, and [docs/AWS_DEPLOYMENT.md](docs/AWS_DEPLOYMENT.md) |

## Limitations & Related Projects

- **Synthetic fault signatures**: Real propulsion shafts add sea-state loading, hull-transmitted vibration, and sensor drift; benchmark scores compare architectures under identical conditions rather than estimating field precision.
- **Unsupervised field gap**: Deploying a model selected on the synthetic benchmark still requires maintenance-log validation and additional conditioning variables (load, sea state, hull fouling).
- **Related**: [Vehicle-Anomaly-Algorithm](https://github.com/chaeminyoon/Vehicle-Anomaly-Algorithm) (same labeled synthetic-benchmark methodology) · [AIS-Traffic-Model](https://github.com/chaeminyoon/AIS-Traffic-Model) / [AIS-Traffic-Ops](https://github.com/chaeminyoon/AIS-Traffic-Ops) · License: [MIT](LICENSE)
