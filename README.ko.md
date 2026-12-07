<p align="center">
  <a href="README.md">English</a> | <a href="README.ko.md">한국어</a>
</p>

<h1 align="center">선박 추진축계 CBM 이상탐지</h1>

<p align="center">선박 추진축 상태기반정비(CBM): MLflow로 추적하는 3종 비지도 탐지 모델, Streamlit 모니터링 대시보드, 라벨 기반 합성 결함 벤치마크 (최고 F1 0.93)</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/MLflow-Tracking-0194E2?logo=mlflow&logoColor=white" alt="MLflow">
  <img src="https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/Benchmark-F1%200.93-green.svg" alt="F1 0.93">
  <a href="https://github.com/chaeminyoon/CBM-Anomaly-Dashboard/actions/workflows/ci.yml"><img src="https://github.com/chaeminyoon/CBM-Anomaly-Dashboard/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
</p>

선박 추진축의 진동·RPM 센서는 라벨 없는 시계열을 연속 생성합니다. 이 프로젝트는 3종의 비지도 모델(**Isolation Forest**, **Dense Autoencoder**, **LSTM Autoencoder**)로 정상 운전 패턴을 학습해 MLflow로 추적하고, 센서별 $\sigma$ 이탈 기여도를 함께 보여 주는 Streamlit 운영 대시보드로 서빙합니다.

실데이터에는 정답 라벨이 없어 *"윈도우 X% 이상 판정"*만으로는 실제 결함을 잡았는지 검증할 수 없습니다. 이를 보완하기 위해 **물리 기반 합성 결함 벤치마크**를 함께 구성해 4종 결함을 주입하고, 임계값은 정상 학습 데이터만으로 보정해 Precision/Recall/F1을 비교합니다.

## 데이터

원본 데이터는 한국해양대 실습선 *한바다* 추진축계 센서(비공개)로, 회전속도계(`RTTN_SPDMTR`)와 4개 진동 채널의 1초 윈도우 통계(`mean`, `std`, `RMS`, `peak-to-peak`, `kurtosis`, `skewness`)입니다.

원자료를 재배포할 수 없으므로 `evaluation/synthetic_data_generator.py`가 동일 스키마(`1x`/`2x`/`3x` RPM 고조파, 원심력 스케일링, 센서 잡음)와 심각도가 `0.15 -> 1.0`으로 점진 증가하는 4종 결함을 생성합니다.

| 결함 | 물리적 신호 | 특징 반응 |
|---|---|---|
| 불평형 (unbalance) | `1x` RPM 진폭 증가, 반경방향 우세 | RMS / p2p ↑ |
| 정렬불량 (misalignment) | `2x` (및 `3x`) 고조파, 축/수평방향 | RMS ↑, 파형 변화 |
| 베어링 마모 (bearing wear) | 결함 주파수의 주기적 충격 임펄스 | Kurtosis ↑↑ |
| 기계적 풀림 (looseness) | `0.5x` 아저조파 + 광대역 버스트 | Std / skewness ↑ |

## 벤치마크 결과

정상 학습 `2,000`윈도우, 테스트 `2,900`윈도우(결함 `1,440`개: 4종 × 3항차)에서 학습 점수 95% 분위수를 임계값으로 측정했습니다(`python evaluation/synthetic_fault_eval.py`).

| 모델 | PR-AUC | Precision | Recall | F1 | 불평형 | 정렬불량 | 베어링 | 풀림 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Isolation Forest | 0.845 | 0.91 | 0.75 | 0.82 | 89% | 90% | 41% | 78% |
| **Dense Autoencoder** | **0.975** | **0.96** | **0.91** | **0.93** | **100%** | **100%** | **72%** | **91%** |
| LSTM-AE (`t=10`) | 0.846 | 0.88 | 0.73 | 0.80 | 87% | 95% | 39% | 72% |

![Synthetic fault benchmark](docs/analysis/synthetic_fault_eval.png)

- **Dense Autoencoder 우위 (`F1 0.93`)**: 정상 특징 결합 분포를 재구성해 불평형·정렬불량을 `100%` 탐지합니다.
- **베어링 마모 공통 병목 (`39~72%` recall)**: 초기 저심각도 충격 임펄스가 잡음에 묻히므로 포락선 스펙트럼(envelope-spectrum) 특징 추가가 다음 과제입니다.
- **LSTM-AE 비효율**: 순항 RPM이 완만하게 변하는 환경에서는 시간 윈도우가 신호보다 잡음을 늘려 오경보율이 가장 높습니다(`10.9%`).

### 대시보드가 Isolation Forest를 기본 모델로 쓰는 이유

합성 벤치마크 1위는 Dense Autoencoder(`F1 0.93`)이지만, Streamlit 운영 대시보드는 기본적으로 최신 **Isolation Forest** 런(`params.model_type = 'IsolationForest'`)을 로드합니다. 서빙 앱이 처음부터 CPU 환경에서 딥러닝 추론 의존성 없이 가볍게 도는 scikit-learn 파이프라인을 전제로 구축되었기 때문이며, 이 과정에서 실제 축계 운전 RPM 변화에 따른 정적 임계값 오경보 문제가 드러났습니다. 모델을 무작정 교체하기 전에 먼저 임계값 계층을 보정해 Isolation Forest의 `PR-AUC`를 `0.845 -> 0.905`로 끌어올렸고, 향후 서빙 모델을 Dense AE(`PR-AUC 0.975`, RPM 입력으로 자체 조건화)로 전환하는 것이 다음 개선 단계입니다.

## 운전 영역별 임계값 보정

진동은 $\text{RPM}^2$에 비례하므로 단일 전역 `q95` 임계값은 스로틀 구간별 오경보율이 크게 흔들립니다. 학습 RPM 범위(`105–150`)를 벗어난 정상 평가 구간(`90–140`, 전체의 `2.8%`)에서는 정적 `q95`가 무려 **`97.6%`**를 이상으로 오탐했습니다(범위 내부는 `4.7%`).

![임계값 규칙 선정 과정](docs/analysis/threshold_method.png)

| 임계값 규칙 | PR-AUC | F1 | RPM 4분위별 오경보율 (저 -> 고) | 편차 |
|---|---:|---:|---|---:|
| 정적 `q95` (기준) | 0.845 | 0.82 | 27.8% · 0.0% · 0.2% · 5.9% | 27.8 pt |
| POT / EVT (`q=0.05`) | 0.845 | 0.82 | 27.4% · 0.0% · 0.2% · 5.7% | 27.4 pt |
| **RPM 조건부** | **0.905** | 0.78 | 18.5% · 3.2% · 0.7% · 4.4% | **17.8 pt** |
| 롤링 `q95` (스트리밍) | 0.792 | 0.62 | 21.0% · 0.0% · 0.7% · 14.8% | 21.0 pt |

![Dynamic threshold evaluation](docs/analysis/dynamic_threshold_eval.png)

정규화 점수 `s - threshold` 기준 RPM 조건부 규칙은 순위 자체(`PR-AUC 0.845 -> 0.905`)를 개선하며, 특히 알람 예산이 제한된 운영 환경에서 차이가 큽니다.

| 허용 알람 수 (건전 1,460개 중) | 10 | 20 | 30 | 50 | 106 | 200 |
|---|---:|---:|---:|---:|---:|---:|
| 정적 `q95` F1 | **0.00** | 0.08 | 0.30 | 0.51 | **0.82** | 0.83 |
| 조건부 F1 | **0.45** | 0.65 | 0.70 | 0.76 | 0.80 | 0.82 |

10개 알람 예산에서 정적 규칙은 낯선 RPM 구간에 예산을 전부 소진해 결함을 하나도 못 찾습니다. 반면 느슨한 예산(`106`개)에서는 조건부 F1이 소폭 낮고(`0.80` vs `0.82`) 학습 RPM 범위 밖에서는 클램프 후 대시보드 경고로 표시합니다. POT/EVT는 단일 전역 값이라 순위 변화가 없고(`0.845`), 롤링 분위수는 점진적 고장에 적응해 탐지를 놓칩니다(`PR-AUC 0.792`).

Dense Autoencoder는 RPM 자체를 입력 특징으로 받아 운전점을 함께 재구성하므로 조건부 임계값 추가 이득이 거의 없으며(`PR-AUC 0.975 -> 0.977`), 가능할 때는 임계값보다 점수 모델 내부에서 운전점을 조건화하는 편이 유리함을 확인했습니다.

### 라벨 없는 실데이터 임계값 감사

운전점별 오경보율 균형은 정상 기준 데이터와 RPM 채널만으로 측정 가능하므로, `evaluation/threshold_field_audit.py`가 라벨 없이 MLflow 배포 모델의 경보율 편차(`18.9%`)와 범위 밖 경보 배수(`29x`)를 점검합니다(학습 분포 자체만 감사하면 `6.0%`로 축소되어 문제를 놓치게 됨).

```bash
python evaluation/dynamic_threshold_eval.py
python evaluation/threshold_field_audit.py --calibration data/field_healthy.parquet --audit data/field_recent.parquet
```

## 대시보드 및 빠른 시작

```bash
pip install -r requirements.txt

python evaluation/synthetic_data_generator.py  # preprocessed_shaft_data.parquet 생성
python training/train_models_mlflow.py         # 3종 모델 학습 및 MLflow 기록
streamlit run app.py                           # 4페이지 대시보드 실행 (최신 Isolation Forest 런)

# 단독 벤치마크 및 단위 테스트 (MLflow 불필요)
python evaluation/synthetic_fault_eval.py
pytest -q tests/
```

대시보드(`app.py`, `pages/`)는 실시간 탐지·배치 분석·통계/트렌드·설정 페이지를 제공하며 컨테이너 배포 절차는 [docs/AWS_DEPLOYMENT.md](docs/AWS_DEPLOYMENT.md)에 있습니다.

![Main dashboard](docs/screenshots/dashboard_main.png)

| 실시간 탐지 (라이브 판정) | 일별 이상 트렌드 분석 |
|---|---|
| ![Real-time detection](docs/screenshots/realtime_detection.png) | ![Statistics & trends](docs/screenshots/statistics_trends.png) |

## 저장소 구조

| 경로 | 내용 |
|---|---|
| `training/train_models_mlflow.py`, `anomaly_cause_analysis.py` | MLflow 학습 및 최대 이탈 센서 원인 귀속 |
| `evaluation/synthetic_data_generator.py`, `synthetic_fault_eval.py` | 물리 기반 4종 결함 시뮬레이터 및 라벨 벤치마크 |
| `evaluation/dynamic_threshold_eval.py`, `threshold_method_figure.py`, `threshold_field_audit.py` | 정적/조건부/POT/롤링 임계값 비교 및 비지도 실데이터 감사 |
| `app.py`, `pages/`, `utils/model_utils.py`, `utils/threshold_utils.py` | 4페이지 Streamlit UI, MLflow 로더, 임계값 규칙 |
| `tests/`, `docs/` | 오프라인 단위 테스트(CI 검증), 가이드, [docs/AWS_DEPLOYMENT.md](docs/AWS_DEPLOYMENT.md) |

## 한계 및 관련 프로젝트

- **합성 결함 신호**: 실제 선박 데이터에는 해상 상태 하중, 선체 전달 진동, 센서 드리프트가 존재하므로 벤치마크 수치는 동일 조건 내 모델 비교 기준으로 해석해야 합니다.
- **비지도 실데이터 한계**: 현장 배포 전에는 정비 이력 대조 검증과 함께 부하·해상 상태·오손 등 추가 조건 변수 반영이 필요합니다.
- **관련**: [Vehicle-Anomaly-Algorithm](https://github.com/chaeminyoon/Vehicle-Anomaly-Algorithm) (동일한 라벨 기반 합성 벤치마크 방법론) · [AIS-Traffic-Model](https://github.com/chaeminyoon/AIS-Traffic-Model) / [AIS-Traffic-Ops](https://github.com/chaeminyoon/AIS-Traffic-Ops) · 라이선스: [MIT](LICENSE)
