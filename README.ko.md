<p align="center">
  <a href="README.md">English</a> | <a href="README.ko.md">한국어</a>
</p>

<h1 align="center">선박 추진축계 CBM 이상탐지</h1>

<p align="center">선박 추진축 상태기반정비(CBM) — MLflow로 추적하는 3종 비지도 탐지 모델, Streamlit 모니터링 대시보드, 라벨 있는 합성 결함 벤치마크 (최고 F1 0.93)</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/MLflow-Tracking-0194E2?logo=mlflow&logoColor=white" alt="MLflow">
  <img src="https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/Benchmark-F1%200.93-green.svg" alt="F1 0.93">
  <a href="https://github.com/chaeminyoon/CBM-Anomaly-Dashboard/actions/workflows/ci.yml"><img src="https://github.com/chaeminyoon/CBM-Anomaly-Dashboard/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
</p>

선박 추진축의 진동·RPM 센서는 라벨 없는 데이터를 끊임없이 쏟아냅니다. 이 프로젝트는
그 스트림의 정상 신호 패턴을 3종의 비지도 모델 — **Isolation Forest**, **Dense
Autoencoder**, **LSTM Autoencoder** — 로 학습하고, 모든 학습 런을 MLflow로 추적하며,
이상 원인 귀속(어느 센서가 몇 σ 벗어났는가)을 제공하는 Streamlit 운영 대시보드로
서빙합니다.

실데이터에 라벨이 없으므로 "윈도우의 X%가 이상으로 판정됨"이라는 보고는 *올바른*
윈도우가 판정됐는지를 전혀 말해주지 못합니다. 그래서 이 저장소는 **물리 기반 합성
결함 벤치마크**를 포함합니다: 회전기계의 고전적 결함 4종을 라벨과 함께 모의 축계
진동에 주입하고, 3개 모델을 Precision/Recall/F1로 채점합니다 — 임계값은 정상
데이터만으로 보정하며, 테스트 라벨로 튜닝하지 않습니다.

## 데이터

원본 센서는 비공개입니다(한국해양대 실습선 *한바다* 추진축계 모니터링): 회전속도계
(`RTTN_SPDMTR`)와 4개 진동 채널(축계 하단/상단, 수직, 수평)을 1초 윈도우 단위로
mean / std / RMS / peak-to-peak / kurtosis / skewness 로 요약한 특징입니다.

원자료를 재배포할 수 없으므로 `evaluation/synthetic_data_generator.py` 가 같은
스키마의 대체 데이터를 생성합니다: 정상 상태는 1×/2×/3× RPM 고조파 합성 + 원심력
진폭 스케일링 + 센서 잡음으로, 결함 4종은 채널별 감도 프로필과 함께 주입합니다:

| 결함 | 물리적 신호 | 특징 반응 |
|---|---|---|
| 불평형 (unbalance) | 1×RPM 진폭 증가, 반경방향 우세 | RMS / p2p ↑ |
| 정렬불량 (misalignment) | 2× (및 3×) 고조파, 축/수평방향 | RMS ↑, 파형 변화 |
| 베어링 마모 (bearing wear) | 결함 주파수의 주기적 충격 임펄스 | Kurtosis ↑↑ |
| 기계적 풀림 (looseness) | 0.5× 아저조파 + 광대역 버스트 | Std / skewness ↑ |

모든 결함 구간은 **심각도가 0.15 → 1.0으로 점진 증가**(진행성 열화)하므로 초기
저심각도 윈도우는 정말로 어렵습니다 — 완전히 진행된 고장만이 아니라 조기 탐지를
평가하는 벤치마크입니다.

## 벤치마크 결과

정상 학습 윈도우 2,000개; 테스트 윈도우 2,900개 중 결함 1,440개(4종 × 3항차).
임계값 = 학습 점수의 95% 분위수. `python evaluation/synthetic_fault_eval.py` 로 재현:

| 모델 | PR-AUC | Precision | Recall | F1 | 불평형 | 정렬불량 | 베어링 | 풀림 |
|---|---|---|---|---|---|---|---|---|
| Isolation Forest | 0.845 | 0.91 | 0.75 | 0.82 | 89% | 90% | 41% | 78% |
| **Dense Autoencoder** | **0.975** | **0.96** | **0.91** | **0.93** | **100%** | **100%** | **72%** | **91%** |
| LSTM-AE (t=10) | 0.846 | 0.88 | 0.73 | 0.80 | 87% | 95% | 39% | 72% |

![Synthetic fault benchmark](docs/analysis/synthetic_fault_eval.png)

**라벨이 드러낸 것:**

- **Dense Autoencoder의 확실한 우세** (F1 0.93) — 정상 특징의 결합 분포를 재구성해
  어떤 방향의 이탈에도 반응하며, 불평형·정렬불량은 100% 탐지.
- **베어링 마모가 공통 병목** (recall 39~72%): 신호가 거의 kurtosis에만 실리는데,
  저심각도 구간에서는 충격 임펄스가 잡음에 묻힙니다. "윈도우 5% 판정" 식 보고로는
  절대 드러나지 않았을 정직한 약점이며 — 다음 단계로 포락선 스펙트럼(envelope
  spectrum) 특징 도입의 근거가 됩니다.
- **LSTM-AE는 비용값을 못 합니다**: 순항 RPM이 느리게 변하는 조건에서 시간 문맥은
  신호가 아니라 잡음을 보탭니다(오경보율도 10.9%로 최고). 시퀀스 모델이 점 단위
  모델을 이기려면 시간 구조를 가진 결함(과도 이벤트 등)이 필요합니다.

## 임계값 보정 — 하나의 컷오프는 하나의 오경보율이 아니다

위의 규칙("학습 점수의 95% 분위수")은 명목 오경보율 5%를 **평균적으로만** 지킵니다.
축 진동은 RPM²에 비례하므로 건전한 축이라도 스로틀 설정에 따라 점수가 달라집니다.
건전한 평가 구간을 RPM 4분위로 나누면 평균이 감추고 있던 것이 드러납니다.

이 검토는 한 가지 원칙을 따랐습니다: **고치기 전에 문제부터 측정**하고, 모든 후보를
대표 지표(F1)만으로는 통과할 수 없는 **두 관문**에 통과시킬 것.

![임계값 규칙 선정 과정](docs/analysis/threshold_method.png)

| 임계값 규칙 | PR-AUC | F1 | RPM 4분위별 오경보율 (저 → 고) | 편차 |
|---|---|---|---|---|
| 정적 q95 (기준) | 0.845 | 0.82 | 27.8% · 0.0% · 0.2% · 5.9% | 27.8 pt |
| POT / EVT (q=0.05) | 0.845 | 0.82 | 27.4% · 0.0% · 0.2% · 5.7% | 27.4 pt |
| **RPM 조건부** | **0.905** | 0.78 | 18.5% · 3.2% · 0.7% · 4.4% | **17.8 pt** |
| 롤링 q95 (스트리밍) | 0.792 | 0.62 | 21.0% · 0.0% · 0.7% · 14.8% | 21.0 pt |

![Dynamic threshold evaluation](docs/analysis/dynamic_threshold_eval.png)

**근본 원인.** 건전한 평가 구간 중 학습에서 본 적 없는 RPM(학습 105–150, 평가
90–140)은 2.8%뿐인데, **그중 97.6%가 이상으로 판정**됩니다(학습 범위 안은 4.7%).
정적 규칙은 알람 예산의 상당 부분을 기계 상태가 아니라 **낯선 운전 조건**에
쓰고 있었습니다.

**조건부로 얻는 것과 잃는 것.** 임계값 규칙은 결국 점수 정규화(`s − threshold`)와
같으므로 임계값 무관 지표로 판정할 수 있습니다. 조건부는 PR-AUC를 0.845 → 0.905로
끌어올립니다 — 운영점 이동이 아닌 실제 순위 개선입니다. 그리고 이득은 정비 현장이
실제로 놓인 조건, 즉 **알람 예산이 빠듯할 때** 집중됩니다:

| 허용 알람 수 (건전 구간 1,460개 중) | 10 | 20 | 30 | 50 | 106 | 200 |
|---|---|---|---|---|---|---|
| 정적 q95 — F1 | **0.00** | 0.08 | 0.30 | 0.51 | **0.82** | 0.83 |
| 조건부 — F1 | **0.45** | 0.65 | 0.70 | 0.76 | 0.80 | 0.82 |

알람 10개 예산에서 정적 규칙은 **고장을 하나도 못 찾습니다** — 상위 알람이 전부
낯선 RPM 구간이기 때문입니다. 조건부는 이를 해결합니다. 정직하게 덧붙이면, 기본
운영점(알람 106개)에서는 조건부가 오히려 조금 **나쁘고**(F1 0.82 → 0.80), 영역 간
편차도 없애는 게 아니라 절반으로 줄일 뿐입니다. 최악의 영역이 학습 RPM 범위 밖이라
건전 보정 데이터 자체가 없기 때문입니다. 그래서 대시보드는 그 구간의 판정을 조용히
클램프하지 않고 **경고로 표시**합니다.

**기각한 두 대안과 그 이유.**

- **POT / EVT**는 컷오프를 목표 오경보율의 함수로 재매개화해 해석을 돕지만, 여전히
  하나의 전역 값이라 순위가 바뀌지 않습니다(PR-AUC 0.845, 정적과 동일). 운전 영역
  의존성 자체를 다루지 못합니다.
- **롤링/스트리밍 분위수**는 여기서는 해롭습니다. 최근 데이터로 재보정하므로 서서히
  진행되는 고장이 알람 기준을 함께 끌어올리고(위 그림 오른쪽), PR-AUC가 0.792로
  떨어집니다. 플래그된 구간을 버퍼에서 제외하면(SPOT 방식) 마스킹은 피하지만
  오경보율이 26.4%로 폭증합니다.

**더 깊은 교훈:** Dense Autoencoder는 이득이 거의 없습니다(PR-AUC 0.975 → 0.977).
RPM이 입력 특징이라 운전점까지 재구성하며 **스스로 조건화**하기 때문입니다. 운전
영역 의존성은 임계값보다 **점수 쪽에서 푸는 편이 낫고**, 조건부 임계값은 점수가
스스로 못 할 때(Isolation Forest처럼) 쓰는 처방입니다.

재현: `python evaluation/dynamic_threshold_eval.py`. 대시보드 규칙은
`config.THRESHOLD_MODE`(기본 `conditional`, `static`·`pot` 선택 가능)입니다.

### 실데이터(라벨 없음)로 가져가기

위 비교는 라벨이 필요해서 합성 벤치마크에서만 돌 수 있습니다. 실제 축계 데이터에는
라벨이 없지만, **조건부 규칙을 도입하게 만든 진단 자체는 라벨이 필요 없었습니다.**
경보율이 운전점 전반에서 명목값을 지키는지는 정상 기준 데이터 + RPM 채널만으로
결정되는 성질이므로, `evaluation/threshold_field_audit.py`가 실데이터에서 이를 직접
측정하고 Precision/Recall/F1은 **일부러 하나도 보고하지 않습니다**:

```bash
python evaluation/threshold_field_audit.py \
    --calibration data/field_healthy.parquet \
    --audit data/field_recent.parquet
```

배포된 MLflow 모델을 감사하고, 경보율을 운전점별로 분해하며, 임계값 규칙들을
비교하고, 보정 범위를 벗어난 윈도우를 표시합니다. 합성 코퍼스의 보류 정상 기간에
돌려보면 **라벨을 한 개도 쓰지 않고** 병리를 재현합니다 — 정적 규칙 편차 18.9%
(목표 5%), 보정 RPM 범위 밖 윈도우는 안쪽보다 **29배 더 자주** 경보.

이런 보고서를 읽을 때 유념할 점이 하나 있습니다: **학습 데이터 자체를 감사하면
편차가 6.0%뿐**이고, 그러면 도구도 "조건화가 불필요할 수 있다"고 답합니다. 문제는
보정이 커버하지 못한 운전점을 방문하는 데이터에서만 드러납니다 — 자기 학습 분포에서
검증한 파이프라인이 이 문제를 놓치는 이유가 정확히 이것입니다.

## 저장소 구조

| 경로 | 내용 |
|---|---|
| `training/train_models_mlflow.py` | 3개 모델 학습, 파라미터/메트릭/아티팩트/모델을 MLflow에 기록 |
| `training/anomaly_cause_analysis.py` | 최신 런을 로드해 각 이상을 최대 이탈 센서로 귀속 |
| `evaluation/synthetic_data_generator.py` | 물리 기반 축계 진동 시뮬레이터 (정상 + 결함 4종, 라벨 포함) |
| `evaluation/synthetic_fault_eval.py` | 라벨 기반 벤치마크: 모델별 PR-AUC / P / R / F1, 결함별 recall |
| `evaluation/dynamic_threshold_eval.py` | 정적 vs 조건부/POT/롤링 임계값 비교, 알람 예산 매칭 검증 |
| `evaluation/threshold_method_figure.py` | 임계값 규칙 선정 과정을 담은 방법론 그림 생성 |
| `evaluation/threshold_field_audit.py` | 라벨 없는 실데이터용 임계값 감사 (운전점별 경보율, 커버리지) |
| `app.py`, `pages/` | Streamlit 대시보드: 실시간 탐지, 배치 분석, 통계/트렌드, 설정 |
| `utils/model_utils.py` | 모델 로딩(최신 MLflow 런 자동 해석), 예측, 원인 귀속 |
| `utils/threshold_utils.py` | 임계값 규칙: 정적 분위수, RPM 조건부, POT/EVT 꼬리 적합 |
| `docs/` | 모델 선택 가이드, 대시보드 가이드, 시각화 해석 가이드, AWS 배포 노트 |

## 빠른 시작

```bash
pip install -r requirements.txt

# 1. 합성 대체 데이터 생성 (preprocessed_shaft_data.parquet 생성)
python evaluation/synthetic_data_generator.py

# 2. 3개 모델 학습 + MLflow 추적
python training/train_models_mlflow.py
mlflow ui --port 5000          # http://localhost:5000 에서 런 확인

# 3. 모니터링 대시보드 실행 (최신 Isolation Forest 런 사용)
streamlit run app.py

# 4. 라벨 기반 벤치마크 재현 (단독 실행 — MLflow 불필요)
python evaluation/synthetic_fault_eval.py
```

## 대시보드

운영 관점의 4개 페이지: **실시간 탐지**(윈도우 단위 점수 + 센서별 원인 귀속),
**배치 분석**(CSV/parquet 업로드 일괄 채점), **통계/트렌드**(이상률 이력),
**설정**(모델 정보, 임계값 조정). 컨테이너 배포용 `Dockerfile` 포함;
[docs/AWS_DEPLOYMENT.md](docs/AWS_DEPLOYMENT.md) 참고.

**메인 모니터링 화면** — KPI, 경보 임계값 대비 점수 분포(음영: 운전점별 임계값
범위), 이상 기여 상위 센서, 임계값이 RPM을 따라 움직이는 점수 타임라인, 이동
이상률. 표시되는 경보와 차트에 그려진 임계값은 **같은 보정 규칙**에서 나옵니다:

![Main dashboard](docs/screenshots/dashboard_main.png)

| 실시간 탐지 (라이브 판정) | 일별 이상 트렌드 분석 |
|---|---|
| ![Real-time detection](docs/screenshots/realtime_detection.png) | ![Statistics & trends](docs/screenshots/statistics_trends.png) |

위 탐지 화면이 조건부 임계값이 실제로 하는 일입니다: 120 RPM에서 +3σ 진동 값은
점수 −0.532로 임계값 −0.476을 넘어 고장으로 판정되지만, 같은 점수라도 134 RPM
(임계값 −0.568)에서는 정상 운전 잡음으로 통과합니다.

## 한계

- 벤치마크는 합성입니다: 결함 신호는 회전기계 교과서 이론을 따르지만, 실제 축계
  데이터에는 시뮬레이터가 모델링하지 않는 해상 상태 하중, 선체 전달 진동, 센서
  드리프트가 있습니다. 수치는 **동일 조건에서의 모델 간 비교**용이지 절대적 현장
  성능이 아닙니다.
- 실데이터 파이프라인은 여전히 비지도입니다. 합성 벤치마크로 고른 모델도 정비
  일지와의 대조를 통한 현장 검증이 필요합니다.
- 조건부 임계값은 RPM만으로 보정합니다. 실제 항해는 부하·해상 상태·오손에 따라서도
  달라지므로, 현장 배포에서는 이들도 조건 변수로 넣어야 합니다. 또 보정 범위를
  벗어나면 외삽이 아니라 클램프되며, 대시보드는 이를 판정 대신 경고로 표시합니다.

## 관련 프로젝트

- [Vehicle-Anomaly-Algorithm](https://github.com/chaeminyoon/Vehicle-Anomaly-Algorithm) — 도로 CCTV 궤적 이상탐지 (같은 "정직한 평가" 방법론)
- [AIS-Traffic-Model](https://github.com/chaeminyoon/AIS-Traffic-Model) / [AIS-Traffic-Ops](https://github.com/chaeminyoon/AIS-Traffic-Ops) — 해상 교통 예측 연구 & MLOps
