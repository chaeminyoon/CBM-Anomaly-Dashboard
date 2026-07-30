# 🔧 CBM 추진축계 이상 탐지 시스템 - MLflow 통합 버전

**MLflow를 활용한 체계적인 머신러닝 실험 관리 및 모델 추적 시스템**

---

## 📋 프로젝트 개요

이 프로젝트는 선박 추진축계의 센서 데이터를 분석하여 이상을 탐지하고 고장을 예측하는 **Condition-Based Maintenance (CBM)** 시스템입니다.

**MLflow 통합 버전의 주요 특징:**
- ✅ 모든 실험의 파라미터와 메트릭 자동 추적
- ✅ 여러 모델 버전의 성능 비교
- ✅ 모델 아티팩트 체계적 관리
- ✅ 웹 UI를 통한 직관적인 결과 시각화
- ✅ 재현 가능한 실험 환경

---

## 🚀 빠른 시작 (5분 안에!)

### 1단계: MLflow 데모 실행

```bash
# 패키지 설치
pip install mlflow scikit-learn numpy pandas

# MLflow 빠른 데모 실행
python quick_start_mlflow.py demo

# MLflow UI 실행
mlflow ui --port 5000
```

브라우저에서 `http://localhost:5000` 접속하여 결과를 확인하세요!

### 2단계: CBM 프로젝트 실행

```bash
# 전체 패키지 설치
pip install -r requirements_mlflow.txt

# 이상 탐지 모델 학습 (Autoencoder, Isolation Forest, LSTM Autoencoder)
python cbm_anomaly_detection_mlflow.py

# 예측 유지보수 모델 학습 (고장 분류, RUL 예측)
python cbm_predictive_maintenance_mlflow.py

# MLflow UI에서 결과 확인
mlflow ui --port 5000
```

---

## 📁 파일 구조

```
CBM/
├── 📊 데이터
│   ├── data.json                                      # 원본 데이터 (73.5 GB)
│   └── preprocessed_shaft_data.parquet                # 전처리된 데이터 (23.6 MB)
│
├── 🔬 MLflow 통합 코드
│   ├── cbm_anomaly_detection_mlflow.py                # 이상 탐지 (3개 모델)
│   ├── cbm_predictive_maintenance_mlflow.py           # 예측 유지보수 (3개 모델)
│   └── quick_start_mlflow.py                          # 빠른 시작 스크립트
│
├── 📚 문서
│   ├── README_MLflow.md                               # 이 파일
│   ├── MLflow_실행가이드.md                          # 상세 가이드
│   └── requirements_mlflow.txt                        # 의존성 패키지
│
└── 📂 MLflow 추적 데이터 (자동 생성)
    └── mlruns/                                        # 실험, 메트릭, 모델
```

---

## 🧪 포함된 모델

### 이상 탐지 모델 (Anomaly Detection)

1. **Autoencoder** (`cbm_anomaly_detection_mlflow.py`)
   - 신경망 기반 재구성 오차 분석
   - 정상 패턴 학습 후 이상 탐지
   - MLflow 추적: 파라미터, Loss, Threshold, 이상 비율

2. **Isolation Forest** (`cbm_anomaly_detection_mlflow.py`)
   - 앙상블 트리 기반 이상치 스코어링
   - 빠른 학습 및 추론
   - MLflow 추적: 트리 개수, 이상 점수, 탐지 비율

3. **LSTM Autoencoder** (`cbm_anomaly_detection_mlflow.py`)
   - 시계열 패턴 인식
   - 시간적 의존성 학습
   - MLflow 추적: LSTM 유닛, 시퀀스 길이, 재구성 오차

### 예측 유지보수 모델 (Predictive Maintenance)

4. **고장 분류기 (Random Forest)** (`cbm_predictive_maintenance_mlflow.py`)
   - 고장 발생 여부 이진 분류
   - Feature Importance 제공
   - MLflow 추적: Accuracy, Precision, Recall, F1

5. **RUL 회귀 모델 (Random Forest)** (`cbm_predictive_maintenance_mlflow.py`)
   - 잔여 수명(Remaining Useful Life) 예측
   - 유지보수 일정 최적화
   - MLflow 추적: MSE, MAE, R²

6. **LSTM RUL 모델** (`cbm_predictive_maintenance_mlflow.py`)
   - 시계열 기반 RUL 예측
   - 동적 패턴 학습
   - MLflow 추적: Loss, MAE, R²

---

## 🛠 설치 및 환경 설정

### 필수 요구사항

- **Python**: 3.8 이상
- **RAM**: 8GB 이상 (대용량 데이터 처리 시)
- **디스크 공간**: 100GB 이상 (원본 데이터 포함)

### 패키지 설치

```bash
# 방법 1: requirements 파일 사용 (권장)
pip install -r requirements_mlflow.txt

# 방법 2: 개별 설치
pip install mlflow pandas numpy scikit-learn tensorflow matplotlib seaborn pyarrow
```

### MLflow 데이터베이스 백엔드 설정 (선택사항)

프로덕션 환경에서는 데이터베이스 사용을 권장합니다.

```bash
# PostgreSQL 설치 및 설정
sudo apt-get install postgresql
sudo -u postgres createdb mlflow_db

# 환경 변수 설정
export MLFLOW_TRACKING_URI="postgresql://user:password@localhost/mlflow_db"

# 또는 코드에서 설정
import mlflow
mlflow.set_tracking_uri("postgresql://user:password@localhost/mlflow_db")
```

---

## 📊 실행 방법

### 이상 탐지 모델 학습

```bash
python cbm_anomaly_detection_mlflow.py
```

**실행 내용:**
1. `preprocessed_shaft_data.parquet` 로드
2. 데이터 정규화 및 Train/Test 분할
3. 3가지 이상 탐지 모델 순차 학습:
   - Autoencoder (약 5-10분)
   - Isolation Forest (약 2-5분)
   - LSTM Autoencoder (약 10-20분)
4. 각 모델의 성능 메트릭 및 시각화 저장
5. MLflow에 모든 정보 자동 기록

**생성되는 출력:**
- `mlruns/`: MLflow 추적 데이터
- `autoencoder_*.png`: 시각화 이미지
- `isolation_forest_*.png`: 시각화 이미지
- `lstm_autoencoder_*.png`: 시각화 이미지
- `*_threshold.npy`: 임계값 파일
- `*.pkl`, `*.h5`: 모델 파일

### 예측 유지보수 모델 학습

```bash
python cbm_predictive_maintenance_mlflow.py
```

**실행 내용:**
1. 고장 라벨 및 RUL 라벨 자동 생성
2. 3가지 예측 모델 학습:
   - 고장 분류기 (Random Forest)
   - RUL 회귀 모델 (Random Forest)
   - LSTM RUL 모델
3. 성능 평가 및 Feature Importance 분석
4. MLflow에 모든 정보 자동 기록

### MLflow UI 실행

```bash
# 기본 포트(5000)로 실행
mlflow ui

# 또는 포트 지정
mlflow ui --port 8080

# 외부 접속 허용
mlflow ui --host 0.0.0.0 --port 5000
```

브라우저에서 `http://localhost:5000` 접속

---

## 🖥 MLflow UI 사용 가이드

### 1. Experiments 페이지

- **CBM_Shaft_Anomaly_Detection**: 이상 탐지 실험
- **CBM_Predictive_Maintenance**: 예측 유지보수 실험
- **Quick_Start_Demo**: 빠른 시작 데모

### 2. Runs 비교

1. 비교할 Run 선택 (체크박스)
2. **Compare** 버튼 클릭
3. 파라미터와 메트릭을 차트로 비교

**비교 가능한 메트릭:**
- `test_anomaly_rate`: 테스트 이상 비율
- `test_accuracy`: 테스트 정확도
- `test_f1`: F1 스코어
- `test_mse`: 평균 제곱 오차
- `test_r2`: R² 스코어

### 3. Artifacts 탐색

각 Run의 Artifacts 탭에서:
- 📊 시각화 이미지 (PNG)
- 🤖 학습된 모델 (HDF5, PKL)
- 📈 임계값 파일 (NPY)

### 4. 필터링 및 검색

```
# 메트릭 필터
metrics.test_anomaly_rate < 5.0

# 파라미터 필터
params.model_type = "Autoencoder"

# 복합 조건
metrics.test_f1 > 0.9 AND params.n_estimators = 100
```

---

## 🔍 모델 로드 및 사용

### Python에서 모델 로드

```python
import mlflow
import mlflow.keras
import mlflow.sklearn
import numpy as np

# Run ID로 모델 로드 (MLflow UI에서 확인)
run_id = "abc123def456..."

# Keras 모델 (Autoencoder, LSTM)
model = mlflow.keras.load_model(f"runs:/{run_id}/model")
predictions = model.predict(X_test)

# Scikit-learn 모델 (Random Forest, Isolation Forest)
model = mlflow.sklearn.load_model(f"runs:/{run_id}/model")
predictions = model.predict(X_test)
```

### 최고 성능 모델 자동 선택

```python
from mlflow.tracking import MlflowClient

client = MlflowClient()
experiment = client.get_experiment_by_name("CBM_Shaft_Anomaly_Detection")

# test_anomaly_rate가 가장 낮은 모델 선택
runs = client.search_runs(
    experiment_ids=[experiment.experiment_id],
    order_by=["metrics.test_anomaly_rate ASC"],
    max_results=1
)

best_run = runs[0]
best_model = mlflow.keras.load_model(f"runs:/{best_run.info.run_id}/model")

print(f"Best Model: {best_run.data.params['model_type']}")
print(f"Test Anomaly Rate: {best_run.data.metrics['test_anomaly_rate']:.2f}%")
```

---

## 📈 기대 결과

### 이상 탐지 성능

| 모델 | Train 이상률 | Test 이상률 | 학습 시간 |
|------|-------------|------------|----------|
| Autoencoder | ~5% | ~5% | 5-10분 |
| Isolation Forest | ~5% | ~5% | 2-5분 |
| LSTM Autoencoder | ~5% | ~5% | 10-20분 |

### 예측 유지보수 성능

| 모델 | Accuracy | F1 / R² | 학습 시간 |
|------|----------|---------|----------|
| 고장 분류기 (RF) | ~0.95 | ~0.90 | 2-5분 |
| RUL 회귀 (RF) | - | ~0.85 | 2-5분 |
| LSTM RUL | - | ~0.80 | 10-15분 |

---

## 🔧 고급 기능

### 1. 하이퍼파라미터 튜닝

```python
import mlflow

mlflow.set_experiment("Hyperparameter_Tuning")

param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [5, 10, 15]
}

for n_est in param_grid['n_estimators']:
    for max_d in param_grid['max_depth']:
        with mlflow.start_run(run_name=f"RF_n{n_est}_d{max_d}"):
            mlflow.log_params({"n_estimators": n_est, "max_depth": max_d})

            model = RandomForestClassifier(n_estimators=n_est, max_depth=max_d)
            model.fit(X_train, y_train)

            accuracy = model.score(X_test, y_test)
            mlflow.log_metric("accuracy", accuracy)
            mlflow.sklearn.log_model(model, "model")
```

### 2. Model Registry 사용

```python
import mlflow
from mlflow.tracking import MlflowClient

# 모델 등록
model_uri = f"runs:/{run_id}/model"
model_name = "cbm_best_autoencoder"

mlflow.register_model(model_uri, model_name)

# 프로덕션으로 승격
client = MlflowClient()
client.transition_model_version_stage(
    name=model_name,
    version=1,
    stage="Production"
)

# 프로덕션 모델 로드
model = mlflow.keras.load_model(f"models:/{model_name}/Production")
```

### 3. 원격 MLflow 서버

```bash
# 서버 시작
mlflow server \
    --backend-store-uri postgresql://user:password@localhost/mlflow_db \
    --default-artifact-root s3://my-mlflow-bucket/ \
    --host 0.0.0.0 \
    --port 5000
```

클라이언트 코드:
```python
import mlflow
mlflow.set_tracking_uri("http://mlflow-server:5000")
```

### 4. AWS S3에 Artifacts 저장

```bash
# AWS 자격증명 설정
export AWS_ACCESS_KEY_ID="your-key"
export AWS_SECRET_ACCESS_KEY="your-secret"
export MLFLOW_S3_ENDPOINT_URL="https://s3.amazonaws.com"

# Python 코드
import mlflow
mlflow.set_tracking_uri("postgresql://user:password@localhost/mlflow_db")

with mlflow.start_run():
    mlflow.log_artifact("model.h5")
    # s3://bucket/artifacts/run-id/model.h5에 저장
```

---

## 🐛 문제 해결

### MLflow UI가 실행되지 않을 때

```bash
# 포트 충돌 시
mlflow ui --port 5001

# mlruns 디렉토리 권한 확인
ls -la mlruns/
chmod -R 755 mlruns/
```

### 모델 로드 오류

```python
# TensorFlow 버전 확인
import tensorflow as tf
print(tf.__version__)  # 2.10.0 이상 권장

# MLflow 버전 확인
import mlflow
print(mlflow.__version__)  # 2.9.0 이상 권장
```

### 메모리 부족 오류

```python
# 배치 크기 줄이기
batch_size = 128  # 기본값: 256

# 데이터 샘플링
df_sample = df.sample(frac=0.1, random_state=42)
```

---

## 📚 추가 자료

### 공식 문서
- **MLflow 공식 문서**: https://mlflow.org/docs/latest/
- **MLflow Tracking**: https://mlflow.org/docs/latest/tracking.html
- **MLflow Models**: https://mlflow.org/docs/latest/models.html
- **MLflow Model Registry**: https://mlflow.org/docs/latest/model-registry.html

### 예제 및 튜토리얼
- **MLflow GitHub**: https://github.com/mlflow/mlflow
- **MLflow Examples**: https://github.com/mlflow/mlflow/tree/master/examples

### 커뮤니티
- **MLflow Slack**: https://mlflow.org/slack
- **GitHub Issues**: https://github.com/mlflow/mlflow/issues

---

## 🎯 다음 단계

1. ✅ **MLflow 데모 실행**: `python quick_start_mlflow.py demo`
2. ✅ **MLflow UI 탐색**: `mlflow ui --port 5000`
3. ✅ **이상 탐지 모델 학습**: `python cbm_anomaly_detection_mlflow.py`
4. ✅ **예측 모델 학습**: `python cbm_predictive_maintenance_mlflow.py`
5. ✅ **모델 성능 비교**: MLflow UI에서 Compare 기능 사용
6. ✅ **최고 모델 선택**: 메트릭 기반 자동 선택
7. ✅ **프로덕션 배포**: Model Registry 사용

---

## 💡 팁

1. **실험 조직화**: 관련된 Run들을 하나의 Experiment로 그룹화
2. **Run 이름 지정**: 의미 있는 이름으로 식별 용이성 향상
3. **태그 활용**: `mlflow.set_tag("team", "maintenance")`로 메타데이터 추가
4. **주기적 백업**: `mlruns/` 디렉토리 또는 DB 정기 백업
5. **버전 관리**: Git으로 코드, MLflow로 모델 버전 관리

---

## 🤝 기여

이 프로젝트는 CBM 시스템에 MLflow를 통합한 예제입니다. 개선 사항이나 제안이 있으시면 이슈를 등록해주세요.

---

## 📄 라이선스

이 프로젝트는 교육 및 연구 목적으로 제공됩니다.

---

## ✅ 체크리스트

- [ ] MLflow 설치 완료
- [ ] 빠른 데모 실행 성공
- [ ] MLflow UI 접속 확인
- [ ] 이상 탐지 모델 학습 완료
- [ ] 예측 모델 학습 완료
- [ ] 모델 비교 및 최고 모델 식별
- [ ] Run ID로 모델 로드 성공
- [ ] (선택) 데이터베이스 백엔드 설정
- [ ] (선택) Model Registry 사용
- [ ] (선택) 원격 서버 구축

---

**🎉 MLflow를 활용한 체계적인 머신러닝 실험 관리를 시작하세요!**

문의: MLflow 공식 문서 또는 GitHub Issues 참고
