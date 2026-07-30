# 🚀 CBM 프로젝트 MLflow 실행 가이드

이 가이드는 MLflow가 통합된 CBM 추진축계 이상 탐지 시스템의 실행 방법을 설명합니다.

## 📋 목차
1. [환경 설정](#환경-설정)
2. [MLflow 기본 사용법](#mlflow-기본-사용법)
3. [모델 학습 실행](#모델-학습-실행)
4. [MLflow UI 사용](#mlflow-ui-사용)
5. [모델 로드 및 추론](#모델-로드-및-추론)
6. [고급 기능](#고급-기능)

---

## 🛠 환경 설정

### 1. Python 패키지 설치

```bash
# MLflow 통합 버전 requirements 설치
pip install -r requirements_mlflow.txt
```

또는 개별 설치:

```bash
pip install mlflow pandas numpy scikit-learn tensorflow matplotlib seaborn pyarrow
```

### 2. 디렉토리 구조 확인

```
CBM/
├── data.json                                    # 원본 데이터
├── preprocessed_shaft_data.parquet              # 전처리된 데이터
├── cbm_anomaly_detection_mlflow.py              # MLflow 통합 이상 탐지
├── requirements_mlflow.txt                       # 의존성 패키지
└── mlruns/                                      # MLflow 추적 데이터 (자동 생성)
```

---

## 📊 MLflow 기본 사용법

### MLflow란?

**MLflow**는 머신러닝 실험을 추적하고 관리하는 오픈소스 플랫폼입니다.

**주요 기능:**
- 🔬 **실험 추적**: 파라미터, 메트릭, 아티팩트 자동 기록
- 📦 **모델 관리**: 모델 버전 관리 및 배포
- 🔄 **재현성**: 실험 환경 완벽 재현
- 📈 **시각화**: 실험 결과 비교 및 분석

### MLflow 핵심 개념

```
Experiment (실험)
  └── Run 1 (실행 1)
       ├── Parameters (파라미터): encoding_dim=32, epochs=50
       ├── Metrics (메트릭): loss=0.01, accuracy=0.95
       ├── Model (모델): autoencoder.h5
       └── Artifacts (아티팩트): 시각화 이미지, 로그 파일
  └── Run 2 (실행 2)
       └── ...
```

---

## 🏃 모델 학습 실행

### 1. 기본 실행

```bash
# 전체 파이프라인 실행 (3개 모델 자동 학습 및 추적)
python cbm_anomaly_detection_mlflow.py
```

### 2. 실행 결과

```
================================================================================
🔧 CBM 추진축계 이상 탐지 시스템 - MLflow 통합 버전
================================================================================

✅ MLflow 실험 설정: CBM_Shaft_Anomaly_Detection

📂 데이터 로드 중: preprocessed_shaft_data.parquet
   데이터 shape: (1000000, 15)
   특징 컬럼 수: 14

🔧 데이터 준비 중 (test_size=0.2)
   Train shape: (800000, 14)
   Test shape: (200000, 14)

🚀 Autoencoder 모델 학습 시작
   Epoch 1/50 ...
   ✅ 학습 완료!
   - Threshold: 0.012345
   - Train 이상 비율: 4.85%
   - Test 이상 비율: 5.12%
   📊 MLflow Run ID: abc123...

🌲 Isolation Forest 모델 학습 시작
   ✅ 학습 완료!
   - Train 이상 비율: 5.00%
   - Test 이상 비율: 5.23%
   📊 MLflow Run ID: def456...

🔄 LSTM Autoencoder 모델 학습 시작
   Epoch 1/50 ...
   ✅ 학습 완료!
   - Threshold: 0.008765
   - Train 이상 비율: 4.92%
   - Test 이상 비율: 5.18%
   📊 MLflow Run ID: ghi789...

📊 MLflow에서 모델 성능 비교
Model Type           Test Anomaly Rate    Run ID
--------------------------------------------------------------------------------
LSTM_Autoencoder     5.18                 ghi789...
IsolationForest      5.23                 def456...
Autoencoder          5.12                 abc123...

✅ 모든 모델 학습 및 MLflow 추적 완료!

📊 MLflow UI 실행:
   mlflow ui --port 5000
   브라우저에서 http://localhost:5000 접속
```

### 3. 생성되는 파일

- **mlruns/**: MLflow 추적 데이터
- **autoencoder_anomaly_visualization.png**: Autoencoder 시각화
- **isolation_forest_anomaly_visualization.png**: Isolation Forest 시각화
- **lstm_autoencoder_anomaly_visualization.png**: LSTM Autoencoder 시각화
- **autoencoder_threshold.npy**: Autoencoder threshold
- **lstm_autoencoder_threshold.npy**: LSTM threshold
- **isolation_forest_model.pkl**: Isolation Forest 모델 (백업)

---

## 🖥 MLflow UI 사용

### 1. MLflow UI 실행

```bash
# 기본 포트(5000)로 실행
mlflow ui

# 또는 포트 지정
mlflow ui --port 8080

# 특정 호스트에서 접근 가능하도록 설정
mlflow ui --host 0.0.0.0 --port 5000
```

### 2. UI 접속

브라우저에서 `http://localhost:5000` 접속

### 3. UI 주요 기능

#### 📊 **Experiments 페이지**
- 모든 실험 목록 확인
- `CBM_Shaft_Anomaly_Detection` 실험 선택

#### 🔬 **Runs 비교**
1. 비교할 Run들 선택 (체크박스)
2. **"Compare"** 버튼 클릭
3. 파라미터, 메트릭 차트로 비교

#### 📈 **메트릭 차트**
- X축: Epoch, Timestamp 등
- Y축: Loss, Accuracy 등
- 여러 Run을 동시에 시각화

#### 📂 **Artifacts 탐색**
- 저장된 모델 파일
- 시각화 이미지
- 로그 파일
- Threshold 파일

#### 🔍 **필터링 및 검색**
```
# 메트릭 필터
metrics.test_anomaly_rate < 5.2

# 파라미터 필터
params.model_type = "Autoencoder"

# 복합 조건
metrics.test_anomaly_rate < 5.2 AND params.epochs >= 50
```

---

## 🎯 모델 로드 및 추론

### 1. Run ID로 모델 로드

```python
import mlflow
import mlflow.keras
import mlflow.sklearn
import numpy as np

# Keras 모델 (Autoencoder, LSTM Autoencoder)
run_id = "abc123..."  # MLflow UI에서 확인한 Run ID
model = mlflow.keras.load_model(f"runs:/{run_id}/model")

# 추론
predictions = model.predict(X_test)

# Scikit-learn 모델 (Isolation Forest)
run_id = "def456..."
model = mlflow.sklearn.load_model(f"runs:/{run_id}/model")
predictions = model.predict(X_test)
```

### 2. 모델 이름으로 로드 (Model Registry 사용 시)

```python
# 모델 Registry에 등록된 경우
model_name = "cbm_autoencoder"
model_version = 1

model_uri = f"models:/{model_name}/{model_version}"
model = mlflow.keras.load_model(model_uri)
```

### 3. 전체 Run 정보 가져오기

```python
from mlflow.tracking import MlflowClient

client = MlflowClient()
run_id = "abc123..."

# Run 정보
run = client.get_run(run_id)

# 파라미터
params = run.data.params
print(f"Encoding Dim: {params['encoding_dim']}")

# 메트릭
metrics = run.data.metrics
print(f"Test Anomaly Rate: {metrics['test_anomaly_rate']}")

# Artifacts 다운로드
artifact_path = "autoencoder_threshold.npy"
local_path = client.download_artifacts(run_id, artifact_path)
threshold = np.load(local_path)
```

### 4. 최고 성능 모델 자동 선택

```python
import mlflow
from mlflow.tracking import MlflowClient

client = MlflowClient()
experiment = client.get_experiment_by_name("CBM_Shaft_Anomaly_Detection")

# test_anomaly_rate가 가장 낮은 Run 찾기
runs = client.search_runs(
    experiment_ids=[experiment.experiment_id],
    filter_string="",
    order_by=["metrics.test_anomaly_rate ASC"],
    max_results=1
)

best_run = runs[0]
best_run_id = best_run.info.run_id
best_model = mlflow.keras.load_model(f"runs:/{best_run_id}/model")

print(f"Best Run ID: {best_run_id}")
print(f"Test Anomaly Rate: {best_run.data.metrics['test_anomaly_rate']:.2f}%")
```

---

## 🔧 고급 기능

### 1. 데이터베이스 백엔드 사용

기본적으로 MLflow는 로컬 파일 시스템(`mlruns/`)을 사용하지만, 프로덕션에서는 데이터베이스를 권장합니다.

#### PostgreSQL 설정

```bash
# PostgreSQL 설치 (Ubuntu)
sudo apt-get install postgresql

# 데이터베이스 생성
sudo -u postgres createdb mlflow_db

# MLflow Tracking URI 설정
export MLFLOW_TRACKING_URI="postgresql://user:password@localhost/mlflow_db"

# 또는 코드에서 설정
import mlflow
mlflow.set_tracking_uri("postgresql://user:password@localhost/mlflow_db")
```

#### MySQL 설정

```bash
# MLflow Tracking URI 설정
export MLFLOW_TRACKING_URI="mysql://user:password@localhost/mlflow_db"
```

### 2. 원격 서버 모드

```bash
# 서버 시작 (다른 머신에서 접속 가능)
mlflow server \
    --backend-store-uri postgresql://user:password@localhost/mlflow_db \
    --default-artifact-root s3://my-mlflow-bucket/ \
    --host 0.0.0.0 \
    --port 5000
```

클라이언트 코드:
```python
import mlflow
mlflow.set_tracking_uri("http://server-ip:5000")
```

### 3. AWS S3에 Artifacts 저장

```bash
# AWS 자격증명 설정
export AWS_ACCESS_KEY_ID="your-access-key"
export AWS_SECRET_ACCESS_KEY="your-secret-key"

# Python 코드에서
import mlflow
mlflow.set_tracking_uri("postgresql://user:password@localhost/mlflow_db")

# S3 버킷을 artifact 저장소로 사용
with mlflow.start_run():
    mlflow.log_artifact("model.h5", artifact_path="models")
    # s3://my-bucket/mlflow/artifacts/run-id/models/model.h5 에 저장됨
```

### 4. Model Registry 사용

모델을 프로덕션, 스테이징, 아카이브 단계로 관리:

```python
import mlflow
from mlflow.tracking import MlflowClient

client = MlflowClient()

# 모델 등록
model_uri = f"runs:/{run_id}/model"
model_name = "cbm_autoencoder"

# Registry에 등록
result = mlflow.register_model(model_uri, model_name)

# 모델 버전을 프로덕션으로 승격
client.transition_model_version_stage(
    name=model_name,
    version=result.version,
    stage="Production"
)

# 프로덕션 모델 로드
model = mlflow.keras.load_model(f"models:/{model_name}/Production")
```

### 5. Autologging 사용

코드 수정 최소화:

```python
import mlflow
import mlflow.tensorflow

# 자동 로깅 활성화 (Keras/TensorFlow)
mlflow.tensorflow.autolog()

# 일반적인 학습 코드
with mlflow.start_run():
    model.fit(X_train, y_train, epochs=50, validation_split=0.1)
    # 파라미터, 메트릭, 모델이 자동으로 로깅됨!
```

### 6. 커스텀 메트릭 로깅

```python
import mlflow

with mlflow.start_run():
    # 단일 메트릭
    mlflow.log_metric("custom_score", 0.95)

    # 시계열 메트릭 (학습 과정 추적)
    for epoch in range(50):
        loss = train_one_epoch()
        mlflow.log_metric("epoch_loss", loss, step=epoch)

    # 여러 메트릭 한번에
    mlflow.log_metrics({
        "accuracy": 0.95,
        "precision": 0.92,
        "recall": 0.90
    })
```

### 7. 하이퍼파라미터 튜닝 + MLflow

```python
import mlflow
from sklearn.model_selection import GridSearchCV

mlflow.set_experiment("Hyperparameter_Tuning")

param_grid = {
    'encoding_dim': [16, 32, 64],
    'epochs': [30, 50, 100],
    'batch_size': [128, 256, 512]
}

for encoding_dim in param_grid['encoding_dim']:
    for epochs in param_grid['epochs']:
        for batch_size in param_grid['batch_size']:
            with mlflow.start_run(run_name=f"dim{encoding_dim}_ep{epochs}_bs{batch_size}"):
                mlflow.log_params({
                    "encoding_dim": encoding_dim,
                    "epochs": epochs,
                    "batch_size": batch_size
                })

                # 모델 학습
                model = build_autoencoder(encoding_dim)
                history = model.fit(X_train, X_train, epochs=epochs, batch_size=batch_size)

                # 메트릭 로깅
                mlflow.log_metric("final_loss", history.history['loss'][-1])
                mlflow.keras.log_model(model, "model")
```

---

## 🐛 문제 해결

### MLflow UI가 실행되지 않을 때

```bash
# 포트가 이미 사용 중인 경우
mlflow ui --port 5001

# mlruns 디렉토리 확인
ls -la mlruns/

# 권한 문제 해결
chmod -R 755 mlruns/
```

### 모델 로드 오류

```python
# TensorFlow/Keras 버전 확인
import tensorflow as tf
print(tf.__version__)

# MLflow 버전 확인
import mlflow
print(mlflow.__version__)

# 호환성 문제 시 명시적 로드
import keras
model = keras.models.load_model('mlruns/.../artifacts/model/data/model.h5')
```

### 대용량 모델 저장 시간 단축

```python
# 모델만 로깅 (아티팩트 제외)
mlflow.keras.log_model(model, "model", save_format="h5")

# 또는 가벼운 포맷 사용
mlflow.keras.log_model(model, "model", save_format="tf")  # SavedModel 포맷
```

---

## 📚 추가 자료

### 공식 문서
- **MLflow 공식 문서**: https://mlflow.org/docs/latest/index.html
- **MLflow Tracking**: https://mlflow.org/docs/latest/tracking.html
- **MLflow Models**: https://mlflow.org/docs/latest/models.html

### 예제 코드
- **MLflow GitHub**: https://github.com/mlflow/mlflow
- **Examples**: https://github.com/mlflow/mlflow/tree/master/examples

### 커뮤니티
- **Slack**: https://mlflow.org/slack
- **GitHub Issues**: https://github.com/mlflow/mlflow/issues

---

## ✅ 체크리스트

- [ ] MLflow 설치 완료
- [ ] 모델 학습 실행 및 추적 확인
- [ ] MLflow UI 접속 및 실험 결과 확인
- [ ] Run ID로 모델 로드 성공
- [ ] 최고 성능 모델 식별
- [ ] (선택) 데이터베이스 백엔드 설정
- [ ] (선택) Model Registry 사용

---

## 🎉 완료!

이제 MLflow를 활용하여 CBM 프로젝트의 실험을 체계적으로 관리할 수 있습니다!

**문의사항이 있으시면 MLflow 공식 문서를 참고하거나 이슈를 등록해주세요.**
