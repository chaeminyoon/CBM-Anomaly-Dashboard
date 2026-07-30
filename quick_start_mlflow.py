"""
MLflow 빠른 시작 스크립트
샘플 데이터로 MLflow 기능을 빠르게 테스트합니다.
"""

import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import warnings
warnings.filterwarnings('ignore')


def quick_mlflow_demo():
    """MLflow 빠른 데모"""

    print("=" * 80)
    print("🚀 MLflow 빠른 시작 데모")
    print("=" * 80)

    # MLflow 실험 설정
    mlflow.set_experiment("Quick_Start_Demo")
    print("\n✅ MLflow 실험 생성: Quick_Start_Demo")

    # 샘플 데이터 생성
    print("\n📊 샘플 데이터 생성 중...")
    X, y = make_classification(
        n_samples=10000,
        n_features=20,
        n_informative=15,
        n_redundant=5,
        random_state=42
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print(f"   Train shape: {X_train.shape}")
    print(f"   Test shape: {X_test.shape}")

    # 3개의 다른 설정으로 모델 학습
    configs = [
        {"n_estimators": 50, "max_depth": 5},
        {"n_estimators": 100, "max_depth": 10},
        {"n_estimators": 200, "max_depth": 15}
    ]

    print("\n🌲 3가지 설정으로 모델 학습 시작...")

    for i, config in enumerate(configs, 1):
        print(f"\n   모델 {i}/3: n_estimators={config['n_estimators']}, max_depth={config['max_depth']}")

        with mlflow.start_run(run_name=f"Model_{i}"):
            # 파라미터 로깅
            mlflow.log_params(config)

            # 모델 학습
            model = RandomForestClassifier(**config, random_state=42)
            model.fit(X_train, y_train)

            # 예측 및 평가
            y_pred = model.predict(X_test)

            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred)
            recall = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)

            # 메트릭 로깅
            mlflow.log_metrics({
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1_score": f1
            })

            # 모델 저장
            mlflow.sklearn.log_model(model, "model")

            print(f"      ✅ Accuracy: {accuracy:.4f}, F1: {f1:.4f}")

    print("\n" + "=" * 80)
    print("✅ MLflow 빠른 시작 완료!")
    print("=" * 80)
    print("\n📊 결과 확인:")
    print("   1. 터미널에서 실행: mlflow ui --port 5000")
    print("   2. 브라우저에서 접속: http://localhost:5000")
    print("   3. 'Quick_Start_Demo' 실험 선택")
    print("   4. 3개 모델의 성능 비교")
    print("\n💡 비교 방법:")
    print("   - 체크박스로 여러 Run 선택")
    print("   - 'Compare' 버튼 클릭")
    print("   - 파라미터와 메트릭 비교 차트 확인")
    print("\n🔍 모델 로드 예제:")
    print("   import mlflow")
    print("   model = mlflow.sklearn.load_model('runs:/RUN_ID/model')")
    print("   predictions = model.predict(X_test)")


def test_cbm_mlflow_integration():
    """CBM 프로젝트 MLflow 통합 테스트"""

    print("\n" + "=" * 80)
    print("🔧 CBM 프로젝트 MLflow 통합 테스트")
    print("=" * 80)

    import os

    # 필요한 파일 확인
    required_files = [
        'preprocessed_shaft_data.parquet',
        'cbm_anomaly_detection_mlflow.py',
        'cbm_predictive_maintenance_mlflow.py'
    ]

    print("\n📋 필수 파일 확인:")
    all_files_exist = True

    for file in required_files:
        exists = os.path.exists(file)
        status = "✅" if exists else "❌"
        print(f"   {status} {file}")
        if not exists:
            all_files_exist = False

    if all_files_exist:
        print("\n✅ 모든 필수 파일이 존재합니다!")
        print("\n🚀 실행 가능한 명령어:")
        print("   # 이상 탐지 모델 학습")
        print("   python cbm_anomaly_detection_mlflow.py")
        print("\n   # 예측 유지보수 모델 학습")
        print("   python cbm_predictive_maintenance_mlflow.py")
        print("\n   # MLflow UI 실행")
        print("   mlflow ui --port 5000")
    else:
        print("\n⚠️ 일부 파일이 없습니다.")
        print("   먼저 데이터 전처리를 수행하거나")
        print("   preprocessed_shaft_data.parquet 파일을 준비해주세요.")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "demo":
        # 샘플 데이터로 데모 실행
        quick_mlflow_demo()
    elif len(sys.argv) > 1 and sys.argv[1] == "test":
        # CBM 통합 테스트
        test_cbm_mlflow_integration()
    else:
        print("사용법:")
        print("  python quick_start_mlflow.py demo   # MLflow 빠른 데모 실행")
        print("  python quick_start_mlflow.py test   # CBM 프로젝트 파일 확인")
        print("\n먼저 'demo'를 실행해서 MLflow를 체험해보세요!")
        print("\n실행 예시:")
        print("  python quick_start_mlflow.py demo")
