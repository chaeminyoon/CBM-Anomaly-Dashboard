"""
CBM 예측 유지보수 시스템 - MLflow 통합 버전
고장 예측 및 잔여 수명(RUL) 추정 모델

MLflow를 사용하여 예측 모델의 실험, 파라미터, 성능을 추적합니다.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import classification_report, confusion_matrix, mean_squared_error, mean_absolute_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import mlflow
import mlflow.sklearn
import mlflow.keras
from mlflow.tracking import MlflowClient
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = 'NanumGothic'
plt.rcParams['axes.unicode_minus'] = False


class PredictiveMaintenanceMLflow:
    """MLflow를 활용한 예측 유지보수 시스템"""

    def __init__(self, data_path='preprocessed_shaft_data.parquet', experiment_name='CBM_Predictive_Maintenance'):
        """
        초기화

        Args:
            data_path: 전처리된 데이터 경로
            experiment_name: MLflow 실험 이름
        """
        self.data_path = data_path
        self.experiment_name = experiment_name

        # MLflow 실험 설정
        mlflow.set_experiment(experiment_name)
        print(f"✅ MLflow 실험 설정: {experiment_name}")

        # 데이터 로드
        self.load_data()

    def load_data(self):
        """데이터 로드 및 준비"""
        print(f"\n📂 데이터 로드 중: {self.data_path}")
        self.df = pd.read_parquet(self.data_path)
        print(f"   데이터 shape: {self.df.shape}")

        # 특징 컬럼
        self.feature_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        if 'timestamp' in self.feature_cols:
            self.feature_cols.remove('timestamp')

        print(f"   특징 컬럼 수: {len(self.feature_cols)}")

    def create_failure_labels(self, threshold_percentile=95):
        """
        고장 라벨 생성 (이상치 기반)

        Args:
            threshold_percentile: 이상치 판단 임계값 백분위수
        """
        print(f"\n🏷️ 고장 라벨 생성 중 (threshold_percentile={threshold_percentile})")

        # 간단한 휴리스틱: 센서 값의 분산이 큰 경우 고장으로 간주
        variance = self.df[self.feature_cols].var(axis=1)
        threshold = np.percentile(variance, threshold_percentile)

        self.df['failure'] = (variance > threshold).astype(int)

        failure_rate = self.df['failure'].mean() * 100
        print(f"   고장 라벨 비율: {failure_rate:.2f}%")

        return self.df['failure']

    def create_rul_labels(self, window_size=100):
        """
        잔여 수명(RUL) 라벨 생성

        Args:
            window_size: RUL 계산 윈도우 크기
        """
        print(f"\n⏳ RUL 라벨 생성 중 (window_size={window_size})")

        # 고장 발생 시점부터 역순으로 카운트
        rul = []
        failure_indices = self.df[self.df['failure'] == 1].index.tolist()

        for idx in self.df.index:
            # 다음 고장까지의 거리
            future_failures = [f for f in failure_indices if f > idx]
            if future_failures:
                rul.append(min(future_failures) - idx)
            else:
                rul.append(window_size)  # 최대 RUL

        self.df['rul'] = np.minimum(rul, window_size)

        print(f"   평균 RUL: {self.df['rul'].mean():.2f}")
        print(f"   최대 RUL: {self.df['rul'].max()}")

        return self.df['rul']

    def prepare_classification_data(self, test_size=0.2, random_state=42):
        """고장 분류 데이터 준비"""
        print(f"\n🔧 분류 데이터 준비 중 (test_size={test_size})")

        X = self.df[self.feature_cols]
        y = self.df['failure']

        # Train/Test 분할
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        # 정규화
        self.scaler_clf = StandardScaler()
        X_train_scaled = self.scaler_clf.fit_transform(X_train)
        X_test_scaled = self.scaler_clf.transform(X_test)

        print(f"   Train shape: {X_train_scaled.shape}")
        print(f"   Test shape: {X_test_scaled.shape}")
        print(f"   Train 고장 비율: {y_train.mean()*100:.2f}%")
        print(f"   Test 고장 비율: {y_test.mean()*100:.2f}%")

        return X_train_scaled, X_test_scaled, y_train, y_test

    def prepare_regression_data(self, test_size=0.2, random_state=42):
        """RUL 회귀 데이터 준비"""
        print(f"\n🔧 회귀 데이터 준비 중 (test_size={test_size})")

        X = self.df[self.feature_cols]
        y = self.df['rul']

        # Train/Test 분할
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )

        # 정규화
        self.scaler_reg = StandardScaler()
        X_train_scaled = self.scaler_reg.fit_transform(X_train)
        X_test_scaled = self.scaler_reg.transform(X_test)

        print(f"   Train shape: {X_train_scaled.shape}")
        print(f"   Test shape: {X_test_scaled.shape}")
        print(f"   Train RUL 평균: {y_train.mean():.2f}")
        print(f"   Test RUL 평균: {y_test.mean():.2f}")

        return X_train_scaled, X_test_scaled, y_train, y_test

    def train_failure_classifier(self, n_estimators=100, max_depth=10):
        """
        Random Forest 고장 분류 모델 학습

        Args:
            n_estimators: 트리 개수
            max_depth: 최대 깊이
        """
        print(f"\n🌲 고장 분류 모델 학습 시작 (Random Forest)")

        with mlflow.start_run(run_name="Failure_Classifier_RF") as run:
            # 파라미터 로깅
            params = {
                "model_type": "RandomForest_Classifier",
                "n_estimators": n_estimators,
                "max_depth": max_depth,
                "random_state": 42
            }
            mlflow.log_params(params)

            # 데이터 준비
            X_train, X_test, y_train, y_test = self.prepare_classification_data()

            # 모델 학습
            clf = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                random_state=42,
                n_jobs=-1
            )
            clf.fit(X_train, y_train)

            # 예측
            y_train_pred = clf.predict(X_train)
            y_test_pred = clf.predict(X_test)

            # 메트릭 계산
            from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

            train_accuracy = accuracy_score(y_train, y_train_pred)
            test_accuracy = accuracy_score(y_test, y_test_pred)
            test_precision = precision_score(y_test, y_test_pred, zero_division=0)
            test_recall = recall_score(y_test, y_test_pred, zero_division=0)
            test_f1 = f1_score(y_test, y_test_pred, zero_division=0)

            # 메트릭 로깅
            mlflow.log_metrics({
                "train_accuracy": train_accuracy,
                "test_accuracy": test_accuracy,
                "test_precision": test_precision,
                "test_recall": test_recall,
                "test_f1": test_f1
            })

            print(f"   ✅ 학습 완료!")
            print(f"   - Train Accuracy: {train_accuracy:.4f}")
            print(f"   - Test Accuracy: {test_accuracy:.4f}")
            print(f"   - Test Precision: {test_precision:.4f}")
            print(f"   - Test Recall: {test_recall:.4f}")
            print(f"   - Test F1: {test_f1:.4f}")

            # 시각화
            self._plot_classification_results(y_test, y_test_pred, clf, X_train)

            # 모델 저장
            mlflow.sklearn.log_model(clf, "model")
            mlflow.log_artifact('failure_classifier_confusion_matrix.png')
            mlflow.log_artifact('failure_classifier_feature_importance.png')

            self.failure_classifier_run_id = run.info.run_id
            print(f"   📊 MLflow Run ID: {self.failure_classifier_run_id}")

            return clf

    def train_rul_regressor(self, n_estimators=100, max_depth=10):
        """
        Random Forest RUL 회귀 모델 학습

        Args:
            n_estimators: 트리 개수
            max_depth: 최대 깊이
        """
        print(f"\n🌲 RUL 회귀 모델 학습 시작 (Random Forest)")

        with mlflow.start_run(run_name="RUL_Regressor_RF") as run:
            # 파라미터 로깅
            params = {
                "model_type": "RandomForest_Regressor",
                "n_estimators": n_estimators,
                "max_depth": max_depth,
                "random_state": 42
            }
            mlflow.log_params(params)

            # 데이터 준비
            X_train, X_test, y_train, y_test = self.prepare_regression_data()

            # 모델 학습
            reg = RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                random_state=42,
                n_jobs=-1
            )
            reg.fit(X_train, y_train)

            # 예측
            y_train_pred = reg.predict(X_train)
            y_test_pred = reg.predict(X_test)

            # 메트릭 계산
            train_mse = mean_squared_error(y_train, y_train_pred)
            test_mse = mean_squared_error(y_test, y_test_pred)
            train_mae = mean_absolute_error(y_train, y_train_pred)
            test_mae = mean_absolute_error(y_test, y_test_pred)
            train_r2 = r2_score(y_train, y_train_pred)
            test_r2 = r2_score(y_test, y_test_pred)

            # 메트릭 로깅
            mlflow.log_metrics({
                "train_mse": train_mse,
                "test_mse": test_mse,
                "train_mae": train_mae,
                "test_mae": test_mae,
                "train_r2": train_r2,
                "test_r2": test_r2
            })

            print(f"   ✅ 학습 완료!")
            print(f"   - Train MSE: {train_mse:.4f}, MAE: {train_mae:.4f}, R²: {train_r2:.4f}")
            print(f"   - Test MSE: {test_mse:.4f}, MAE: {test_mae:.4f}, R²: {test_r2:.4f}")

            # 시각화
            self._plot_regression_results(y_test, y_test_pred, reg, X_train)

            # 모델 저장
            mlflow.sklearn.log_model(reg, "model")
            mlflow.log_artifact('rul_regressor_predictions.png')
            mlflow.log_artifact('rul_regressor_feature_importance.png')

            self.rul_regressor_run_id = run.info.run_id
            print(f"   📊 MLflow Run ID: {self.rul_regressor_run_id}")

            return reg

    def train_lstm_rul_model(self, lstm_units=64, epochs=50, batch_size=256, timesteps=10):
        """
        LSTM RUL 예측 모델 학습

        Args:
            lstm_units: LSTM 유닛 수
            epochs: 학습 에포크
            batch_size: 배치 크기
            timesteps: 시계열 윈도우 크기
        """
        print(f"\n🔄 LSTM RUL 모델 학습 시작")

        with mlflow.start_run(run_name="RUL_LSTM") as run:
            # 데이터 준비
            X_train, X_test, y_train, y_test = self.prepare_regression_data()

            # 시계열 변환
            X_train_lstm = self._create_sequences(X_train, timesteps)
            X_test_lstm = self._create_sequences(X_test, timesteps)
            y_train_lstm = y_train[timesteps-1:]
            y_test_lstm = y_test[timesteps-1:]

            # 파라미터 로깅
            params = {
                "model_type": "LSTM_RUL",
                "lstm_units": lstm_units,
                "epochs": epochs,
                "batch_size": batch_size,
                "timesteps": timesteps,
                "optimizer": "adam",
                "loss": "mse"
            }
            mlflow.log_params(params)

            # 모델 구성
            model = Sequential([
                LSTM(lstm_units, activation='relu', return_sequences=True,
                     input_shape=(timesteps, X_train.shape[1])),
                Dropout(0.2),
                LSTM(lstm_units // 2, activation='relu'),
                Dropout(0.2),
                Dense(32, activation='relu'),
                Dense(1)
            ])

            model.compile(optimizer='adam', loss='mse', metrics=['mae'])

            # Early Stopping
            early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

            # 학습
            history = model.fit(
                X_train_lstm, y_train_lstm,
                epochs=epochs,
                batch_size=batch_size,
                validation_split=0.1,
                callbacks=[early_stop],
                verbose=1
            )

            # 메트릭 로깅
            mlflow.log_metric("final_train_loss", history.history['loss'][-1])
            mlflow.log_metric("final_val_loss", history.history['val_loss'][-1])
            mlflow.log_metric("epochs_trained", len(history.history['loss']))

            # 예측
            y_train_pred = model.predict(X_train_lstm, verbose=0).flatten()
            y_test_pred = model.predict(X_test_lstm, verbose=0).flatten()

            # 메트릭 계산
            test_mse = mean_squared_error(y_test_lstm, y_test_pred)
            test_mae = mean_absolute_error(y_test_lstm, y_test_pred)
            test_r2 = r2_score(y_test_lstm, y_test_pred)

            mlflow.log_metrics({
                "test_mse": test_mse,
                "test_mae": test_mae,
                "test_r2": test_r2
            })

            print(f"   ✅ 학습 완료!")
            print(f"   - Test MSE: {test_mse:.4f}, MAE: {test_mae:.4f}, R²: {test_r2:.4f}")

            # 시각화
            self._plot_lstm_results(history, y_test_lstm, y_test_pred)

            # 모델 저장
            mlflow.keras.log_model(model, "model")
            mlflow.log_artifact('lstm_rul_training_history.png')
            mlflow.log_artifact('lstm_rul_predictions.png')

            self.lstm_rul_run_id = run.info.run_id
            print(f"   📊 MLflow Run ID: {self.lstm_rul_run_id}")

            return model

    def _create_sequences(self, data, timesteps):
        """시계열 시퀀스 생성"""
        sequences = []
        for i in range(len(data) - timesteps + 1):
            sequences.append(data[i:i+timesteps])
        return np.array(sequences)

    def _plot_classification_results(self, y_true, y_pred, model, X_train):
        """분류 결과 시각화"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Confusion Matrix
        cm = confusion_matrix(y_true, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0])
        axes[0].set_xlabel('예측')
        axes[0].set_ylabel('실제')
        axes[0].set_title('Confusion Matrix')

        # Feature Importance
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1][:10]

        axes[1].barh(range(len(indices)), importances[indices])
        axes[1].set_yticks(range(len(indices)))
        axes[1].set_yticklabels([self.feature_cols[i] for i in indices])
        axes[1].set_xlabel('중요도')
        axes[1].set_title('상위 10개 특징 중요도')
        axes[1].invert_yaxis()

        plt.tight_layout()
        plt.savefig('failure_classifier_confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.close()

        # Feature importance 별도 저장
        plt.figure(figsize=(10, 6))
        plt.barh(range(len(indices)), importances[indices])
        plt.yticks(range(len(indices)), [self.feature_cols[i] for i in indices])
        plt.xlabel('중요도')
        plt.title('고장 예측 특징 중요도')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig('failure_classifier_feature_importance.png', dpi=300, bbox_inches='tight')
        plt.close()

    def _plot_regression_results(self, y_true, y_pred, model, X_train):
        """회귀 결과 시각화"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # 예측 vs 실제
        axes[0].scatter(y_true, y_pred, alpha=0.5, s=1)
        axes[0].plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
        axes[0].set_xlabel('실제 RUL')
        axes[0].set_ylabel('예측 RUL')
        axes[0].set_title('RUL 예측 vs 실제')
        axes[0].grid(True)

        # Feature Importance
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1][:10]

        axes[1].barh(range(len(indices)), importances[indices])
        axes[1].set_yticks(range(len(indices)))
        axes[1].set_yticklabels([self.feature_cols[i] for i in indices])
        axes[1].set_xlabel('중요도')
        axes[1].set_title('상위 10개 특징 중요도')
        axes[1].invert_yaxis()

        plt.tight_layout()
        plt.savefig('rul_regressor_predictions.png', dpi=300, bbox_inches='tight')
        plt.close()

        # Feature importance 별도 저장
        plt.figure(figsize=(10, 6))
        plt.barh(range(len(indices)), importances[indices])
        plt.yticks(range(len(indices)), [self.feature_cols[i] for i in indices])
        plt.xlabel('중요도')
        plt.title('RUL 예측 특징 중요도')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig('rul_regressor_feature_importance.png', dpi=300, bbox_inches='tight')
        plt.close()

    def _plot_lstm_results(self, history, y_true, y_pred):
        """LSTM 결과 시각화"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # 학습 히스토리
        axes[0].plot(history.history['loss'], label='Train Loss')
        axes[0].plot(history.history['val_loss'], label='Validation Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('LSTM RUL 학습 히스토리')
        axes[0].legend()
        axes[0].grid(True)

        # 예측 vs 실제
        axes[1].scatter(y_true, y_pred, alpha=0.5, s=1)
        axes[1].plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
        axes[1].set_xlabel('실제 RUL')
        axes[1].set_ylabel('예측 RUL')
        axes[1].set_title('LSTM RUL 예측 vs 실제')
        axes[1].grid(True)

        plt.tight_layout()
        plt.savefig('lstm_rul_predictions.png', dpi=300, bbox_inches='tight')
        plt.close()

        # 학습 히스토리 별도 저장
        plt.figure(figsize=(10, 6))
        plt.plot(history.history['loss'], label='Train Loss')
        plt.plot(history.history['val_loss'], label='Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('LSTM RUL 학습 히스토리')
        plt.legend()
        plt.grid(True)
        plt.savefig('lstm_rul_training_history.png', dpi=300, bbox_inches='tight')
        plt.close()


def main():
    """메인 실행 함수"""
    print("=" * 80)
    print("🔧 CBM 예측 유지보수 시스템 - MLflow 통합 버전")
    print("=" * 80)

    # 초기화
    pm = PredictiveMaintenanceMLflow(
        data_path='preprocessed_shaft_data.parquet',
        experiment_name='CBM_Predictive_Maintenance'
    )

    # 라벨 생성
    pm.create_failure_labels(threshold_percentile=95)
    pm.create_rul_labels(window_size=100)

    # 1. 고장 분류 모델 학습
    failure_clf = pm.train_failure_classifier(n_estimators=100, max_depth=10)

    # 2. RUL 회귀 모델 학습
    rul_reg = pm.train_rul_regressor(n_estimators=100, max_depth=10)

    # 3. LSTM RUL 모델 학습
    lstm_rul = pm.train_lstm_rul_model(lstm_units=64, epochs=50, batch_size=256, timesteps=10)

    print("\n" + "=" * 80)
    print("✅ 모든 예측 모델 학습 및 MLflow 추적 완료!")
    print("=" * 80)
    print("\n📊 MLflow UI 실행:")
    print("   mlflow ui --port 5000")
    print("   브라우저에서 http://localhost:5000 접속")


if __name__ == "__main__":
    main()
