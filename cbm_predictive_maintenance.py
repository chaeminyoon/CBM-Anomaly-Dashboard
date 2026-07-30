"""
선박 추진축계 CBM - 예지 보전 (Predictive Maintenance)
RUL (Remaining Useful Life) 예측
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import joblib
import warnings
warnings.filterwarnings('ignore')


class HealthIndexEstimator:
    """건강 지수(Health Index) 추정"""

    def __init__(self):
        self.baseline_stats = {}

    def compute_health_index(self, df, method='degradation_score'):
        """
        건강 지수 계산

        Parameters:
        -----------
        df : pd.DataFrame
            특징 데이터
        method : str
            'degradation_score', 'weighted_features'

        Returns:
        --------
        health_index : array
            건강 지수 (0~100, 100이 최상)
        """
        if method == 'degradation_score':
            # 진동 기반 열화 점수
            vibration_cols = ['SH_LD_EBY_VIBRAT_rms', 'SH_TD_EBY_VIBRAT_rms',
                             'VD_EBY_VIBRAT_rms', 'HD_EBY_VIBRAT_rms']

            # 정규화된 진동 값들의 평균
            vibration_score = df[vibration_cols].mean(axis=1)

            # 건강 지수로 변환 (높은 진동 = 낮은 건강 지수)
            health_index = 100 * (1 - (vibration_score - vibration_score.min()) /
                                 (vibration_score.max() - vibration_score.min()))

        elif method == 'weighted_features':
            # 가중치 기반 건강 지수
            weights = {
                'total_vibration': 0.3,
                'max_vibration': 0.2,
                'SH_LD_EBY_VIBRAT_rms': 0.15,
                'SH_TD_EBY_VIBRAT_rms': 0.15,
                'vibration_variance': 0.1,
                'rpm_std': 0.1
            }

            weighted_sum = 0
            for feature, weight in weights.items():
                if feature in df.columns:
                    normalized = (df[feature] - df[feature].min()) / (df[feature].max() - df[feature].min())
                    weighted_sum += weight * normalized

            health_index = 100 * (1 - weighted_sum)

        return health_index.values

    def compute_rul(self, health_index, failure_threshold=30, current_idx=None):
        """
        RUL (Remaining Useful Life) 계산

        Parameters:
        -----------
        health_index : array
            건강 지수
        failure_threshold : float
            고장 임계값 (건강 지수가 이 값 이하면 고장으로 간주)
        current_idx : int
            현재 시점 인덱스 (None이면 각 시점별 RUL 계산)

        Returns:
        --------
        rul : array or int
            잔여 수명 (시간 단위)
        """
        if current_idx is not None:
            # 특정 시점의 RUL
            current_hi = health_index[current_idx]
            if current_hi <= failure_threshold:
                return 0

            # 선형 열화 가정
            future_hi = health_index[current_idx:]
            failure_points = np.where(future_hi <= failure_threshold)[0]

            if len(failure_points) > 0:
                return failure_points[0]
            else:
                # 선형 외삽
                degradation_rate = np.gradient(health_index[max(0, current_idx-100):current_idx+1])
                avg_degradation = np.mean(degradation_rate[degradation_rate < 0])

                if avg_degradation < 0:
                    rul = (current_hi - failure_threshold) / abs(avg_degradation)
                    return max(0, int(rul))
                else:
                    return 999999  # 열화가 관찰되지 않음

        else:
            # 모든 시점의 RUL
            rul_array = np.zeros(len(health_index))
            for i in range(len(health_index)):
                rul_array[i] = self.compute_rul(health_index, failure_threshold, current_idx=i)

            return rul_array


class RULPredictor:
    """RUL 예측 모델 (RandomForest, GradientBoosting)"""

    def __init__(self, model_type='random_forest'):
        """
        Parameters:
        -----------
        model_type : str
            'random_forest', 'gradient_boosting'
        """
        self.model_type = model_type

        if model_type == 'random_forest':
            self.model = RandomForestRegressor(
                n_estimators=100,
                max_depth=20,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )
        elif model_type == 'gradient_boosting':
            self.model = GradientBoostingRegressor(
                n_estimators=100,
                max_depth=10,
                learning_rate=0.1,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42
            )

        self.feature_importance = None

    def fit(self, X_train, y_train):
        """모델 학습"""
        print(f"[{self.model_type}] RUL 예측 모델 학습 중...")
        self.model.fit(X_train, y_train)

        # Feature Importance
        self.feature_importance = pd.DataFrame({
            'feature': [f'feature_{i}' for i in range(X_train.shape[1])],
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)

        print(f"✓ 학습 완료")
        return self

    def predict(self, X):
        """RUL 예측"""
        return self.model.predict(X)

    def evaluate(self, X_test, y_test):
        """모델 평가"""
        y_pred = self.predict(X_test)

        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        print(f"\n[{self.model_type}] 평가 결과")
        print(f"  RMSE: {rmse:.2f}")
        print(f"  MAE: {mae:.2f}")
        print(f"  R²: {r2:.4f}")

        return y_pred, {'rmse': rmse, 'mae': mae, 'r2': r2}

    def plot_feature_importance(self, top_n=20):
        """Feature Importance 시각화"""
        if self.feature_importance is None:
            print("Feature importance가 없습니다.")
            return

        plt.figure(figsize=(10, 6))
        top_features = self.feature_importance.head(top_n)
        plt.barh(range(len(top_features)), top_features['importance'].values)
        plt.yticks(range(len(top_features)), top_features['feature'].values)
        plt.xlabel('Importance')
        plt.title(f'Top {top_n} Feature Importance - {self.model_type}')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig(f'{self.model_type}_feature_importance.png', dpi=150)
        print(f"✓ Feature Importance 저장: {self.model_type}_feature_importance.png")

    def save_model(self, path):
        """모델 저장"""
        joblib.dump(self.model, path)
        print(f"✓ 모델 저장: {path}")

    def load_model(self, path):
        """모델 로드"""
        self.model = joblib.load(path)
        print(f"✓ 모델 로드: {path}")


class LSTMRULPredictor:
    """LSTM 기반 RUL 예측 모델"""

    def __init__(self, sequence_length, n_features):
        """
        Parameters:
        -----------
        sequence_length : int
            시퀀스 길이
        n_features : int
            특징 개수
        """
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.model = None
        self.history = None

    def build_model(self):
        """LSTM 모델 구축 (NaN 방지 버전)"""
        model = keras.Sequential([
            layers.LSTM(64, activation='tanh', return_sequences=True,
                       input_shape=(self.sequence_length, self.n_features),
                       recurrent_dropout=0.1),
            layers.BatchNormalization(),
            layers.LSTM(32, activation='tanh', return_sequences=False,
                       recurrent_dropout=0.1),
            layers.BatchNormalization(),
            layers.Dense(32, activation='relu'),
            layers.Dropout(0.2),
            layers.Dense(16, activation='relu'),
            layers.Dense(1, activation='linear')  # RUL 출력
        ])

        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.0001, clipnorm=1.0),
            loss='mse',
            metrics=['mae', 'mse']
        )

        self.model = model

        print("[LSTM RUL] 모델 구조:")
        self.model.summary()

        return self

    def fit(self, X_train, y_train, X_val=None, y_val=None, epochs=100, batch_size=64):
        """모델 학습"""
        if self.model is None:
            self.build_model()

        callbacks = [
            EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=7, min_lr=1e-6),
            ModelCheckpoint('lstm_rul_best.h5', monitor='val_loss', save_best_only=True)
        ]

        print(f"\n[LSTM RUL] 학습 시작...")
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val) if X_val is not None else None,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )

        print(f"✓ 학습 완료")
        return self

    def predict(self, X):
        """RUL 예측"""
        return self.model.predict(X, verbose=0).flatten()

    def evaluate(self, X_test, y_test):
        """모델 평가"""
        y_pred = self.predict(X_test)

        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        print(f"\n[LSTM RUL] 평가 결과")
        print(f"  RMSE: {rmse:.2f}")
        print(f"  MAE: {mae:.2f}")
        print(f"  R²: {r2:.4f}")

        return y_pred, {'rmse': rmse, 'mae': mae, 'r2': r2}

    def plot_training_history(self):
        """학습 히스토리 시각화"""
        if self.history is None:
            print("학습 히스토리가 없습니다.")
            return

        fig, axes = plt.subplots(1, 2, figsize=(14, 4))

        # Loss
        axes[0].plot(self.history.history['loss'], label='Train Loss')
        if 'val_loss' in self.history.history:
            axes[0].plot(self.history.history['val_loss'], label='Val Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Training History - Loss')
        axes[0].legend()
        axes[0].grid(True)

        # MAE
        axes[1].plot(self.history.history['mae'], label='Train MAE')
        if 'val_mae' in self.history.history:
            axes[1].plot(self.history.history['val_mae'], label='Val MAE')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('MAE')
        axes[1].set_title('Training History - MAE')
        axes[1].legend()
        axes[1].grid(True)

        plt.tight_layout()
        plt.savefig('lstm_rul_training_history.png', dpi=150)
        print("✓ 학습 히스토리 저장: lstm_rul_training_history.png")

    def save_model(self, path):
        """모델 저장"""
        self.model.save(path)
        print(f"✓ 모델 저장: {path}")

    def load_model(self, path):
        """모델 로드"""
        self.model = keras.models.load_model(path)
        print(f"✓ 모델 로드: {path}")


def visualize_rul_predictions(y_true, y_pred, method_name=''):
    """RUL 예측 결과 시각화"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. 실제 vs 예측
    axes[0, 0].scatter(y_true, y_pred, alpha=0.5, s=10)
    axes[0, 0].plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()],
                    'r--', lw=2, label='Perfect Prediction')
    axes[0, 0].set_xlabel('Actual RUL')
    axes[0, 0].set_ylabel('Predicted RUL')
    axes[0, 0].set_title(f'{method_name} - Actual vs Predicted RUL')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # 2. 시간에 따른 RUL
    time_idx = np.arange(len(y_true))
    axes[0, 1].plot(time_idx, y_true, label='Actual RUL', alpha=0.7)
    axes[0, 1].plot(time_idx, y_pred, label='Predicted RUL', alpha=0.7)
    axes[0, 1].set_xlabel('Time Index')
    axes[0, 1].set_ylabel('RUL')
    axes[0, 1].set_title('RUL over Time')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # 3. 예측 오차 분포
    errors = y_pred - y_true
    axes[1, 0].hist(errors, bins=50, edgecolor='black', alpha=0.7)
    axes[1, 0].axvline(x=0, color='red', linestyle='--', lw=2)
    axes[1, 0].set_xlabel('Prediction Error')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].set_title('Prediction Error Distribution')
    axes[1, 0].grid(True, alpha=0.3)

    # 4. 오차 vs 실제 RUL
    axes[1, 1].scatter(y_true, errors, alpha=0.5, s=10)
    axes[1, 1].axhline(y=0, color='red', linestyle='--', lw=2)
    axes[1, 1].set_xlabel('Actual RUL')
    axes[1, 1].set_ylabel('Prediction Error')
    axes[1, 1].set_title('Error vs Actual RUL')
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    filename = f'{method_name.lower().replace(" ", "_")}_rul_visualization.png'
    plt.savefig(filename, dpi=150)
    print(f"✓ 시각화 저장: {filename}")


def main():
    """예지 보전 모델 학습 및 평가"""
    print("="*60)
    print("선박 추진축계 예지 보전 시스템")
    print("="*60)

    # 전처리된 데이터 로드
    print("\n[1/5] 데이터 로드 중...")
    df = pd.read_parquet('preprocessed_shaft_data.parquet')
    print(f"✓ 데이터 로드 완료: {df.shape}")

    # 건강 지수 계산
    print("\n[2/5] 건강 지수 및 RUL 계산 중...")
    health_estimator = HealthIndexEstimator()
    health_index = health_estimator.compute_health_index(df, method='degradation_score')
    rul_labels = health_estimator.compute_rul(health_index, failure_threshold=30)

    # 데이터프레임에 추가
    df['health_index'] = health_index
    df['rul'] = rul_labels

    print(f"✓ 건강 지수: {health_index.min():.2f} ~ {health_index.max():.2f}")
    print(f"✓ RUL 범위: {rul_labels.min():.0f} ~ {rul_labels.max():.0f}")

    # 건강 지수 시각화
    plt.figure(figsize=(14, 4))
    plt.plot(health_index, label='Health Index', alpha=0.7)
    plt.axhline(y=30, color='red', linestyle='--', lw=2, label='Failure Threshold')
    plt.xlabel('Time Index')
    plt.ylabel('Health Index')
    plt.title('Health Index over Time')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('health_index_timeline.png', dpi=150)
    print("✓ 건강 지수 시각화 저장: health_index_timeline.png")

    # 특징 선택
    feature_cols = [col for col in df.columns if col not in
                   ['VSL_NO', 'TRNNG_SHP_NAME', 'MSRM_DTM', 'health_index', 'rul']
                   and '_outlier' not in col]

    X = df[feature_cols].values
    y = df['rul'].values

    # 학습/테스트 분할
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"  학습 데이터: {X_train.shape}")
    print(f"  테스트 데이터: {X_test.shape}")

    # ===== 1. Random Forest =====
    print("\n" + "="*60)
    print("[3/5] Random Forest RUL 예측 모델")
    print("="*60)
    rf_predictor = RULPredictor(model_type='random_forest')
    rf_predictor.fit(X_train, y_train)
    rf_pred, rf_metrics = rf_predictor.evaluate(X_test, y_test)
    rf_predictor.save_model('random_forest_rul_model.pkl')
    # rf_predictor.plot_feature_importance(top_n=20)

    # 시각화
    visualize_rul_predictions(y_test, rf_pred, 'Random Forest')

    # ===== 2. Gradient Boosting =====
    print("\n" + "="*60)
    print("[4/5] Gradient Boosting RUL 예측 모델")
    print("="*60)
    gb_predictor = RULPredictor(model_type='gradient_boosting')
    gb_predictor.fit(X_train, y_train)
    gb_pred, gb_metrics = gb_predictor.evaluate(X_test, y_test)
    gb_predictor.save_model('gradient_boosting_rul_model.pkl')
    # gb_predictor.plot_feature_importance(top_n=20)

    # 시각화
    visualize_rul_predictions(y_test, gb_pred, 'Gradient Boosting')

    # ===== 3. LSTM RUL =====
    print("\n" + "="*60)
    print("[5/5] LSTM RUL 예측 모델")
    print("="*60)

    # 시퀀스 데이터 생성 (직접 구현 + 데이터 검증)
    def create_sequences_with_target(data, target, sequence_length=100):
        X, y = [], []
        for i in range(len(data) - sequence_length):
            X.append(data[i:i+sequence_length])
            y.append(target[i+sequence_length])
        return np.array(X), np.array(y)

    sequence_length = 100

    # 데이터 검증: NaN/Inf 체크 및 제거
    feature_data = df[feature_cols].values
    rul_data = df['rul'].values

    print(f"  데이터 검증 중...")
    print(f"    특징 NaN 개수: {np.isnan(feature_data).sum()}")
    print(f"    특징 Inf 개수: {np.isinf(feature_data).sum()}")
    print(f"    RUL NaN 개수: {np.isnan(rul_data).sum()}")
    print(f"    RUL Inf 개수: {np.isinf(rul_data).sum()}")

    # NaN/Inf를 0으로 치환
    feature_data = np.nan_to_num(feature_data, nan=0.0, posinf=0.0, neginf=0.0)
    rul_data = np.nan_to_num(rul_data, nan=0.0, posinf=1000.0, neginf=0.0)

    X_seq, y_seq = create_sequences_with_target(
        feature_data,
        rul_data,
        sequence_length=sequence_length
    )
    print(f"  시퀀스 데이터: {X_seq.shape}")
    print(f"  RUL 데이터 범위: [{y_seq.min():.2f}, {y_seq.max():.2f}]")

    # 학습/테스트 분할
    X_train_seq, X_test_seq, y_train_seq, y_test_seq = train_test_split(
        X_seq, y_seq, test_size=0.2, random_state=42
    )
    X_train_lstm, X_val_lstm, y_train_lstm, y_val_lstm = train_test_split(
        X_train_seq, y_train_seq, test_size=0.2, random_state=42
    )

    lstm_predictor = LSTMRULPredictor(
        sequence_length=sequence_length,
        n_features=X_seq.shape[2]
    )
    lstm_predictor.build_model()
    lstm_predictor.fit(X_train_lstm, y_train_lstm, X_val_lstm, y_val_lstm,
                      epochs=100, batch_size=64)
    lstm_pred, lstm_metrics = lstm_predictor.evaluate(X_test_seq, y_test_seq)
    lstm_predictor.save_model('lstm_rul_model.h5')
    lstm_predictor.plot_training_history()

    # 시각화
    visualize_rul_predictions(y_test_seq, lstm_pred, 'LSTM')

    # ===== 결과 비교 =====
    print("\n" + "="*60)
    print("모델 비교")
    print("="*60)
    print(f"{'모델':<20} {'RMSE':<12} {'MAE':<12} {'R²':<12}")
    print("-"*60)
    print(f"{'Random Forest':<20} {rf_metrics['rmse']:>8.2f} {rf_metrics['mae']:>12.2f} {rf_metrics['r2']:>12.4f}")
    print(f"{'Gradient Boosting':<20} {gb_metrics['rmse']:>8.2f} {gb_metrics['mae']:>12.2f} {gb_metrics['r2']:>12.4f}")
    print(f"{'LSTM':<20} {lstm_metrics['rmse']:>8.2f} {lstm_metrics['mae']:>12.2f} {lstm_metrics['r2']:>12.4f}")

    print("\n✓ 모든 예지 보전 모델 학습 및 평가 완료!")

    # 최종 결과 저장
    results_df = pd.DataFrame({
        'actual_rul': y_test[:1000],
        'rf_pred': rf_pred[:1000],
        'gb_pred': gb_pred[:1000],
    })
    results_df.to_csv('rul_predictions_comparison.csv', index=False)
    print("✓ 예측 결과 저장: rul_predictions_comparison.csv")


if __name__ == "__main__":
    main()
