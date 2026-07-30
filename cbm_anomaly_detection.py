"""
선박 추진축계 CBM - 이상 탐지 모델
Isolation Forest, Autoencoder, LSTM-Autoencoder
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import joblib
import warnings
warnings.filterwarnings('ignore')


class IsolationForestDetector:
    """Isolation Forest 기반 이상 탐지"""

    def __init__(self, contamination=0.1, random_state=42):
        """
        Parameters:
        -----------
        contamination : float
            이상치 비율 (0.1 = 10%)
        random_state : int
            랜덤 시드
        """
        self.model = IsolationForest(
            contamination=contamination,
            random_state=random_state,
            n_estimators=100,
            max_samples='auto',
            max_features=1.0,
            n_jobs=-1
        )
        self.contamination = contamination

    def fit(self, X):
        """
        모델 학습

        Parameters:
        -----------
        X : array-like
            학습 데이터
        """
        print(f"[Isolation Forest] 학습 시작...")
        self.model.fit(X)
        print(f"✓ 학습 완료")
        return self

    def predict(self, X):
        """
        이상 탐지 예측

        Parameters:
        -----------
        X : array-like
            테스트 데이터

        Returns:
        --------
        predictions : array
            1: 정상, -1: 이상
        scores : array
            이상 점수 (음수일수록 이상)
        """
        predictions = self.model.predict(X)
        scores = self.model.decision_function(X)
        return predictions, scores

    def evaluate(self, X, y_true=None):
        """
        모델 평가

        Parameters:
        -----------
        X : array-like
            테스트 데이터
        y_true : array-like
            실제 레이블 (있는 경우)
        """
        predictions, scores = self.predict(X)
        anomaly_ratio = (predictions == -1).sum() / len(predictions)

        print(f"\n[Isolation Forest] 평가 결과")
        print(f"  이상 탐지 비율: {anomaly_ratio*100:.2f}%")
        print(f"  이상 점수 범위: [{scores.min():.4f}, {scores.max():.4f}]")

        if y_true is not None:
            # 레이블이 있는 경우
            predictions_binary = (predictions == -1).astype(int)
            print(f"\n{classification_report(y_true, predictions_binary)}")

        return predictions, scores

    def save_model(self, path):
        """모델 저장"""
        joblib.dump(self.model, path)
        print(f"✓ 모델 저장: {path}")

    def load_model(self, path):
        """모델 로드"""
        self.model = joblib.load(path)
        print(f"✓ 모델 로드: {path}")


class AutoencoderDetector:
    """Autoencoder 기반 이상 탐지"""

    def __init__(self, input_dim, encoding_dim=32, hidden_layers=[64, 32]):
        """
        Parameters:
        -----------
        input_dim : int
            입력 차원
        encoding_dim : int
            인코딩 차원 (잠재 공간)
        hidden_layers : list
            히든 레이어 구조
        """
        self.input_dim = input_dim
        self.encoding_dim = encoding_dim
        self.hidden_layers = hidden_layers
        self.model = None
        self.threshold = None
        self.history = None

    def build_model(self):
        """Autoencoder 모델 구축"""
        # Encoder
        input_layer = layers.Input(shape=(self.input_dim,))
        encoded = input_layer

        for units in self.hidden_layers:
            encoded = layers.Dense(units, activation='relu')(encoded)
            encoded = layers.Dropout(0.2)(encoded)

        encoded = layers.Dense(self.encoding_dim, activation='relu', name='encoding')(encoded)

        # Decoder
        decoded = encoded
        for units in reversed(self.hidden_layers):
            decoded = layers.Dense(units, activation='relu')(decoded)
            decoded = layers.Dropout(0.2)(decoded)

        decoded = layers.Dense(self.input_dim, activation='linear')(decoded)

        # Autoencoder
        self.model = Model(inputs=input_layer, outputs=decoded)
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )

        print("[Autoencoder] 모델 구조:")
        self.model.summary()

        return self

    def fit(self, X_train, X_val=None, epochs=100, batch_size=256):
        """
        모델 학습

        Parameters:
        -----------
        X_train : array-like
            학습 데이터
        X_val : array-like
            검증 데이터
        epochs : int
            에포크 수
        batch_size : int
            배치 크기
        """
        if self.model is None:
            self.build_model()

        callbacks = [
            EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)
        ]

        print(f"\n[Autoencoder] 학습 시작...")
        self.history = self.model.fit(
            X_train, X_train,
            validation_data=(X_val, X_val) if X_val is not None else None,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )

        # 재구성 오차 임계값 설정 (95 percentile)
        train_reconstructions = self.model.predict(X_train)
        train_errors = np.mean(np.abs(X_train - train_reconstructions), axis=1)
        self.threshold = np.percentile(train_errors, 95)

        print(f"✓ 학습 완료")
        print(f"  재구성 오차 임계값: {self.threshold:.6f}")

        return self

    def predict(self, X):
        """
        이상 탐지 예측

        Parameters:
        -----------
        X : array-like
            테스트 데이터

        Returns:
        --------
        predictions : array
            0: 정상, 1: 이상
        errors : array
            재구성 오차
        """
        reconstructions = self.model.predict(X, verbose=0)
        errors = np.mean(np.abs(X - reconstructions), axis=1)
        predictions = (errors > self.threshold).astype(int)

        return predictions, errors

    def evaluate(self, X, y_true=None):
        """모델 평가"""
        predictions, errors = self.predict(X)
        anomaly_ratio = predictions.sum() / len(predictions)

        print(f"\n[Autoencoder] 평가 결과")
        print(f"  이상 탐지 비율: {anomaly_ratio*100:.2f}%")
        print(f"  재구성 오차 범위: [{errors.min():.6f}, {errors.max():.6f}]")
        print(f"  임계값: {self.threshold:.6f}")

        if y_true is not None:
            print(f"\n{classification_report(y_true, predictions)}")

        return predictions, errors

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
        plt.savefig('autoencoder_training_history.png', dpi=150)
        print("✓ 학습 히스토리 저장: autoencoder_training_history.png")

    def save_model(self, path):
        """모델 저장"""
        self.model.save(path)
        # 임계값 저장
        np.save(path.replace('.h5', '_threshold.npy'), self.threshold)
        print(f"✓ 모델 저장: {path}")

    def load_model(self, path):
        """모델 로드"""
        self.model = keras.models.load_model(path)
        # 임계값 로드
        self.threshold = np.load(path.replace('.h5', '_threshold.npy'))
        print(f"✓ 모델 로드: {path}")


class LSTMAutoencoderDetector:
    """LSTM Autoencoder 기반 시계열 이상 탐지"""

    def __init__(self, sequence_length, n_features, encoding_dim=32):
        """
        Parameters:
        -----------
        sequence_length : int
            시퀀스 길이
        n_features : int
            특징 개수
        encoding_dim : int
            인코딩 차원
        """
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.encoding_dim = encoding_dim
        self.model = None
        self.threshold = None
        self.history = None

    def build_model(self):
        """LSTM Autoencoder 모델 구축 (NaN 방지 버전)"""
        # Encoder
        input_layer = layers.Input(shape=(self.sequence_length, self.n_features))

        # LSTM Encoder - tanh 활성화 함수 사용 (relu 대신)
        encoded = layers.LSTM(64, activation='tanh', return_sequences=True,
                            recurrent_dropout=0.1)(input_layer)
        encoded = layers.BatchNormalization()(encoded)
        encoded = layers.LSTM(32, activation='tanh', return_sequences=False,
                            recurrent_dropout=0.1)(encoded)
        encoded = layers.BatchNormalization()(encoded)
        encoded = layers.Dense(self.encoding_dim, activation='tanh', name='encoding')(encoded)

        # Decoder
        decoded = layers.RepeatVector(self.sequence_length)(encoded)
        decoded = layers.LSTM(32, activation='tanh', return_sequences=True,
                            recurrent_dropout=0.1)(decoded)
        decoded = layers.BatchNormalization()(decoded)
        decoded = layers.LSTM(64, activation='tanh', return_sequences=True,
                            recurrent_dropout=0.1)(decoded)
        decoded = layers.BatchNormalization()(decoded)
        decoded = layers.TimeDistributed(layers.Dense(self.n_features))(decoded)

        # LSTM Autoencoder
        self.model = Model(inputs=input_layer, outputs=decoded)

        # Learning rate 낮추고 gradient clipping 추가
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.0001, clipnorm=1.0),
            loss='mse',
            metrics=['mae']
        )

        print("[LSTM Autoencoder] 모델 구조:")
        self.model.summary()

        return self

    def fit(self, X_train, X_val=None, epochs=50, batch_size=128):
        """모델 학습"""
        if self.model is None:
            self.build_model()

        callbacks = [
            EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)
        ]

        print(f"\n[LSTM Autoencoder] 학습 시작...")
        self.history = self.model.fit(
            X_train, X_train,
            validation_data=(X_val, X_val) if X_val is not None else None,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )

        # 재구성 오차 임계값 설정
        train_reconstructions = self.model.predict(X_train)
        train_errors = np.mean(np.abs(X_train - train_reconstructions), axis=(1, 2))
        self.threshold = np.percentile(train_errors, 95)

        print(f"✓ 학습 완료")
        print(f"  재구성 오차 임계값: {self.threshold:.6f}")

        return self

    def predict(self, X):
        """이상 탐지 예측"""
        reconstructions = self.model.predict(X, verbose=0)
        errors = np.mean(np.abs(X - reconstructions), axis=(1, 2))
        predictions = (errors > self.threshold).astype(int)

        return predictions, errors

    def evaluate(self, X, y_true=None):
        """모델 평가"""
        predictions, errors = self.predict(X)
        anomaly_ratio = predictions.sum() / len(predictions)

        print(f"\n[LSTM Autoencoder] 평가 결과")
        print(f"  이상 탐지 비율: {anomaly_ratio*100:.2f}%")
        print(f"  재구성 오차 범위: [{errors.min():.6f}, {errors.max():.6f}]")
        print(f"  임계값: {self.threshold:.6f}")

        if y_true is not None:
            print(f"\n{classification_report(y_true, predictions)}")

        return predictions, errors

    def save_model(self, path):
        """모델 저장"""
        self.model.save(path)
        np.save(path.replace('.h5', '_threshold.npy'), self.threshold)
        print(f"✓ 모델 저장: {path}")

    def load_model(self, path):
        """모델 로드"""
        self.model = keras.models.load_model(path)
        self.threshold = np.load(path.replace('.h5', '_threshold.npy'))
        print(f"✓ 모델 로드: {path}")


def visualize_anomalies(df, predictions, errors, method_name=''):
    """이상 탐지 결과 시각화"""
    fig, axes = plt.subplots(3, 1, figsize=(15, 10))

    # 시간 인덱스
    time_idx = np.arange(len(predictions))

    # 1. 진동 데이터 + 이상 탐지
    axes[0].plot(time_idx, df['total_vibration'].values[:len(predictions)], label='Total Vibration', alpha=0.7)
    anomaly_idx = np.where(predictions == 1)[0] if predictions.max() == 1 else np.where(predictions == -1)[0]
    axes[0].scatter(anomaly_idx, df['total_vibration'].values[anomaly_idx], color='red', label='Anomaly', s=10)
    axes[0].set_ylabel('Total Vibration')
    axes[0].set_title(f'{method_name} - Anomaly Detection Results')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # 2. RPM
    axes[1].plot(time_idx, df['RTTN_SPDMTR'].values[:len(predictions)], label='RPM', color='green', alpha=0.7)
    axes[1].scatter(anomaly_idx, df['RTTN_SPDMTR'].values[anomaly_idx], color='red', label='Anomaly', s=10)
    axes[1].set_ylabel('RPM')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # 3. 이상 점수
    axes[2].plot(time_idx, errors, label='Anomaly Score', color='blue', alpha=0.7)
    axes[2].axhline(y=np.percentile(errors, 95), color='red', linestyle='--', label='Threshold (95%)')
    axes[2].set_xlabel('Time Index')
    axes[2].set_ylabel('Anomaly Score')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    filename = f'{method_name.lower().replace(" ", "_")}_anomaly_visualization.png'
    plt.savefig(filename, dpi=150)
    print(f"✓ 시각화 저장: {filename}")


def main():
    """이상 탐지 모델 학습 및 평가"""
    print("="*60)
    print("선박 추진축계 이상 탐지 모델")
    print("="*60)

    # 전처리된 데이터 로드
    print("\n[1/4] 데이터 로드 중...")
    df = pd.read_parquet('preprocessed_shaft_data.parquet')
    print(f"✓ 데이터 로드 완료: {df.shape}")

    # 특징 선택
    feature_cols = [col for col in df.columns if col not in
                   ['VSL_NO', 'TRNNG_SHP_NAME', 'MSRM_DTM'] and '_outlier' not in col]

    X = df[feature_cols].values
    print(f"  특징 개수: {len(feature_cols)}")

    # 학습/테스트 분할
    X_train, X_test = train_test_split(X, test_size=0.2, random_state=42)
    print(f"  학습 데이터: {X_train.shape}")
    print(f"  테스트 데이터: {X_test.shape}")

    # ===== 1. Isolation Forest =====
    print("\n" + "="*60)
    print("[2/4] Isolation Forest 모델")
    print("="*60)
    if_detector = IsolationForestDetector(contamination=0.05)
    if_detector.fit(X_train)
    if_predictions, if_scores = if_detector.evaluate(X_test)
    if_detector.save_model('isolation_forest_model.pkl')

    # 시각화
    visualize_anomalies(df.iloc[-len(X_test):], if_predictions, -if_scores, 'Isolation Forest')

    # ===== 2. Autoencoder =====
    print("\n" + "="*60)
    print("[3/4] Autoencoder 모델")
    print("="*60)
    ae_detector = AutoencoderDetector(
        input_dim=X_train.shape[1],
        encoding_dim=32,
        hidden_layers=[64, 32]
    )
    ae_detector.build_model()

    # 검증 데이터 분할
    X_train_ae, X_val_ae = train_test_split(X_train, test_size=0.2, random_state=42)
    ae_detector.fit(X_train_ae, X_val_ae, epochs=100, batch_size=256)
    ae_predictions, ae_errors = ae_detector.evaluate(X_test)
    ae_detector.save_model('autoencoder_model.h5')
    ae_detector.plot_training_history()

    # 시각화
    visualize_anomalies(df.iloc[-len(X_test):], ae_predictions, ae_errors, 'Autoencoder')

    # ===== 3. LSTM Autoencoder =====
    print("\n" + "="*60)
    print("[4/4] LSTM Autoencoder 모델")
    print("="*60)

    # 시퀀스 데이터 생성 (직접 구현 + 데이터 검증)
    def create_sequences(data, sequence_length=100):
        X = []
        for i in range(len(data) - sequence_length):
            X.append(data[i:i+sequence_length])
        return np.array(X)

    sequence_length = 100

    # 데이터 검증: NaN/Inf 체크 및 제거
    feature_data = df[feature_cols].values
    print(f"  데이터 검증 중...")
    print(f"    NaN 개수: {np.isnan(feature_data).sum()}")
    print(f"    Inf 개수: {np.isinf(feature_data).sum()}")

    # NaN/Inf를 0으로 치환 (또는 제거)
    feature_data = np.nan_to_num(feature_data, nan=0.0, posinf=0.0, neginf=0.0)

    X_seq = create_sequences(feature_data, sequence_length=sequence_length)
    print(f"  시퀀스 데이터: {X_seq.shape}")
    print(f"  시퀀스 데이터 범위: [{X_seq.min():.4f}, {X_seq.max():.4f}]")

    # 학습/테스트 분할
    X_train_seq, X_test_seq = train_test_split(X_seq, test_size=0.2, random_state=42)
    X_train_lstm, X_val_lstm = train_test_split(X_train_seq, test_size=0.2, random_state=42)

    lstm_detector = LSTMAutoencoderDetector(
        sequence_length=sequence_length,
        n_features=X_seq.shape[2],
        encoding_dim=32
    )
    lstm_detector.build_model()
    lstm_detector.fit(X_train_lstm, X_val_lstm, epochs=50, batch_size=128)
    lstm_predictions, lstm_errors = lstm_detector.evaluate(X_test_seq)
    lstm_detector.save_model('lstm_autoencoder_model.h5')

    # 시각화
    visualize_anomalies(df.iloc[-len(X_test_seq):], lstm_predictions, lstm_errors, 'LSTM Autoencoder')

    # ===== 결과 비교 =====
    print("\n" + "="*60)
    print("모델 비교")
    print("="*60)
    print(f"{'모델':<20} {'이상 탐지 비율':<15} {'평균 이상 점수':<15}")
    print("-"*60)

    if_anomaly_ratio = (if_predictions == -1).sum() / len(if_predictions) * 100
    ae_anomaly_ratio = ae_predictions.sum() / len(ae_predictions) * 100
    lstm_anomaly_ratio = lstm_predictions.sum() / len(lstm_predictions) * 100

    print(f"{'Isolation Forest':<20} {if_anomaly_ratio:>6.2f}% {np.abs(if_scores).mean():>15.6f}")
    print(f"{'Autoencoder':<20} {ae_anomaly_ratio:>6.2f}% {ae_errors.mean():>15.6f}")
    print(f"{'LSTM Autoencoder':<20} {lstm_anomaly_ratio:>6.2f}% {lstm_errors.mean():>15.6f}")

    print("\n✓ 모든 모델 학습 및 평가 완료!")


if __name__ == "__main__":
    main()
