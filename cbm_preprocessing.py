"""
선박 추진축계 CBM - 데이터 전처리 파이프라인
"""
import pandas as pd
import numpy as np
import json
import ijson
from scipy import stats, signal
from scipy.fft import fft, fftfreq
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import warnings
warnings.filterwarnings('ignore')


class ShaftDataPreprocessor:
    """추진축계 데이터 전처리 클래스"""

    def __init__(self):
        self.scaler = StandardScaler()
        self.feature_columns = []

    def load_data_streaming(self, json_path, chunk_size=100000, max_records=None):
        """
        대용량 JSON 파일 스트리밍 방식 로드

        Parameters:
        -----------
        json_path : str
            JSON 파일 경로
        chunk_size : int
            청크 크기
        max_records : int
            최대 로드 레코드 수 (None이면 전체)

        Yields:
        -------
        pd.DataFrame
            청크 단위 데이터프레임
        """
        records = []
        count = 0

        with open(json_path, 'r', encoding='utf-8') as file:
            parser = ijson.items(file, 'item')

            for record in parser:
                records.append(record)
                count += 1

                if len(records) >= chunk_size:
                    df = pd.DataFrame(records)
                    yield self._initial_process(df)
                    records = []

                if max_records and count >= max_records:
                    break

            # 남은 데이터 처리
            if records:
                df = pd.DataFrame(records)
                yield self._initial_process(df)

    def _initial_process(self, df):
        """초기 데이터 처리"""
        # 날짜 변환
        df['MSRM_DTM'] = pd.to_datetime(df['MSRM_DTM'])

        # 숫자형 변환
        numeric_cols = ['RTTN_SPDMTR', 'SH_LD_EBY_VIBRAT', 'SH_TD_EBY_VIBRAT',
                       'VD_EBY_VIBRAT', 'HD_EBY_VIBRAT']
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce')

        # 시간순 정렬
        df = df.sort_values('MSRM_DTM').reset_index(drop=True)

        return df

    def handle_missing_values(self, df, method='interpolate'):
        """
        결측치 처리

        Parameters:
        -----------
        df : pd.DataFrame
            데이터프레임
        method : str
            'interpolate', 'forward_fill', 'drop'
        """
        if method == 'interpolate':
            # 선형 보간
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            df[numeric_cols] = df[numeric_cols].interpolate(method='linear', limit_direction='both')
        elif method == 'forward_fill':
            df = df.fillna(method='ffill').fillna(method='bfill')
        elif method == 'drop':
            df = df.dropna()

        return df

    def detect_outliers(self, df, columns, method='iqr', threshold=3):
        """
        이상치 탐지 및 마킹

        Parameters:
        -----------
        df : pd.DataFrame
            데이터프레임
        columns : list
            이상치 탐지 대상 컬럼
        method : str
            'iqr', 'zscore'
        threshold : float
            임계값

        Returns:
        --------
        pd.DataFrame
            이상치 플래그가 추가된 데이터프레임
        """
        outlier_flags = pd.DataFrame(index=df.index)

        for col in columns:
            if method == 'iqr':
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower = Q1 - threshold * IQR
                upper = Q3 + threshold * IQR
                outlier_flags[f'{col}_outlier'] = ((df[col] < lower) | (df[col] > upper))

            elif method == 'zscore':
                z_scores = np.abs(stats.zscore(df[col].dropna()))
                outlier_flags[f'{col}_outlier'] = z_scores > threshold

        return pd.concat([df, outlier_flags], axis=1)

    def feature_engineering(self, df, window_size=100):
        """
        특징 엔지니어링

        Parameters:
        -----------
        df : pd.DataFrame
            데이터프레임
        window_size : int
            이동 윈도우 크기

        Returns:
        --------
        pd.DataFrame
            특징이 추가된 데이터프레임
        """
        vibration_cols = ['SH_LD_EBY_VIBRAT', 'SH_TD_EBY_VIBRAT', 'VD_EBY_VIBRAT', 'HD_EBY_VIBRAT']

        # 1. 통계적 특징
        for col in vibration_cols:
            # RMS (Root Mean Square)
            df[f'{col}_rms'] = df[col].rolling(window=window_size).apply(
                lambda x: np.sqrt(np.mean(x**2)), raw=True
            )

            # Peak-to-Peak
            df[f'{col}_p2p'] = df[col].rolling(window=window_size).apply(
                lambda x: np.max(x) - np.min(x), raw=True
            )

            # Kurtosis (첨도)
            df[f'{col}_kurtosis'] = df[col].rolling(window=window_size).apply(
                lambda x: stats.kurtosis(x), raw=True
            )

            # Skewness (왜도)
            df[f'{col}_skewness'] = df[col].rolling(window=window_size).apply(
                lambda x: stats.skew(x), raw=True
            )

            # Standard Deviation
            df[f'{col}_std'] = df[col].rolling(window=window_size).std()

            # Moving Average
            df[f'{col}_ma'] = df[col].rolling(window=window_size).mean()

        # 2. 진동 종합 특징
        df['total_vibration'] = df[vibration_cols].abs().mean(axis=1)
        df['max_vibration'] = df[vibration_cols].abs().max(axis=1)
        df['vibration_variance'] = df[vibration_cols].var(axis=1)

        # 3. RPM 관련 특징
        df['rpm_change'] = df['RTTN_SPDMTR'].diff()
        df['rpm_acceleration'] = df['rpm_change'].diff()
        df['rpm_ma'] = df['RTTN_SPDMTR'].rolling(window=window_size).mean()
        df['rpm_std'] = df['RTTN_SPDMTR'].rolling(window=window_size).std()

        # 4. 시간 특징
        df['hour'] = df['MSRM_DTM'].dt.hour
        df['day_of_week'] = df['MSRM_DTM'].dt.dayofweek
        df['month'] = df['MSRM_DTM'].dt.month

        # 초기 NaN 값 제거 (rolling window로 인한)
        df = df.dropna()

        return df

    def compute_fft_features(self, signal_data, sampling_rate=1.0, n_features=10):
        """
        FFT 기반 주파수 영역 특징 추출

        Parameters:
        -----------
        signal_data : array-like
            신호 데이터
        sampling_rate : float
            샘플링 레이트
        n_features : int
            추출할 주파수 특징 개수

        Returns:
        --------
        dict
            주파수 영역 특징
        """
        # FFT 계산
        n = len(signal_data)
        yf = fft(signal_data)
        xf = fftfreq(n, 1/sampling_rate)

        # 양의 주파수만 사용
        positive_freq_idx = xf > 0
        xf_positive = xf[positive_freq_idx]
        yf_positive = np.abs(yf[positive_freq_idx])

        # 상위 N개 주파수 성분
        top_n_idx = np.argsort(yf_positive)[-n_features:]

        features = {
            'dominant_freq': xf_positive[np.argmax(yf_positive)],
            'max_amplitude': np.max(yf_positive),
            'mean_amplitude': np.mean(yf_positive),
            'spectral_centroid': np.sum(xf_positive * yf_positive) / np.sum(yf_positive),
            'spectral_rolloff': xf_positive[int(0.85 * len(xf_positive))],
        }

        # 상위 주파수 성분들
        for i, idx in enumerate(top_n_idx):
            features[f'freq_peak_{i+1}'] = xf_positive[idx]
            features[f'amp_peak_{i+1}'] = yf_positive[idx]

        return features

    def normalize_data(self, df, method='standard', columns=None):
        """
        데이터 정규화

        Parameters:
        -----------
        df : pd.DataFrame
            데이터프레임
        method : str
            'standard', 'minmax'
        columns : list
            정규화할 컬럼 (None이면 모든 숫자형 컬럼)

        Returns:
        --------
        pd.DataFrame
            정규화된 데이터프레임
        """
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()
            # 시간 관련 컬럼 제외
            columns = [col for col in columns if col not in ['hour', 'day_of_week', 'month']]

        if method == 'standard':
            scaler = StandardScaler()
        elif method == 'minmax':
            scaler = MinMaxScaler()

        df[columns] = scaler.fit_transform(df[columns])
        self.scaler = scaler
        self.feature_columns = columns

        return df

    def create_sequences(self, df, sequence_length=100, target_col=None):
        """
        시계열 시퀀스 생성 (LSTM 등을 위한)

        Parameters:
        -----------
        df : pd.DataFrame
            데이터프레임
        sequence_length : int
            시퀀스 길이
        target_col : str
            타겟 컬럼 (예측 대상)

        Returns:
        --------
        tuple
            (X, y) numpy arrays
        """
        feature_cols = self.feature_columns if self.feature_columns else df.columns.tolist()

        X, y = [], []
        data = df[feature_cols].values

        for i in range(len(data) - sequence_length):
            X.append(data[i:i+sequence_length])

            if target_col:
                y.append(df[target_col].iloc[i+sequence_length])
            else:
                y.append(data[i+sequence_length])

        return np.array(X), np.array(y)

    def save_processed_data(self, df, output_path, format='parquet'):
        """
        전처리된 데이터 저장

        Parameters:
        -----------
        df : pd.DataFrame
            데이터프레임
        output_path : str
            저장 경로
        format : str
            'parquet', 'csv', 'pickle'
        """
        if format == 'parquet':
            df.to_parquet(output_path, compression='snappy', index=False)
        elif format == 'csv':
            df.to_csv(output_path, index=False)
        elif format == 'pickle':
            df.to_pickle(output_path)

        print(f"✓ 데이터 저장 완료: {output_path}")
        print(f"  - Shape: {df.shape}")
        print(f"  - Memory: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")


def main():
    """전처리 파이프라인 실행 예제"""
    print("="*60)
    print("선박 추진축계 데이터 전처리 파이프라인")
    print("="*60)

    # 전처리기 초기화
    preprocessor = ShaftDataPreprocessor()

    # 데이터 로드 (샘플: 처음 100만 레코드)
    json_path = "한바다호+선박의+추진축계+모니터링+데이터.json"
    print(f"\n[1/6] 데이터 로드 중... (샘플: 100만 레코드)")

    all_chunks = []
    for i, chunk in enumerate(preprocessor.load_data_streaming(json_path, chunk_size=100000, max_records=1000000)):
        print(f"  청크 {i+1} 처리 완료: {len(chunk)} 레코드")
        all_chunks.append(chunk)

        if i >= 9:  # 100만 레코드
            break

    df = pd.concat(all_chunks, ignore_index=True)
    print(f"✓ 총 {len(df):,} 레코드 로드 완료")
    print(f"  기간: {df['MSRM_DTM'].min()} ~ {df['MSRM_DTM'].max()}")

    # 결측치 처리
    print(f"\n[2/6] 결측치 처리 중...")
    missing_before = df.isnull().sum().sum()
    df = preprocessor.handle_missing_values(df, method='interpolate')
    missing_after = df.isnull().sum().sum()
    print(f"✓ 결측치: {missing_before} → {missing_after}")

    # 이상치 탐지
    print(f"\n[3/6] 이상치 탐지 중...")
    vibration_cols = ['SH_LD_EBY_VIBRAT', 'SH_TD_EBY_VIBRAT', 'VD_EBY_VIBRAT', 'HD_EBY_VIBRAT']
    df = preprocessor.detect_outliers(df, vibration_cols, method='iqr', threshold=3)
    outlier_count = df[[col for col in df.columns if '_outlier' in col]].sum().sum()
    print(f"✓ 이상치 탐지 완료: {outlier_count:,}개 발견")

    # 특징 엔지니어링
    print(f"\n[4/6] 특징 엔지니어링 중...")
    features_before = len(df.columns)
    df = preprocessor.feature_engineering(df, window_size=100)
    features_after = len(df.columns)
    print(f"✓ 특징 생성 완료: {features_before} → {features_after} 컬럼")

    # 데이터 정규화
    print(f"\n[5/6] 데이터 정규화 중...")
    df = preprocessor.normalize_data(df, method='standard')
    print(f"✓ 정규화 완료")

    # 데이터 저장
    print(f"\n[6/6] 전처리 데이터 저장 중...")
    preprocessor.save_processed_data(df, 'preprocessed_shaft_data.parquet', format='parquet')

    # 요약 통계
    print(f"\n{'='*60}")
    print("전처리 완료 요약")
    print(f"{'='*60}")
    print(f"최종 데이터셋 크기: {df.shape}")
    print(f"특징 컬럼 수: {len(preprocessor.feature_columns)}")
    print(f"데이터 기간: {df['MSRM_DTM'].max() - df['MSRM_DTM'].min()}")
    print(f"\n주요 통계:")
    print(df[['RTTN_SPDMTR', 'total_vibration', 'max_vibration']].describe())

    return df, preprocessor


if __name__ == "__main__":
    df, preprocessor = main()
