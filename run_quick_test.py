"""
빠른 테스트 - 소규모 샘플로 전체 파이프라인 확인 (인코딩 문제 해결)
"""
import pandas as pd
import numpy as np
import sys
import os

# UTF-8 출력 설정
sys.stdout.reconfigure(encoding='utf-8')

from cbm_preprocessing import ShaftDataPreprocessor

print("="*60)
print("빠른 테스트 시작 (10만 레코드 샘플)")
print("="*60)

# 전처리기 초기화
preprocessor = ShaftDataPreprocessor()

# 데이터 로드 (10만 레코드만)
json_path = "data.json"
print(f"\n[1/6] 데이터 로드 중... (샘플: 10만 레코드)")

all_chunks = []
try:
    for i, chunk in enumerate(preprocessor.load_data_streaming(json_path, chunk_size=50000, max_records=100000)):
        print(f"  청크 {i+1} 처리 완료: {len(chunk)} 레코드")
        all_chunks.append(chunk)
except Exception as e:
    print(f"오류 발생: {e}")
    sys.exit(1)

df = pd.concat(all_chunks, ignore_index=True)
print(f"[OK] 총 {len(df):,} 레코드 로드 완료")
print(f"  기간: {df['MSRM_DTM'].min()} ~ {df['MSRM_DTM'].max()}")

# 결측치 처리
print(f"\n[2/6] 결측치 처리 중...")
missing_before = df.isnull().sum().sum()
df = preprocessor.handle_missing_values(df, method='interpolate')
missing_after = df.isnull().sum().sum()
print(f"[OK] 결측치: {missing_before} -> {missing_after}")

# 이상치 탐지
print(f"\n[3/6] 이상치 탐지 중...")
vibration_cols = ['SH_LD_EBY_VIBRAT', 'SH_TD_EBY_VIBRAT', 'VD_EBY_VIBRAT', 'HD_EBY_VIBRAT']
df = preprocessor.detect_outliers(df, vibration_cols, method='iqr', threshold=3)
outlier_count = df[[col for col in df.columns if '_outlier' in col]].sum().sum()
print(f"[OK] 이상치 탐지 완료: {outlier_count:,}개 발견")

# 특징 엔지니어링
print(f"\n[4/6] 특징 엔지니어링 중...")
features_before = len(df.columns)
df = preprocessor.feature_engineering(df, window_size=100)
features_after = len(df.columns)
print(f"[OK] 특징 생성 완료: {features_before} -> {features_after} 컬럼")

# 데이터 정규화
print(f"\n[5/6] 데이터 정규화 중...")
df = preprocessor.normalize_data(df, method='standard')
print(f"[OK] 정규화 완료")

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

print("\n[OK] 빠른 테스트 완료!")
print("  다음 단계: 모델 학습 진행 가능")
