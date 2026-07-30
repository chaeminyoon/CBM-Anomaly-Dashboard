"""
선박 추진축계 CBM - 실시간 모니터링 대시보드
Streamlit 기반 인터랙티브 대시보드
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import joblib
from tensorflow import keras
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')


# 페이지 설정
st.set_page_config(
    page_title="선박 추진축계 CBM 대시보드",
    page_icon="⚓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 스타일
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 1rem 0;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .warning-card {
        background: #ff6b6b;
        padding: 1rem;
        border-radius: 10px;
        color: white;
        margin: 0.5rem 0;
    }
    .normal-card {
        background: #51cf66;
        padding: 1rem;
        border-radius: 10px;
        color: white;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    """데이터 로드"""
    try:
        df = pd.read_parquet('preprocessed_shaft_data.parquet')
        return df
    except FileNotFoundError:
        st.error("전처리된 데이터 파일이 없습니다. 먼저 cbm_preprocessing.py를 실행하세요.")
        return None


@st.cache_resource
def load_models():
    """모델 로드"""
    models = {}

    try:
        # Isolation Forest
        models['isolation_forest'] = joblib.load('isolation_forest_model.pkl')
    except:
        st.warning("Isolation Forest 모델을 찾을 수 없습니다.")

    try:
        # Autoencoder
        models['autoencoder'] = keras.models.load_model('autoencoder_model.h5')
        models['ae_threshold'] = np.load('autoencoder_model_threshold.npy')
    except:
        st.warning("Autoencoder 모델을 찾을 수 없습니다.")

    try:
        # RUL 예측 모델
        models['rul_rf'] = joblib.load('random_forest_rul_model.pkl')
        models['rul_gb'] = joblib.load('gradient_boosting_rul_model.pkl')
    except:
        st.warning("RUL 예측 모델을 찾을 수 없습니다.")

    return models


def create_gauge_chart(value, title, max_value=100, threshold=70):
    """게이지 차트 생성"""
    color = "green" if value > threshold else "orange" if value > threshold*0.7 else "red"

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=value,
        title={'text': title, 'font': {'size': 20}},
        delta={'reference': threshold},
        gauge={
            'axis': {'range': [None, max_value]},
            'bar': {'color': color},
            'steps': [
                {'range': [0, threshold*0.7], 'color': "lightgray"},
                {'range': [threshold*0.7, threshold], 'color': "gray"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': threshold
            }
        }
    ))

    fig.update_layout(height=250, margin=dict(l=10, r=10, t=50, b=10))
    return fig


def create_vibration_chart(df, window_size=1000):
    """진동 데이터 차트"""
    recent_data = df.tail(window_size)

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('축계 하단 진동', '축계 상단 진동', '수직 진동', '수평 진동')
    )

    vibration_cols = [
        ('SH_LD_EBY_VIBRAT', 1, 1),
        ('SH_TD_EBY_VIBRAT', 1, 2),
        ('VD_EBY_VIBRAT', 2, 1),
        ('HD_EBY_VIBRAT', 2, 2)
    ]

    for col, row, col_num in vibration_cols:
        fig.add_trace(
            go.Scatter(
                x=recent_data.index,
                y=recent_data[col],
                mode='lines',
                name=col,
                line=dict(width=1.5)
            ),
            row=row, col=col_num
        )

    fig.update_xaxes(title_text="Time Index")
    fig.update_yaxes(title_text="Vibration (normalized)")
    fig.update_layout(height=500, showlegend=False, title_text="진동 센서 실시간 모니터링")

    return fig


def create_rpm_chart(df, window_size=1000):
    """RPM 차트"""
    recent_data = df.tail(window_size)

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=recent_data.index,
        y=recent_data['RTTN_SPDMTR'],
        mode='lines',
        name='RPM',
        line=dict(color='green', width=2)
    ))

    # 이동 평균선
    if 'rpm_ma' in recent_data.columns:
        fig.add_trace(go.Scatter(
            x=recent_data.index,
            y=recent_data['rpm_ma'],
            mode='lines',
            name='Moving Average',
            line=dict(color='blue', width=1, dash='dash')
        ))

    fig.update_layout(
        title="회전 속도 (RPM) 모니터링",
        xaxis_title="Time Index",
        yaxis_title="RPM",
        height=300,
        hovermode='x unified'
    )

    return fig


def create_health_index_chart(df, window_size=5000):
    """건강 지수 차트"""
    if 'health_index' not in df.columns:
        return None

    recent_data = df.tail(window_size)

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=recent_data.index,
        y=recent_data['health_index'],
        mode='lines',
        name='Health Index',
        line=dict(color='blue', width=2),
        fill='tozeroy',
        fillcolor='rgba(31, 119, 180, 0.2)'
    ))

    # 임계값선
    fig.add_hline(y=30, line_dash="dash", line_color="red",
                  annotation_text="고장 임계값", annotation_position="right")
    fig.add_hline(y=70, line_dash="dash", line_color="orange",
                  annotation_text="경고 임계값", annotation_position="right")

    fig.update_layout(
        title="건강 지수 (Health Index) 추이",
        xaxis_title="Time Index",
        yaxis_title="Health Index (0-100)",
        height=400,
        hovermode='x unified'
    )

    return fig


def create_rul_chart(df, window_size=5000):
    """RUL 차트"""
    if 'rul' not in df.columns:
        return None

    recent_data = df.tail(window_size)

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=recent_data.index,
        y=recent_data['rul'],
        mode='lines',
        name='RUL',
        line=dict(color='purple', width=2)
    ))

    fig.update_layout(
        title="잔여 수명 (RUL) 예측",
        xaxis_title="Time Index",
        yaxis_title="RUL (시간)",
        height=400,
        hovermode='x unified'
    )

    return fig


def anomaly_detection_section(df, models):
    """이상 탐지 섹션"""
    st.header("🔍 이상 탐지 분석")

    # 최근 데이터
    recent_data = df.tail(1000)
    feature_cols = [col for col in df.columns if col not in
                   ['VSL_NO', 'TRNNG_SHP_NAME', 'MSRM_DTM', 'health_index', 'rul']
                   and '_outlier' not in col]

    X_recent = recent_data[feature_cols].values

    col1, col2, col3 = st.columns(3)

    # Isolation Forest
    if 'isolation_forest' in models:
        with col1:
            predictions = models['isolation_forest'].predict(X_recent)
            anomaly_ratio = (predictions == -1).sum() / len(predictions) * 100

            if anomaly_ratio > 10:
                st.markdown(f"""
                <div class="warning-card">
                    <h3>⚠️ Isolation Forest</h3>
                    <h2>{anomaly_ratio:.1f}%</h2>
                    <p>이상 탐지 비율 (경고!)</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="normal-card">
                    <h3>✅ Isolation Forest</h3>
                    <h2>{anomaly_ratio:.1f}%</h2>
                    <p>이상 탐지 비율 (정상)</p>
                </div>
                """, unsafe_allow_html=True)

    # Autoencoder
    if 'autoencoder' in models:
        with col2:
            reconstructions = models['autoencoder'].predict(X_recent, verbose=0)
            errors = np.mean(np.abs(X_recent - reconstructions), axis=1)
            anomalies = errors > models['ae_threshold']
            anomaly_ratio = anomalies.sum() / len(anomalies) * 100

            if anomaly_ratio > 10:
                st.markdown(f"""
                <div class="warning-card">
                    <h3>⚠️ Autoencoder</h3>
                    <h2>{anomaly_ratio:.1f}%</h2>
                    <p>이상 탐지 비율 (경고!)</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="normal-card">
                    <h3>✅ Autoencoder</h3>
                    <h2>{anomaly_ratio:.1f}%</h2>
                    <p>이상 탐지 비율 (정상)</p>
                </div>
                """, unsafe_allow_html=True)

    # 종합 평가
    with col3:
        total_vibration = recent_data['total_vibration'].mean()
        status = "정상" if total_vibration < 0.5 else "경고" if total_vibration < 1.0 else "위험"
        color_class = "normal-card" if status == "정상" else "warning-card"

        st.markdown(f"""
        <div class="{color_class}">
            <h3>📊 종합 평가</h3>
            <h2>{status}</h2>
            <p>평균 진동: {total_vibration:.4f}</p>
        </div>
        """, unsafe_allow_html=True)


def predictive_maintenance_section(df, models):
    """예지 보전 섹션"""
    st.header("🔮 예지 보전 분석")

    if 'health_index' in df.columns:
        col1, col2 = st.columns(2)

        with col1:
            # 건강 지수 게이지
            current_health = df['health_index'].iloc[-1]
            fig = create_gauge_chart(current_health, "현재 건강 지수", max_value=100, threshold=70)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            # RUL 게이지
            if 'rul' in df.columns:
                current_rul = df['rul'].iloc[-1]
                fig = create_gauge_chart(
                    min(current_rul, 1000),
                    "잔여 수명 (RUL)",
                    max_value=1000,
                    threshold=500
                )
                st.plotly_chart(fig, use_container_width=True)

        # 건강 지수 차트
        fig = create_health_index_chart(df)
        if fig:
            st.plotly_chart(fig, use_container_width=True)

        # RUL 차트
        fig = create_rul_chart(df)
        if fig:
            st.plotly_chart(fig, use_container_width=True)

    else:
        st.info("건강 지수 데이터가 없습니다. cbm_predictive_maintenance.py를 실행하세요.")


def main():
    """메인 대시보드"""

    # 헤더
    st.markdown('<h1 class="main-header">⚓ 선박 추진축계 CBM 실시간 모니터링 대시보드</h1>',
                unsafe_allow_html=True)

    # 사이드바
    st.sidebar.title("📋 설정")
    st.sidebar.markdown("---")

    # 데이터 로드
    df = load_data()
    if df is None:
        st.stop()

    models = load_models()

    # 선박 정보
    st.sidebar.subheader("선박 정보")
    vessel_name = df['TRNNG_SHP_NAME'].iloc[0] if 'TRNNG_SHP_NAME' in df.columns else "한바다"
    vessel_no = df['VSL_NO'].iloc[0] if 'VSL_NO' in df.columns else "N/A"

    st.sidebar.info(f"""
    **선박명:** {vessel_name}
    **선박번호:** {vessel_no}
    **데이터 기간:** {df['MSRM_DTM'].min()} ~ {df['MSRM_DTM'].max()}
    **총 레코드:** {len(df):,}
    """)

    # 윈도우 크기 설정
    st.sidebar.subheader("모니터링 설정")
    window_size = st.sidebar.slider("표시할 데이터 포인트", 100, 10000, 1000, 100)

    # 새로고침
    if st.sidebar.button("🔄 데이터 새로고침"):
        st.cache_data.clear()
        st.rerun()

    st.sidebar.markdown("---")

    # 메인 탭
    tab1, tab2, tab3, tab4 = st.tabs(["📊 실시간 모니터링", "🔍 이상 탐지", "🔮 예지 보전", "📈 통계 분석"])

    with tab1:
        st.header("📊 실시간 센서 모니터링")

        # 주요 메트릭
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            current_rpm = df['RTTN_SPDMTR'].iloc[-1]
            avg_rpm = df['RTTN_SPDMTR'].mean()
            st.metric("현재 RPM", f"{current_rpm:.2f}", f"{current_rpm - avg_rpm:+.2f}")

        with col2:
            current_vibration = df['total_vibration'].iloc[-1]
            avg_vibration = df['total_vibration'].mean()
            st.metric("총 진동", f"{current_vibration:.4f}", f"{current_vibration - avg_vibration:+.4f}")

        with col3:
            max_vibration = df['max_vibration'].iloc[-1]
            st.metric("최대 진동", f"{max_vibration:.4f}")

        with col4:
            if 'health_index' in df.columns:
                health = df['health_index'].iloc[-1]
                st.metric("건강 지수", f"{health:.1f}/100")

        # 진동 차트
        fig = create_vibration_chart(df, window_size)
        st.plotly_chart(fig, use_container_width=True)

        # RPM 차트
        fig = create_rpm_chart(df, window_size)
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        anomaly_detection_section(df, models)

        # 이상 탐지 히스토리
        st.subheader("이상 탐지 히스토리")
        outlier_cols = [col for col in df.columns if '_outlier' in col]
        if outlier_cols:
            outlier_summary = df[outlier_cols].sum()
            fig = px.bar(
                x=outlier_summary.index,
                y=outlier_summary.values,
                labels={'x': '센서', 'y': '이상치 개수'},
                title='센서별 이상치 탐지 횟수'
            )
            st.plotly_chart(fig, use_container_width=True)

    with tab3:
        predictive_maintenance_section(df, models)

        # 유지보수 권장사항
        st.subheader("📝 유지보수 권장사항")

        if 'health_index' in df.columns:
            current_health = df['health_index'].iloc[-1]
            current_rul = df['rul'].iloc[-1] if 'rul' in df.columns else None

            if current_health < 30:
                st.error("⚠️ **긴급**: 건강 지수가 매우 낮습니다. 즉시 점검이 필요합니다!")
            elif current_health < 70:
                st.warning("⚠️ **주의**: 건강 지수가 저하되고 있습니다. 조속한 점검을 권장합니다.")
            else:
                st.success("✅ **양호**: 현재 정상 상태입니다.")

            if current_rul is not None and current_rul < 100:
                st.error(f"⚠️ **경고**: 예상 잔여 수명이 {current_rul:.0f} 시간 남았습니다!")
            elif current_rul is not None and current_rul < 500:
                st.warning(f"⚠️ **주의**: 예상 잔여 수명이 {current_rul:.0f} 시간 남았습니다.")

    with tab4:
        st.header("📈 통계 분석")

        # 기술 통계
        st.subheader("주요 센서 통계")
        key_cols = ['RTTN_SPDMTR', 'total_vibration', 'max_vibration']
        if 'health_index' in df.columns:
            key_cols.append('health_index')

        stats_df = df[key_cols].describe()
        st.dataframe(stats_df.style.format("{:.4f}"), use_container_width=True)

        # 상관관계 분석
        st.subheader("특징 상관관계")
        corr_features = ['RTTN_SPDMTR', 'total_vibration', 'max_vibration', 'vibration_variance']
        if all(col in df.columns for col in corr_features):
            corr_matrix = df[corr_features].corr()
            fig = px.imshow(
                corr_matrix,
                text_auto='.2f',
                aspect='auto',
                color_continuous_scale='RdBu_r',
                title='특징 간 상관관계 히트맵'
            )
            st.plotly_chart(fig, use_container_width=True)

        # 시간대별 분석
        if 'hour' in df.columns:
            st.subheader("시간대별 진동 분석")
            hourly_stats = df.groupby('hour')['total_vibration'].agg(['mean', 'std', 'max'])
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=hourly_stats.index,
                y=hourly_stats['mean'],
                name='평균 진동',
                error_y=dict(type='data', array=hourly_stats['std'])
            ))
            fig.update_layout(
                title="시간대별 평균 진동",
                xaxis_title="시간",
                yaxis_title="진동",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)

    # 푸터
    st.sidebar.markdown("---")
    st.sidebar.info("""
    **선박 추진축계 CBM 시스템**
    버전: 1.0.0
    최종 업데이트: 2025-11-03
    """)


if __name__ == "__main__":
    main()
