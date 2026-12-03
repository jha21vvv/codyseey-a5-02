"""[보너스 과제 1] Streamlit 인터랙티브 고객 페르소나 & SHAP 연체 위험 대시보드.

실행 방법:
    streamlit run app.py
"""

# [1차]: 파이썬 3.10+ 타입 어노테이션 지연 평가를 활성화합니다.
# [2차]: 함수 타입 명세를 깔끔하게 쓰기 위한 기본 설정입니다.
from __future__ import annotations

# [1차]: 시각화(matplotlib), 표(pandas), XAI(shap), 웹 대시보드(streamlit) 라이브러리를 불러옵니다.
# [2차]: 웹 브라우저 창구 화면(streamlit)과 실시간 설명 차트(shap/matplotlib) 도구를 준비합니다.
import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st

from src.analysis_clustering import run_clustering_analysis
from src.analysis_shap import extract_positive_shap_values, train_mission23_classifier
from src.config import (
    FEATURE_COLUMNS,
    REJECT_PROB_THRESHOLD,
    configure_matplotlib_korean,
)
from src.data_loader import load_finance_data


# [1차]: @st.cache_resource 데코레이터로 모델 학습과 TreeExplainer 초기화를 서버 실행 시 1회만 수행합니다.
# [2차]: 슬라이더를 움직일 때마다 매번 1만 명 데이터를 다시 공부하지 않도록 AI 두뇌를 메모리에 고정해 둡니다.
@st.cache_resource
def load_models_and_artifacts():
    """데이터 로드, 군집 모델, 분류 모델 및 TreeExplainer를 1회 캐싱합니다."""
    df = load_finance_data()
    cluster_res, _ = run_clustering_analysis(df)
    model, _X_tr, _X_te, _y_tr, _y_te, metrics = train_mission23_classifier(df)
    explainer = shap.TreeExplainer(model)
    return df, cluster_res, model, explainer, metrics


def main() -> None:
    # [1차]: 브라우저 탭 제목, 파비콘, 와이드 레이아웃을 페이지 최상단에서 설정합니다.
    # [2차]: 웹 대시보드 창을 넓게 펼치고 간판 제목을 내겁니다.
    st.set_page_config(
        page_title="금융 고객 페르소나 & SHAP XAI 대시보드",
        page_icon="🏦",
        layout="wide",
    )
    st.title("🏦 금융 고객 군집 페르소나 & SHAP 대출 심사 대시보드")
    st.caption("고객 정보를 입력하면 소속 군집 페르소나, 연체 예측 확률, 그리고 Local SHAP 판정 근거를 실시간으로 설명합니다.")

    # [1차]: 캐싱된 군집화/분류/SHAP 객체를 불러옵니다.
    # [2차]: 메모리에 대기 중인 군집화·심사·SHAP 전문가 3인방을 호출합니다.
    _df, cluster_res, model, explainer, metrics = load_models_and_artifacts()

    # [1차]: 좌측 사이드바에 6개 입력 변수의 슬라이더 위젯을 배치해 사용자 입력을 받습니다.
    # [2차]: 은행 창구 직원이 고객의 나이·소득·부채 등을 손쉽게 조절하는 입력 패널입니다.
    with st.sidebar:
        st.header("👤 고객 정보 입력")
        age = st.slider("나이 (age)", 20, 70, 38)
        annual_income = st.slider("연 소득 (만원, annual_income)", 1500, 12000, 4800, step=100)
        spending_score = st.slider("소비 점수 (1~99, spending_score)", 1, 99, 55)
        debt_ratio = st.slider("부채 비율 (0.0~1.0, debt_ratio)", 0.0, 1.0, 0.45, step=0.01)
        credit_card_count = st.slider("보유 신용카드 수 (credit_card_count)", 1, 10, 4)
        overdue_count_6m = st.slider("최근 6개월 연체 횟수 (overdue_count_6m)", 0, 5, 0)

        st.divider()
        st.markdown(
            f"**분류 모델 성능 (RandomForest)**\n"
            f"- F1-Score: `{metrics['f1_score']:.4f}`\n"
            f"- ROC-AUC: `{metrics['roc_auc']:.4f}`"
        )

    # [1차]: 슬라이더 입력값을 학습 시와 동일한 FEATURE_COLUMNS 순서의 1행 DataFrame으로 구성합니다.
    # [2차]: 방금 입력받은 고객 1명의 정보를 모델이 읽을 수 있는 1줄짜리 신청서로 만듭니다.
    input_df = pd.DataFrame(
        [
            {
                "age": age,
                "annual_income": float(annual_income),
                "spending_score": spending_score,
                "debt_ratio": float(debt_ratio),
                "credit_card_count": credit_card_count,
                "overdue_count_6m": overdue_count_6m,
            }
        ],
        columns=FEATURE_COLUMNS,
    )

    # [1차]: 학습된 StandardScaler로 변환(transform) 후 K-Means로 소속 군집과 페르소나를 예측합니다.
    # [2차]: 고객을 기존 5개 페르소나 중 가장 가까운 모둠에 배정합니다.
    scaled_input = cluster_res.scaler.transform(input_df)
    cluster_id = int(cluster_res.kmeans.predict(scaled_input)[0])
    persona = cluster_res.personas[cluster_id]

    # [1차]: RandomForest의 양성(연체=1) 예측 확률을 계산하고 임계값(0.5)과 비교합니다.
    # [2차]: 이 고객이 연체할 확률이 50% 이상이면 '거절', 미만이면 '승인' 도장을 찍습니다.
    prob_overdue = float(model.predict_proba(input_df)[0, 1])
    is_reject = prob_overdue >= REJECT_PROB_THRESHOLD

    # [1차]: TreeExplainer로 해당 고객 1건의 양성 클래스 Local SHAP 기여도를 계산합니다.
    # [2차]: 왜 이 확률이 나왔는지 6개 변수별 가점/감점 명세서를 실시간으로 뽑아냅니다.
    shap_pos, base_pos = extract_positive_shap_values(explainer, input_df)
    shap_row = shap_pos[0]

    # [1차]: 3열 KPI 카드와 페르소나 전략 안내 박스를 화면 상단에 렌더링합니다.
    # [2차]: 연체 확률·승인 여부·페르소나 3가지 핵심 숫자를 전광판처럼 한눈에 보여줍니다.
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("예측 연체 확률 (is_overdue=1)", f"{prob_overdue * 100:.1f}%")
    with col2:
        st.metric("심사 판정 (임계값 50%)", "🔴 거절 (고위험)" if is_reject else "🟢 승인 (저위험)")
    with col3:
        st.metric("소속 고객 페르소나", f"C{cluster_id}: {persona['name']}")

    st.info(f"**페르소나 설명**: {persona['description']}  \n**권장 전략**: {persona['strategy']}")

    # [1차]: 좌측에는 Local SHAP Waterfall Plot, 우측에는 절댓값 순 정렬 기여도 표를 배치합니다.
    # [2차]: 왼쪽에는 폭포수 그래프, 오른쪽에는 변수별 점수표를 나란히 띄워 고객 상담에 바로 씁니다.
    left, right = st.columns([1.3, 1.0])
    with left:
        st.subheader("📊 Local SHAP Waterfall Plot (판정 근거)")
        configure_matplotlib_korean()
        explanation = shap.Explanation(
            values=shap_row,
            base_values=base_pos,
            data=input_df.iloc[0].values,
            feature_names=FEATURE_COLUMNS,
        )
        fig = plt.figure(figsize=(8.5, 4.8))
        shap.plots.waterfall(explanation, max_display=len(FEATURE_COLUMNS), show=False)
        st.pyplot(fig, clear_figure=True)

    with right:
        st.subheader("🔍 변수별 기여도 상세 표")
        contrib_df = pd.DataFrame(
            {
                "변수": FEATURE_COLUMNS,
                "입력값": [input_df.iloc[0][f] for f in FEATURE_COLUMNS],
                "SHAP 기여도": [round(float(v), 4) for v in shap_row],
                "위험 방향": ["🔺 위험 증가" if v > 0 else "🔹 위험 감소" for v in shap_row],
            }
        ).sort_values(by="SHAP 기여도", key=lambda s: s.abs(), ascending=False)
        st.dataframe(contrib_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
