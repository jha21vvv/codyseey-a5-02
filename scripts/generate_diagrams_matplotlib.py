"""고해상도 아키텍처 및 개념 원리 다이어그램 PNG 4종을 Matplotlib으로 생성하는 스크립트."""

from __future__ import annotations

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from src.config import DIAGRAM_DIR, configure_console_utf8, configure_matplotlib_korean


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    facecolor: str = "#e8f1fa",
    edgecolor: str = "#2b6cb0",
    title_color: str = "#1a365d",
) -> None:
    """둥근 모서리 아키텍처 박스를 그립니다."""
    box = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        linewidth=1.8,
        edgecolor=edgecolor,
        facecolor=facecolor,
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(
            x + w / 2,
            y + h * 0.64,
            title,
            ha="center",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            color=title_color,
        )
        ax.text(
            x + w / 2,
            y + h * 0.30,
            subtitle,
            ha="center",
            va="center",
            fontsize=8.6,
            color="#334155",
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            title,
            ha="center",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            color=title_color,
        )


def _draw_arrow(
    ax: plt.Axes,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = "#475569",
) -> None:
    """두 지점을 연결하는 화살표를 그립니다."""
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops={"arrowstyle": "->", "color": color, "lw": 2.0, "mutation_scale": 15},
    )


def generate_01_pipeline_architecture(save_path: Path) -> None:
    """다이어그램 1: 전체 비지도 군집화 + 지도 분류 + SHAP XAI 통합 아키텍처."""
    configure_matplotlib_korean()
    fig, ax = plt.subplots(figsize=(13.5, 6.8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")

    ax.text(
        5.0,
        5.65,
        "금융 고객 군집화(Clustering) & XAI(SHAP) 통합 분석 아키텍처",
        ha="center",
        va="center",
        fontsize=15,
        fontweight="bold",
        color="#0f172a",
    )

    # 입력 데이터
    _draw_box(
        ax, 0.3, 2.35, 1.85, 1.35,
        "finance_data.csv",
        "10,000건 × 8컬럼\n(입력 6 + 타겟 2)",
        facecolor="#fef3c7", edgecolor="#d97706", title_color="#92400e",
    )

    # 상단 트랙: 비지도 군집화
    _draw_box(
        ax, 2.7, 3.85, 2.15, 1.15,
        "1. 비지도 전처리",
        "타겟(credit_score, is_overdue)\n완전 제외 + StandardScaler",
        facecolor="#dbeafe", edgecolor="#2563eb", title_color="#1e3a8a",
    )
    _draw_box(
        ax, 5.3, 3.85, 2.1, 1.15,
        "2. K-Means & PCA 2D",
        "Elbow + Silhouette 최적 K\n페르소나 정의 · 대표 고객",
        facecolor="#dbeafe", edgecolor="#2563eb", title_color="#1e3a8a",
    )

    # 하단 트랙: 지도 분류 + SHAP
    _draw_box(
        ax, 2.7, 1.0, 2.15, 1.15,
        "3. Mission 23 분류 모델",
        "8:2 Stratified Split\nRandomForest (Balanced)",
        facecolor="#dcfce7", edgecolor="#16a34a", title_color="#14532d",
    )
    _draw_box(
        ax, 5.3, 1.0, 2.1, 1.15,
        "4. TreeExplainer (SHAP)",
        "Global Summary/Dependence\nLocal Waterfall/Force",
        facecolor="#dcfce7", edgecolor="#16a34a", title_color="#14532d",
    )

    # 최종 통합 산출물
    _draw_box(
        ax, 7.85, 2.25, 1.9, 1.55,
        "5. 통합 의사결정",
        "페르소나 × Local SHAP\nREADME 리포트\nStreamlit 대시보드",
        facecolor="#f3e8ff", edgecolor="#7c3aed", title_color="#4c1d95",
    )

    # 화살표 연결
    _draw_arrow(ax, 2.15, 3.35, 2.7, 4.4)
    _draw_arrow(ax, 2.15, 2.65, 2.7, 1.58)
    _draw_arrow(ax, 4.85, 4.42, 5.3, 4.42)
    _draw_arrow(ax, 4.85, 1.58, 5.3, 1.58)
    _draw_arrow(ax, 7.4, 4.42, 7.85, 3.35)
    _draw_arrow(ax, 7.4, 1.58, 7.85, 2.65)

    # 하단 요약 띠
    ax.text(
        5.0,
        0.35,
        "실행 순서: analysis_clustering (누구인가?)  ->  analysis_shap (왜 그런 판정인가?)  ->  README & Streamlit (어떻게 대응할까?)",
        ha="center",
        va="center",
        fontsize=10,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#f1f5f9", "edgecolor": "#94a3b8"},
        color="#1e293b",
    )

    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def generate_02_clustering_pca_principle(save_path: Path) -> None:
    """다이어그램 2: 스케일링 전/후 거리 왜곡 비교와 PCA 2차원 축소 원리."""
    configure_matplotlib_korean()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    # 좌측 패널: 스케일링 전 vs 후 비교 막대
    features = ["annual_income\n(1,500~12,000)", "spending_score\n(1~99)", "age\n(20~70)", "debt_ratio\n(0.0~1.0)"]
    raw_ranges = [10500, 98, 50, 1.0]
    scaled_ranges = [1.0, 1.0, 1.0, 1.0]

    x = np.arange(len(features))
    axes[0].bar(x - 0.18, np.log10(np.array(raw_ranges) + 1), width=0.35, color="#ef4444", alpha=0.85, label="스케일링 전 (log10 범위)")
    axes[0].bar(x + 0.18, scaled_ranges, width=0.35, color="#3b82f6", alpha=0.85, label="StandardScaler 후 (표준편차=1)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(features, fontsize=8.8)
    axes[0].set_ylabel("거리 영향력 스케일")
    axes[0].set_title("① StandardScaler가 K-Means에 필수인 이유", fontsize=11.5, fontweight="bold")
    axes[0].legend(fontsize=8.8)
    axes[0].grid(True, axis="y", alpha=0.3)

    # 우측 패널: PCA 주성분(PC1/PC2) 투영 개념도
    rng = np.random.default_rng(7)
    pts = rng.multivariate_normal([0, 0], [[2.0, 1.4], [1.4, 1.2]], size=120)
    axes[1].scatter(pts[:, 0], pts[:, 1], alpha=0.45, color="#64748b", s=24, label="6차원 원본 고객 분포(개념 투영)")
    axes[1].annotate("", xy=(2.9, 2.15), xytext=(-2.9, -2.15), arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 2.6})
    axes[1].annotate("", xy=(-1.1, 1.5), xytext=(1.1, -1.5), arrowprops={"arrowstyle": "->", "color": "#16a34a", "lw": 2.4})
    axes[1].text(2.4, 2.35, "PC1 (최대 분산 축)", color="#dc2626", fontweight="bold", fontsize=9.5)
    axes[1].text(-2.2, 1.65, "PC2 (직교 2순위 축)", color="#16a34a", fontweight="bold", fontsize=9.5)
    axes[1].set_title("② PCA: 6개 원본 변수를 2개 합성 축(PC1, PC2)으로 압축", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("축 1 (원본 특성의 선형 조합 ≠ 단일 원본 컬럼)")
    axes[1].set_ylabel("축 2 (PC1과 직교)")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def generate_03_shap_global_vs_local(save_path: Path) -> None:
    """다이어그램 3: Global SHAP vs Local SHAP(Additive Feature Attribution) 원리."""
    configure_matplotlib_korean()
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))

    # 좌측: Global vs Local 개념 비교 표식
    axes[0].set_xlim(0, 10)
    axes[0].set_ylim(0, 6)
    axes[0].axis("off")
    axes[0].set_title("① Global SHAP vs Local SHAP 비교", fontsize=12, fontweight="bold")

    _draw_box(
        ax=axes[0], x=0.4, y=3.3, w=9.2, h=2.1,
        title="Global Interpretation (숲 전체 보기 — Summary / Dependence Plot)",
        subtitle="• 질문: '전체 고객 1,000명에서 모델이 가장 중요하게 보는 변수는?'\n• 활용: 전사 리스크 심사 정책 수립, 비선형 임계 구간(소득/부채) 파악",
        facecolor="#e0f2fe", edgecolor="#0284c7", title_color="#0c4a6e",
    )
    _draw_box(
        ax=axes[0], x=0.4, y=0.6, w=9.2, h=2.1,
        title="Local Interpretation (나무 한 그루 보기 — Waterfall / Force Plot)",
        subtitle="• 질문: '왜 홍길동 고객의 대출이 거절(연체확률 85%)되었는가?'\n• 활용: 금융 규제 대응(거절 사유 고지), 고객별 맞춤 상담 근거 제시",
        facecolor="#fce7f3", edgecolor="#db2777", title_color="#831843",
    )

    # 우측: Local SHAP 가법성(Additive) 분해 예시
    steps = ["기준값\n(Base)", "연체횟수\n(+0.22)", "낮은 소득\n(+0.18)", "높은 부채\n(+0.11)", "나이/기타\n(-0.04)", "최종 예측\n(0.97)"]
    starts = [0.0, 0.50, 0.72, 0.90, 1.01, 0.0]
    heights = [0.50, 0.22, 0.18, 0.11, -0.04, 0.97]
    colors = ["#64748b", "#dc2626", "#dc2626", "#dc2626", "#2563eb", "#7c3aed"]

    for i in range(len(steps)):
        bottom = starts[i] if heights[i] >= 0 else starts[i] + heights[i]
        axes[1].bar(i, abs(heights[i]), bottom=bottom, color=colors[i], alpha=0.88, width=0.58)
        label_y = bottom + abs(heights[i]) + 0.025
        axes[1].text(i, label_y, f"{heights[i]:+.2f}" if i not in (0, 5) else f"{heights[i]:.2f}", ha="center", fontsize=8.8, fontweight="bold")

    axes[1].axhline(0.50, color="#ef4444", linestyle="--", linewidth=1.3, label="거절 임계값 (0.50)")
    axes[1].set_xticks(range(len(steps)))
    axes[1].set_xticklabels(steps, fontsize=8.5)
    axes[1].set_ylim(0, 1.15)
    axes[1].set_ylabel("연체 예측 확률 기여도")
    axes[1].set_title("② Local SHAP 가법성 공식: Base + Σ(SHAP) = 예측값", fontsize=11.5, fontweight="bold")
    axes[1].legend(loc="upper left", fontsize=8.5)
    axes[1].grid(True, axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def generate_04_persona_to_action(save_path: Path) -> None:
    """다이어그램 4: 페르소나별 리스크 진단 → SHAP 근거 → 비즈니스 실행 전략 매핑."""
    configure_matplotlib_korean()
    fig, ax = plt.subplots(figsize=(13.2, 5.4))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.5)
    ax.axis("off")

    ax.text(
        6.0, 5.15,
        "군집 페르소나 → SHAP 핵심 요인 → 맞춤형 금융 비즈니스 실행 프레임워크",
        ha="center", va="center", fontsize=14, fontweight="bold", color="#0f172a",
    )

    rows = [
        ("고위험 연체 집중군", "연체횟수 상승 · 저소득\n(SHAP [+] 위험 급증)", "자동 거절 사유 고지\n조기경보(EWS) · 채무조정", "#fee2e2", "#dc2626"),
        ("고부채 레버리지군", "부채비율 상승 집중\n(SHAP [+] 잠재 위험)", "대환대출·분할상환 전환\n추가 한도 증액 제한", "#fef3c7", "#d97706"),
        ("고소득 우량 자산군", "고소득 · 무연체\n(SHAP [-] 위험 대폭 감소)", "우대금리 신용대출 승인\n자산관리(WM) 교차판매", "#dcfce7", "#16a34a"),
        ("일반/저소비 안정군", "안정 소득 · 보통 부채\n(SHAP [-] 저위험 유지)", "맞춤형 캐시백 카드·적금\n건전 한도 관리 안내", "#dbeafe", "#2563eb"),
    ]

    for idx, (persona, shap_msg, action, bg, edge) in enumerate(rows):
        y = 3.85 - idx * 1.15
        _draw_box(ax, 0.4, y, 2.9, 0.88, persona, facecolor=bg, edgecolor=edge, title_color="#111827")
        _draw_box(ax, 4.15, y, 3.3, 0.88, "SHAP 판정 근거", shap_msg, facecolor="#f8fafc", edgecolor="#64748b", title_color="#334155")
        _draw_box(ax, 8.3, y, 3.3, 0.88, "비즈니스 실행 액션", action, facecolor=bg, edgecolor=edge, title_color="#111827")
        _draw_arrow(ax, 3.3, y + 0.44, 4.15, y + 0.44, color=edge)
        _draw_arrow(ax, 7.45, y + 0.44, 8.3, y + 0.44, color=edge)

    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def generate_all_diagrams(diagram_dir: Path = DIAGRAM_DIR) -> list[str]:
    """4종의 아키텍처 및 개념 다이어그램을 생성하고 파일 경로 목록을 반환합니다."""
    diagram_dir.mkdir(parents=True, exist_ok=True)
    targets = [
        (diagram_dir / "01_end_to_end_pipeline.png", generate_01_pipeline_architecture),
        (diagram_dir / "02_clustering_pca_principle.png", generate_02_clustering_pca_principle),
        (diagram_dir / "03_shap_global_vs_local.png", generate_03_shap_global_vs_local),
        (diagram_dir / "04_persona_to_action_workflow.png", generate_04_persona_to_action),
    ]
    created: list[str] = []
    for path, fn in targets:
        fn(path)
        created.append(str(path))
        print(f"[다이어그램 생성 완료] {path.name}")
    return created


if __name__ == "__main__":
    configure_console_utf8()
    generate_all_diagrams()
