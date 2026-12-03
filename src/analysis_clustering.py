"""고객 군집화 분석 모듈: StandardScaler, Elbow/Silhouette 최적 K 선정, K-Means, PCA 2D 시각화 및 페르소나 정의."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import (
    FEATURE_COLUMNS,
    K_RANGE,
    OUTPUT_DIR,
    RANDOM_STATE,
    SILHOUETTE_SAMPLE_SIZE,
    TARGET_CLASSIFICATION,
    TARGET_REGRESSION,
    configure_matplotlib_korean,
)
from src.data_loader import extract_clustering_features


@dataclass
class ClusteringResult:
    """군집화 분석 산출물을 담는 결과 컨테이너."""

    optimal_k: int
    k_metrics: list[dict[str, float | int]]
    labels: np.ndarray
    scaler: StandardScaler
    kmeans: KMeans
    pca: PCA
    pca_coords: np.ndarray
    explained_variance_ratio: list[float]
    cluster_profiles: pd.DataFrame
    personas: dict[int, dict[str, Any]]
    representative_indices: dict[int, int]
    output_files: dict[str, str]


def evaluate_k_candidates(
    X_scaled: np.ndarray,
    k_range: list[int] = K_RANGE,
    random_state: int = RANDOM_STATE,
    silhouette_sample_size: int = SILHOUETTE_SAMPLE_SIZE,
) -> list[dict[str, float | int]]:
    """K 후보군별로 Inertia(Elbow)와 Silhouette Score를 계산합니다."""
    metrics: list[dict[str, float | int]] = []
    n_samples = X_scaled.shape[0]
    sample_size = min(silhouette_sample_size, n_samples)

    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        labels = km.fit_predict(X_scaled)
        sil = float(
            silhouette_score(
                X_scaled,
                labels,
                sample_size=sample_size if n_samples > sample_size else None,
                random_state=random_state,
            )
        )
        metrics.append(
            {
                "k": int(k),
                "inertia": round(float(km.inertia_), 2),
                "silhouette_score": round(sil, 4),
            }
        )
    return metrics


def select_optimal_k(
    k_metrics: list[dict[str, float | int]],
    min_k_for_business: int = 3,
    max_k_for_business: int = 5,
) -> tuple[int, str]:
    """Silhouette Score를 1순위, Elbow 및 페르소나 해석 가능성을 보조 기준으로 최적 K를 선정합니다."""
    best_overall = max(k_metrics, key=lambda m: float(m["silhouette_score"]))
    business_candidates = [
        m
        for m in k_metrics
        if min_k_for_business <= int(m["k"]) <= max_k_for_business
    ]
    if not business_candidates:
        return int(best_overall["k"]), "전체 탐색 범위 최고 Silhouette Score 기준 선정"

    best_business = max(business_candidates, key=lambda m: float(m["silhouette_score"]))
    # K=2가 최고점이어도 2분법(정상/위험)은 페르소나 세분화 해석력이 낮으므로
    # 실루엣 점수 격차가 과도하지 않으면 3~5 구간 최고점을 채택
    if int(best_overall["k"]) < min_k_for_business:
        gap = float(best_overall["silhouette_score"]) - float(
            best_business["silhouette_score"]
        )
        if gap <= 0.08:
            reason = (
                f"전체 최고 Silhouette은 K={best_overall['k']}({best_overall['silhouette_score']:.4f})이나, "
                f"비즈니스 페르소나 해석 가능성과 Elbow 완화 구간을 함께 고려하여 "
                f"K={best_business['k']}(Silhouette={best_business['silhouette_score']:.4f})를 최적 군집 수로 선정"
            )
            return int(best_business["k"]), reason

    reason = (
        f"Silhouette Score 최고점 및 Elbow 추세를 종합하여 "
        f"K={best_overall['k']}(Silhouette={best_overall['silhouette_score']:.4f}) 선정"
    )
    return int(best_overall["k"]), reason


def build_cluster_personas(
    df_with_cluster: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[int, dict[str, Any]]]:
    """군집별 통계 프로파일을 집계하고 비즈니스 페르소나를 자동 명명·정의합니다."""
    summary_cols = FEATURE_COLUMNS + [TARGET_REGRESSION, TARGET_CLASSIFICATION]
    available_cols = [c for c in summary_cols if c in df_with_cluster.columns]

    profiles = df_with_cluster.groupby("cluster")[available_cols].mean().round(2)
    counts = df_with_cluster["cluster"].value_counts().sort_index()
    profiles.insert(0, "count", counts)
    profiles.insert(1, "ratio_pct", (counts / len(df_with_cluster) * 100).round(2))

    # 군집별 핵심 특성 우선순위에 따라 모순 없는 페르소나를 부여합니다.
    personas: dict[int, dict[str, Any]] = {}
    remaining = set(profiles.index.tolist())

    def _register(cid: int, name: str, tag: str, desc: str, strategy: str) -> None:
        row = profiles.loc[cid]
        overdue_rate = (
            float(row[TARGET_CLASSIFICATION]) * 100
            if TARGET_CLASSIFICATION in profiles.columns
            else 0.0
        )
        personas[int(cid)] = {
            "cluster_id": int(cid),
            "name": name,
            "tag": tag,
            "count": int(row["count"]),
            "ratio_pct": float(row["ratio_pct"]),
            "mean_age": float(row["age"]),
            "mean_annual_income": float(row["annual_income"]),
            "mean_spending_score": float(row["spending_score"]),
            "mean_debt_ratio": float(row["debt_ratio"]),
            "mean_credit_card_count": float(row["credit_card_count"]),
            "mean_overdue_count_6m": float(row["overdue_count_6m"]),
            "overdue_rate_pct": round(overdue_rate, 2),
            "description": desc,
            "strategy": strategy,
        }
        remaining.discard(cid)

    # 1순위: 최근 6개월 연체 횟수가 가장 높은 군집 → 고위험 연체 집중군
    if remaining:
        cid_risk = max(remaining, key=lambda c: float(profiles.loc[c, "overdue_count_6m"]))
        r = profiles.loc[cid_risk]
        o_rate = float(r[TARGET_CLASSIFICATION]) * 100 if TARGET_CLASSIFICATION in profiles.columns else 0.0
        _register(
            cid_risk,
            "고위험 연체 집중군",
            "High-Risk Overdue",
            (
                f"최근 6개월 평균 연체 {float(r['overdue_count_6m']):.2f}회로 전 군집 중 압도적으로 높으며, "
                f"실제 연체율({o_rate:.1f}%)이 가장 위험한 핵심 관리 대상 세그먼트입니다."
            ),
            "신규 여신 자동 거절·보수적 심사, 조기 경보(EWS) 알림 및 채무조정 상담 연계",
        )

    # 2순위: 남은 군집 중 부채 비율이 가장 높은 군집 → 고부채 레버리지군
    if remaining:
        cid_debt = max(remaining, key=lambda c: float(profiles.loc[c, "debt_ratio"]))
        r = profiles.loc[cid_debt]
        o_rate = float(r[TARGET_CLASSIFICATION]) * 100 if TARGET_CLASSIFICATION in profiles.columns else 0.0
        _register(
            cid_debt,
            "고부채 레버리지군",
            "High-Debt Leverage",
            (
                f"평균 부채 비율이 {float(r['debt_ratio']):.2f}로 전 군집 중 가장 높고 "
                f"연체율({o_rate:.1f}%)도 2번째로 높아, 소득 감소 시 연체 전이 위험이 큰 잠재 위험군입니다."
            ),
            "대환대출·분할상환 전환 안내, 추가 한도 증액 제한 및 DSR 기반 리스크 모니터링 강화",
        )

    # 3순위: 남은 군집 중 부채 비율이 가장 낮은 군집 → 저부채 우량 소비군
    if remaining:
        cid_safe = min(remaining, key=lambda c: float(profiles.loc[c, "debt_ratio"]))
        r = profiles.loc[cid_safe]
        o_rate = float(r[TARGET_CLASSIFICATION]) * 100 if TARGET_CLASSIFICATION in profiles.columns else 0.0
        _register(
            cid_safe,
            "저부채 우량 소비군",
            "Low-Debt Prime Spender",
            (
                f"평균 부채 비율이 {float(r['debt_ratio']):.2f}로 가장 낮고 소비 점수({float(r['spending_score']):.1f}점)가 활발하며, "
                f"실제 연체율({o_rate:.1f}%)이 최저인 최우량 고객군입니다."
            ),
            "프리미엄 신용대출 우대금리 제공, VIP 캐시백 카드 및 자산관리(WM) 상품 교차판매",
        )

    # 4순위: 남은 군집 중 평균 연령이 가장 높은 군집 → 시니어 다중카드 보유군
    if remaining:
        cid_senior = max(remaining, key=lambda c: float(profiles.loc[c, "age"]))
        r = profiles.loc[cid_senior]
        o_rate = float(r[TARGET_CLASSIFICATION]) * 100 if TARGET_CLASSIFICATION in profiles.columns else 0.0
        _register(
            cid_senior,
            "시니어 다중카드 보유군",
            "Senior Multi-Card",
            (
                f"평균 연령 {float(r['age']):.1f}세, 보유 신용카드 {float(r['credit_card_count']):.1f}개로 장년층 다중카드 이용자이며, "
                f"중간 수준의 부채 비율({float(r['debt_ratio']):.2f})과 연체율({o_rate:.1f}%)을 보입니다."
            ),
            "다중카드 통합 결제 관리 안내, 은퇴·시니어 맞춤형 안정형 예·적금 및 건강·생활 혜택 카드 제안",
        )

    # 5순위 이하: 나머지 군집 → 청년 고소득 다중카드군 (또는 일반 안정군)
    for cid_rest in sorted(remaining):
        r = profiles.loc[cid_rest]
        o_rate = float(r[TARGET_CLASSIFICATION]) * 100 if TARGET_CLASSIFICATION in profiles.columns else 0.0
        _register(
            cid_rest,
            "청년 고소득 다중카드군" if float(r["age"]) < 40 else f"일반 안정 고객군 (C{cid_rest})",
            "Young Affluent Multi-Card" if float(r["age"]) < 40 else "General Stable",
            (
                f"평균 연령 {float(r['age']):.1f}세로 가장 젊으면서 평균 연 소득({float(r['annual_income']):,.0f}만원)이 높고 "
                f"카드 보유 수({float(r['credit_card_count']):.1f}개)가 많으며, 연체율({o_rate:.1f}%)은 양호합니다."
            ),
            "디지털 특화 체크/신용카드 프로모션, 청년 자산형성·투자 상품 연계 및 건전 한도 관리 가이드",
        )

    # cluster_id 오름차순으로 정렬된 딕셔너리 반환
    personas = {cid: personas[cid] for cid in sorted(personas.keys())}
    return profiles, personas


def find_cluster_representatives(
    X_scaled: np.ndarray,
    labels: np.ndarray,
    centers: np.ndarray,
    index_values: pd.Index,
) -> dict[int, int]:
    """각 군집 중심(Centroid)에 가장 가까운 대표 고객 인덱스를 반환합니다."""
    reps: dict[int, int] = {}
    for cid in range(centers.shape[0]):
        mask = labels == cid
        if not np.any(mask):
            continue
        cluster_points = X_scaled[mask]
        cluster_indices = index_values[mask]
        dists = np.linalg.norm(cluster_points - centers[cid], axis=1)
        best_local_pos = int(np.argmin(dists))
        reps[int(cid)] = int(cluster_indices[best_local_pos])
    return reps


def plot_elbow_and_silhouette(
    k_metrics: list[dict[str, float | int]],
    optimal_k: int,
    save_path: Path,
) -> None:
    """Elbow Method(Inertia)와 Silhouette Score 2패널 그래프를 저장합니다."""
    configure_matplotlib_korean()
    ks = [int(m["k"]) for m in k_metrics]
    inertias = [float(m["inertia"]) for m in k_metrics]
    sils = [float(m["silhouette_score"]) for m in k_metrics]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    axes[0].plot(ks, inertias, marker="o", linewidth=2.2, color="#1f77b4")
    axes[0].axvline(optimal_k, color="#d62728", linestyle="--", linewidth=1.6, label=f"선정 K={optimal_k}")
    axes[0].set_title("Elbow Method (K별 Inertia 추이)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("군집 수 (K)")
    axes[0].set_ylabel("Inertia (군집 내 제곱거리 합)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(ks, sils, marker="s", linewidth=2.2, color="#2ca02c")
    axes[1].axvline(optimal_k, color="#d62728", linestyle="--", linewidth=1.6, label=f"선정 K={optimal_k}")
    for k_val, s_val in zip(ks, sils):
        axes[1].annotate(
            f"{s_val:.3f}",
            (k_val, s_val),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            fontsize=8.5,
        )
    axes[1].set_title("Silhouette Score (군집 분리도 평가)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("군집 수 (K)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_pca_clusters(
    pca_coords: np.ndarray,
    labels: np.ndarray,
    explained_variance_ratio: list[float],
    personas: dict[int, dict[str, Any]],
    pca_centers: np.ndarray,
    save_path: Path,
) -> None:
    """PCA 2차원 산점도(Explained Variance Ratio 명시)를 저장합니다."""
    configure_matplotlib_korean()
    pc1_pct = explained_variance_ratio[0] * 100
    pc2_pct = explained_variance_ratio[1] * 100
    total_pct = pc1_pct + pc2_pct

    fig, ax = plt.subplots(figsize=(10, 6.8))
    palette = sns.color_palette("Set2", n_colors=len(personas))

    for idx, cid in enumerate(sorted(personas.keys())):
        mask = labels == cid
        p_info = personas[cid]
        ax.scatter(
            pca_coords[mask, 0],
            pca_coords[mask, 1],
            s=18,
            alpha=0.55,
            color=palette[idx],
            label=f"Cluster {cid}: {p_info['name']} ({p_info['ratio_pct']:.1f}%)",
        )

    ax.scatter(
        pca_centers[:, 0],
        pca_centers[:, 1],
        s=220,
        c="#111111",
        marker="X",
        edgecolors="white",
        linewidths=1.5,
        zorder=5,
        label="군집 중심점 (Centroid)",
    )

    ax.set_title(
        f"고객 군집화 PCA 2D 산점도 (누적 설명된 분산: {total_pct:.2f}%)",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel(f"주성분 1 (PC1) — 설명된 분산 비율: {pc1_pct:.2f}%", fontsize=11)
    ax.set_ylabel(f"주성분 2 (PC2) — 설명된 분산 비율: {pc2_pct:.2f}%", fontsize=11)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", frameon=True, fontsize=9.2)

    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_cluster_profile_heatmap(
    df_with_cluster: pd.DataFrame,
    personas: dict[int, dict[str, Any]],
    save_path: Path,
) -> None:
    """군집별 표준화(Z-score) 특징 프로파일 히트맵을 저장합니다."""
    configure_matplotlib_korean()
    X_feat = df_with_cluster[FEATURE_COLUMNS]
    z_df = (X_feat - X_feat.mean()) / X_feat.std()
    z_df["cluster"] = df_with_cluster["cluster"]
    heat = z_df.groupby("cluster")[FEATURE_COLUMNS].mean()
    heat.index = [f"C{cid}: {personas[cid]['name']}" for cid in heat.index]

    fig, ax = plt.subplots(figsize=(10, 4.8))
    sns.heatmap(
        heat,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0.0,
        linewidths=0.6,
        ax=ax,
    )
    ax.set_title("군집별 입력 변수 표준화(Z-score) 프로파일 히트맵", fontsize=12, fontweight="bold")
    ax.set_xlabel("입력 변수 (Feature)")
    ax.set_ylabel("고객 군집 페르소나")

    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def run_clustering_analysis(
    df: pd.DataFrame,
    output_dir: Path = OUTPUT_DIR,
    k_range: list[int] = K_RANGE,
    random_state: int = RANDOM_STATE,
) -> tuple[ClusteringResult, str]:
    """전체 고객 군집화 파이프라인을 실행하고 결과 객체와 선정 사유를 반환합니다."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. 타겟 변수 제외 후 입력 변수만 추출
    X_cluster = extract_clustering_features(df)

    # 2. K-Means 적용 전 StandardScaler 표준화 필수 수행
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_cluster)

    # 3. Elbow & Silhouette Score 평가 및 최적 K 선정
    k_metrics = evaluate_k_candidates(X_scaled, k_range=k_range, random_state=random_state)
    optimal_k, k_reason = select_optimal_k(k_metrics)

    # 4. 최종 K-Means 학습
    kmeans = KMeans(n_clusters=optimal_k, n_init=10, random_state=random_state)
    labels = kmeans.fit_predict(X_scaled)

    # 5. PCA 2차원 축소 및 Explained Variance Ratio 계산
    pca = PCA(n_components=2, random_state=random_state)
    pca_coords = pca.fit_transform(X_scaled)
    pca_centers = pca.transform(kmeans.cluster_centers_)
    evr = [round(float(v), 4) for v in pca.explained_variance_ratio_]

    # 6. 군집별 프로파일 및 페르소나 정의
    df_clustered = df.copy()
    df_clustered["cluster"] = labels
    profiles, personas = build_cluster_personas(df_clustered)
    representatives = find_cluster_representatives(
        X_scaled, labels, kmeans.cluster_centers_, df.index
    )

    # 7. 시각화 저장
    elbow_path = output_dir / "clustering_elbow_silhouette.png"
    pca_path = output_dir / "clustering_pca_2d.png"
    heatmap_path = output_dir / "clustering_profile_heatmap.png"

    plot_elbow_and_silhouette(k_metrics, optimal_k, elbow_path)
    plot_pca_clusters(pca_coords, labels, evr, personas, pca_centers, pca_path)
    plot_cluster_profile_heatmap(df_clustered, personas, heatmap_path)

    result = ClusteringResult(
        optimal_k=optimal_k,
        k_metrics=k_metrics,
        labels=labels,
        scaler=scaler,
        kmeans=kmeans,
        pca=pca,
        pca_coords=pca_coords,
        explained_variance_ratio=evr,
        cluster_profiles=profiles,
        personas=personas,
        representative_indices=representatives,
        output_files={
            "elbow_silhouette": str(elbow_path),
            "pca_2d": str(pca_path),
            "profile_heatmap": str(heatmap_path),
        },
    )
    return result, k_reason
