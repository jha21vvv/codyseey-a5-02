"""[보너스 과제 2] 군집화 알고리즘 비교 모듈: K-Means vs Hierarchical Clustering(Ward) vs DBSCAN."""

# [1차]: 최신 파이썬 타입 힌트(float | None 등)를 안전하게 파싱합니다.
# [2차]: 함수가 어떤 모양의 값을 주고받는지 미리 표기하는 설계 약속입니다.
from __future__ import annotations

from pathlib import Path
from typing import Any

# [1차]: 수치 연산, 시각화, 3종 군집 알고리즘(KMeans, Agglomerative, DBSCAN) 및 평가지표를 불러옵니다.
# [2차]: 3가지 모둠 편성 방식(중심 거리, 족보 트리, 밀집도)과 채점표(Silhouette, Davies-Bouldin)를 준비합니다.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import OUTPUT_DIR, RANDOM_STATE, configure_matplotlib_korean
from src.data_loader import extract_clustering_features


def _safe_clustering_scores(
    X_scaled: np.ndarray,
    labels: np.ndarray,
) -> tuple[float | None, float | None, int, float]:
    """노이즈(-1)를 제외한 유효 군집에 대해 Silhouette 및 Davies-Bouldin 점수를 안전하게 계산합니다."""
    # [1차]: DBSCAN이 어느 군집에도 넣지 못한 이상치(-1) 마스크와 노이즈 비율(%)을 계산합니다.
    # [2차]: 어느 모둠에도 못 끼고 혼자 남은 외톨이(-1)가 전체의 몇 %인지 먼저 셉니다.
    noise_mask = labels == -1
    noise_ratio_pct = round(float(noise_mask.mean() * 100), 2)
    # [1차]: 노이즈를 제외한 유효 데이터와 라벨만 필터링하여 고유 군집 수를 구합니다.
    # [2차]: 외톨이를 빼고 실제로 모둠이 몇 개나 만들어졌는지 확인합니다.
    valid_labels = labels[~noise_mask]
    valid_X = X_scaled[~noise_mask]
    unique_clusters = np.unique(valid_labels)
    n_clusters = int(len(unique_clusters))

    # [1차]: 유효 군집이 2개 미만이면 Silhouette/DBI 정의가 불가능하므로 None을 반환해 크래시를 방어합니다.
    # [2차]: 모둠이 0개나 1개뿐이면 "모둠끼리 얼마나 잘 떨어졌는지" 채점할 수 없으므로 안전하게 N/A 처리합니다.
    if n_clusters < 2 or len(valid_X) < n_clusters + 1:
        return None, None, n_clusters, noise_ratio_pct

    # [1차]: Silhouette(높을수록 우수)과 Davies-Bouldin(낮을수록 우수) 지표를 반올림해 반환합니다.
    # [2차]: 모둠 안은 뭉치고 모둠 간은 멀수록 높은 점수(Sil)와 낮을수록 좋은 겹침 점수(DBI)를 계산합니다.
    sil = round(float(silhouette_score(valid_X, valid_labels)), 4)
    dbi = round(float(davies_bouldin_score(valid_X, valid_labels)), 4)
    return sil, dbi, n_clusters, noise_ratio_pct


def run_clustering_comparison(
    df: pd.DataFrame,
    optimal_k: int = 4,
    sample_size: int = 2000,
    output_dir: Path = OUTPUT_DIR,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """K-Means, Agglomerative(Hierarchical), DBSCAN 3종 군집 알고리즘을 비교하고 PNG를 저장합니다."""
    output_dir.mkdir(parents=True, exist_ok=True)
    # [1차]: 타겟이 제외된 6개 입력 변수만 추출하고, O(N^2) 계층적 군집화 연산량을 위해 2,000건 샘플링합니다.
    # [2차]: 1만 명을 족보 트리로 다 엮으면 메모리가 무거우므로, 공정하게 2,000명 대표 표본을 뽑아 비교합니다.
    X_raw = extract_clustering_features(df)
    if len(X_raw) > sample_size:
        X_sub = X_raw.sample(n=sample_size, random_state=random_state)
    else:
        X_sub = X_raw.copy()

    # [1차]: 3개 알고리즘에 동일한 StandardScaler 표준화 데이터와 PCA 2D 투영 좌표를 공유합니다.
    # [2차]: 세 선수(K-Means, 계층적, DBSCAN)가 똑같은 운동장에서 똑같은 줄자로 경쟁하도록 맞춥니다.
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_sub)
    pca = PCA(n_components=2, random_state=random_state)
    coords = pca.fit_transform(X_scaled)
    evr = [round(float(v), 4) for v in pca.explained_variance_ratio_]

    # [1차]: K-Means, Ward 연결법 계층적 군집화, DBSCAN(반경 1.35, 최소 이웃 15명)을 각각 실행합니다.
    # [2차]: ①중심점 거리, ②가까운 이웃끼리 합치기, ③사람이 몰린 밀도 섬 찾기 3가지 방식으로 나눕니다.
    km_labels = KMeans(n_clusters=optimal_k, n_init=10, random_state=random_state).fit_predict(X_scaled)
    hc_labels = AgglomerativeClustering(n_clusters=optimal_k, linkage="ward").fit_predict(X_scaled)
    db_labels = DBSCAN(eps=1.35, min_samples=15).fit_predict(X_scaled)

    algo_runs = [
        ("K-Means", km_labels),
        ("Hierarchical (Ward)", hc_labels),
        ("DBSCAN (eps=1.35, min=15)", db_labels),
    ]

    # [1차]: 각 알고리즘의 군집 수, 노이즈 비율, Silhouette, DBI를 리스트에 누적합니다.
    # [2차]: 세 선수의 성적표를 한 장의 표로 정리합니다.
    comparison_rows: list[dict[str, Any]] = []
    for algo_name, lbls in algo_runs:
        sil, dbi, n_cls, noise_pct = _safe_clustering_scores(X_scaled, lbls)
        comparison_rows.append(
            {
                "algorithm": algo_name,
                "n_clusters": n_cls,
                "noise_ratio_pct": noise_pct,
                "silhouette_score": sil,
                "davies_bouldin_index": dbi,
            }
        )

    # [1차]: 1행 3열 서브플롯에 각 알고리즘의 PCA 2D 군집 분포를 그리고 PNG로 저장합니다.
    # [2차]: 3가지 모둠 편성 결과를 나란히 3칸짜리 사진 액자에 담아 저장합니다.
    configure_matplotlib_korean()
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.0))
    for ax, (algo_name, lbls), row in zip(axes, algo_runs, comparison_rows):
        unique_lbls = sorted(np.unique(lbls))
        palette = sns.color_palette("Set2", n_colors=max(len(unique_lbls), 1))
        for idx, cid in enumerate(unique_lbls):
            mask = lbls == cid
            color = "#999999" if cid == -1 else palette[idx % len(palette)]
            label_str = "Noise (-1)" if cid == -1 else f"C{cid}"
            ax.scatter(
                coords[mask, 0],
                coords[mask, 1],
                s=14,
                alpha=0.55,
                color=color,
                label=label_str,
            )
        sil_str = f"{row['silhouette_score']:.3f}" if row["silhouette_score"] is not None else "N/A"
        ax.set_title(
            f"{algo_name}\n군집 {row['n_clusters']}개 | Sil={sil_str} | Noise={row['noise_ratio_pct']:.1f}%",
            fontsize=10.5,
            fontweight="bold",
        )
        ax.set_xlabel(f"PC1 ({evr[0]*100:.1f}%)")
        ax.set_ylabel(f"PC2 ({evr[1]*100:.1f}%)")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8, loc="best")

    plt.suptitle("보너스 비교: K-Means vs Hierarchical vs DBSCAN (PCA 2D 투영)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    save_path = output_dir / "bonus_clustering_comparison.png"
    fig.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.close(fig)

    return {
        "sample_size": int(len(X_sub)),
        "optimal_k_reference": int(optimal_k),
        "comparison": comparison_rows,
        "output_file": str(save_path),
    }
