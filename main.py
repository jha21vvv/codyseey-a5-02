"""전체 비지도 군집화 및 XAI(SHAP) 분석 파이프라인 실행 진입점.

실행 순서: analysis_clustering → analysis_shap → clustering_comparison(보너스) → JSON 요약 저장.
"""

# [1차]: 최신 타입 힌트 지연 평가를 활성화합니다.
# [2차]: 함수 입출력 타입을 깔끔하게 표기하기 위한 선언입니다.
from __future__ import annotations

# [1차]: JSON 직렬화, 경로 객체, 타입 힌트 및 핵심 분석 모듈 3종을 임포트합니다.
# [2차]: 1단계(군집화), 2단계(SHAP 해석), 3단계(보너스 비교) 담당자들을 한 무대로 부릅니다.
import json
from pathlib import Path
from typing import Any

from src.analysis_clustering import run_clustering_analysis
from src.analysis_shap import run_shap_analysis
from src.clustering_comparison import run_clustering_comparison
from src.config import (
    DATA_PATH,
    OUTPUT_DIR,
    configure_console_utf8,
    ensure_directories,
)
from src.data_loader import load_finance_data


def run_full_pipeline(
    csv_path: Path | str = DATA_PATH,
    output_dir: Path = OUTPUT_DIR,
) -> dict[str, Any]:
    """군집화, SHAP 해석, 보너스 알고리즘 비교를 순차 실행하고 요약 JSON을 저장합니다."""
    # [1차]: 출력 폴더를 생성하고 finance_data.csv를 로드·검증합니다.
    # [2차]: 작업실 서랍을 준비하고 고객 1만 명 장부를 책상 위에 펼칩니다.
    ensure_directories()
    df = load_finance_data(csv_path)

    # [1차]: Step 1 — 타겟을 제외한 6개 변수로 고객 군집화 및 페르소나를 도출합니다.
    # [2차]: 1막 "누구인가?" — 고객들을 5개 성격 그룹(페르소나)으로 나눕니다.
    print(f"[1/3] 데이터 로드 완료: {len(df):,}건 (연체율: {df['is_overdue'].mean()*100:.2f}%)")
    print("[1/3] 고객 군집화 분석(analysis_clustering) 실행 중...")
    cluster_res, k_reason = run_clustering_analysis(df, output_dir=output_dir)
    print(
        f"      → 최적 K={cluster_res.optimal_k} 선정 | "
        f"PCA 설명된 분산: PC1={cluster_res.explained_variance_ratio[0]*100:.2f}%, "
        f"PC2={cluster_res.explained_variance_ratio[1]*100:.2f}%"
    )

    # [1차]: Step 2 — RandomForest 분류 모델과 TreeExplainer를 실행하며 군집 페르소나를 연결합니다.
    # [2차]: 2막 "왜 그런 판정인가?" — 승인/거절 이유와 군집 대표 고객의 속마음을 SHAP으로 해부합니다.
    print("[2/3] XAI 모델 해석(analysis_shap, TreeExplainer) 실행 중...")
    shap_res = run_shap_analysis(
        df=df,
        cluster_labels=cluster_res.labels,
        personas=cluster_res.personas,
        representative_indices=cluster_res.representative_indices,
        output_dir=output_dir,
    )
    print(
        f"      → RandomForest Test F1={shap_res.model_metrics['f1_score']:.4f}, "
        f"ROC-AUC={shap_res.model_metrics['roc_auc']:.4f}"
    )
    print(
        f"      → Global Top-3 변수: "
        f"{[item['feature'] for item in shap_res.global_importance[:3]]}"
    )

    # [1차]: Step 3 — 보너스 과제로 K-Means, Hierarchical, DBSCAN 3종 알고리즘을 정량 비교합니다.
    # [2차]: 3막 "보너스 비교 실험" — 다른 모둠 편성 방법들과 K-Means의 성적을 겨뤄봅니다.
    print("[3/3] 보너스 군집화 알고리즘 비교(K-Means vs Hierarchical vs DBSCAN) 실행 중...")
    comp_res = run_clustering_comparison(
        df=df,
        optimal_k=cluster_res.optimal_k,
        output_dir=output_dir,
    )

    # [1차]: 모든 정량 지표와 파일 경로를 하나의 구조화된 딕셔너리로 통합합니다.
    # [2차]: 리포트와 검증 스크립트가 바로 꺼내 쓸 수 있도록 전체 성적표를 JSON 파일로 묶습니다.
    summary: dict[str, Any] = {
        "dataset": {
            "total_samples": int(len(df)),
            "overdue_rate_pct": round(float(df["is_overdue"].mean() * 100), 2),
        },
        "clustering": {
            "optimal_k": cluster_res.optimal_k,
            "selection_reason": k_reason,
            "k_metrics": cluster_res.k_metrics,
            "explained_variance_ratio": cluster_res.explained_variance_ratio,
            "cumulative_variance_pct": round(
                sum(cluster_res.explained_variance_ratio) * 100, 2
            ),
            "personas": list(cluster_res.personas.values()),
            "representative_indices": cluster_res.representative_indices,
            "output_files": cluster_res.output_files,
        },
        "shap": {
            "model_metrics": shap_res.model_metrics,
            "base_value_pos": round(shap_res.base_value_pos, 4),
            "sample_size": int(len(shap_res.shap_sample_X)),
            "global_importance": shap_res.global_importance,
            "approve_case": shap_res.approve_case,
            "reject_case": shap_res.reject_case,
            "cluster_representative_cases": shap_res.cluster_representative_cases,
            "dependence_features": shap_res.dependence_features,
            "output_files": shap_res.output_files,
        },
        "bonus_clustering_comparison": comp_res,
    }

    # [1차]: UTF-8 인코딩 및 ensure_ascii=False로 한글이 그대로 보존된 JSON을 디스크에 저장합니다.
    # [2차]: 한글 페르소나 이름이 깨지지 않게 예쁘게 들여쓰기해서 파일로 기록합니다.
    summary_path = output_dir / "analysis_summary.json"
    with summary_path.open("w", encoding="utf-8") as fp:
        json.dump(summary, fp, ensure_ascii=False, indent=2)

    print(f"\n✅ 전체 파이프라인 완료! 요약 파일: {summary_path}")
    return summary


# [1차]: 스크립트를 직접 실행할 때만 UTF-8 콘솔 설정 후 파이프라인을 구동합니다.
# [2차]: 다른 파일이 이 파일을 부품으로 가져갈 때는 자동 실행되지 않도록 안전장치를 겁니다.
if __name__ == "__main__":
    configure_console_utf8()
    run_full_pipeline()
