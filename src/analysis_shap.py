"""XAI(SHAP) 모델 해석 모듈: RandomForest 분류 모델 학습, TreeExplainer 기반 Global/Local/Dependence Plot 생성."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import (
    FEATURE_COLUMNS,
    MISSION23_RF_PARAMS,
    OUTPUT_DIR,
    RANDOM_STATE,
    REJECT_PROB_THRESHOLD,
    SHAP_SAMPLE_SIZE,
    configure_matplotlib_korean,
)
from src.data_loader import split_classification_data


@dataclass
class ShapAnalysisResult:
    """SHAP 모델 해석 결과 컨테이너."""

    model: RandomForestClassifier
    model_metrics: dict[str, float]
    shap_sample_X: pd.DataFrame
    shap_values_pos: np.ndarray
    base_value_pos: float
    global_importance: list[dict[str, float | str]]
    approve_case: dict[str, Any]
    reject_case: dict[str, Any]
    cluster_representative_cases: list[dict[str, Any]]
    dependence_features: list[str]
    output_files: dict[str, str]


def extract_positive_shap_values(
    explainer: shap.TreeExplainer,
    X: pd.DataFrame,
) -> tuple[np.ndarray, float]:
    """SHAP 버전에 무관하게 양성 클래스(is_overdue=1)의 2D SHAP 배열과 기준값(base_value)을 추출합니다."""
    raw_shap = explainer.shap_values(X)
    expected = explainer.expected_value

    if isinstance(raw_shap, list):
        shap_pos = np.asarray(raw_shap[1], dtype=float)
    else:
        arr = np.asarray(raw_shap, dtype=float)
        if arr.ndim == 3:
            shap_pos = arr[:, :, 1]
        elif arr.ndim == 2:
            shap_pos = arr
        else:
            raise ValueError(f"예상하지 못한 SHAP 배열 차원입니다: {arr.shape}")

    if isinstance(expected, (list, tuple, np.ndarray)):
        expected_arr = np.asarray(expected, dtype=float).ravel()
        base_pos = float(expected_arr[1] if len(expected_arr) > 1 else expected_arr[0])
    else:
        base_pos = float(expected)

    return shap_pos, base_pos


def train_mission23_classifier(
    df: pd.DataFrame,
    rf_params: dict[str, object] | None = None,
) -> tuple[RandomForestClassifier, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, dict[str, float]]:
    """Mission 23과 동일한 8:2 Stratified Split과 RandomForest 설정으로 분류 모델을 학습합니다."""
    X_train, X_test, y_train, y_test = split_classification_data(df)
    params = dict(MISSION23_RF_PARAMS if rf_params is None else rf_params)

    model = RandomForestClassifier(**params)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
    }
    return model, X_train, X_test, y_train, y_test, metrics


def _save_waterfall_plot(
    shap_row: np.ndarray,
    base_value: float,
    feature_row: pd.Series,
    title: str,
    save_path: Path,
) -> None:
    """개별 고객 1건의 Local SHAP Waterfall Plot을 PNG로 저장합니다."""
    configure_matplotlib_korean()
    explanation = shap.Explanation(
        values=shap_row,
        base_values=base_value,
        data=feature_row.values,
        feature_names=list(feature_row.index),
    )
    plt.figure(figsize=(9.5, 5.2))
    shap.plots.waterfall(explanation, max_display=len(feature_row), show=False)
    plt.title(title, fontsize=12, fontweight="bold", pad=14)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.close()


def _save_force_plot_html(
    shap_row: np.ndarray,
    base_value: float,
    feature_row: pd.Series,
    save_path: Path,
) -> None:
    """개별 고객 1건의 Local SHAP Force Plot을 인터랙티브 HTML로 저장합니다."""
    force_plot = shap.force_plot(
        base_value,
        shap_row,
        feature_row,
        matplotlib=False,
    )
    shap.save_html(str(save_path), force_plot)


def _select_approve_and_reject_cases(
    X_sample: pd.DataFrame,
    y_sample_prob: np.ndarray,
    cluster_labels_sample: np.ndarray | None = None,
) -> tuple[int, int]:
    """승인(저위험) 케이스와 거절(연체 확률 >= 0.5 고위험) 케이스의 대표 위치를 선정합니다."""
    reject_positions = np.where(y_sample_prob >= REJECT_PROB_THRESHOLD)[0]
    approve_positions = np.where(y_sample_prob < REJECT_PROB_THRESHOLD)[0]

    if len(reject_positions) == 0:
        reject_pos = int(np.argmax(y_sample_prob))
    else:
        # 전형적인 고위험 거절 사례 선정 (확률 상위 90% 부근)
        reject_probs = y_sample_prob[reject_positions]
        target_p = np.quantile(reject_probs, 0.85)
        reject_pos = int(reject_positions[np.argmin(np.abs(reject_probs - target_p))])

    if len(approve_positions) == 0:
        approve_pos = int(np.argmin(y_sample_prob))
    else:
        # 전형적인 저위험 승인 사례 선정 (확률 하위 15% 부근)
        approve_probs = y_sample_prob[approve_positions]
        target_p = np.quantile(approve_probs, 0.15)
        approve_pos = int(approve_positions[np.argmin(np.abs(approve_probs - target_p))])

    return approve_pos, reject_pos


def _build_case_summary(
    case_type: str,
    customer_index: int,
    feature_row: pd.Series,
    pred_prob: float,
    actual_overdue: int,
    base_value: float,
    shap_row: np.ndarray,
    cluster_id: int | None = None,
    persona_name: str | None = None,
) -> dict[str, Any]:
    """개별 고객의 예측 결과 및 변수별 SHAP 기여도 요약을 딕셔너리로 구성합니다."""
    contributions = [
        {
            "feature": feat,
            "value": round(float(feature_row[feat]), 4),
            "shap_value": round(float(s_val), 4),
        }
        for feat, s_val in zip(feature_row.index, shap_row)
    ]
    contributions_sorted = sorted(
        contributions, key=lambda x: abs(float(x["shap_value"])), reverse=True
    )
    return {
        "case_type": case_type,
        "customer_index": int(customer_index),
        "cluster_id": int(cluster_id) if cluster_id is not None else None,
        "persona_name": persona_name,
        "predicted_overdue_prob": round(float(pred_prob), 4),
        "decision": "거절 (고위험)" if pred_prob >= REJECT_PROB_THRESHOLD else "승인 (저위험)",
        "actual_is_overdue": int(actual_overdue),
        "base_value": round(float(base_value), 4),
        "shap_sum_plus_base": round(float(base_value + np.sum(shap_row)), 4),
        "features": {k: round(float(v), 4) for k, v in feature_row.items()},
        "top_contributions": contributions_sorted,
    }


def plot_global_summary(
    shap_values_pos: np.ndarray,
    X_sample: pd.DataFrame,
    beeswarm_path: Path,
    bar_path: Path,
) -> None:
    """Global SHAP Summary Plot(Beeswarm + Bar)을 각각 PNG로 저장합니다."""
    configure_matplotlib_korean()

    plt.figure(figsize=(10, 5.8))
    shap.summary_plot(shap_values_pos, X_sample, show=False)
    plt.title("Global SHAP Summary Plot (연체 위험 기여도 및 방향성)", fontsize=12, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(beeswarm_path, bbox_inches="tight", dpi=150)
    plt.close()

    plt.figure(figsize=(9.5, 5.0))
    shap.summary_plot(shap_values_pos, X_sample, plot_type="bar", show=False)
    plt.title("Global SHAP Feature Importance (평균 |SHAP| 기여도)", fontsize=12, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(bar_path, bbox_inches="tight", dpi=150)
    plt.close()


def plot_dependence_charts(
    shap_values_pos: np.ndarray,
    X_sample: pd.DataFrame,
    features: list[str],
    output_dir: Path,
) -> dict[str, str]:
    """주요 변수별 SHAP Dependence Plot을 PNG로 저장합니다."""
    configure_matplotlib_korean()
    saved: dict[str, str] = {}

    for feat in features:
        fig, ax = plt.subplots(figsize=(8.8, 5.2))
        shap.dependence_plot(
            feat,
            shap_values_pos,
            X_sample,
            interaction_index="auto",
            ax=ax,
            show=False,
        )
        ax.set_title(
            f"SHAP Dependence Plot: {feat} 변화에 따른 연체 위험 기여도",
            fontsize=12,
            fontweight="bold",
        )
        ax.grid(True, alpha=0.25)
        plt.tight_layout()
        save_path = output_dir / f"shap_dependence_{feat}.png"
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
        plt.close(fig)
        saved[f"dependence_{feat}"] = str(save_path)

    return saved


def plot_cluster_representatives_shap(
    rep_cases: list[dict[str, Any]],
    save_path: Path,
) -> None:
    """군집별 대표 고객의 Local SHAP 변수별 기여도를 비교 막대 차트로 저장합니다."""
    if not rep_cases:
        return
    configure_matplotlib_korean()
    n_cases = len(rep_cases)
    fig, axes = plt.subplots(1, n_cases, figsize=(5.2 * n_cases, 4.8), sharey=True)
    if n_cases == 1:
        axes = [axes]

    for ax, case in zip(axes, rep_cases):
        contrib_map = {c["feature"]: c["shap_value"] for c in case["top_contributions"]}
        vals = [contrib_map[f] for f in FEATURE_COLUMNS]
        colors = ["#d62728" if v >= 0 else "#1f77b4" for v in vals]
        ax.barh(FEATURE_COLUMNS, vals, color=colors, alpha=0.85)
        ax.axvline(0.0, color="#333333", linewidth=1.0)
        title = (
            f"C{case['cluster_id']}: {case['persona_name']}\n"
            f"연체확률 {case['predicted_overdue_prob']*100:.1f}% ({case['decision']})"
        )
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("SHAP 기여도 (연체=1 방향)")
        ax.grid(True, axis="x", alpha=0.25)

    plt.suptitle("군집별 대표 고객 Local SHAP 기여도 비교", fontsize=13, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def run_shap_analysis(
    df: pd.DataFrame,
    cluster_labels: np.ndarray | None = None,
    personas: dict[int, dict[str, Any]] | None = None,
    representative_indices: dict[int, int] | None = None,
    output_dir: Path = OUTPUT_DIR,
    sample_size: int = SHAP_SAMPLE_SIZE,
    rf_params: dict[str, object] | None = None,
) -> ShapAnalysisResult:
    """RandomForest 분류 모델 학습 및 TreeExplainer 기반 Global/Local/Dependence SHAP 분석을 실행합니다."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Mission 23 분류 모델 학습
    model, _X_train, X_test, _y_train, y_test, model_metrics = train_mission23_classifier(
        df, rf_params=rf_params
    )

    # 2. 연산 최적화를 위한 테스트셋 샘플링 (1,000건 기본)
    n_eval = min(sample_size, len(X_test))
    X_sample = X_test.sample(n=n_eval, random_state=RANDOM_STATE)
    y_sample_true = y_test.loc[X_sample.index]
    y_sample_prob = model.predict_proba(X_sample)[:, 1]

    # 3. TreeExplainer 적용 (KernelExplainer 지양)
    explainer = shap.TreeExplainer(model)
    shap_values_pos, base_value_pos = extract_positive_shap_values(explainer, X_sample)

    # 4. Global 변수 중요도 집계 (평균 |SHAP| 기준 내림차순)
    mean_abs = np.abs(shap_values_pos).mean(axis=0)
    mean_signed = shap_values_pos.mean(axis=0)
    global_importance = sorted(
        [
            {
                "feature": feat,
                "mean_abs_shap": round(float(abs_v), 4),
                "mean_signed_shap": round(float(sig_v), 4),
            }
            for feat, abs_v, sig_v in zip(FEATURE_COLUMNS, mean_abs, mean_signed)
        ],
        key=lambda x: float(x["mean_abs_shap"]),
        reverse=True,
    )

    # 5. Global Summary Plots 저장
    beeswarm_path = output_dir / "shap_summary_beeswarm.png"
    bar_path = output_dir / "shap_summary_bar.png"
    plot_global_summary(shap_values_pos, X_sample, beeswarm_path, bar_path)

    # 6. Local 승인/거절 케이스 선정 및 Waterfall PNG + Force HTML 저장
    sample_clusters = (
        cluster_labels[X_sample.index.to_numpy()] if cluster_labels is not None else None
    )
    approve_pos, reject_pos = _select_approve_and_reject_cases(
        X_sample, y_sample_prob, sample_clusters
    )

    def _get_persona_meta(df_idx: int) -> tuple[int | None, str | None]:
        if cluster_labels is None:
            return None, None
        cid = int(cluster_labels[df_idx])
        p_name = personas[cid]["name"] if personas and cid in personas else f"Cluster {cid}"
        return cid, p_name

    approve_df_idx = int(X_sample.index[approve_pos])
    reject_df_idx = int(X_sample.index[reject_pos])
    app_cid, app_persona = _get_persona_meta(approve_df_idx)
    rej_cid, rej_persona = _get_persona_meta(reject_df_idx)

    approve_case = _build_case_summary(
        case_type="approve",
        customer_index=approve_df_idx,
        feature_row=X_sample.iloc[approve_pos],
        pred_prob=float(y_sample_prob[approve_pos]),
        actual_overdue=int(y_sample_true.iloc[approve_pos]),
        base_value=base_value_pos,
        shap_row=shap_values_pos[approve_pos],
        cluster_id=app_cid,
        persona_name=app_persona,
    )
    reject_case = _build_case_summary(
        case_type="reject",
        customer_index=reject_df_idx,
        feature_row=X_sample.iloc[reject_pos],
        pred_prob=float(y_sample_prob[reject_pos]),
        actual_overdue=int(y_sample_true.iloc[reject_pos]),
        base_value=base_value_pos,
        shap_row=shap_values_pos[reject_pos],
        cluster_id=rej_cid,
        persona_name=rej_persona,
    )

    approve_wf_path = output_dir / "shap_local_approve_waterfall.png"
    reject_wf_path = output_dir / "shap_local_reject_waterfall.png"
    approve_force_path = output_dir / "shap_local_approve_force.html"
    reject_force_path = output_dir / "shap_local_reject_force.html"

    _save_waterfall_plot(
        shap_values_pos[approve_pos],
        base_value_pos,
        X_sample.iloc[approve_pos],
        f"Local SHAP Waterfall — 승인 케이스 (고객 #{approve_df_idx}, 연체확률 {approve_case['predicted_overdue_prob']*100:.1f}%)",
        approve_wf_path,
    )
    _save_waterfall_plot(
        shap_values_pos[reject_pos],
        base_value_pos,
        X_sample.iloc[reject_pos],
        f"Local SHAP Waterfall — 거절 케이스 (고객 #{reject_df_idx}, 연체확률 {reject_case['predicted_overdue_prob']*100:.1f}%)",
        reject_wf_path,
    )
    _save_force_plot_html(
        shap_values_pos[approve_pos],
        base_value_pos,
        X_sample.iloc[approve_pos],
        approve_force_path,
    )
    _save_force_plot_html(
        shap_values_pos[reject_pos],
        base_value_pos,
        X_sample.iloc[reject_pos],
        reject_force_path,
    )

    # 7. 군집별 대표 고객 Local SHAP 연결 분석
    rep_cases: list[dict[str, Any]] = []
    rep_chart_path = output_dir / "shap_cluster_representatives.png"
    if representative_indices:
        rep_idx_list = [representative_indices[cid] for cid in sorted(representative_indices.keys())]
        X_reps = df.loc[rep_idx_list, FEATURE_COLUMNS]
        rep_probs = model.predict_proba(X_reps)[:, 1]
        rep_shap_pos, _ = extract_positive_shap_values(explainer, X_reps)

        for pos, cid in enumerate(sorted(representative_indices.keys())):
            df_idx = representative_indices[cid]
            p_name = personas[cid]["name"] if personas and cid in personas else f"Cluster {cid}"
            rep_cases.append(
                _build_case_summary(
                    case_type=f"cluster_{cid}_representative",
                    customer_index=df_idx,
                    feature_row=X_reps.iloc[pos],
                    pred_prob=float(rep_probs[pos]),
                    actual_overdue=int(df.loc[df_idx, "is_overdue"]),
                    base_value=base_value_pos,
                    shap_row=rep_shap_pos[pos],
                    cluster_id=cid,
                    persona_name=p_name,
                )
            )
        plot_cluster_representatives_shap(rep_cases, rep_chart_path)

    # 8. Dependence Plots (상위 2개 변수 + 비즈니스 핵심 변수 debt_ratio)
    top2 = [str(item["feature"]) for item in global_importance[:2]]
    dep_features = list(top2)
    if "debt_ratio" not in dep_features:
        dep_features.append("debt_ratio")
    elif len(dep_features) < 3:
        for candidate in [str(item["feature"]) for item in global_importance]:
            if candidate not in dep_features:
                dep_features.append(candidate)
                break

    dep_files = plot_dependence_charts(shap_values_pos, X_sample, dep_features, output_dir)

    output_files: dict[str, str] = {
        "summary_beeswarm": str(beeswarm_path),
        "summary_bar": str(bar_path),
        "local_approve_waterfall": str(approve_wf_path),
        "local_reject_waterfall": str(reject_wf_path),
        "local_approve_force_html": str(approve_force_path),
        "local_reject_force_html": str(reject_force_path),
        "cluster_representatives_shap": str(rep_chart_path),
        **dep_files,
    }

    return ShapAnalysisResult(
        model=model,
        model_metrics=model_metrics,
        shap_sample_X=X_sample,
        shap_values_pos=shap_values_pos,
        base_value_pos=base_value_pos,
        global_importance=global_importance,
        approve_case=approve_case,
        reject_case=reject_case,
        cluster_representative_cases=rep_cases,
        dependence_features=dep_features,
        output_files=output_files,
    )
