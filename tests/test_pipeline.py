"""초고속 단위 테스트 스위트: 데이터 로더, 군집화, SHAP 해석, 보너스 비교 및 엣지 케이스 검증."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

from src.analysis_clustering import (
    build_cluster_personas,
    evaluate_k_candidates,
    run_clustering_analysis,
    select_optimal_k,
)
from src.analysis_shap import (
    extract_positive_shap_values,
    run_shap_analysis,
)
from src.clustering_comparison import (
    _safe_clustering_scores,
    run_clustering_comparison,
)
from src.config import FEATURE_COLUMNS, TARGET_COLUMNS
from src.data_loader import (
    extract_clustering_features,
    load_finance_data,
    split_classification_data,
)


def _make_synthetic_df(n: int = 160, seed: int = 42) -> pd.DataFrame:
    """외부 CSV 없이 초고속 테스트를 수행하기 위한 소규모 합성 금융 데이터를 생성합니다."""
    rng = np.random.default_rng(seed)
    age = rng.integers(20, 70, size=n)
    annual_income = np.maximum(rng.normal(5000, 1800, size=n).round(0), 1500)
    spending_score = rng.integers(1, 100, size=n)
    debt_ratio = np.round(rng.uniform(0.0, 1.0, size=n), 2)
    credit_card_count = rng.integers(1, 10, size=n)
    overdue_count_6m = rng.poisson(0.6, size=n)

    credit_score = np.clip(
        300 + (annual_income / 100) * 3 - overdue_count_6m * 50 - debt_ratio * 100 + rng.normal(0, 20, size=n),
        0,
        1000,
    ).round(0)
    threshold = np.quantile(credit_score, 0.25)
    is_overdue = np.where(credit_score < threshold, 1, 0)

    return pd.DataFrame(
        {
            "age": age,
            "annual_income": annual_income,
            "spending_score": spending_score,
            "debt_ratio": debt_ratio,
            "credit_card_count": credit_card_count,
            "overdue_count_6m": overdue_count_6m,
            "credit_score": credit_score,
            "is_overdue": is_overdue,
        }
    )


class TestDataLoader(unittest.TestCase):
    """데이터 로드 및 타겟 누수 차단 검증."""

    def test_missing_file_raises_file_not_found(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_finance_data(Path("non_existent_finance_data_999.csv"))

    def test_missing_column_raises_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_csv = Path(tmp) / "bad.csv"
            pd.DataFrame({"age": [30, 40]}).to_csv(bad_csv, index=False)
            with self.assertRaises(ValueError):
                load_finance_data(bad_csv)

    def test_nan_imputation_and_valid_load(self) -> None:
        df = _make_synthetic_df(40)
        df.loc[0, "annual_income"] = np.nan
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "finance_test.csv"
            df.to_csv(csv_path, index=False)
            loaded = load_finance_data(csv_path)
            self.assertEqual(len(loaded), 40)
            self.assertFalse(loaded["annual_income"].isna().any())

    def test_extract_clustering_features_excludes_targets(self) -> None:
        df = _make_synthetic_df(50)
        X_cluster = extract_clustering_features(df)
        self.assertEqual(list(X_cluster.columns), FEATURE_COLUMNS)
        for t_col in TARGET_COLUMNS:
            self.assertNotIn(t_col, X_cluster.columns)

    def test_stratified_split_ratio(self) -> None:
        df = _make_synthetic_df(100)
        X_tr, X_te, y_tr, y_te = split_classification_data(df, test_size=0.2, random_state=42)
        self.assertEqual(len(X_tr), 80)
        self.assertEqual(len(X_te), 20)
        self.assertAlmostEqual(y_tr.mean(), y_te.mean(), delta=0.05)


class TestClusteringAnalysis(unittest.TestCase):
    """K-Means, Elbow/Silhouette, PCA 및 페르소나 정의 검증."""

    def test_select_optimal_k_prefers_business_range_when_gap_small(self) -> None:
        metrics = [
            {"k": 2, "inertia": 500.0, "silhouette_score": 0.22},
            {"k": 3, "inertia": 410.0, "silhouette_score": 0.20},
            {"k": 4, "inertia": 350.0, "silhouette_score": 0.21},
            {"k": 5, "inertia": 310.0, "silhouette_score": 0.18},
        ]
        k, reason = select_optimal_k(metrics)
        self.assertEqual(k, 4)
        self.assertIn("K=4", reason)

    def test_evaluate_k_candidates_and_personas(self) -> None:
        df = _make_synthetic_df(120)
        X_scaled = (df[FEATURE_COLUMNS] - df[FEATURE_COLUMNS].mean()) / df[FEATURE_COLUMNS].std()
        k_metrics = evaluate_k_candidates(X_scaled.to_numpy(), k_range=[2, 3, 4], silhouette_sample_size=120)
        self.assertEqual(len(k_metrics), 3)
        self.assertGreater(k_metrics[0]["inertia"], k_metrics[-1]["inertia"])

        df_c = df.copy()
        df_c["cluster"] = np.arange(len(df_c)) % 3
        profiles, personas = build_cluster_personas(df_c)
        self.assertEqual(len(profiles), 3)
        self.assertEqual(len(personas), 3)

    def test_run_clustering_analysis_generates_pngs(self) -> None:
        df = _make_synthetic_df(120)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            res, reason = run_clustering_analysis(df, output_dir=out_dir, k_range=[2, 3, 4])
            self.assertIn(res.optimal_k, [2, 3, 4])
            self.assertEqual(len(res.explained_variance_ratio), 2)
            self.assertGreater(sum(res.explained_variance_ratio), 0.0)
            self.assertTrue(reason)
            for p_str in res.output_files.values():
                self.assertTrue(Path(p_str).exists())


class TestShapAndBonusComparison(unittest.TestCase):
    """SHAP 다차원 호환성, TreeExplainer 파이프라인 및 보너스 군집 비교 검증."""

    def test_extract_positive_shap_values_handles_list_and_3d_array(self) -> None:
        X = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})

        mock_explainer_list = MagicMock()
        mock_explainer_list.shap_values.return_value = [
            np.array([[-0.1, 0.2], [0.3, -0.4]]),
            np.array([[0.1, -0.2], [-0.3, 0.4]]),
        ]
        mock_explainer_list.expected_value = [0.6, 0.4]
        vals, base = extract_positive_shap_values(mock_explainer_list, X)
        self.assertEqual(vals.shape, (2, 2))
        self.assertAlmostEqual(base, 0.4)
        self.assertAlmostEqual(vals[0, 0], 0.1)

        mock_explainer_3d = MagicMock()
        arr_3d = np.zeros((2, 2, 2))
        arr_3d[:, :, 1] = np.array([[0.25, -0.15], [0.05, 0.35]])
        mock_explainer_3d.shap_values.return_value = arr_3d
        mock_explainer_3d.expected_value = np.array([0.5, 0.5])
        vals_3d, base_3d = extract_positive_shap_values(mock_explainer_3d, X)
        self.assertEqual(vals_3d.shape, (2, 2))
        self.assertAlmostEqual(base_3d, 0.5)
        self.assertAlmostEqual(vals_3d[1, 1], 0.35)

    def test_run_shap_analysis_end_to_end_fast(self) -> None:
        df = _make_synthetic_df(160)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            cluster_res, _ = run_clustering_analysis(df, output_dir=out_dir, k_range=[2, 3])
            fast_rf = {
                "n_estimators": 15,
                "max_depth": 5,
                "class_weight": "balanced",
                "random_state": 42,
            }
            shap_res = run_shap_analysis(
                df=df,
                cluster_labels=cluster_res.labels,
                personas=cluster_res.personas,
                representative_indices=cluster_res.representative_indices,
                output_dir=out_dir,
                sample_size=30,
                rf_params=fast_rf,
            )
            self.assertEqual(len(shap_res.global_importance), len(FEATURE_COLUMNS))
            self.assertGreaterEqual(len(shap_res.dependence_features), 2)
            self.assertIn("predicted_overdue_prob", shap_res.approve_case)
            self.assertIn("predicted_overdue_prob", shap_res.reject_case)
            for p_str in shap_res.output_files.values():
                self.assertTrue(Path(p_str).exists(), f"Missing SHAP output: {p_str}")

    def test_safe_clustering_scores_handles_all_noise(self) -> None:
        X = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
        sil, dbi, n_cls, noise_pct = _safe_clustering_scores(X, np.array([-1, -1, -1]))
        self.assertIsNone(sil)
        self.assertIsNone(dbi)
        self.assertEqual(n_cls, 0)
        self.assertEqual(noise_pct, 100.0)

    def test_run_clustering_comparison_generates_png(self) -> None:
        df = _make_synthetic_df(100)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            comp = run_clustering_comparison(df, optimal_k=3, sample_size=100, output_dir=out_dir)
            self.assertEqual(len(comp["comparison"]), 3)
            self.assertTrue(Path(comp["output_file"]).exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
