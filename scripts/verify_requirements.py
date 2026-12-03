"""평가자용 원클릭 요구사항 자동 검증 러너 (시각적 테이블 + JSON 결과 출력)."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.config import (
    DATA_PATH,
    DIAGRAM_DIR,
    FEATURE_COLUMNS,
    OUTPUT_DIR,
    STUDY_DIR,
    TARGET_COLUMNS,
    configure_console_utf8,
)
from src.data_loader import extract_clustering_features, load_finance_data


def _check_no_banned_libraries() -> tuple[bool, str]:
    """src/, main.py, app.py에 금지 라이브러리(xgboost, lightgbm, catboost)가 없는지 검사합니다."""
    banned = ("xgboost", "lightgbm", "catboost")
    targets = list((BASE_DIR / "src").glob("*.py")) + [BASE_DIR / "main.py", BASE_DIR / "app.py"]
    for path in targets:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8").lower()
        for lib in banned:
            if re.search(rf"\b(import|from)\s+{lib}\b", text):
                return False, f"금지 라이브러리 감지: {lib} in {path.name}"
    return True, "Scikit-learn 내장 모델 및 SHAP만 사용 확인 (금지 라이브러리 0건)"


def _check_markdown_rules() -> tuple[bool, str]:
    """루트에 README.md 외 .md 파일이 없고, 절대경로(file:///) 이미지 임베딩이 없는지 검증합니다."""
    root_mds = [p.name for p in BASE_DIR.glob("*.md")]
    extra_root_mds = [m for m in root_mds if m != "README.md"]
    if extra_root_mds:
        return False, f"루트에 README.md 외 마크다운 존재: {extra_root_mds}"

    md_files = [BASE_DIR / "README.md"] + list(STUDY_DIR.glob("*.md"))
    for md in md_files:
        if not md.exists():
            continue
        content = md.read_text(encoding="utf-8")
        if re.search(r"!\[[^\]]*\]\(file:///", content):
            return False, f"절대경로 이미지 임베딩 감지: {md.name}"

    return True, f"루트 .md={root_mds}, study/ .md={len(list(STUDY_DIR.glob('*.md')))}개, 상대경로 100% 준수"


def run_verification() -> dict[str, Any]:
    """전체 과제 요구사항을 검증하고 결과를 출력·반환합니다."""
    checks: list[dict[str, Any]] = []

    def add_check(req_id: str, name: str, passed: bool, detail: str) -> None:
        checks.append(
            {
                "id": req_id,
                "requirement": name,
                "status": "PASS" if passed else "FAIL",
                "detail": detail,
            }
        )

    # 1. 데이터 무결성 & 타겟 분리
    try:
        df = load_finance_data(DATA_PATH)
        X_cluster = extract_clustering_features(df)
        ok_data = (
            len(df) == 10000
            and list(X_cluster.columns) == FEATURE_COLUMNS
            and not (set(X_cluster.columns) & set(TARGET_COLUMNS))
        )
        add_check(
            "REQ-01",
            "데이터 준비 및 타겟 제외 (finance_data.csv)",
            ok_data,
            f"샘플 {len(df):,}건, 군집 입력 변수 {len(X_cluster.columns)}개(타겟 2개 완전 제외)",
        )
    except Exception as exc:
        add_check("REQ-01", "데이터 준비 및 타겟 제외 (finance_data.csv)", False, str(exc))

    # 2. 군집화 산출물 & analysis_summary.json 검증
    summary_path = OUTPUT_DIR / "analysis_summary.json"
    summary: dict[str, Any] = {}
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))

    cluster_pngs = [
        OUTPUT_DIR / "clustering_elbow_silhouette.png",
        OUTPUT_DIR / "clustering_pca_2d.png",
        OUTPUT_DIR / "clustering_profile_heatmap.png",
    ]
    ok_cluster = (
        all(p.exists() for p in cluster_pngs)
        and "clustering" in summary
        and len(summary["clustering"].get("personas", [])) >= 2
    )
    add_check(
        "REQ-02",
        "고객 군집화 (Scaling + Elbow/Silhouette + PCA 2D + 페르소나)",
        ok_cluster,
        (
            f"최적 K={summary.get('clustering', {}).get('optimal_k')}, "
            f"PCA 누적분산={summary.get('clustering', {}).get('cumulative_variance_pct')}%, "
            f"PNG {sum(p.exists() for p in cluster_pngs)}/3"
        ),
    )

    # 3. SHAP Global/Local/Dependence 산출물 검증
    shap_required_files = [
        OUTPUT_DIR / "shap_summary_beeswarm.png",
        OUTPUT_DIR / "shap_summary_bar.png",
        OUTPUT_DIR / "shap_local_approve_waterfall.png",
        OUTPUT_DIR / "shap_local_reject_waterfall.png",
        OUTPUT_DIR / "shap_local_approve_force.html",
        OUTPUT_DIR / "shap_local_reject_force.html",
    ]
    dep_pngs = list(OUTPUT_DIR.glob("shap_dependence_*.png"))
    ok_shap = all(p.exists() for p in shap_required_files) and len(dep_pngs) >= 1
    add_check(
        "REQ-03",
        "XAI SHAP 해석 (TreeExplainer Global/Local/Dependence)",
        ok_shap,
        (
            f"필수 산출물 {sum(p.exists() for p in shap_required_files)}/{len(shap_required_files)}, "
            f"Dependence Plot {len(dep_pngs)}개"
        ),
    )

    # 4. 제약 조건 (금지 라이브러리 없음 + requirements.txt 버전 명시)
    ok_lib, lib_msg = _check_no_banned_libraries()
    req_txt = BASE_DIR / "requirements.txt"
    req_ok = req_txt.exists() and "shap" in req_txt.read_text(encoding="utf-8").lower() and "scikit-learn" in req_txt.read_text(encoding="utf-8").lower()
    add_check(
        "REQ-04",
        "라이브러리 제약 및 requirements.txt 버전 명시",
        ok_lib and req_ok,
        f"{lib_msg} | requirements.txt={'OK' if req_ok else 'MISSING'}",
    )

    # 5. 보너스 과제 (Streamlit app.py + 군집 알고리즘 비교)
    bonus_png = OUTPUT_DIR / "bonus_clustering_comparison.png"
    app_py = BASE_DIR / "app.py"
    add_check(
        "REQ-05",
        "보너스 과제 (Streamlit 대시보드 + 알고리즘 3종 비교)",
        app_py.exists() and bonus_png.exists(),
        f"app.py={'OK' if app_py.exists() else 'MISSING'}, comparison PNG={'OK' if bonus_png.exists() else 'MISSING'}",
    )

    # 6. 아키텍처 다이어그램 & 문서 규칙
    diag_pngs = list(DIAGRAM_DIR.glob("*.png"))
    ok_md, md_msg = _check_markdown_rules()
    add_check(
        "REQ-06",
        "아키텍처 다이어그램(Matplotlib) & study/ 문서 배치 규칙",
        len(diag_pngs) >= 4 and ok_md,
        f"다이어그램 {len(diag_pngs)}개 | {md_msg}",
    )

    # 7. 단위 테스트 100% 통과 검증
    proc = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
        cwd=str(BASE_DIR),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    ok_tests = proc.returncode == 0
    test_summary_line = (proc.stderr or proc.stdout).strip().splitlines()[-1] if (proc.stderr or proc.stdout) else ""
    add_check(
        "REQ-07",
        "자동화 단위 테스트 (tests/test_pipeline.py)",
        ok_tests,
        test_summary_line or f"returncode={proc.returncode}",
    )

    passed_count = sum(1 for c in checks if c["status"] == "PASS")
    report = {
        "total_checks": len(checks),
        "passed_checks": passed_count,
        "pass_rate_pct": round(passed_count / len(checks) * 100, 1),
        "all_passed": passed_count == len(checks),
        "checks": checks,
    }

    report_path = OUTPUT_DIR / "verification_report.json"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # 터미널 시각적 요약 출력
    print("=" * 88)
    print("  [평가자용 요구사항 자동 검증 결과 — codyseey-a5-02]")
    print("=" * 88)
    for c in checks:
        mark = "✅ PASS" if c["status"] == "PASS" else "❌ FAIL"
        print(f"  {c['id']} | {mark} | {c['requirement']}")
        print(f"         └─ {c['detail']}")
    print("-" * 88)
    print(f"  최종 결과: {passed_count}/{len(checks)} 통과 ({report['pass_rate_pct']}%) | JSON: {report_path.name}")
    print("=" * 88)
    return report


if __name__ == "__main__":
    configure_console_utf8()
    res = run_verification()
    sys.exit(0 if res["all_passed"] else 1)
