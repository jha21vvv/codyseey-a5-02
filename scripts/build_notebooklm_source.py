"""순수 프로덕션 소스 코드만 하나의 텍스트 파일(study/NOTEBOOKLM_FULL_SOURCE.txt)로 통합하는 빌더 스크립트."""

from __future__ import annotations

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.config import STUDY_DIR, configure_console_utf8

SOURCE_FILES: list[str] = [
    "data_gen.py",
    "src/config.py",
    "src/data_loader.py",
    "src/analysis_clustering.py",
    "src/analysis_shap.py",
    "src/clustering_comparison.py",
    "main.py",
    "app.py",
]


def build_notebooklm_source(output_path: Path | None = None) -> Path:
    """프로덕션 소스 코드 파일들을 헤더와 함께 단일 텍스트 파일로 병합합니다."""
    target = output_path or (STUDY_DIR / "NOTEBOOKLM_FULL_SOURCE.txt")
    target.parent.mkdir(parents=True, exist_ok=True)

    blocks: list[str] = [
        "================================================================================",
        "PROJECT: codyseey-a5-02 (금융 고객 군집화 Clustering & XAI SHAP 분석 파이프라인)",
        "PURPOSE: Google NotebookLM Audio Overview용 순수 프로덕션 소스 코드 통합본",
        "================================================================================\n",
    ]

    included = 0
    for rel_path in SOURCE_FILES:
        file_path = BASE_DIR / rel_path
        if not file_path.exists():
            continue
        code = file_path.read_text(encoding="utf-8")
        blocks.append(
            f"\n{'#' * 80}\n"
            f"# FILE: {rel_path}\n"
            f"{'#' * 80}\n\n"
            f"{code.rstrip()}\n"
        )
        included += 1

    target.write_text("\n".join(blocks), encoding="utf-8")
    print(f"[NotebookLM 소스 통합 완료] {included}개 파일 → {target}")
    return target


if __name__ == "__main__":
    configure_console_utf8()
    build_notebooklm_source()
