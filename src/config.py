"""프로젝트 전역 설정, 경로, 상수 및 Matplotlib 한글 폰트 유틸리티."""

# [1차]: 파이썬 3.10+ 타입 힌트(list[str], Path | str 등)의 지연 평가를 활성화합니다.
# [2차]: 설계도(타입 힌트)를 나중에 해석하도록 미리 약속해 두는 문법 스위치입니다.
from __future__ import annotations

# [1차]: OS 독립적 경로 객체(Path)와 시스템 표준 입출력(sys)을 가져옵니다.
# [2차]: 윈도우와 맥 어디서든 폴더 주소를 틀리지 않게 다루는 만능 주소록과 콘솔 도구입니다.
from pathlib import Path
import sys
# [1차]: 시각화 라이브러리 Matplotlib과 폰트 탐색기(font_manager)를 가져옵니다.
# [2차]: 차트를 그릴 도화지(plt)와 PC에 깔린 한글 글꼴을 찾아줄 돋보기(font_manager)입니다.
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager

# [1차]: GUI 창을 띄우지 않고 메모리에서 PNG 이미지로만 렌더링하는 'Agg' 백엔드를 강제합니다.
# [2차]: 모니터 화면을 팝업으로 띄우지 않고 조용히 사진 파일로만 저장하는 무음 촬영 모드입니다.
matplotlib.use("Agg")

# [1차]: 현재 파일(__file__)의 두 단계 상위 폴더를 프로젝트 루트(BASE_DIR)로 계산합니다.
# [2차]: src/config.py에서 두 계단 위로 올라가 프로젝트 본관 주소를 자동으로 찾아냅니다.
BASE_DIR: Path = Path(__file__).resolve().parent.parent
# [1차]: 입력 CSV 및 산출물 저장 폴더 경로를 상수로 정의합니다.
# [2차]: 재료 창고(finance_data.csv), 결과 전시실(outputs), 도면실(diagrams), 서재(study) 주소표입니다.
DATA_PATH: Path = BASE_DIR / "finance_data.csv"
OUTPUT_DIR: Path = BASE_DIR / "outputs"
DIAGRAM_DIR: Path = BASE_DIR / "diagrams"
STUDY_DIR: Path = BASE_DIR / "study"

# [1차]: 모델 학습 및 군집화에 사용할 6개의 순수 입력 변수(Feature) 목록을 정의합니다.
# [2차]: 고객을 평가할 6가지 시험 과목 목록입니다(정답지 2개는 철저히 제외).
FEATURE_COLUMNS: list[str] = [
    "age",
    "annual_income",
    "spending_score",
    "debt_ratio",
    "credit_card_count",
    "overdue_count_6m",
]
# [1차]: 회귀 타겟(credit_score)과 분류 타겟(is_overdue) 컬럼명을 상수로 분리합니다.
# [2차]: 군집화할 때 절대 컨닝하면 안 되는 '봉인된 정답지' 이름표입니다.
TARGET_REGRESSION: str = "credit_score"
TARGET_CLASSIFICATION: str = "is_overdue"
TARGET_COLUMNS: list[str] = [TARGET_REGRESSION, TARGET_CLASSIFICATION]

# [1차]: 영문 컬럼명을 리포트/차트용 한글 라벨로 매핑하는 딕셔너리입니다.
# [2차]: 영어 변수명을 비기술자(영업팀)도 바로 읽을 수 있게 번역해 주는 단어장입니다.
FEATURE_LABELS_KO: dict[str, str] = {
    "age": "나이(세)",
    "annual_income": "연 소득(만원)",
    "spending_score": "소비 점수(1~99)",
    "debt_ratio": "부채 비율(0~1)",
    "credit_card_count": "신용카드 수(개)",
    "overdue_count_6m": "최근 6개월 연체 횟수",
}

# [1차]: 난수 시드(42)와 테스트 분할 비율(20%)을 Mission 23과 동일하게 고정합니다.
# [2차]: 누가 언제 실행해도 똑같은 주사위 눈금이 나오도록 고정한 재현성 열쇠입니다.
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.2

# [1차]: K-Means 최적 군집 수 탐색 범위(2~8)와 Silhouette 계산용 샘플 크기(3,000)입니다.
# [2차]: 모둠을 2개부터 8개까지 나눠보되, 거리 계산이 너무 오래 걸리지 않게 3,000명 표본으로 채점합니다.
K_RANGE: list[int] = list(range(2, 9))
SILHOUETTE_SAMPLE_SIZE: int = 3000

# [1차]: Mission 23 GridSearchCV에서 도출된 최적 RandomForest 하이퍼파라미터 딕셔너리입니다.
# [2차]: 지난 미션에서 36가지 레시피 중 1등을 차지한 황금 Random Forest 설정값을 그대로 가져옵니다.
MISSION23_RF_PARAMS: dict[str, object] = {
    "n_estimators": 100,
    "max_depth": None,
    "min_samples_split": 10,
    "min_samples_leaf": 3,
    "class_weight": "balanced",
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}

# [1차]: SHAP 연산 속도 최적화를 위한 샘플링 크기(1,000건)와 거절 판정 임계값(0.5)입니다.
# [2차]: 1만 명 전부 계산하면 느리므로 대표 1,000명을 뽑고, 연체 확률 50% 이상이면 '거절'로 판정합니다.
SHAP_SAMPLE_SIZE: int = 1000
REJECT_PROB_THRESHOLD: float = 0.5


def configure_console_utf8() -> None:
    """Windows 콘솔 환경에서 한글 깨짐을 방지하기 위해 UTF-8 출력을 설정합니다."""
    # [1차]: sys.stdout에 reconfigure 메서드가 있으면 출력 인코딩을 UTF-8로 전환합니다.
    # [2차]: 윈도우 터미널에서 한글이 외계어로 깨지지 않도록 통역기를 UTF-8로 맞춥니다.
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass


def configure_matplotlib_korean() -> str:
    """시스템에서 사용 가능한 한글 폰트를 찾아 Matplotlib에 설정합니다."""
    # [1차]: Windows/macOS/Linux 대표 한글 폰트를 우선순위대로 나열합니다.
    # [2차]: PC에 설치된 한글 글꼴 후보 명단입니다(맑은 고딕 → 나눔고딕 → 애플고딕 순).
    candidate_fonts = [
        "Malgun Gothic",
        "NanumGothic",
        "AppleGothic",
        "Noto Sans CJK KR",
        "DejaVu Sans",
    ]
    # [1차]: font_manager가 인식한 시스템 폰트 이름들을 집합(set)으로 추출해 O(1) 조회합니다.
    # [2차]: 컴퓨터 서랍에 실제로 들어있는 글꼴 이름들을 한꺼번에 목록으로 뽑아둡니다.
    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen = "DejaVu Sans"
    for font_name in candidate_fonts:
        if font_name in available:
            chosen = font_name
            break

    # [1차]: 선택된 폰트 적용 및 음수 부호(-) 깨짐 방지를 위해 unicode_minus를 False로 설정합니다.
    # [2차]: 찾은 한글 글꼴을 도화지에 장착하고, 마이너스(-) 기호가 네모(□)로 깨지지 않게 막아줍니다.
    plt.rcParams["font.family"] = chosen
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 140
    return chosen


def ensure_directories() -> None:
    """출력물 저장 디렉터리를 생성합니다."""
    # [1차]: outputs, diagrams, study 폴더가 없으면 상위 경로 포함하여 안전하게 생성합니다.
    # [2차]: 결과물을 담을 서랍 3개가 없으면 미리 만들어 둡니다(이미 있으면 통과).
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    DIAGRAM_DIR.mkdir(parents=True, exist_ok=True)
    STUDY_DIR.mkdir(parents=True, exist_ok=True)
