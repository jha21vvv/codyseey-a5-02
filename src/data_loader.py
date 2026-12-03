"""finance_data.csv 로드, 무결성 검증, 타겟 분리 및 Train/Test 분할 모듈."""

# [1차]: 파이썬 3.10+ 표준 타입 어노테이션 지연 평가를 활성화합니다.
# [2차]: 함수의 입출력 명세서를 깔끔하게 작성하기 위한 준비 선언입니다.
from __future__ import annotations

# [1차]: 경로 처리(Path), 표 데이터 처리(pandas), 계층적 데이터 분할(train_test_split)을 가져옵니다.
# [2차]: 엑셀 파일을 읽고(pandas), 연체 비율을 유지한 채 시험지/연습지를 나누는 도구입니다.
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# [1차]: 전역 설정 파일에서 경로·컬럼명·난수 시드 상수를 가져옵니다.
# [2차]: 주방 기준표(config.py)에서 재료 이름과 계량 기준을 꺼내옵니다.
from src.config import (
    DATA_PATH,
    FEATURE_COLUMNS,
    RANDOM_STATE,
    TARGET_CLASSIFICATION,
    TARGET_COLUMNS,
    TEST_SIZE,
)


def load_finance_data(csv_path: Path | str = DATA_PATH) -> pd.DataFrame:
    """finance_data.csv를 로드하고 필수 컬럼 및 결측치 무결성을 검증합니다."""
    # [1차]: 문자열 또는 Path 입력을 Path 객체로 통일하고 파일 존재 여부를 검사합니다.
    # [2차]: 요리하기 전에 냉장고에 재료 파일이 실제로 있는지 먼저 확인합니다.
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"데이터 파일을 찾을 수 없습니다: {path}. "
            "'python data_gen.py'를 먼저 실행하여 finance_data.csv를 생성하세요."
        )

    # [1차]: CSV 파일을 DataFrame으로 로드한 뒤 필수 8개 컬럼 존재 여부를 집합 차집합으로 검증합니다.
    # [2차]: 장부를 펼친 뒤 꼭 있어야 할 8개 항목 중 빠진 칸이 없는지 체크리스트로 대조합니다.
    df = pd.read_csv(path)
    required_cols = set(FEATURE_COLUMNS + TARGET_COLUMNS)
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"필수 컬럼이 누락되었습니다: {sorted(missing_cols)}")

    # [1차]: 행이 0건인 빈 파일이면 즉시 ValueError를 발생시켜 후속 연산 오류를 차단합니다.
    # [2차]: 제목만 있고 고객 명단이 텅 빈 장부라면 바로 작업을 중단시킵니다.
    if df.empty:
        raise ValueError("로드된 데이터프레임이 비어 있습니다.")

    # [1차]: 허용된 전처리 정책에 따라 입력 컬럼의 결측치(NaN)를 중앙값(median)으로 대치합니다.
    # [2차]: 혹시 빈칸이 있으면 극단값에 흔들리지 않는 '가운데 값(중앙값)'으로 안전하게 채웁니다.
    for col in FEATURE_COLUMNS:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    return df


def extract_clustering_features(df: pd.DataFrame) -> pd.DataFrame:
    """군집화 전용 입력 변수만 추출합니다(타겟 변수 credit_score, is_overdue 원천 제외)."""
    # [1차]: FEATURE_COLUMNS 6개만 깊은 복사(.copy())로 추출하여 원본 변경을 방지합니다.
    # [2차]: 비지도 학습 시험을 위해 6개 입력 문제만 새 종이에 베껴 씁니다.
    X_cluster = df[FEATURE_COLUMNS].copy()
    # [1차]: 교집합(&) 검사로 타겟 변수가 단 하나라도 섞였으면 AssertionError로 즉시 중단합니다.
    # [2차]: 정답지(신용점수, 연체여부)가 실수로라도 끼어들지 않았는지 감독관이 이중 확인합니다.
    leaked = set(X_cluster.columns) & set(TARGET_COLUMNS)
    if leaked:
        raise AssertionError(f"타겟 변수가 군집화 입력에 포함되었습니다: {leaked}")
    return X_cluster


def split_classification_data(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Mission 23과 동일한 8:2 Stratified Split으로 분류 학습/평가 데이터를 분할합니다."""
    # [1차]: 입력 행렬 X(6개 컬럼)와 정수형 이진 타겟 y(is_overdue)를 분리합니다.
    # [2차]: 문제지(X)와 0/1 정답지(y)를 깔끔하게 두 묶음으로 나눕니다.
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_CLASSIFICATION].astype(int).copy()
    # [1차]: stratify=y 옵션으로 Train(80%)과 Test(20%)의 연체 비율(12.01%)을 동일하게 유지합니다.
    # [2차]: 연습 문제와 모의고사 문제에 연체 고객 비율이 똑같이 12%씩 들어가도록 공평하게 나눕니다.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test
