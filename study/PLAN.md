# 📋 프로젝트 설계 및 실행 계획서 (`study/PLAN.md`)

> **프로젝트명**: 금융 고객 군집화(Clustering) & XAI(SHAP) 모델 해석 통합 파이프라인 (`codyseey-a5-02`)  
> **원본 과제**: Mission 24 — 비지도 학습(K-Means, PCA)과 설명 가능한 AI(SHAP)를 활용한 고객 페르소나 도출 및 대출 승인/거절 판정 근거 설명  
> **실행 순서**: `analysis_clustering` → `analysis_shap` → `clustering_comparison`(보너스) → `README.md` 리포트 정리

---

## 1. 요구사항 분해 (Requirement Breakdown)

### 1.1 핵심 스토리라인
1. **고객 군집화(누구인가?)**: 타겟 변수(`credit_score`, `is_overdue`)를 완전히 제외한 6개 입력 변수만으로 `StandardScaler` 스케일링 → `K-Means` 군집화(Elbow Method + Silhouette Score로 최적 K 선정) → `PCA` 2차원 시각화(Explained Variance Ratio 표시) → 군집별 통계적 특징 및 페르소나 정의.
2. **분류 모델 학습(승인인가, 거절인가?)**: Mission 23(`codyssey-a5-01`)과 동일한 `finance_data.csv`(10,000건, `RANDOM_STATE=42`, 8:2 Stratified Split) 및 최적 Random Forest 설정(`n_estimators=100`, `min_samples_split=10`, `min_samples_leaf=3`, `max_depth=None`, `class_weight='balanced'`)으로 연체(`is_overdue`) 분류 모델 학습.
3. **SHAP 해석(왜 그런 판정인가?)**:
   - **Global Interpretation**: `shap.TreeExplainer`로 전체 변수 중요도와 방향성 시각화 (`SHAP Summary Plot` PNG 저장 필수).
   - **Local Interpretation**: 승인 케이스(`is_overdue=0`, 저위험) 및 거절 케이스(`is_overdue=1` 예측 확률 ≥ 0.5, 고위험) 대표 고객을 선정하고, 군집 페르소나와 연결하여 `Waterfall Plot` PNG(필수) 및 `Force Plot` HTML 저장. 추가적으로 군집별 대표 고객의 Local SHAP 요약 테이블 제공.
   - **Dependence Plot**: Summary Plot 상위 변수 1~2개(`annual_income`, `overdue_count_6m`) + 비즈니스 의미가 큰 변수 1개(`debt_ratio`)에 대한 Dependence Plot PNG 저장 및 각 2문장 이상의 비즈니스 인사이트 도출.
4. **인사이트 리포트 (`README.md`)**:
   - 문제/목표, 군집 요약표, 페르소나 정의(군집별 3줄), Global SHAP 해석(상위 3변수 방향/해석), Local 사례 2건(승인/거절 + 페르소나 연결), Dependence Plot 인사이트, 실행 제언(대상/메시지/액션), 한계/추가 실험, 평가자 검증 러너 가이드 수록.
5. **보너스 과제**:
   - **보너스 1**: Streamlit 인터랙티브 대시보드 (`app.py`) — 고객 정보 입력 시 연체 확률, 소속 군집 페르소나, 실시간 Waterfall SHAP 설명 시각화.
   - **보너스 2**: 군집화 알고리즘 비교 (`src/clustering_comparison.py`) — K-Means vs Hierarchical Clustering(Ward) vs DBSCAN 정량 비교(Silhouette Score, Davies-Bouldin Index, 군집 분포) 및 2D PCA 비교 시각화.

### 1.2 제약 조건 및 정책 준수
- **데이터 정책**: Mission 23의 `finance_data.csv` 그대로 사용. 허용(스케일링, 결측치/이상치 처리), 금지(임의 컬럼 추가, 외부 데이터 병합, 데이터 증강).
- **라이브러리 제약**:
  - 필수: `scikit-learn`, `shap` (버전을 `requirements.txt`에 명시)
  - 허용: `numpy`, `pandas`, `matplotlib`, `seaborn` (+ 보너스용 `streamlit`)
  - 금지: `xgboost`, `lightgbm`, `catboost` 등 외부 모델링 라이브러리 (Scikit-learn 내장 모델만 사용)
- **XAI 제약**: `TreeExplainer` 우선 사용 (`KernelExplainer` 지양). SHAP 연산 속도 최적화를 위해 Test Set(2,000건) 또는 샘플링(1,000~2,000건) 적용.
- **문서 배치 규칙**: 저장소 루트에는 `README.md`만 유지, 그 외 모든 `.md` 파일은 `study/` 폴더에 배치. 모든 이미지 링크는 저장소 기준 상대경로 사용.

---

## 2. 모듈 아키텍처 설계 (SRP 준수)

```text
codyseey-a5-02/
├── README.md                              # 최종 인사이트 리포트 & 평가자 가이드
├── requirements.txt                       # Python 패키지 및 shap/scikit-learn 버전 명시
├── .gitignore                             # *.csv, __pycache__, .pytest_cache 등 제외
├── data_gen.py                            # finance_data.csv 생성 스크립트 (Mission 23 동일)
├── finance_data.csv                       # 입력 데이터셋 (로컬 실행용, .gitignore 등록)
├── main.py                                # 전체 파이프라인 진입점 (clustering → shap → comparison)
├── app.py                                 # [보너스 1] Streamlit 인터랙티브 XAI 대시보드
├── src/
│   ├── __init__.py
│   ├── config.py                          # 경로, 상수, 컬럼명, 하이퍼파라미터, 한글 폰트 설정
│   ├── data_loader.py                     # CSV 로드, 스키마/결측치 검증, 타겟 분리, 8:2 분할
│   ├── analysis_clustering.py             # 스케일링, Elbow/Silhouette 최적 K, K-Means, PCA 2D, 페르소나 프로파일링
│   ├── analysis_shap.py                   # RandomForest 학습, TreeExplainer, Summary/Waterfall/Force/Dependence Plot
│   └── clustering_comparison.py           # [보너스 2] K-Means vs Hierarchical vs DBSCAN 비교 분석
├── scripts/
│   ├── generate_diagrams_matplotlib.py    # 고해상도 아키텍처 & 개념 원리 다이어그램 PNG 생성
│   ├── verify_requirements.py             # 평가자용 원클릭 요구사항 자동 검증 러너
│   └── build_notebooklm_source.py         # 순수 프로덕션 소스코드 단일 텍스트 통합 빌더
├── tests/
│   └── test_pipeline.py                   # 초고속 Mock/합성 데이터 단위 테스트 (외부 의존성 0)
├── outputs/                               # 파이프라인 실행 결과물 (PNG, HTML, JSON)
├── diagrams/                              # Matplotlib 아키텍처·원리 다이어그램 PNG
└── study/                                 # README.md 외 모든 학습·설계·리포트 마크다운 문서
    ├── PLAN.md
    ├── 스터디.md
    ├── REPORT.md
    ├── NOTEBOOKLM_GUIDE.md
    ├── NOTEBOOKLM_FULL_SOURCE.txt
    ├── 핵심_코드_스터디.md
    ├── 3개월차_주니어_완전정복_가이드.md
    ├── 코디세이 a5-02.md
    └── PROJECT_WORKFLOW_PROMPT_TEMPLATE.md
```

---

## 3. 예외 처리 및 엣지 케이스 설계
1. **데이터 파일 누락 방어**: `finance_data.csv`가 없을 경우 명확한 안내 메시지(`FileNotFoundError`)와 함께 `data_gen.py` 실행 가이드를 출력.
2. **타겟 누수(Target Leakage) 원천 차단**: 군집화 입력 행렬 `X_cluster` 생성 시 `FEATURE_COLUMNS` 6개만 명시적으로 선택하고, `credit_score` 및 `is_overdue`가 포함되지 않았음을 Assertion/검증 함수로 보장.
3. **SHAP 다차원 배열 호환성 방어**: `shap` 버전(`0.44+` vs 구버전)에 따라 `TreeExplainer.shap_values(X)`가 `(n_samples, n_features, 2)` 3D ndarray 또는 `[class0_arr, class1_arr]` 리스트를 반환하는 차이를 추상화 헬퍼(`extract_positive_shap_values`)로 일원화.
4. **Windows 한글 폰트 및 UTF-8 콘솔 방어**: `Malgun Gothic` 자동 탐색 및 `axes.unicode_minus = False` 설정으로 한글 깨짐/마이너스 기호 깨짐 방지, `sys.stdout.reconfigure(encoding='utf-8')` 적용.
5. **승인/거절 케이스 선정 안정성**: `predict_proba[:, 1] >= 0.5`인 고위험(거절) 고객과 확률이 낮은 저위험(승인) 고객을 결정론적으로 선정하고, 군집별 대표 고객(중심점 최근접 고객)과 매핑.

---

## 4. 마일스톤
- **Step 1**: `PLAN.md` 수립 및 문서 배치 규칙 반영 (완료)
- **Step 2**: 핵심 모듈(`src/*`, `main.py`, `app.py`) 구현 및 파이프라인 실행
- **Step 3**: 단위 테스트(`tests/test_pipeline.py`) 작성 및 100% 통과 검증
- **Step 4**: 아키텍처·개념 다이어그램 생성(`diagrams/*.png`) 및 `study/스터디.md` 작성
- **Step 5**: 평가자 검증 러너(`scripts/verify_requirements.py`), `study/REPORT.md`, `README.md` 완성
- **Step 6**: 전 라인 2단 주석 적용 및 NotebookLM 소스 번들(`study/NOTEBOOKLM_FULL_SOURCE.txt`, `study/NOTEBOOKLM_GUIDE.md`) 생성
- **Step 7**: `study/핵심_코드_스터디.md` 및 `study/3개월차_주니어_완전정복_가이드.md` 작성 및 최종 감사
