# 🔬 세부 엔지니어링 리포트 (`study/REPORT.md`)

> 본 문서는 **금융 고객 군집화(Clustering) & XAI(SHAP) 모델 해석 파이프라인(`codyseey-a5-02`)**의 아키텍처 의사결정, 복잡도·성능 분석, 엣지 케이스 해결 내역, 보너스 알고리즘 비교 결과를 기록한 기술 리포트입니다.

---

## 1. 아키텍처 및 알고리즘 선정 근거

### 1.1 비지도 군집화 (StandardScaler + K-Means + PCA)
- **전처리 (`StandardScaler`)**: `annual_income`(1,500~12,000)과 `debt_ratio`(0.0~1.0) 간 10,000배 이상의 스케일 격차가 유클리드 거리 계산을 왜곡하므로, 평균 0·표준편차 1로 표준화했습니다.
- **최적 K 선정 전략 (`K=5`)**:
  - Silhouette Score 1순위 + Elbow Method 완화 구간 + 비즈니스 페르소나 해석 가능성을 종합 평가했습니다.
  - `K=2`가 전체 최고 Silhouette(`0.1374`)이지만, 단순 2분법(정상/위험)은 마케팅·리스크 세분화 전략 수립에 한계가 있습니다. 3~5 구간에서 최고 Silhouette(`0.1314`)이자 `K=2`와의 격차가 `0.006`에 불과한 **`K=5`**를 채택하여 **5개의 명확한 고객 페르소나**를 도출했습니다.
- **차원 축소 (`PCA 2D`)**: 6차원 입력 공간을 주성분 2개(`PC1=17.47%`, `PC2=17.13%`, 누적 `34.60%`)로 투영했습니다. 6개 변수가 독립 분포(정규·균일·포아송)로 생성되어 분산이 균등하게 퍼져 있으므로, 2개 주성분이 이론적 기대치(`2/6 = 33.3%`)에 근접한 `34.60%`를 설명함을 정량 확인했습니다.
- **시간/공간 복잡도**:
  - K-Means: $O(T \cdot K \cdot N \cdot D)$ ($N=10,000, D=6, K=5$ 기준 1초 미만)
  - Silhouette Score: 전체 $O(N^2)$ 연산 병목을 피하기 위해 `sample_size=3,000` 계층적 랜덤 샘플링 적용.

### 1.2 XAI 모델 해석 (RandomForest + `shap.TreeExplainer`)
- **모델 일관성**: Mission 23(`codyssey-a5-01`)의 최적 `RandomForestClassifier`(`n_estimators=100`, `min_samples_split=10`, `min_samples_leaf=3`, `class_weight='balanced'`, `random_state=42`)와 8:2 Stratified Split을 그대로 재현했습니다.
  - 성능: **Test Accuracy `0.9100`, Precision `0.5949`, Recall `0.7833`, F1-Score `0.6763`, ROC-AUC `0.9423`**.
- **`TreeExplainer` 채택 이유**:
  - `KernelExplainer`는 모델 독립적이지만 샘플당 조합 근사 비용이 $O(2^D)$로 매우 느리고 근사 오차가 발생합니다.
  - `TreeExplainer`는 트리 내부 분기 구조를 직접 추적해 **정확한(Exact) Shapley 값**을 다항 시간 $O(T \cdot L \cdot D^2)$에 계산합니다. 테스트셋 중 1,000건 샘플링으로 정확도와 실행 속도를 동시에 확보했습니다.

---

## 2. 발견된 엣지 케이스 및 해결 내역

| # | 발견된 엣지 케이스 / 이슈 | 원인 분석 | 적용된 해결 방안 |
| :-: | :--- | :--- | :--- |
| 1 | **NumPy 2.x vs Anaconda ABI 충돌** | `shap` 최신 버전 설치 시 `numpy 2.4.6`으로 강제 업그레이드되어 `pandas 2.0.3` C-확장(`ValueError: numpy.dtype size changed`) 오류 발생 | `numpy==1.26.4`, `scipy==1.11.1`, `shap==0.46.0` 호환 조합으로 고정하고 `requirements.txt`에 버전 명시 |
| 2 | **`threadpoolctl` OpenBLAS 크래시** | 구버전 `threadpoolctl 2.2.0`이 Windows OpenBLAS 환경에서 `KMeans.fit()` 시 `AttributeError: 'NoneType' object has no attribute 'split'` 발생 | `threadpoolctl==3.8.0` 업그레이드로 K-Means 스레드 풀 제어 정상화 |
| 3 | **SHAP 버전별 반환 차원 차이** | `shap` 버전에 따라 이진 분류 `shap_values(X)`가 `[class0, class1]` 리스트 또는 `(N, F, 2)` 3차원 ndarray로 다르게 반환 | `extract_positive_shap_values()` 헬퍼에서 리스트·3D·2D 모든 형태를 일원화하고 단위 테스트로 양쪽 형태 모두 Mock 검증 |
| 4 | **페르소나 자동 명명 의미 모순 방어** | 초기 순차 조건문에서 `Cluster 2`(부채비율 0.76 최고)가 뒤순위로 밀려 "부채비율이 낮다"로 오분류되는 모순 발견 | 도메인 핵심 지표 우선순위(①최고 연체 → ②최고 부채 → ③최저 부채 → ④최고령 → ⑤청년 고소득) 기반의 배타적 배정 로직으로 전면 개선 |
| 5 | **Matplotlib 한글·이모지 깨짐 방어** | `Malgun Gothic` 폰트에 일부 유니코드 이모지(`➔`, `🔺`, `🔹`)가 없어 Glyph Warning 발생 | `configure_matplotlib_korean()` + `axes.unicode_minus=False` 적용 및 다이어그램 특수기호를 폰트 안전 문자로 교체 (경고 0건) |
| 6 | **문서 구조 및 이미지 상대경로 강제** | 루트에 다수 `.md`가 혼재하거나 `file:///` 절대경로 사용 시 GitHub 렌더링 깨짐 | 루트에는 `README.md`만 유지, 나머지 모든 `.md`는 `study/`에 배치하고 `scripts/verify_requirements.py`에서 자동 감시 |

---

## 3. 보너스 과제 2: 군집화 알고리즘 3종 정량 비교

동일한 표준화 샘플($N=2,000$, `random_state=42`)에서 **K-Means**, **Hierarchical Clustering(Ward)**, **DBSCAN**을 비교했습니다.

![보너스 군집 알고리즘 비교](../outputs/bonus_clustering_comparison.png)

| 알고리즘 | 도출 군집 수 | 노이즈(-1) 비율 | Silhouette Score (↑) | Davies-Bouldin Index (↓) | 종합 평가 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **K-Means (`K=5`)** | **5** | 0.0% | **0.1441** | **1.7723** | 구형·연속 분포 금융 데이터에서 분리도·응집도 모두 최고 |
| Hierarchical (Ward, `K=5`) | 5 | 0.0% | 0.0579 | 2.2811 | 병합 트리 구조로 초기 병합 오차가 누적되어 분리도 저하 |
| DBSCAN (`eps=1.35, min=15`) | 2 | 11.5% | 0.1006 | 3.0398 | 밀도 균일성이 높은 6차원 연속 공간에서 2개 군집+노이즈 11.5%로 세분화 한계 |

- **엔지니어링 결론**: 본 금융 데이터셋처럼 6개 변수가 연속적·균등 분포를 띠고 이상치 밀도 섬이 뚜렷하지 않은 경우, **K-Means**가 가장 안정적이고 비즈니스 페르소나 해석력이 높습니다.

---

## 4. 단위 테스트 및 평가자 자동 검증 결과

- **단위 테스트 (`tests/test_pipeline.py`)**: 12개 테스트 케이스 **100% 통과 (OK)**
  - 파일 누락(`FileNotFoundError`), 컬럼 누락(`ValueError`), 결측치 중앙값 대치, 타겟 누수 차단, 8:2 Stratified Split, 최적 K 선정, K-Means/PCA PNG 생성, SHAP 리스트/3D 배열 호환성, TreeExplainer End-to-End, DBSCAN 전체 노이즈 방어 검증 완료.
- **평가자 원클릭 검증 (`scripts/verify_requirements.py`)**: 7대 요구사항 항목(REQ-01 ~ REQ-07) 자동 점검 및 `outputs/verification_report.json` 생성.
