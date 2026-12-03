# 🎙️ Google NotebookLM 학습 & 딥다이브 팟캐스트 가이드 (`study/NOTEBOOKLM_GUIDE.md`)

> ## ✅ [최상단 필수 체크리스트] NotebookLM 업로드 권장 소스 파일 목록
> Google NotebookLM 새 노트북을 만들고 아래 **5개 파일**을 그대로 업로드하세요. (`.py` 파일은 NotebookLM이 직접 지원하지 않으므로 통합 텍스트 파일인 `NOTEBOOKLM_FULL_SOURCE.txt`를 업로드합니다.)
>
> - [ ] `study/NOTEBOOKLM_FULL_SOURCE.txt` — 순수 프로덕션 소스 코드 전체 통합본 (2단 주석 포함, 테스트/가이드 제외)
> - [ ] `README.md` — 최종 비즈니스 인사이트 리포트 (페르소나 5종, Global/Local SHAP, 실행 제언)
> - [ ] `study/스터디.md` — 원본 과제 전문, 요구사항 1:1 감사표, 아키텍처 다이어그램 주니어 해설
> - [ ] `study/REPORT.md` — 엔지니어링 의사결정, 엣지 케이스 해결, 알고리즘 3종 비교 리포트
> - [ ] `study/3개월차_주니어_완전정복_가이드.md` — 전문용어 선(先)정의 · 차트 선(先)해독 · 초보자 Q&A 완전해설서

---

## 1. 팟캐스트 기획 배경 (호스트 2인 구성)

- **호스트 A (시니어 ML/XAI 아키텍트)**: 금융권 신용리스크 모델링과 설명 가능한 AI(SHAP) 실무 경험이 풍부한 멘토. 왜 블랙박스 모델을 그대로 쓰면 금융 규제에 걸리는지, `StandardScaler`와 `TreeExplainer`가 왜 필수인지 명쾌하게 짚어줍니다.
- **호스트 B (3개월 차 주니어 개발자)**: K-Means, PCA, SHAP을 처음 프로젝트에 적용하며 "PCA 축이 원본 컬럼과 왜 다르지?", "K=2가 실루엣 1등인데 왜 K=5를 골랐지?", "SHAP 음수가 왜 승인 사유지?" 같은 현실적인 질문을 던집니다.

---

## 2. 핵심 기술적 결정 3가지 & 일상 비유 모음

1. **타겟 누수 차단 & `StandardScaler` 필수 적용**
   - *비유*: "연 소득(1,500~12,000만원)과 부채비율(0.0~1.0)을 그대로 섞어 거리를 재면, 키를 밀리미터(mm)로 재고 몸무게를 톤(ton)으로 재서 비교하는 것과 같습니다."
2. **`K=2` 대신 `K=5`를 최적 군집 수로 선정한 비즈니스 판단**
   - *비유*: "수학 점수(Silhouette) 0.006점 차이 때문에 모든 손님을 '위험 vs 안 위험' 두 칸에만 넣으면 영업팀이 할 일이 없습니다. `K=5`로 나누니 고위험 연체 집중군(연체율 39%)부터 저부채 우량 소비군(연체율 3%)까지 5가지 선명한 페르소나가 살아났습니다."
3. **`KernelExplainer` 대신 `TreeExplainer` & Global vs Local 분리**
   - *비유*: "Global SHAP은 '은행 전체 리스크 지도(숲)'를 보여주고, Local SHAP Waterfall은 '홍길동 고객 1명의 거절 영수증(나무)'을 `기준점 0.50 + 각 변수 기여도 = 0.89`로 정확히 쪼개 보여줍니다."

---

## 3. 3개월 차 주니어가 반드시 깨달아야 할 청취 포인트 3가지

1. **PCA의 `PC1`, `PC2`는 원본 컬럼이 아니라 6개 변수가 섞인 '합성 축'**이며, 누적 분산 `34.6%`가 낮은 이유(6개 독립 분포 변수)를 해석할 수 있어야 합니다.
2. **SHAP의 가법성(`Base Value + Σ SHAP = 최종 예측값`)** 덕분에 고객 `#9679`의 거절 확률 `89.3%`가 연 소득(`+0.2411`)과 최근 6개월 연체 2회(`+0.2330`) 때문임을 수학적으로 투명하게 설명할 수 있습니다.
3. **군집 페르소나 + Local SHAP의 연결**: 같은 고부채 군집(`C2`)이라도 무연체 이력(`-0.2680`)이 있으면 승인될 수 있고, 고위험 연체 군집(`C0`)은 연체 1~2회만으로 위험이 폭발하므로 '최초 1회 연체 예방'이 핵심 레버리지입니다.

---

## 4. NotebookLM Customize Audio Overview 복사용 프롬프트

### 🇰🇷 한국어 전용 프롬프트
```text
두 명의 호스트(시니어 ML 아키텍트와 3개월 차 주니어 개발자)가 codyseey-a5-02 프로젝트의 금융 고객 군집화(K-Means, PCA)와 설명 가능한 AI(SHAP) 파이프라인을 알기 쉽게 대화 형식으로 해설해 주세요.
1) 왜 군집화할 때 타겟 변수(credit_score, is_overdue)를 빼고 StandardScaler를 꼭 써야 하는지,
2) Silhouette 1등인 K=2 대신 비즈니스 해석력을 고려해 K=5(5개 페르소나)를 선택한 이유와 PCA 누적 분산 34.6%의 의미,
3) Global SHAP(상위 3변수: 연 소득, 6개월 연체 횟수, 부채 비율)과 Local SHAP(승인 고객 #3310 vs 거절 고객 #9679 Waterfall)의 차이,
4) K-Means vs Hierarchical vs DBSCAN 비교 결과와 Streamlit 대시보드 활용법을 일상 비유와 실제 숫자를 섞어 흥미롭게 설명해 주세요.
```

### 🇺🇸 English Prompt
```text
Create an engaging two-host deep-dive podcast between a Senior ML/XAI Architect and a 3-month Junior Developer walking through the codyseey-a5-02 financial customer clustering and SHAP explainability pipeline.
Cover: (1) preventing target leakage and why StandardScaler is mandatory before K-Means, (2) why K=5 (5 distinct personas ranging from 3% to 39% overdue rate) was chosen over K=2 despite a tiny 0.006 Silhouette gap and how to interpret PCA's 34.6% explained variance without confusing PCs with raw features, (3) Global SHAP top-3 drivers (annual_income, overdue_count_6m, debt_ratio) vs Local SHAP Waterfall explanations for Approved (#3310, 0.0%) and Rejected (#9679, 89.3%) cases, and (4) the bonus comparison of K-Means vs Hierarchical vs DBSCAN plus the Streamlit dashboard. Use concrete numbers and intuitive everyday analogies.
```
