# healthscan-ocr

> 개인 병원 혈액·소변 검사 결과지를 OCR로 자동 추출해 날짜별·항목별로 관리하는 개인용 웹앱


---

## 만든 이유

정기적으로 다니는 개인 병원에서 혈액·소변 검사를 받을 때마다 종이 결과지를 받는데, 날짜별로 수치를 비교하거나 사진을 찾아보는 게 불편했다.

특히 이 병원의 결과지는 항목명이 `일반혈액검사(CBC)-[혈구세포-장비측정]_백혈구수` 처럼 길고 복잡한 형식이라 일반적인 OCR 도구로는 제대로 파싱이 되지 않았다. 직접 파이프라인을 만들어서 검사 결과를 날짜별로 누적 관리하고, 수치 추이를 한눈에 보고 싶어서 시작한 프로젝트다.

---

## 주요 기능

- 검사 결과지 사진 여러 장을 한 번에 업로드
- PaddleOCR로 한국어 텍스트 자동 추출
- LLM(Groq)으로 항목명·수치·단위·정상범위 구조화
- 날짜별·항목별 pivot 테이블 정리 (정상/이상 수치 색상 구분)
- 숫자 수치 항목에 한해 날짜별 추이 그래프 시각화 (정상범위 음영 표시)
- 개인정보(이름·주민번호) 자동 마스킹 후 LLM 전달
- SQLite에 날짜별 누적 저장

---

## 기술 스택

| 역할 | 기술 | 선택 이유 |
|---|---|---|
| OCR | PaddleOCR | 한국어 특화, 표/레이아웃 인식, 경량 |
| 이미지 전처리 | OpenCV, Pillow | 기울기 보정·노이즈 제거·대비 향상 |
| LLM 파싱 | Groq API (기본: llama-3.3-70b-versatile) | JSON 구조화 정확도 우선 |
| 항목명 정규화 | difflib (퍼지 매칭) | 병원 특화 항목명 변형 대응 |
| 웹 UI | Streamlit | 빠른 프로토타이핑, 차트 내장 |
| 시각화 | Plotly | 인터랙티브 추이 그래프 |
| DB | SQLite + SQLAlchemy | 로컬 환경, 별도 설치 불필요 |
| 컨테이너 | Docker + Docker Compose | 환경 독립적 실행 |

---

## 파이프라인 구조

```
사진 업로드 (Streamlit)
        ↓
전처리 (OpenCV)
  - 기울기 보정
  - CLAHE 대비 향상
  - 노이즈 제거
  - 저해상도 이미지 업스케일 (소수점 인식률 향상)
        ↓
OCR (PaddleOCR, 한국어)
  - 한국어 텍스트 라인 추출
  - 소수점 인식 보정용 detection 파라미터 튜닝
        ↓
개인정보 마스킹
  - 이름·주민번호·생년월일 정규식 자동 제거
        ↓
항목명 정규화 (normalize.py)
  - OCR 오인식 교정 (k9→kg, 포스타파제→포스파타제 등)
  - 병원 특화 항목 사전 매핑
  - 퍼지 매칭 폴백 (유사도 80% 이상)
        ↓
LLM 구조화 파싱 (Groq)
  - 항목명·수치·단위·정상범위·status 추출
  - 비수치 항목 (음성/1+/2++) 별도 처리
  - 표준 항목명 참고 목록(text_normalized 후보) 기반 item/item_ko 정렬
  - JSON only 응답
        ↓
SQLite 저장 (upsert)
        ↓
테이블 + 추이 그래프 렌더링
```

---

## 폴더 구조

```
healthscan-ocr/
├── app/
│   └── streamlit_app.py        # 웹 UI 메인
├── pipeline/
│   ├── __init__.py
│   ├── preprocess.py           # OpenCV 전처리
│   ├── ocr.py                  # PaddleOCR 텍스트 추출
│   ├── parser.py               # Groq LLM 구조화 파싱
│   ├── masking.py              # 개인정보 마스킹
│   └── normalize.py            # 항목명 정규화 + 표준 사전
├── db/
│   └── database.py             # SQLite CRUD (SQLAlchemy ORM)
├── data/
│   ├── samples/                # 샘플 이미지 (마스킹 완료본)
│   └── results/                # 추출 결과 JSON
├── tests/
│   ├── test_preprocess.py
│   ├── test_ocr.py
│   └── test_parser.py
├── .gitignore
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## 실행 (Docker Compose)

```bash
# 1. 환경변수 설정
cp .env.example .env
# .env에 GROQ_API_KEY 입력

# 2. 실행
docker compose up --build
```

접속: `http://localhost:8501`

## 실행 (로컬)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

export GROQ_API_KEY=...   # 또는 .env 사용
streamlit run app/streamlit_app.py
```

## 테스트

```bash
pytest -q
```

---

## 데이터 / DB

- `./data` 및 `./db`는 Docker Compose로 컨테이너에 볼륨 마운트
- SQLite 파일: `db/healthscan.db`
- 같은 날짜·같은 항목이 중복 업로드되면 upsert (덮어쓰기)

---

## 개선점 및 한계

### 1. 소수점 인식 오류

OCR이 소수점(`.`)을 누락하거나 다른 문자로 오인식하는 경우가 발생한다.

```
실제값  →  OCR 결과
0.948   →  0948       # . 누락
20.89   →  20,89      # . 을 , 로 오인식
1.005   →  1·005      # . 을 · 로 오인식
```

현재 적용 중인 완화 방법:
- 저해상도 입력에서 업스케일 + 대비 향상으로 소수점 가시성 개선
- OCR detection 파라미터를 소수점/작은 문자에 맞춰 튜닝
- OCR 텍스트 결합 단계에서 `12,34` 형태를 `12.34`로 교정
- LLM 구조화 규칙 + 항목명 정규화로 잘못 인식된 결과의 후처리 안정화

근본적 해결을 위해서는 소수점에 특화된 OCR 파인튜닝이 필요하다.

### 2. OCR 전반적 성능

이 병원 결과지 특유의 긴 항목명(`일반혈액검사(CBC)-[혈구세포-장비측정]_백혈구수` 등)과 한영 혼재, 괄호·대괄호 중첩 구조로 인해 OCR 인식 오류가 일반 문서보다 빈번하다.

현재 적용 중인 완화 방법:
- 항목명 정규화 사전 + 퍼지 매칭
- 퍼지 매칭으로 1~2글자 오인식 흡수
- OCR 오인식 패턴 교정 테이블 (k9→kg, 포스타파제→포스파타제 등)
- LLM 프롬프트에 표준 항목명 참고 목록을 함께 제공해 item/item_ko 일관성 강화

병원 결과지 양식이 바뀌거나 다른 병원 결과지를 사용하면 정규화 사전과 섹션 매핑 추가가 필요하다.

---

## 주의사항

- 개인용 프로젝트로 제작되었으며 의료적 진단·판단에 사용할 수 없다
- 검사 결과 해석은 반드시 의료 전문가에게 문의할 것
- 실제 검사 결과지 이미지는 `.gitignore`로 저장소에 포함되지 않음

---
