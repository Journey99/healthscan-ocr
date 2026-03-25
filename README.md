# healthscan-ocr

혈액·소변·요화학·면역 검사 결과지 사진(여러 장)을 업로드하면 **PaddleOCR(한국어)** + **Gemini 2.0 Flash 파싱**으로 항목/수치를 추출하고, 날짜별·항목별 표 및 추이 그래프를 보여주는 **Streamlit 웹앱**입니다.

## 실행 (Docker Compose)

1) `.env` 생성

2) `.env`에 `GEMINI_API_KEY` 입력

3) 실행

```bash
docker-compose up --build
```

접속: `http://localhost:8501`

## 실행 (로컬)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export GEMINI_API_KEY=... # 또는 .env 사용
streamlit run app/streamlit_app.py
```

## 테스트

```bash
pytest -q
```

## 데이터/DB

- `./data` 및 `./db`는 docker-compose로 컨테이너에 볼륨 마운트됩니다.
- SQLite 파일: `db/healthscan.db`
