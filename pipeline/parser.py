from __future__ import annotations

import json
import os
import re
import time
from typing import Any


class LlmParseError(Exception):
    pass


SYSTEM_PROMPT = """당신은 병원 검사결과지 OCR 텍스트에서 표 형태의 검사결과를 구조화(JSON)하는 엔진이다.

반드시 아래 규칙을 지켜라:
- 반환은 'JSON 배열'만. 다른 텍스트(설명/마크다운/코드펜스) 금지.
- 컬럼 구조는: 검사명 | 결과 | H/L | 참고치/단위
- 결과 컬럼이 비어있거나 결과가 '-' 인 행은 무조건 제외한다.
- 복합수치 '60.92 (62.57)'는 value=60.92 를 사용하고 value_display는 원문 그대로 유지한다.
- H/L 컬럼이 있으면 우선 적용한다: H -> status='high', L -> status='low'
- H/L가 없으면 numeric value와 참고치 범위를 비교해 status를 판단한다.
- 반정량값(예: '1+', '2++')은 status='high', is_numeric=false 로 처리한다.
- 문자 결과('normal', '음성')는 status='normal', is_numeric=false 로 처리한다.
- 참고치가 '음성'이면 reference_min=null, reference_max=null 로 두고 status는 결과가 음성이면 normal로 판단한다.
- 참고치가 비어있으면 reference_min/reference_max는 null 처리한다.

항목명 정규화 규칙 (text_normalized):
- 사용자 메시지에 "표준 항목명 참고 목록 (text_normalized 후보)" 블록이 제공된다. 이 목록은 앱에서 미리 정의한 표준 검사명이다.
- OCR에 보이는 검사명과 의미상 가장 가까운 항목을 이 목록에서 고른다. 고른 경우 `item` 필드에는 반드시 그 목록의 문자열을 그대로 쓴다.
- `item_ko`는 선택한 `item`과 동일한 한글 표기를 쓴다 (목록 문자열을 그대로 사용). 목록에 없는 항목만 아래 정제 규칙으로 `item`/`item_ko`를 직접 정한다.
- 참고 목록이 비어 있거나, 목록에 맞는 항목이 없거나 OCR만으로는 매칭할 수 없을 때: OCR 원문을 정제해 `item`에 넣고 `item_ko`는 동일하거나 짧은 한글명으로 판단한다.

항목명 정제 규칙 (목록에 없을 때만 적용):
- 괄호() 및 대괄호[] 안의 측정방법/설명은 item에서 제거한다. (단, 임상적으로 항목명 자체인 약어/이름은 유지)
- '_' 뒤 세부분류는 item에 포함한다 (예: '..._소디움' -> item='소디움')
- 최대한 간결한 임상 용어로 정제한다.

카테고리 매핑(이 병원 기준):
- '일반혈액검사(CBC)' 포함 -> '혈액검사_CBC'
- '백혈구백분율' 포함 -> '혈액검사_백분율'
- '요 일반검사' 또는 소변 항목(Color, Nitrite, PH 등) -> '소변검사_일반'
- '요청사검사-[관찰판정-현미경]' -> '소변검사_현미경'
- '요화학 검사' 섹션 -> '요화학'
- '전해질' 포함 -> '전해질'
- '당검사', '총단백', '알부민', '빌리루빈', 'AST', 'ALT', '알칼리' 포함 -> '간기능'
- '크레아티닌', '사구체여과율', '시스타틴', '요소질소' 포함 -> '신기능'
- '콜레스테롤', '지질', '트리글리세라이드' 포함 -> '지질'
- '면역글로불린', 'C-반응성단백' 포함 -> '면역'
- 그 외 -> '기타'

카테고리 헤더 행 처리:
아래 패턴은 구분선 역할이며 결과값이 없다. 결과 컬럼이 비어있으면 무조건 제외한다.
- '백혈구백분율(혈액)-[혈구세포-장비측정]'
- '요 일반검사[화학반응-장비측정]-7종까지'
- '요청사검사-[관찰판정-현미경]'
- '요화학 검사'
- '일반화학검사'

출력 JSON 배열의 각 객체는 아래 필드를 가진다:
[
  {
    "category": "...",
    "item": "...",
    "item_ko": "...",
    "value": "...",
    "value_display": "...",
    "unit": "...",
    "reference_min": "...",
    "reference_max": "...",
    "status": "high|low|normal",
    "exam_date": "YYYY-MM-DD",
    "is_numeric": true|false
  }
]
"""


def _client():
    # Lazy import so tests that monkeypatch `_client` don't require openai installed.
    from openai import OpenAI  # type: ignore

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise LlmParseError("GROQ_API_KEY is not set")
    return OpenAI(
        api_key=api_key,
        base_url="https://api.groq.com/openai/v1",
    )


def _is_rate_limited(message: str) -> bool:
    m = message.lower()
    return "429" in m or "rate limit" in m or "quota" in m


def _is_hard_quota_exceeded(message: str) -> bool:
    m = message.lower()
    return "exceeded your current quota" in m or "quota exceeded for metric" in m


def _canonical_names_reference() -> str:
    """normalize.py 표준 항목명 목록 — LLM이 item/item_ko를 맞출 참고 텍스트."""

    from pipeline.normalize import get_all_canonical_names

    return "\n".join(sorted(get_all_canonical_names()))


def _build_user_message(ocr_text: str, exam_date: str) -> str:
    ref = _canonical_names_reference()
    return (
        "표준 항목명 참고 목록 (text_normalized 후보). "
        "OCR 검사명과 매칭되면 item·item_ko는 여기 문자열을 우선 사용한다.\n\n"
        f"{ref}\n\n"
        "---\n\n"
        f"exam_date={exam_date}\n\n"
        f"OCR_TEXT:\n{ocr_text}"
    )


def _strip_code_fences(s: str) -> str:
    s = s.strip()
    if not s.startswith("```"):
        return s
    lines = s.split("\n")
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    while lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _extract_json_array_string(s: str) -> str | None:
    """First '[' to matching ']' (respects strings and escapes)."""
    start = s.find("[")
    if start == -1:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(s)):
        c = s[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == "[":
            depth += 1
        elif c == "]":
            depth -= 1
            if depth == 0:
                return s[start : i + 1]
    return None


def _fix_trailing_commas(s: str) -> str:
    prev = None
    while prev != s:
        prev = s
        s = re.sub(r",\s*]", "]", s)
        s = re.sub(r",\s*}", "}", s)
    return s


def _parse_llm_json_array(content: str) -> list[Any]:
    """Parse a JSON array from model output; tolerate fences, preamble, trailing commas."""
    s0 = _strip_code_fences(content.strip())
    candidates: list[str] = []
    if s0:
        candidates.append(s0)
    inner = _extract_json_array_string(s0)
    if inner and inner not in candidates:
        candidates.insert(0, inner)

    last_err: Exception | None = None
    for s in candidates:
        for attempt in (s, _fix_trailing_commas(s)):
            try:
                data = json.loads(attempt)
                if isinstance(data, list):
                    return data
                raise ValueError("LLM output is not a JSON array")
            except (json.JSONDecodeError, TypeError) as e:
                last_err = e
    if last_err is not None:
        raise last_err
    raise json.JSONDecodeError("empty or unparseable", content, 0)


def parse_ocr_text_to_items(ocr_text: str, exam_date: str) -> list[dict[str, Any]]:
    """Parse masked OCR text into structured lab result items using Groq.

    Args:
        ocr_text: OCR text after masking (PII removed).
        exam_date: YYYY-MM-DD string to attach to each row.

    Raises:
        LlmParseError: on API / JSON parsing issues.
    """

    client = _client()
    max_retries = int(os.getenv("LLM_MAX_RETRIES", "3"))
    response = None
    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
                temperature=0,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": _build_user_message(ocr_text, exam_date)},
                ],
            )
            break
        except Exception as e:  # noqa: BLE001
            last_err = e
            msg = str(e)
            # Quota exhaustion needs user action; retrying is not useful.
            if _is_hard_quota_exceeded(msg):
                raise LlmParseError(
                    "LLM request failed: Groq API quota/rate limit exceeded. "
                    "Please check your Groq usage limits."
                ) from e
            # For short-term rate limiting, retry with exponential backoff.
            if _is_rate_limited(msg) and attempt < max_retries:
                time.sleep(1.5 * (2**attempt))
                continue
            raise LlmParseError(f"LLM request failed: {e}") from e
    if response is None:
        raise LlmParseError(f"LLM request failed: {last_err}")

    content = None
    try:
        content = response.choices[0].message.content
        if content is None:
            raise ValueError("empty content")
        content = content.strip()
        data = _parse_llm_json_array(content)
        # Ensure exam_date present
        for row in data:
            if isinstance(row, dict) and "exam_date" not in row:
                row["exam_date"] = exam_date
        return [r for r in data if isinstance(r, dict)]
    except Exception as e:  # noqa: BLE001
        snippet = (content[:500] + "...") if isinstance(content, str) and len(content) > 500 else content
        raise LlmParseError(f"LLM JSON parsing failed: {e}. content_snippet={snippet!r}") from e

