from __future__ import annotations

import os

import pytest

import pipeline.parser as parser


class _FakeChoice:
    def __init__(self, content: str):
        self.message = type("msg", (), {"content": content})


class _FakeResp:
    def __init__(self, content: str):
        self.choices = [_FakeChoice(content)]


class _FakeCompletions:
    def __init__(self, content: str):
        self._content = content

    def create(self, **kwargs):  # noqa: ANN003
        return _FakeResp(self._content)


class _FakeChat:
    def __init__(self, content: str):
        self.completions = _FakeCompletions(content)


class _FakeClient:
    def __init__(self, content: str):
        self.chat = _FakeChat(content)


class _FailingCompletions:
    def create(self, **kwargs):  # noqa: ANN003
        raise RuntimeError(
            "Error code: 429 - {'error': {'code': 429, 'message': "
            "'You exceeded your current quota. Quota exceeded for metric.'}}"
        )


class _FailingChat:
    def __init__(self):
        self.completions = _FailingCompletions()


class _FailingClient:
    def __init__(self):
        self.chat = _FailingChat()


def test_parse_ocr_text_to_items_parses_markdown_fenced_json(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "dummy")

    content = """```json
[
  {
    "category": "신기능",
    "item": "Na",
    "item_ko": "나트륨",
    "value": "140",
    "value_display": "140",
    "unit": "mEq/L",
    "reference_min": "135",
    "reference_max": "145",
    "status": "normal",
    "exam_date": "2026-03-19",
    "is_numeric": true
  },
]
```""".strip()

    monkeypatch.setattr(parser, "_client", lambda: _FakeClient(content))
    items = parser.parse_ocr_text_to_items("OCR TEXT", exam_date="2026-03-19")
    assert len(items) == 1
    assert items[0]["item"] == "Na"


def test_parse_ocr_text_to_items_parses_json_array(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "dummy")

    content = """
    [
      {
        "category": "신기능",
        "item": "Creatinine",
        "item_ko": "크레아티닌",
        "value": "0.948",
        "value_display": "0.948",
        "unit": "mg/dL",
        "reference_min": "0.5",
        "reference_max": "0.9",
        "status": "high",
        "exam_date": "2026-03-19",
        "is_numeric": true
      }
    ]
    """.strip()

    monkeypatch.setattr(parser, "_client", lambda: _FakeClient(content))
    items = parser.parse_ocr_text_to_items("OCR TEXT", exam_date="2026-03-19")
    assert isinstance(items, list)
    assert items[0]["item"] == "Creatinine"


def test_parse_ocr_text_to_items_raises_on_non_json(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "dummy")
    monkeypatch.setattr(parser, "_client", lambda: _FakeClient("NOT JSON"))
    with pytest.raises(parser.LlmParseError):
        parser.parse_ocr_text_to_items("OCR TEXT", exam_date="2026-03-19")


def test_parse_ocr_text_to_items_raises_clear_message_on_quota_exceeded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "dummy")
    monkeypatch.setattr(parser, "_client", lambda: _FailingClient())
    with pytest.raises(parser.LlmParseError, match="quota exceeded"):
        parser.parse_ocr_text_to_items("OCR TEXT", exam_date="2026-03-19")

