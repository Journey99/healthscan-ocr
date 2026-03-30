from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np


@dataclass(frozen=True)
class OcrResult:
    texts: list[str]
    raw: Any


_OCR_SINGLETON: PaddleOCR | None = None


def _get_ocr() -> PaddleOCR:
    # Lazy import so that non-OCR unit tests can run without paddleocr installed.
    from paddleocr import PaddleOCR  # type: ignore

    global _OCR_SINGLETON
    if _OCR_SINGLETON is None:
        _OCR_SINGLETON = PaddleOCR(
            lang="korean",
            use_textline_orientation=True,
            # 소수점·쉼 작은 글자: 검출 민감도↑, 박스 확장↑ (숫자·점이 한 박스에 들어가게)
            det_db_thresh=0.22,
            det_db_box_thresh=0.45,
            det_db_unclip_ratio=2.2,
            det_limit_side_len=1280,
            rec_batch_num=6,
            max_text_length=25,
        )
    return _OCR_SINGLETON


def _extract_texts(result: Any) -> list[str]:
    texts: list[str] = []

    # Newer PaddleOCR predict() returns list[dict] with rec_texts.
    if isinstance(result, list):
        for item in result:
            if isinstance(item, dict) and "rec_texts" in item and isinstance(item["rec_texts"], list):
                texts.extend([str(t) for t in item["rec_texts"] if str(t).strip()])
            elif isinstance(item, (list, tuple)):
                # Classic ocr() returns list of [box, (text, score)]
                for line in item:
                    try:
                        t = line[1][0]
                        if str(t).strip():
                            texts.append(str(t))
                    except (TypeError, IndexError, KeyError):
                        continue
    elif isinstance(result, dict) and "rec_texts" in result:
        texts.extend([str(t) for t in result["rec_texts"] if str(t).strip()])

    return texts


def run_ocr(image_bgr: np.ndarray) -> OcrResult:
    """Run PaddleOCR (Korean) on a preprocessed OpenCV BGR image.

    Raises:
        RuntimeError: if OCR returns no text.
    """

    ocr = _get_ocr()

    # PaddleOCR accepts ndarray (RGB) for ocr(), but predict() accepts path.
    # We'll use `ocr.ocr` and feed RGB ndarray.
    rgb = image_bgr[:, :, ::-1]
    raw = ocr.ocr(rgb, cls=True)
    texts = _extract_texts(raw)
    if not texts:
        raise RuntimeError("OCR returned no text")
    return OcrResult(texts=texts, raw=raw)


def normalize_decimal_separators(text: str) -> str:
    """Fix common lab-print patterns: comma as decimal separator (e.g. 12,45 -> 12.45).

    Does not turn thousands separators into decimals: requires at most two digits after
    the comma and no further digit immediately after (so 1,234 stays unchanged).
    """

    import re

    def _sub(m: re.Match[str]) -> str:
        return f"{m.group(1)}.{m.group(2)}"

    return re.sub(r"(\d+),(\d{1,2})(?!\d)", _sub, text)


def join_texts(texts: Iterable[str]) -> str:
    """Join OCR lines into a single text blob."""

    return "\n".join([t.strip() for t in texts if str(t).strip()])


def join_texts_normalized(texts: Iterable[str]) -> str:
    """Join OCR lines and apply light numeric punctuation fixes."""

    return normalize_decimal_separators(join_texts(texts))

