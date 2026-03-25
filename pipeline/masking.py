from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class MaskingResult:
    text: str
    num_replacements: int


_NAME_SUFFIX_RE = re.compile(r"([가-힣]{2,4})(님|씨|귀하)")
_RRN_RE = re.compile(r"\b(\d{6})-([1-4]\d{6})\b")
_BIRTH_RE = re.compile(r"\b(\d{4}[.\-/]\d{2}[.\-/]\d{2})\b")
_AGE_HEADER_RE = re.compile(r"\b(\d+,\s*[가-힣]+\([남여]/\d+세\))\b")


def mask_personal_info(text: str) -> MaskingResult:
    """Mask personal identifiable information from OCR text.

    Applied right after OCR and before sending to LLM.

    Masks:
    - Korean name 2~4 chars + (님/씨/귀하)
    - RRN: 000000-1000000 (1~4)
    - Birth date: YYYY.MM.DD / YYYY-MM-DD / YYYY/MM/DD
    - Age header: '숫자, 이름(남/00세)' or '숫자, 이름(여/00세)'
    """

    out = text
    n = 0

    out, c = _NAME_SUFFIX_RE.subn(r"[이름]\2", out)
    n += c

    out, c = _RRN_RE.subn("[주민번호]", out)
    n += c

    out, c = _BIRTH_RE.subn("[생년월일]", out)
    n += c

    out, c = _AGE_HEADER_RE.subn("[나이헤더]", out)
    n += c

    return MaskingResult(text=out, num_replacements=n)

