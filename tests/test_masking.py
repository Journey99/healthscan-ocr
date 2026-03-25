from __future__ import annotations

from pipeline.masking import mask_personal_info


def test_masking_patterns() -> None:
    src = "홍길동님 900101-1234567 2026-03-19 12, 홍길동(남/34세)"
    res = mask_personal_info(src)
    assert "[이름]" in res.text
    assert "[주민번호]" in res.text
    assert "[생년월일]" in res.text
    assert "[나이헤더]" in res.text
    assert res.num_replacements >= 4

