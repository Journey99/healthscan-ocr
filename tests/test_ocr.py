from __future__ import annotations

from pipeline.ocr import join_texts


def test_join_texts_trims_and_joins() -> None:
    text = join_texts(["  A  ", "", "B", "   ", "C"])
    assert text == "A\nB\nC"

