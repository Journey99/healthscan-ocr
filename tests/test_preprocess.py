from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from pipeline.preprocess import preprocess_image


def test_preprocess_returns_bgr_ndarray() -> None:
    img = Image.new("RGB", (600, 200), "white")
    d = ImageDraw.Draw(img)
    d.text((20, 60), "TEST 123", fill="black")

    res = preprocess_image(img)
    assert isinstance(res.image_bgr, np.ndarray)
    assert res.image_bgr.ndim == 3
    assert res.image_bgr.shape[2] == 3

