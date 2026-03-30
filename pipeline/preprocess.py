from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class PreprocessResult:
    image_bgr: np.ndarray
    angle_deg: float


def _ensure_bgr(img: Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(img, Image.Image):
        rgb = np.array(img.convert("RGB"))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if isinstance(img, np.ndarray):
        if img.ndim == 2:
            return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        if img.shape[2] == 3:
            return img
    raise ValueError("Unsupported image type/shape")


def _upscale_if_small(bgr: np.ndarray, min_side: int = 1000, max_scale: float = 2.5) -> np.ndarray:
    """Low-res scans: enlarge so decimal points and thin strokes are easier to detect."""

    h, w = bgr.shape[:2]
    m = min(h, w)
    if m >= min_side:
        return bgr
    scale = min(min_side / float(m), max_scale)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    return cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_CUBIC)


def _rotate_bound(image: np.ndarray, angle_deg: float) -> np.ndarray:
    (h, w) = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    m = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    cos = abs(m[0, 0])
    sin = abs(m[0, 1])
    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))
    m[0, 2] += (new_w / 2) - center[0]
    m[1, 2] += (new_h / 2) - center[1]
    return cv2.warpAffine(image, m, (new_w, new_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _estimate_skew_angle(gray: np.ndarray) -> float:
    # Use edge + Hough lines to estimate dominant text line angle.
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=100, minLineLength=gray.shape[1] // 4, maxLineGap=20)
    if lines is None or len(lines) == 0:
        return 0.0
    angles = []
    for x1, y1, x2, y2 in lines[:, 0]:
        dx = x2 - x1
        dy = y2 - y1
        if dx == 0:
            continue
        angle = np.degrees(np.arctan2(dy, dx))
        # normalize to [-45, 45]
        while angle < -45:
            angle += 90
        while angle > 45:
            angle -= 90
        angles.append(angle)
    if not angles:
        return 0.0
    return float(np.median(angles))


def preprocess_image(img: Image.Image | np.ndarray) -> PreprocessResult:
    """Apply OpenCV preprocessing: upscale if needed, deskew, denoise, CLAHE.

    Avoids morphological OPEN on the final image: it can remove tiny blobs such as
    decimal points that are detected as separate components.
    """

    bgr = _ensure_bgr(img)
    bgr = _upscale_if_small(bgr)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    denoised = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)

    angle = _estimate_skew_angle(enhanced)
    if abs(angle) >= 0.5:
        bgr = _rotate_bound(bgr, angle)

    g2 = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    denoised2 = cv2.bilateralFilter(g2, d=9, sigmaColor=75, sigmaSpace=75)
    clahe2 = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    enhanced2 = clahe2.apply(denoised2)
    bgr2 = cv2.cvtColor(enhanced2, cv2.COLOR_GRAY2BGR)

    return PreprocessResult(image_bgr=bgr2, angle_deg=float(angle))


def to_pil_image(image_bgr: np.ndarray) -> Image.Image:
    """Convert OpenCV BGR ndarray to PIL Image (RGB)."""

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)

