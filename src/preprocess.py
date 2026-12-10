"""전처리: 크기 줄이기, 흑백 변환, 가우시안 블러."""
from __future__ import annotations

import cv2
import numpy as np


def resize_for_detection(image: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    """긴 변이 max_side가 되게 줄인다. (줄인 사진, 배율)을 돌려준다. 배율 = 줄인 크기 / 원본 크기.

    검출용 사진만 줄이고, 찾은 꼭짓점을 1/배율로 키워 원본에서 투시 변환한다.
    그래서 결과 화질은 원본 그대로다.
    """
    h, w = image.shape[:2]
    scale = min(1.0, max_side / max(h, w)) if max_side > 0 else 1.0
    if scale >= 1.0:
        return image, 1.0
    small = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    return small, scale


def to_gray(image: np.ndarray) -> np.ndarray:
    """(H, W, 3) BGR → (H, W) 밝기. 0.299R + 0.587G + 0.114B."""
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def odd(k: int) -> int:
    """커널 크기는 가운데 칸이 있어야 하므로 홀수로 맞춘다. 1 이하면 1(블러 안 함)."""
    k = int(k)
    if k <= 1:
        return 1
    return k if k % 2 == 1 else k + 1


def blur(gray: np.ndarray, ksize: int) -> np.ndarray:
    """가우시안 블러. sigma=0이면 OpenCV가 커널 크기로 정한다: 0.3*((k-1)*0.5-1)+0.8."""
    k = odd(ksize)
    if k == 1:
        return gray.copy()
    return cv2.GaussianBlur(gray, (k, k), 0)
