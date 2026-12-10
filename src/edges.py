"""엣지 검출: Canny + (선택) 팽창으로 끊긴 선 잇기."""
from __future__ import annotations

import cv2
import numpy as np


def canny(blurred: np.ndarray, low: int, high: int) -> np.ndarray:
    """Canny 엣지 (0 또는 255).

    low/high 두 임계값(이력 임계값, hysteresis):
    - 기울기 크기 >= high: 확실한 엣지(강한 엣지)
    - low <= 기울기 < high: 강한 엣지와 이어져 있을 때만 엣지(약한 엣지)
    - < low: 버림
    high 하나만 쓰면 문서 테두리가 군데군데 끊기고, low 하나만 쓰면 잡무늬까지 엣지가 된다.
    두 값을 쓰면 "확실한 곳에서 시작해 이어진 약한 부분까지 따라간다".
    low > high로 들어오면 OpenCV가 둘을 바꿔 쓰지만, 의도를 분명히 하려고 여기서 정렬한다.
    """
    lo, hi = sorted((int(low), int(high)))
    return cv2.Canny(blurred, lo, hi)


def close_gaps(edges: np.ndarray, iterations: int) -> np.ndarray:
    """3x3 팽창. 엣지 선이 1~2픽셀 끊긴 곳을 이어 닫힌 윤곽선이 되게 한다."""
    if iterations <= 0:
        return edges
    return cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=int(iterations))
