"""후처리: 적응형 이진화로 스캔본 만들기."""
from __future__ import annotations

import cv2
import numpy as np

from preprocess import odd, to_gray


def adaptive_binarize(warped: np.ndarray, block: int, c: int) -> np.ndarray:
    """픽셀마다 주변 block×block 가우시안 가중 평균 - c를 기준으로 흑백을 나눈다.

    전역 임계값 하나(예: 127)를 쓰면 그림자 진 쪽은 통째로 검게, 밝은 쪽은 글씨까지 희게 된다.
    주변 평균을 기준으로 삼으면 "주변보다 어두운 곳 = 글씨"가 되어 조명 얼룩에 덜 흔들린다.
    """
    gray = to_gray(warped)
    b = max(3, odd(block))
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, b, int(c))
