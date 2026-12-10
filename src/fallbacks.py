"""규칙을 더 붙여 보는 실험용 대체 규칙들 (최종 앱 기본값에는 넣지 않았다. 이유는 report.md 4절).

R10 color_segment_quad: "문서는 밝고 채도가 낮다" — 밝기(V) - 채도(S) 점수를 Otsu로 둘로 나눠 가장 큰 덩어리를 문서로 본다.
R11 min_area_rect_quad: 4꼭짓점 근사에 실패하면 가장 큰 윤곽선을 감싸는 최소 회전 직사각형을 쓴다.
R12 whole_image_quad: 아무것도 못 찾으면 사진 전체를 문서로 본다 (배경 없이 꽉 찬 사진 대응).
"""
from __future__ import annotations

import cv2
import numpy as np

from geometry import is_convex_quad, order_points


def color_segment_quad(small: np.ndarray, min_area_ratio: float = 0.10) -> np.ndarray | None:
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    score = np.clip(hsv[..., 2].astype(np.int16) - hsv[..., 1].astype(np.int16), 0, 255).astype(np.uint8)
    score = cv2.GaussianBlur(score, (7, 7), 0)
    _, m = cv2.threshold(score, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = cv2.convexHull(max(cnts, key=cv2.contourArea))
    if cv2.contourArea(c) < min_area_ratio * m.size:
        return None
    peri = cv2.arcLength(c, True)
    for e in (0.02, 0.03, 0.04, 0.05):
        a = cv2.approxPolyDP(c, e * peri, True)
        if len(a) <= 4:
            break
    if len(a) != 4:
        return None
    q = order_points(a.reshape(4, 2))
    return q if is_convex_quad(q) else None


def min_area_rect_quad(contours: list) -> np.ndarray | None:
    if not contours:
        return None
    return order_points(cv2.boxPoints(cv2.minAreaRect(contours[0])))


def whole_image_quad(shape) -> np.ndarray:
    h, w = shape[:2]
    return np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
