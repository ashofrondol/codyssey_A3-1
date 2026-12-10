"""정답과 비교하는 성공 판정.

성공 기준 (명세: "4개의 꼭짓점이 올바르게 검출되어 문서가 반듯하게 변환됨")
- 꼭짓점 오차: 정렬한 검출 꼭짓점과 정답 꼭짓점을 같은 순서끼리 짝지어 거리를 잰다.
- 엄격 성공: 네 꼭짓점 모두 오차가 사진 대각선의 2% 이하 (1448x1086 사진이면 36px).
  2%로 정한 이유: 정답을 눈으로 찍을 때의 오차(수 px)보다 충분히 크고, 그만큼 어긋나도 펴진 결과에서
  글씨 줄이 눈에 띄게 휘지 않는다. 이 기준은 결과를 보기 전에 정했다.
- 보이는 영역 IoU: 정답 사각형을 사진 테두리로 자른 다각형과, 검출 사각형의 겹친 넓이 / 합친 넓이.
  문서가 화면 밖으로 나간 사진은 엄격 성공이 원리상 불가능하므로, "보이는 부분이라도 제대로 잡았나"를 따로 본다.
IoU는 다각형을 마스크로 칠해 픽셀을 센다(cv2.fillPoly). 외부 기하 라이브러리는 쓰지 않는다.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import cv2
import numpy as np

from config import ANNOT_DIR
from geometry import order_points

TOL_RATIO = 0.02
IOU_OK = 0.90


@dataclass
class Score:
    found: bool
    max_err: float          # 꼭짓점 오차 최댓값 (px), 못 찾으면 inf
    max_err_ratio: float    # / 대각선
    iou_visible: float      # 0..1
    strict: bool            # 엄격 성공
    visible_ok: bool        # IoU >= 0.9


def load_gt() -> list[dict]:
    return json.loads((ANNOT_DIR / "ground_truth.json").read_text(encoding="utf-8"))["images"]


def corner_errors(pred, gt) -> np.ndarray:
    p = order_points(pred).astype(np.float64)
    g = order_points(gt).astype(np.float64)
    return np.linalg.norm(p - g, axis=1)


def poly_mask(poly, w: int, h: int, pad: int = 0) -> np.ndarray:
    m = np.zeros((h + 2 * pad, w + 2 * pad), np.uint8)
    pts = np.round(np.asarray(poly, np.float64) + pad).astype(np.int32)
    cv2.fillPoly(m, [pts], 1)
    return m


def iou_visible(pred, gt, w: int, h: int) -> float:
    """정답을 사진 범위로 자른 영역과 검출 사각형의 IoU. 검출도 사진 범위 안만 센다."""
    g = poly_mask(gt, w, h)          # 사진 크기 마스크라 바깥은 자동으로 잘린다
    p = poly_mask(pred, w, h)
    inter = np.logical_and(g, p).sum()
    union = np.logical_or(g, p).sum()
    return float(inter / union) if union else 0.0


def score(pred, gt_item: dict) -> Score:
    w, h = gt_item["width"], gt_item["height"]
    diag = float(np.hypot(w, h))
    if pred is None:
        return Score(False, float("inf"), float("inf"), 0.0, False, False)
    err = corner_errors(pred, gt_item["corners"])
    iou = iou_visible(pred, gt_item["corners"], w, h)
    mx = float(err.max())
    return Score(True, mx, mx / diag, iou, mx / diag <= TOL_RATIO, iou >= IOU_OK)
