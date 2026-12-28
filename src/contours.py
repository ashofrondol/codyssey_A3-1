"""문서 윤곽선 찾기: findContours → 면적 필터 → approxPolyDP로 꼭짓점 4개인 볼록 사각형."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from geometry import is_convex_quad, order_points


@dataclass
class QuadSearch:
    quad: np.ndarray | None                 # 정렬된 꼭짓점 (검출용 사진 좌표) 또는 None
    contours: list = field(default_factory=list)       # 면적 필터를 통과한 윤곽선
    rejected: list = field(default_factory=list)       # (윤곽선, 근사 꼭짓점 수, 이유)
    n_all: int = 0                          # 면적 필터 전 윤곽선 수


def find_document_quad(edges: np.ndarray, min_area_ratio: float, eps_ratio: float, top_k: int,
                       use_hull: bool = False, eps_max: float | None = None) -> QuadSearch:
    """엣지 사진에서 문서 사각형을 찾는다.

    규칙 번호 (README "먼저 알아 둘 것"의 표와 같은 번호. R1 블러, R2 Canny, R3 팽창은 이 함수 전에 처리된다)
    R4 면적이 사진의 min_area_ratio보다 작으면 버린다 (글자, 잡무늬). 윤곽선은 RETR_LIST로 모두 본다.
    R5 면적이 큰 순서로 top_k개만 본다. 문서는 사진에서 가장 큰 사각형이라고 가정한다.
    R6 approxPolyDP(허용 오차 = 둘레 × eps_ratio)로 줄인 꼭짓점이 정확히 4개여야 한다.
    R7 네 점이 볼록 사각형이어야 한다.
    R8 use_hull (최종 설정에서 켬): 윤곽선 대신 볼록 껍질(convex hull)로 면적을 재고 근사한다.
       끊긴 테두리, 구겨짐, 접힌 모서리, 가림으로 생긴 오목한 부분을 무시한다.
    R9 eps_max (실험용, 기본 꺼짐): 꼭짓점이 4개가 아니면 허용 오차를 eps_ratio부터 eps_max까지 0.01씩 키워 다시 근사한다.
    R10~R12는 fallbacks.py (실험용).
    """
    h, w = edges.shape[:2]
    cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    min_area = min_area_ratio * h * w
    if use_hull:
        # 끊긴 테두리는 윤곽선 자체의 면적이 0에 가깝다. 껍질로 바꾸면 끊겨도 문서 크기의 면적이 나온다.
        cnts = [cv2.convexHull(c) for c in cnts]
    big = [c for c in cnts if cv2.contourArea(c) >= min_area]
    big.sort(key=cv2.contourArea, reverse=True)
    res = QuadSearch(quad=None, contours=big, n_all=len(cnts))
    eps_list = [eps_ratio]
    if eps_max is not None:
        e = eps_ratio
        while e + 0.01 <= eps_max + 1e-9:
            e = round(e + 0.01, 4)
            eps_list.append(e)
    for c in big[:top_k]:
        shape = c
        peri = cv2.arcLength(shape, True)
        for e in eps_list:
            approx = cv2.approxPolyDP(shape, e * peri, True)
            if len(approx) <= 4:
                break
        if len(approx) != 4:
            res.rejected.append((c, len(approx), "꼭짓점 4개 아님"))
            continue
        q = order_points(approx.reshape(4, 2))
        if not is_convex_quad(q):
            res.rejected.append((c, 4, "볼록 아님"))
            continue
        res.quad = q
        return res
    return res
