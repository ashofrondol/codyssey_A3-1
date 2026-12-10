"""단계를 이어 붙인 파이프라인. 앱(GUI), 웹캠, 평가 스크립트가 모두 이 함수 하나를 쓴다."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from config import DEFAULT, ScanParams
from contours import QuadSearch, find_document_quad
from edges import canny, close_gaps
from geometry import match_source_orientation, output_size, warp
from postprocess import adaptive_binarize
from preprocess import blur, resize_for_detection, to_gray


@dataclass
class ScanResult:
    params: ScanParams
    scale: float                          # 검출용 사진 / 원본
    small: np.ndarray                     # 검출용 (줄인) 컬러 사진
    gray: np.ndarray
    blurred: np.ndarray
    edges: np.ndarray                     # Canny 결과 (팽창 전)
    edges_closed: np.ndarray              # 팽창 후 (윤곽선 찾기에 쓴 것)
    search: QuadSearch
    quad: np.ndarray | None = None        # 원본 좌표의 정렬된 꼭짓점
    warped: np.ndarray | None = None      # 투시 변환 결과 (컬러)
    scanned: np.ndarray | None = None     # 적응형 이진화 결과
    M: np.ndarray | None = None
    stages: dict = field(default_factory=dict)

    @property
    def found(self) -> bool:
        return self.quad is not None


def detect(image: np.ndarray, p: ScanParams = DEFAULT) -> ScanResult:
    """전처리 → 엣지 → 윤곽선까지. 꼭짓점을 원본 좌표로 돌려준다."""
    small, scale = resize_for_detection(image, p.detect_max_side)
    gray = to_gray(small)
    blurred = blur(gray, p.blur_ksize)
    edges = canny(blurred, p.canny_low, p.canny_high)
    closed = close_gaps(edges, p.dilate_iter)
    search = find_document_quad(closed, p.min_area_ratio, p.approx_eps_ratio, p.top_k, p.use_hull, p.eps_max)
    quad = None if search.quad is None else (search.quad / scale).astype(np.float32)
    return ScanResult(p, scale, small, gray, blurred, edges, closed, search, quad)


def rectify(image: np.ndarray, r: ScanResult) -> ScanResult:
    """찾은 꼭짓점으로 펴고 이진화한다."""
    if r.quad is None:
        return r
    q = match_source_orientation(r.quad) if r.params.match_orientation else r.quad   # r.quad(평가용)는 그대로 둔다
    size = output_size(q, r.params.auto_aspect)
    r.warped, r.M = warp(image, q, size)
    r.scanned = adaptive_binarize(r.warped, r.params.thresh_block, r.params.thresh_c)
    return r


def scan(image: np.ndarray, p: ScanParams = DEFAULT) -> ScanResult:
    r = rectify(image, detect(image, p))
    r.stages = stage_images(image, r)
    return r


def draw_quad(img: np.ndarray, quad, color=(0, 0, 255), thick=3, labels=True) -> np.ndarray:
    out = img.copy()
    q = np.asarray(quad).reshape(4, 2)
    cv2.polylines(out, [q.astype(np.int32)], True, color, thick, cv2.LINE_AA)
    if labels:
        for name, (x, y) in zip(("TL", "TR", "BR", "BL"), q):
            cv2.circle(out, (int(x), int(y)), thick + 4, color, -1, cv2.LINE_AA)
            cv2.putText(out, name, (int(x) + 8, int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    return out


def stage_images(image: np.ndarray, r: ScanResult) -> dict:
    """명세의 5단계 창에 띄울 사진들 (모두 검출용 크기, 결과는 원본 해상도)."""
    contour_vis = r.small.copy()
    cv2.drawContours(contour_vis, r.search.contours[: r.params.top_k], -1, (0, 200, 0), 2)
    if r.search.quad is not None:
        contour_vis = draw_quad(contour_vis, r.search.quad, (0, 0, 255), 3)
    else:
        put_banner(contour_vis, "Document not found - adjust trackbars")
    if r.scanned is not None:
        result = r.scanned
    else:
        result = np.full((300, 500), 255, np.uint8)
        put_banner(result, "No result")
    return {
        "1 Original": r.small,
        "2 Preprocessed": r.blurred,
        "3 Edges": r.edges_closed,
        "4 Contours": contour_vis,
        "5 Result": result,
    }


def put_banner(img: np.ndarray, text: str) -> None:
    cv2.rectangle(img, (0, 0), (img.shape[1], 40), (0, 0, 0) if img.ndim == 3 else 0, -1)
    cv2.putText(img, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255) if img.ndim == 3 else 255, 2, cv2.LINE_AA)
