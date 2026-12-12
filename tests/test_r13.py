"""R13 (변 연장으로 꼭짓점 복원) 테스트. 데이터셋 없이 합성 사진만 쓴다.

  uv run pytest -q tests/test_r13.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from config import DEFAULT  # noqa: E402
from fallbacks import _line_intersection, detect_with_side_extension, side_extension_quad  # noqa: E402
from geometry import order_points  # noqa: E402
from pipeline import detect  # noqa: E402

H, W = 600, 800


def paper(corners, h=H, w=W, lines=True):
    """회색 배경에 흰 종이(글자 줄 몇 개)를 corners 위치에 칠한 사진. corners는 사진 밖이어도 된다."""
    img = np.full((h, w, 3), 90, np.uint8)
    q = np.round(np.asarray(corners, np.float64)).astype(np.int32)
    cv2.fillPoly(img, [q], (240, 240, 240), cv2.LINE_AA)
    if lines:   # 종이 안 글자 줄: 종이 변과 평행한 짧은 선
        c = np.asarray(corners, np.float64)
        for t in np.linspace(0.25, 0.75, 6):
            a = c[0] + t * (c[3] - c[0])
            b = c[1] + t * (c[2] - c[1])
            p0, p1 = a + 0.2 * (b - a), a + 0.7 * (b - a)
            cv2.line(img, tuple(np.int32(p0)), tuple(np.int32(p1)), (40, 40, 40), 2, cv2.LINE_AA)
    return img


def test_line_intersection_basic():
    x = _line_intersection(np.array([0.0, 0.0]), np.array([1.0, 0.0]), np.array([5.0, -3.0]), np.array([0.0, 1.0]))
    assert np.allclose(x, [5.0, 0.0])
    assert _line_intersection(np.array([0.0, 0.0]), np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([2.0, 0.0])) is None


def test_recovers_corner_cut_off_by_frame():
    """우상 꼭짓점이 사진 위로 120px 나간 종이: R1~R8은 사각형을 못 닫고, R13은 변을 늘려 그 꼭짓점을 되찾는다."""
    gt = np.array([[150, 80], [660, -120], [700, 520], [120, 560]], np.float64)
    img = paper(gt)
    r0 = detect(img, DEFAULT)
    assert not r0.found, "R1~R8이 이 사진을 찾으면 R13이 불리지 않아 이 테스트가 의미가 없다"
    r, s, used = detect_with_side_extension(img, DEFAULT)
    assert used == "R13", s.tried
    err = np.linalg.norm(order_points(r.quad) - order_points(gt), axis=1)
    tol = 0.02 * np.hypot(W, H)   # 성공 기준과 같은 2%
    assert err.max() <= tol, (err, r.quad)
    assert r.quad[:, 1].min() < 0   # 복원한 꼭짓점이 실제로 사진 밖에 있다


def test_three_visible_sides_is_rejected():
    """종이 왼쪽 변 전체가 화면 밖이면 보이는 변은 3개뿐: 네 번째 변을 지어내지 않고 실패로 둔다."""
    gt = np.array([[-200, 60], [650, 90], [680, 540], [-180, 520]], np.float64)
    img = paper(gt)
    s = side_extension_quad(detect(img, DEFAULT).edges_closed)
    assert s.quad is None
    assert any(n == 3 for _, n, _ in s.tried), s.tried


def test_rejects_images_without_document():
    """문서가 없는 합성 사진(단색, 잡음, 밝기 기울기)에서는 사각형을 내지 않는다."""
    rng = np.random.default_rng(0)
    grad = np.tile(np.linspace(40, 220, W, dtype=np.float32), (H, 1)).astype(np.uint8)
    for img in (np.full((H, W, 3), 128, np.uint8),
                rng.integers(0, 256, (H, W, 3), dtype=np.uint8),
                cv2.cvtColor(grad, cv2.COLOR_GRAY2BGR)):
        r, s, used = detect_with_side_extension(img, DEFAULT)
        assert r.quad is None and used == ""


def test_rejects_long_thin_strip():
    """사진을 가로지르는 띠(마주 보는 두 변만 길고 짧은 변은 화면 밖): 변 2개라 거절."""
    img = np.full((H, W, 3), 90, np.uint8)
    cv2.fillPoly(img, [np.array([[-50, 200], [850, 230], [850, 420], [-50, 390]], np.int32)], (240, 240, 240))
    r, s, used = detect_with_side_extension(img, DEFAULT)
    assert r.quad is None


def test_does_not_touch_photos_r1_r8_already_solves():
    """R1~R8이 찾은 사진은 R13을 부르지 않고 같은 꼭짓점을 돌려준다 (기존 성공 사진은 바뀌지 않는다)."""
    gt = np.array([[150, 90], [640, 70], [680, 520], [120, 540]], np.float64)
    img = paper(gt)
    r0 = detect(img, DEFAULT)
    assert r0.found
    r, s, used = detect_with_side_extension(img, DEFAULT)
    assert used == "R1~R8" and s is None
    assert np.array_equal(r.quad, r0.quad)
