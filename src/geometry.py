"""꼭짓점 정렬, 결과 크기 계산, 투시 변환.

정렬은 라이브러리 없이 직접 구현한다(명세 제약). 쓰는 것은 NumPy 덧셈/뺄셈과 argmin/argmax뿐이다.
"""
from __future__ import annotations

import cv2
import numpy as np


def order_points(pts) -> np.ndarray:
    """네 점을 [좌상, 우상, 우하, 좌하] 순서로 정렬한다.

    원리 (화면 좌표: x는 오른쪽, y는 아래로 커진다)
    1. 네 점의 무게중심 c를 구하고, 각 점이 c에서 어느 방향에 있는지 각도 atan2(y-cy, x-cx)를 잰다.
       각도 순으로 놓으면 네 점이 시계 방향(화면 기준)으로 한 바퀴 돈다. 사각형이 볼록하면 순서가 꼬이지 않는다.
    2. 시작점(좌상)은 x+y가 가장 작은 점으로 정한다. 좌상은 원점(왼쪽 위)에 가장 가까운 점이기 때문이다.

    흔히 쓰는 "x+y 최소=좌상, x+y 최대=우하, y-x 최소=우상, y-x 최대=좌하" 방법은
    문서가 45도 가까이 돌아가면 두 기준이 같은 점을 고를 수 있다(네 점 중 하나가 두 번 뽑히고 하나가 빠짐).
    각도 정렬은 한 점이 두 번 뽑히는 일이 없다. 시작점만 x+y로 고르므로 결과는 늘 네 점의 순열이다.
    """
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if p.shape != (4, 2):
        raise ValueError(f"점 4개가 필요합니다: {p.shape}")
    c = p.mean(axis=0)
    ang = np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0])   # -pi..pi, 화면에서 시계 방향으로 증가
    cw = p[np.argsort(ang)]                            # 시계 방향 순서
    start = int(np.argmin(cw.sum(axis=1)))            # x+y 최소 = 좌상
    out = np.roll(cw, -start, axis=0)
    return out.astype(np.float32)


def order_points_sumdiff(pts) -> np.ndarray:
    """비교용: 합/차 방법. 45도 근처에서 같은 점을 두 번 고를 수 있다(테스트에서 보임)."""
    p = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    s = p.sum(axis=1)
    d = p[:, 1] - p[:, 0]
    return np.array([p[np.argmin(s)], p[np.argmin(d)], p[np.argmax(s)], p[np.argmax(d)]], np.float32)


def side_lengths(quad) -> tuple[float, float, float, float]:
    """정렬된 꼭짓점의 위, 오른쪽, 아래, 왼쪽 변 길이."""
    q = np.asarray(quad, dtype=np.float64)
    top = np.linalg.norm(q[1] - q[0])
    right = np.linalg.norm(q[2] - q[1])
    bottom = np.linalg.norm(q[2] - q[3])
    left = np.linalg.norm(q[3] - q[0])
    return top, right, bottom, left


def output_size(quad, auto_aspect: bool = True, fixed=(1000, 1414)) -> tuple[int, int]:
    """결과 이미지 (너비, 높이).

    보너스 2(종횡비 자동 보정): 마주 보는 두 변 중 긴 쪽을 쓴다.
    너비 = max(위 변, 아래 변), 높이 = max(왼쪽 변, 오른쪽 변).
    긴 쪽을 쓰는 이유: 비스듬히 찍으면 먼 변이 짧아 보이므로, 가까운 쪽(긴 변)이 실제 크기에 더 가깝다.
    auto_aspect=False면 비율을 무시하고 고정 크기(A4 세로 1:1.414)로 편다.
    """
    if not auto_aspect:
        return fixed
    top, right, bottom, left = side_lengths(quad)
    w = int(round(max(top, bottom)))
    h = int(round(max(left, right)))
    return max(w, 1), max(h, 1)


def match_source_orientation(quad) -> np.ndarray:
    """결과의 가로/세로 방향을 사진 속 문서 모양에 맞춘 꼭짓점 순서 (선택 기능, --match-orientation).

    order_points는 x+y 최소를 좌상으로 고르므로, 비스듬히 놓인 명함(#13)처럼 짧은 변이 위로 와서
    가로로 긴 문서가 세로로 펴지고 글씨가 90도 누울 수 있다.
    사진 속 문서를 감싼 상자가 가로로 길면 결과도 가로로, 세로로 길면 세로로 나오게 시작 꼭짓점을 한 칸 돌린다.
    한 칸 돌리는 두 방향(앞 / 뒤) 중 새 좌상의 x+y가 작은 쪽을 고른다(위 변이 왼쪽에서 오른쪽으로 가게).
    가로세로 길이가 같거나 이미 방향이 맞으면 그대로 둔다.
    """
    q = order_points(quad)
    top, right, bottom, left = side_lengths(q)
    out_landscape = max(top, bottom) > max(left, right)
    span = q.max(axis=0) - q.min(axis=0)
    if span[0] == span[1] or (span[0] > span[1]) == out_landscape:
        return q
    a, b = np.roll(q, -1, axis=0), np.roll(q, 1, axis=0)   # 우상부터 / 좌하부터
    return a if a[0].sum() <= b[0].sum() else b


def warp(image: np.ndarray, quad, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """정렬된 꼭짓점 quad를 size(너비, 높이) 직사각형으로 편다. (결과, 3x3 행렬 M)을 돌려준다.

    getPerspectiveTransform: 점 4쌍으로 3x3 호모그래피 M을 푼다(미지수 8개, 식 8개).
    warpPerspective: 결과의 각 픽셀 (u, v)마다 M의 역행렬로 원본 위치를 찾아 값을 가져온다.
    """
    w, h = size
    src = np.asarray(quad, dtype=np.float32)
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    out = cv2.warpPerspective(image, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out, M


def is_convex_quad(quad) -> bool:
    """정렬된 네 점이 볼록 사각형인지: 이웃한 변의 외적 부호가 모두 같아야 한다."""
    q = np.asarray(quad, dtype=np.float64)
    signs = []
    for i in range(4):
        a, b, c = q[i], q[(i + 1) % 4], q[(i + 2) % 4]
        cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        signs.append(np.sign(cross))
    return all(s == signs[0] and s != 0 for s in signs)


def polygon_area(quad) -> float:
    """신발끈 공식."""
    q = np.asarray(quad, dtype=np.float64)
    x, y = q[:, 0], q[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
