"""보너스 2 확장: 종횡비 추정 두 가지.

1) 변 길이 방법 (geometry.output_size, 앱 기본값)
   너비 = max(위, 아래 변), 높이 = max(왼쪽, 오른쪽 변). 간단하지만 비스듬히 찍을수록 먼 쪽 변이 짧아져 비율이 틀어진다.

2) 투영 기하 방법 (Zhang & He, 2007, "Whiteboard scanning and image enhancement")
   사진 속 사각형이 실제로는 직사각형이라는 사실과 핀홀 카메라 모델로 초점 거리 f를 먼저 구하고,
   그 f로 실제 가로/세로 비율을 계산한다. 주점(u0, v0)은 사진 중앙, 화소는 정사각형이라고 가정한다.
   마주 보는 변이 사진에서도 평행하면(정면 촬영, 한 방향으로만 기울임) f를 구할 수 없으므로 f를 가정하고 식 (20)을 쓴다.
   정면 촬영이면 f가 무엇이든 결과는 변 길이 비율과 같다.

식은 논문(저자 사본 PDF)의 식 (11), (12), (14), (16), (20), (21)과 대조했다(s = 1, 주점 = 사진 중앙).
논문 표기의 m1, m2, m3, m4는 직사각형 (0,0), (w,0), (0,h), (w,h)의 상이므로 좌상, 우상, 좌하, 우하다.
아는 직사각형을 가상 카메라로 찍어 비율과 f가 되살아나는지 테스트로도 확인한다(tests/test_core.py).
논문 3.2.3절은 사각형의 상이 직사각형일 때(원근 없음)를 특이 경우로 다룬다. 한 쌍만 평행한 경우(한 방향으로만 기울임)에도
식 (21)의 분모 n23*n33이 0이 되므로, 그때 f를 사진 긴 변으로 가정하는 것은 이 과제에서 덧붙인 처리다(논문에 없음).
"""
from __future__ import annotations

import numpy as np

from geometry import order_points, side_lengths


def ratio_side_lengths(quad) -> float:
    """너비/높이 (변 길이 방법)."""
    top, right, bottom, left = side_lengths(order_points(quad))
    return max(top, bottom) / max(left, right)


def ratio_projective(quad, image_size: tuple[int, int], f_guess: float | None = None) -> tuple[float, float | None]:
    """(너비/높이, 사진에서 구한 초점 거리 f 또는 None). image_size = (너비, 높이).

    마주 보는 변 한 쌍이 사진에서도 평행하면(한쪽 방향으로만 기울인 경우) f를 사진만으로 정할 수 없다.
    그때는 f_guess(기본: 사진 긴 변 길이, 휴대폰 기본 카메라의 화각 약 65~70도에 해당)를 가정해 계산한다.
    """
    q = order_points(quad).astype(np.float64)
    # 논문 표기: m1 좌상, m2 우상, m3 좌하, m4 우하 (동차 좌표)
    m1, m2, m4, m3 = [np.array([x, y, 1.0]) for x, y in q]
    u0, v0 = image_size[0] / 2.0, image_size[1] / 2.0
    k2 = np.dot(np.cross(m1, m4), m3) / np.dot(np.cross(m2, m4), m3)
    k3 = np.dot(np.cross(m1, m4), m2) / np.dot(np.cross(m3, m4), m2)
    n2 = k2 * m2 - m1
    n3 = k3 * m3 - m1
    denom = n2[2] * n3[2]
    f = None
    # k2, k3가 1에 가까우면(n2[2], n3[2] ~ 0) 그 방향 변이 사진에서도 평행 → 소실점이 무한히 멀어 f를 정할 수 없다.
    # 절댓값 기준(1e-9)만 쓰면 반올림 오차 정도의 값으로 나눠 엉뚱한 f가 나오므로 1e-3을 기준으로 둔다.
    if min(abs(n2[2]), abs(n3[2])) > 1e-3:
        f2 = -((n2[0] * n3[0] - (n2[0] * n3[2] + n2[2] * n3[0]) * u0 + n2[2] * n3[2] * u0 * u0)
               + (n2[1] * n3[1] - (n2[1] * n3[2] + n2[2] * n3[1]) * v0 + n2[2] * n3[2] * v0 * v0)) / denom
        if f2 > 0:
            f = float(np.sqrt(f2))
    f_use = f if f is not None else (f_guess if f_guess else float(max(image_size)))
    A = np.array([[f_use, 0, u0], [0, f_use, v0], [0, 0, 1.0]])
    Ai = np.linalg.inv(A)
    B = Ai.T @ Ai
    r2 = (n2 @ B @ n2) / (n3 @ B @ n3)
    return float(np.sqrt(r2)), f


def project_rectangle(w: float, h: float, f: float, rvec_deg: tuple[float, float, float], dist: float,
                      image_size: tuple[int, int]) -> np.ndarray:
    """시험용: 너비 w, 높이 h 직사각형을 회전시켜 거리 dist에 두고 초점 거리 f 카메라로 찍은 네 꼭짓점."""
    ax, ay, az = np.deg2rad(rvec_deg)
    Rx = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)], [0, np.sin(ax), np.cos(ax)]])
    Ry = np.array([[np.cos(ay), 0, np.sin(ay)], [0, 1, 0], [-np.sin(ay), 0, np.cos(ay)]])
    Rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
    R = Rz @ Ry @ Rx
    P = np.array([[-w / 2, -h / 2, 0], [w / 2, -h / 2, 0], [w / 2, h / 2, 0], [-w / 2, h / 2, 0]])
    X = (R @ P.T).T + np.array([0, 0, dist])
    u0, v0 = image_size[0] / 2, image_size[1] / 2
    return np.stack([f * X[:, 0] / X[:, 2] + u0, f * X[:, 1] / X[:, 2] + v0], axis=1)
