"""보너스 1: 가우시안 블러를 OpenCV 없이 NumPy만으로 구현.

컨볼루션 = 필터를 한 칸씩 옮기며 겹친 픽셀과 필터 값을 곱해 더하는 것(내적).
가우시안 필터는 좌우 대칭이라 뒤집기(엄밀한 컨볼루션)와 그냥 겹치기(상관)가 같다.

가장자리 처리: 바깥 픽셀을 거울처럼 반사한다(…c b | a b c | b a…).
OpenCV GaussianBlur의 기본 가장자리(BORDER_REFLECT_101)와 같은 방식이라 결과를 직접 비교할 수 있다.
"""
from __future__ import annotations

import numpy as np


def gaussian_kernel_1d(ksize: int, sigma: float = 0.0) -> np.ndarray:
    """1차원 가우시안 가중치. sigma<=0이면 OpenCV와 같은 식으로 정한다: 0.3*((k-1)*0.5-1)+0.8."""
    if ksize % 2 == 0 or ksize < 1:
        raise ValueError("커널 크기는 양의 홀수여야 합니다")
    if sigma <= 0:
        sigma = 0.3 * ((ksize - 1) * 0.5 - 1) + 0.8
    r = ksize // 2
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-(x ** 2) / (2 * sigma ** 2))
    return k / k.sum()


def gaussian_kernel_2d(ksize: int, sigma: float = 0.0) -> np.ndarray:
    """2차원 커널 = 1차원 커널의 바깥곱. 합이 1이라 밝기 평균이 유지된다."""
    k = gaussian_kernel_1d(ksize, sigma)
    return np.outer(k, k)


def _pad(img: np.ndarray, r: int) -> np.ndarray:
    return np.pad(img.astype(np.float64), r, mode="reflect")   # numpy 'reflect' = OpenCV REFLECT_101


def blur_loops(img: np.ndarray, ksize: int, sigma: float = 0.0) -> np.ndarray:
    """이중 for문 (출력 픽셀마다 k x k 곱셈을 직접 더한다). 느리지만 정의 그대로."""
    k = gaussian_kernel_2d(ksize, sigma)
    r = ksize // 2
    p = _pad(img, r)
    h, w = img.shape
    out = np.empty((h, w), np.float64)
    for y in range(h):
        for x in range(w):
            s = 0.0
            for dy in range(ksize):
                for dx in range(ksize):
                    s += p[y + dy, x + dx] * k[dy, dx]
            out[y, x] = s
    return out


def blur_loops_window(img: np.ndarray, ksize: int, sigma: float = 0.0) -> np.ndarray:
    """이중 for문 (픽셀 위치만 돌고, 창 안의 곱셈·합은 NumPy로). 명세의 '이중 for문 버전'에 해당."""
    k = gaussian_kernel_2d(ksize, sigma)
    r = ksize // 2
    p = _pad(img, r)
    h, w = img.shape
    out = np.empty((h, w), np.float64)
    for y in range(h):
        for x in range(w):
            out[y, x] = np.sum(p[y:y + ksize, x:x + ksize] * k)
    return out


def blur_vectorized(img: np.ndarray, ksize: int, sigma: float = 0.0) -> np.ndarray:
    """벡터화: 픽셀 대신 커널 칸(k*k개)을 돈다. 칸마다 사진 전체를 한 번에 밀어서 곱해 더한다.

    반복 횟수가 H*W(수십만)에서 k*k(49)로 줄고, 각 반복이 큰 배열 연산이라 빠르다.
    """
    k = gaussian_kernel_2d(ksize, sigma)
    r = ksize // 2
    p = _pad(img, r)
    h, w = img.shape
    out = np.zeros((h, w), np.float64)
    for dy in range(ksize):
        for dx in range(ksize):
            out += k[dy, dx] * p[dy:dy + h, dx:dx + w]
    return out


def blur_separable(img: np.ndarray, ksize: int, sigma: float = 0.0) -> np.ndarray:
    """분리 가능성: 2차원 가우시안 = 가로 1차원 블러 후 세로 1차원 블러. 곱셈 k*k → 2k번."""
    k = gaussian_kernel_1d(ksize, sigma)
    r = ksize // 2
    p = _pad(img, r)
    h, w = img.shape
    tmp = np.zeros((h + 2 * r, w), np.float64)
    for i in range(ksize):
        tmp += k[i] * p[:, i:i + w]
    out = np.zeros((h, w), np.float64)
    for i in range(ksize):
        out += k[i] * tmp[i:i + h, :]
    return out


def blur_strided(img: np.ndarray, ksize: int, sigma: float = 0.0) -> np.ndarray:
    """완전 벡터화: sliding_window_view로 (H, W, k, k) 창 묶음을 만들고 einsum으로 커널과 내적."""
    k = gaussian_kernel_2d(ksize, sigma)
    p = _pad(img, ksize // 2)
    win = np.lib.stride_tricks.sliding_window_view(p, (ksize, ksize))
    return np.einsum("ijkl,kl->ij", win, k)


def to_uint8(x: np.ndarray) -> np.ndarray:
    """OpenCV처럼 반올림해 0..255로 자른다."""
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)
