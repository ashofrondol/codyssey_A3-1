"""2차 미분으로 엣지 찾기: 1차 미분의 봉우리와 2차 미분의 0 통과를 비교한다.

    uv run python experiments/exp_second_derivative.py   # 1분 안쪽. logs/exp_second_derivative.log, figures/second_derivative_*.png

1. 1차원 계단: 1차 봉우리와 2차 0 통과가 같은 자리인가, 잡음은 몇 배로 커지나
2. 정답을 아는 합성 그림(기운 직선, 원, 모서리): 위치 오차, 가짜 엣지, 놓친 테두리
3. 사진 20장: 앱의 detect()와 같은 순서에서 [엣지] 자리만 바꿔 엄격 성공을 센다
4. Canny의 NMS와 "기울기 방향 2차 미분의 0 통과"가 같은 픽셀을 고르나

비교하는 방법 (문턱은 모두 Canny와 같은 눈금, 곧 Sobel 3x3의 |gx| + |gy|로 잰다)
- Canny            : 1차 미분 봉우리(NMS) + 이력 문턱
- LoG              : 가우시안 블러 뒤 라플라시안(Lxx + Lyy)이 0을 지나는 곳
- 방향 2차 미분    : 기울기 방향으로만 두 번 미분한 값이 +에서 −로 0을 지나는 곳 (라플라시안과 달리 테두리를 따라가는 방향의 휨은 넣지 않는다)
앱 코드와 기존 결과는 바꾸지 않는다. 무작위 잡음은 seed를 고정했다.
"""
from __future__ import annotations

from math import erf

import cv2
import matplotlib.pyplot as plt
import numpy as np

from common import FIGURE_DIR, Tee, load_all, mark
from config import DEFAULT
from contours import find_document_quad
from edges import canny, close_gaps
from metrics import score
from plotting import save, setup_korean
from preprocess import blur, resize_for_detection, to_gray

SIGMA_APP = 1.4  # 앱의 7x7 블러와 거의 같은 세기 (OpenCV 고정 표의 표준편차 1.37)
SIGMAS = (1.4, 2.0, 3.0, 4.0)
BLUE, RED, GREEN, GRAY = "#378ADD", "#C8442B", "#1D9E75", "#8A8A8A"


# ------------------------------------------------------------------ 엣지 연산
def smooth(gray, sigma):
    return cv2.GaussianBlur(gray.astype(np.float64), (0, 0), sigma)


def grad(s):
    """Sobel 3x3 gx, gy와 Canny 기본값과 같은 크기 |gx| + |gy|."""
    gx, gy = cv2.Sobel(s, cv2.CV_64F, 1, 0, ksize=3), cv2.Sobel(s, cv2.CV_64F, 0, 1, ksize=3)
    return gx, gy, np.abs(gx) + np.abs(gy)


def second(s):
    """가운데 차분으로 구한 2차 미분 Lxx, Lyy, Lxy."""
    k = np.array([[1.0, -2.0, 1.0]])

    def f(ker):
        return cv2.filter2D(s, cv2.CV_64F, ker)

    return f(k), f(k.T), f(np.array([[1.0, 0, -1], [0, 0, 0], [-1, 0, 1]]) / 4)


def laplacian(s):
    xx, yy, _ = second(s)
    return xx + yy


def directional(s):
    """기울기 방향 2차 미분 (gx²Lxx + 2gxgyLxy + gy²Lyy) / |g|²."""
    gx, gy, _ = grad(s)
    xx, yy, xy = second(s)
    n = gx**2 + gy**2
    return np.where(n > 1e-9, (gx**2 * xx + 2 * gx * gy * xy + gy**2 * yy) / np.maximum(n, 1e-9), 0.0)


def zero_cross(d2, s=None):
    """이웃(가로, 세로) 두 칸의 부호가 다르면 0에 더 가까운 칸을 엣지로 한다.

    s(블러한 밝기)를 주면 "어두운 쪽 +, 밝은 쪽 −"인 곳만 남긴다. 1차 미분의 골짜기(가장 완만한 곳)도
    2차 미분은 0이므로, 봉우리만 고르려면 이 조건이 필요하다.
    돌려주는 값: (엣지 참/거짓, 소수점 위치 배열 (y, x))
    """
    z = np.where(np.abs(d2) < 1e-6, 0.0, d2)
    out, pts = np.zeros(z.shape, bool), []
    h, w = z.shape
    for dy, dx in ((0, 1), (1, 0)):
        for step in (1, 2):  # 2: 가운데 칸이 정확히 0인 경우
            a, b = z[: h - dy * step, : w - dx * step], z[dy * step:, dx * step:]
            hit = a * b < 0
            if step == 2:
                hit &= z[dy: h - dy, dx: w - dx] == 0
            if s is not None:
                sa, sb = s[: h - dy * step, : w - dx * step], s[dy * step:, dx * step:]
                hit &= (a > 0) == (sb > sa)
            y, x = np.nonzero(hit)
            t = np.abs(a[y, x]) / (np.abs(a[y, x]) + np.abs(b[y, x])) * step
            pts.append(np.stack([y + dy * t, x + dx * t], 1))
            r = np.floor(t + 0.5).astype(int)
            out[y + dy * r, x + dx * r] = True
    return out, np.concatenate(pts)


def hysteresis(cand, mag, low, high):
    """후보 중 mag > high가 하나라도 있는 덩어리에서 mag > low인 픽셀을 모두 남긴다 (8방향 연결)."""
    weak = (cand & (mag > low)).astype(np.uint8)
    n, lab = cv2.connectedComponents(weak, connectivity=8)
    keep = np.zeros(n, bool)
    keep[np.unique(lab[(weak > 0) & (mag > high)])] = True
    keep[0] = False
    return keep[lab]


# ------------------------------------------------------------------ 1. 1차원
def diff12(f):
    """가운데 차분으로 구한 1차, 2차 미분 (양 끝은 0)."""
    d1, d2 = np.convolve(f, [0.5, 0, -0.5], "same"), np.convolve(f, [1, -2, 1], "same")
    d1[[0, -1]] = d2[[0, -1]] = 0
    return d1, d2


def part_1d():
    print("=== 1. 1차원 계단: 1차 미분 봉우리 = 2차 미분 0 통과 ===")
    a = np.array([100, 100, 110, 150, 190, 200, 200])
    print(f"숫자 예시: 밝기 {a.tolist()}\n  한 번 빼기 {np.diff(a).tolist()}\n  두 번 빼기 {np.diff(a, 2).tolist()}")
    x, true = np.arange(0, 80.0), 40.3

    def step(se):
        return 100 + 100 * np.array([(1 + erf((v - true) / (se * 2**0.5))) / 2 for v in x])

    print(f"\n정답 위치 {true} (픽셀 사이), 높이 100인 계단을 여러 폭으로 흐리게 한 것")
    print("계단 폭(σ) | 1차 봉우리(보간) | 2차 0 통과(보간) | 1차 최댓값 | 2차 최댓값")
    for se in (1.4, 2.0, 4.0, 8.0):
        d1, d2 = diff12(step(se))
        i = int(d1.argmax())
        l, c, r = d1[i - 1:i + 2]
        p1 = i + 0.5 * (l - r) / (l - 2 * c + r)
        j = next(k for k in range(int(d2.argmax()), 79) if d2[k] > 0 >= d2[k + 1])
        p2 = j + d2[j] / (d2[j] - d2[j + 1])
        print(f"{se:>10} | {p1:>16.3f} | {p2:>16.3f} | {d1.max():>10.2f} | {d2.max():>10.3f}")
    noise = np.random.default_rng(0).normal(0, 5, 200_000)
    print("\n평평한 곳의 잡음(표준편차 5)과 높이 100인 계단: 신호 대 잡음 = 계단의 최댓값 ÷ 잡음 표준편차")
    print("블러 σ |   밝기 | 1차 미분 | 2차 미분 | 1차 ÷ 2차")
    edge = np.where(np.arange(401) >= 200, 100.0, 0.0)
    for sg in (0, 1.4, 2.0, 3.0, 4.0):
        k = np.exp(-np.arange(-20, 21) ** 2 / (2 * sg**2)) if sg else np.array([1.0])
        e, q = np.convolve(edge, k / k.sum(), "valid"), np.convolve(noise, k / k.sum(), "valid")
        d = [np.abs(np.convolve(e, c, "valid")).max() / np.convolve(q, c, "valid").std() for c in ([0.5, 0, -0.5], [1, -2, 1])]
        print(f"{sg:>6} | {100 / q.std():>6.1f} | {d[0]:>8.1f} | {d[1]:>8.1f} | {d[0] / d[1]:>8.2f}")
    print(f"블러 없이 이웃끼리 빼면 잡음 표준편차가 한 번에 {np.diff(noise).std() / noise.std():.2f}배(√2), "
          f"두 번에 {np.diff(noise, 2).std() / noise.std():.2f}배(√6)가 된다")

    fig, axes = plt.subplots(3, 3, figsize=(13, 7.6), sharex=True)
    cols = [("뚜렷한 계단 (폭 1.4)", 1.4, 0), ("완만한 계단 (폭 4)", 4.0, 0), ("완만한 계단 + 잡음 (표준편차 3)", 4.0, 3)]
    for j, (t, se, ns) in enumerate(cols):
        f = step(se) + np.random.default_rng(1).normal(0, ns, len(x)) if ns else step(se)
        d1, d2 = diff12(f)
        for i, (v, c, yl) in enumerate([(f, "#222222", "밝기"), (d1, BLUE, "1차 미분"), (d2, RED, "2차 미분")]):
            ax = axes[i, j]
            ax.plot(x[3:-3], v[3:-3], "o-", ms=2.5, color=c)
            ax.axvline(true, color=GREEN, ls="--", lw=1)
            if i:
                ax.axhline(0, color=GRAY, lw=0.8)
            if j == 0:
                ax.set_ylabel(yl)
            if i == 0:
                ax.set_title(t, fontsize=11)
    axes[1, 0].set_xlabel("봉우리 = 계단 자리", fontsize=9)
    axes[2, 0].set_xlabel("+에서 -로 0을 지남 = 같은 자리", fontsize=9)
    axes[2, 2].set_xlabel("잡음 때문에 0을 여러 번 지난다", fontsize=9)
    fig.suptitle("같은 계단(초록 점선)을 밝기, 1차 미분, 2차 미분으로 본 것", fontsize=12)
    fig.tight_layout()
    save(fig, FIGURE_DIR / "second_derivative_1d.png")


# ------------------------------------------------------------------ 2. 합성 그림
N, SS = 200, 8
C = (N - 1) / 2 + 0.3


def shape_image(kind, r=None):
    """8배로 촘촘히 그려 평균한 그림(배경 100, 도형 200)과, 점에서 진짜 테두리까지의 부호 거리 함수(안쪽 −)."""
    th = np.deg2rad(20 if kind == "line" else 15)

    def f(y, x):
        a, b = (x - C) * np.cos(th) + (y - C) * np.sin(th), -(x - C) * np.sin(th) + (y - C) * np.cos(th)
        if kind == "line":
            return a
        if kind == "circle":
            return np.hypot(x - C, y - C) - r
        u, v = np.abs(a) - 50, np.abs(b) - 50  # 15도 돌린 정사각형, 한 변 100
        return np.hypot(np.maximum(u, 0), np.maximum(v, 0)) + np.minimum(np.maximum(u, v), 0)

    q = (np.arange(N * SS) + 0.5) / SS - 0.5
    yy, xx = np.meshgrid(q, q, indexing="ij")
    return (f(yy, xx) < 0).reshape(N, SS, N, SS).mean((1, 3)) * 100 + 100, f


def canny_subpix(s, e):
    """Canny 픽셀에서 기울기 방향 ±1칸의 기울기 크기를 재고, 포물선 꼭대기로 소수점 위치를 구한다."""
    gx, gy, _ = grad(s)
    m = np.hypot(gx, gy)
    y, x = np.nonzero(e)
    ux, uy = gx[y, x] / m[y, x], gy[y, x] / m[y, x]

    def at(k):
        return cv2.remap(m.astype(np.float32), (x + k * ux).astype(np.float32)[None],
                         (y + k * uy).astype(np.float32)[None], cv2.INTER_CUBIC)[0].astype(float)

    l, c, r = at(-1), at(0), at(1)
    den = l - 2 * c + r
    t = np.clip(np.where(den < -1e-9, 0.5 * (l - r) / np.where(den < -1e-9, den, 1), 0), -1, 1)
    return np.stack([y + t * uy, x + t * ux], 1)


def detect_all(img, sigma, low, high):
    """방법별 (픽셀 위치, 소수점 위치)."""
    s = smooth(img, sigma)
    mag = grad(s)[2]
    e = cv2.Canny(np.clip(np.rint(s), 0, 255).astype(np.uint8), low, high) > 0
    out = {"Canny": (np.argwhere(e).astype(float), canny_subpix(s, e))}
    for name, d2, need in (("LoG", laplacian(s), None), ("방향 2차", directional(s), s)):
        z, pts = zero_cross(d2, need)
        if name == "LoG":
            out["LoG 문턱 없음"] = (np.argwhere(z).astype(float), pts)
        k = hysteresis(z, mag, low, high)
        near = np.rint(pts).astype(int)  # 소수점 위치는 이력 문턱을 통과한 픽셀 옆의 것만
        ok = cv2.dilate(k.astype(np.uint8), np.ones((3, 3), np.uint8))[near[:, 0], near[:, 1]] > 0
        out[f"{name} + 이력"] = (np.argwhere(k).astype(float), pts[ok])
    return out


def part_synthetic():
    print("\n=== 2. 합성 그림 (200x200, 밝기 100 → 200, 정답 테두리를 식으로 앎) ===")
    print("위치 오차 = 정답 테두리에서 3픽셀 안에 있는 엣지의 평균 거리(px). 가짜 = 3픽셀 밖의 엣지 픽셀 수.")
    print("놓침 = 2픽셀 안에 엣지가 없는 정답 테두리의 비율. 블러 σ 1.4, 이력 문턱 50/150, seed 5개 평균, 그림 가장자리 8픽셀은 뺀다.")
    print("도형 | 잡음 | 방법 | 오차(픽셀) | 오차(소수점) | 가짜 | 놓침")

    def inner(p):
        return p[((p > 8) & (p < N - 9)).all(1)]

    for label, kind, r in [("기운 직선 20도", "line", None), ("원 반지름 40", "circle", 40), ("정사각형 15도", "square", None)]:
        img, f = shape_image(kind, r)
        yy, xx = np.mgrid[9:N - 9:0.25, 9:N - 9:0.25]
        on = np.abs(f(yy, xx)) < 0.13
        truth = np.rint(np.stack([yy[on], xx[on]])).astype(int)
        for ns in (0, 5, 10, 20):
            acc = {}
            for seed in range(5 if ns else 1):
                noisy = np.clip(np.rint(img + np.random.default_rng(seed).normal(0, ns, img.shape)), 0, 255) if ns else img
                for name, (px, sub) in detect_all(noisy, SIGMA_APP, 50, 150).items():
                    px, sub = inner(px), inner(sub)
                    dp, ds = np.abs(f(px[:, 0], px[:, 1])), np.abs(f(sub[:, 0], sub[:, 1]))
                    m = np.ones((N, N), np.uint8)
                    m[tuple(px.astype(int).T)] = 0
                    miss = (cv2.distanceTransform(m, cv2.DIST_L2, 5)[tuple(truth)] > 2).mean() * 100
                    acc.setdefault(name, []).append((dp[dp <= 3].mean(), ds[ds <= 3].mean(), (dp > 3).sum(), miss))
            for name, v in acc.items():
                q = np.mean(v, 0)
                print(f"{label} | {ns:>2} | {name:<9} | {q[0]:.3f} | {q[1]:.3f} | {q[2]:>7,.1f} | {q[3]:.1f}%")

    def three(d):
        return d["Canny"][1], d["LoG + 이력"][1], d["방향 2차 + 이력"][1]

    print("\n휘어진 테두리에서 밀리는 양 (잡음 없음, 소수점 위치의 평균 반지름 − 정답 반지름, px. +면 바깥쪽)")
    print("반지름 | 블러 σ | 1차 봉우리 | LoG | 방향 2차")
    for r in (5, 10, 20, 40):
        img, f = shape_image("circle", r)
        for sg in (1.4, 3.0):
            b = [np.mean([v for v in f(p[:, 0], p[:, 1]) if abs(v) < 4]) for p in three(detect_all(img, sg, 5, 15))]
            print(f"{r:>6} | {sg:>6} | {b[0]:>+10.3f} | {b[1]:>+.3f} | {b[2]:>+.3f}")
    print("\n직각 모서리에서 떨어진 거리 (정사각형 15도, 잡음 없음, 네 꼭짓점에서 가장 가까운 소수점 엣지까지의 평균, px)")
    print("괄호 = 엣지 점 하나하나를 정답 테두리와 비교했을 때 가장 멀리 벗어난 거리(px). + 바깥쪽, − 안쪽")
    print("블러 σ | 1차 봉우리 | LoG | 방향 2차")
    img, f = shape_image("square")
    th = np.deg2rad(15)
    cs = [np.array([C + u * np.sin(th) + v * np.cos(th), C + u * np.cos(th) - v * np.sin(th)]) for u in (-50, 50) for v in (-50, 50)]
    for sg in SIGMAS:
        cells = []
        for p in three(detect_all(img, sg, 5, 15)):
            d = f(p[:, 0], p[:, 1])
            cells.append(f"{np.mean([np.hypot(*(p - k).T).min() for k in cs]):.2f} ({d[np.abs(d).argmax()]:+.2f})")
        print(f"{sg:>6} | " + " | ".join(cells))


# ------------------------------------------------------------------ 3, 4. 사진 20장
def part_photos(images, gt):
    print("\n=== 3. 사진 20장: 엣지 단계만 바꾼 엄격 성공 (축소, 팽창, 윤곽선 규칙은 앱 기본값) ===")
    p = DEFAULT
    small = [resize_for_detection(im, p.detect_max_side) for im in images]
    gray = [to_gray(s) for s, _ in small]
    rows = []

    def judge(name, sigma, thr, masks):
        marks, ns = "", []
        for m, (_, scale), g in zip(masks, small, gt):
            e = m.astype(np.uint8) * 255
            ns.append(int((e > 0).sum()))
            s = find_document_quad(close_gaps(e, p.dilate_iter), p.min_area_ratio, p.approx_eps_ratio,
                                   p.top_k, p.use_hull, p.eps_max)
            marks += mark(score(None if s.quad is None else (s.quad / scale).astype(np.float32), g))
        rows.append((name, marks.count("S")))
        print(f"{marks.count('S'):>2}장 | 블러 {sigma} | 문턱 {thr} | {name} | 엣지 {int(np.median(ns)):,} | {marks}")

    print("기호: S 엄격 성공, v 보이는 영역만 맞음, f 찾았지만 틀림, . 못 찾음 (왼쪽부터 #0~#19). 엣지 = 픽셀 수의 중앙값")
    judge("Canny 앱 기본값", "7x7", "50/150", [canny(blur(g, p.blur_ksize), 50, 150) > 0 for g in gray])
    for sg in SIGMAS:
        S = [smooth(g, sg) for g in gray]
        M = [grad(s)[2] for s in S]
        U = [np.clip(np.rint(s), 0, 255).astype(np.uint8) for s in S]
        Z = [zero_cross(laplacian(s))[0] for s in S]
        D = [zero_cross(directional(s), s)[0] for s in S]
        judge("LoG", sg, "없음", Z)
        for t in (25, 50, 100, 150):
            judge("LoG + 기울기 문턱", sg, t, [z & (m > t) for z, m in zip(Z, M)])
        for lo, hi in ((25, 75), (50, 150)):
            judge("Canny", sg, f"{lo}/{hi}", [cv2.Canny(u, lo, hi) > 0 for u in U])
            judge("LoG + 이력 문턱", sg, f"{lo}/{hi}", [hysteresis(z, m, lo, hi) for z, m in zip(Z, M)])
            judge("방향 2차 + 이력 문턱", sg, f"{lo}/{hi}", [hysteresis(z, m, lo, hi) for z, m in zip(D, M)])
    print("\n방법별 요약 (블러 σ 4가지 × 훑은 문턱)")
    for name in ("Canny", "LoG", "LoG + 기울기 문턱", "LoG + 이력 문턱", "방향 2차 + 이력 문턱"):
        v = [n for m, n in rows if m == name]
        print(f"  {name}: 설정 {len(v)}개, 최소 {min(v)}, 중앙값 {np.median(v):g}, 최대 {max(v)}")
    print("주의: 이 20장으로 고른 '최대' 설정은 이 20장에 맞춘 값이다. 1~2장 차이로 방법의 우열을 말할 수 없다.")

    print("\n=== 4. Canny의 NMS와 방향 2차 미분 0 통과가 같은 곳을 고르나 (20장, 앱 블러, 이력 50/150) ===")
    k3 = np.ones((3, 3), np.uint8)
    res = {k: [] for k in ("Canny 엣지 중 방향 2차 엣지와 같은 픽셀", "Canny 엣지 중 방향 2차 엣지가 1픽셀 안에 있음",
                           "방향 2차 엣지 중 Canny 엣지가 1픽셀 안에 있음", "Canny 엣지 중 LoG 엣지가 1픽셀 안에 있음",
                           "LoG 엣지 중 Canny 엣지가 1픽셀 안에 있음")}

    def near(a, b):
        return (a & (cv2.dilate(b.astype(np.uint8), k3) > 0)).sum() / a.sum()

    for g in gray:
        u = blur(g, p.blur_ksize)
        s = u.astype(np.float64)
        m = grad(s)[2]
        a = canny(u, 50, 150) > 0
        b = hysteresis(zero_cross(directional(s), s)[0], m, 50, 150)
        l = hysteresis(zero_cross(laplacian(s))[0], m, 50, 150)
        for key, v in zip(res, ((a & b).sum() / a.sum(), near(a, b), near(b, a), near(a, l), near(l, a))):
            res[key].append(v)
    for key, v in res.items():
        print(f"{key}: 중앙값 {np.median(v) * 100:.1f}%, 최소 {min(v) * 100:.1f}%")

    # 그림: #7
    g = gray[7]
    s = smooth(g, SIGMA_APP)
    m, z = grad(s)[2], zero_cross(laplacian(s))[0]
    panels = [("축소 흑백 #7", g), ("Canny 50/150", canny(blur(g, 7), 50, 150)), ("LoG 0 통과, 문턱 없음", z * 255),
              ("LoG + 이력 50/150", hysteresis(z, m, 50, 150) * 255),
              ("방향 2차 + 이력 50/150", hysteresis(zero_cross(directional(s), s)[0], m, 50, 150) * 255)]
    print("\n그림 (#7, 블러 σ 1.4) 엣지 픽셀 수: " + ", ".join(f"{t} {int((im > 0).sum()):,}" for t, im in panels[1:]))
    fig, axes = plt.subplots(1, 5, figsize=(17, 5.2))
    for ax, (t, im) in zip(axes, panels):
        ax.imshow(im, cmap="gray", vmin=0, vmax=255)
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_title(t if im is g else f"{t}\n{int((im > 0).sum()):,}px", fontsize=11)
    fig.tight_layout()
    save(fig, FIGURE_DIR / "second_derivative_photo.png")


def main():
    log = Tee("exp_second_derivative")
    setup_korean()
    part_1d()
    part_synthetic()
    part_photos(*load_all())
    log.close()


if __name__ == "__main__":
    main()
