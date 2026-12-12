"""README "어떻게 동작하나"의 단계 '안'에서 무슨 일이 일어나는지 보여 주는 그림과 숫자.

기존 그림(theory_stages, architecture_*, binarize_compare)은 단계마다 "결과"만 보여 준다.
여기서는 같은 사진, 같은 src/ 코드, 같은 기본 파라미터로 단계 안의 계산을 꺼내 그린다.
앱 코드와 기존 결과(logs/, results/, figures/의 다른 파일)는 바꾸지 않는다.

- figures/mech_gray.png            : R·G·B 세 채널 → 0.299R + 0.587G + 0.114B, 픽셀 두 개의 계산
- figures/mech_blur.png            : 앱이 실제로 쓰는 7×7 가우시안 가중치, 블러 전후 숫자, 한 줄 밝기 프로필
- figures/mech_canny_grad_nms.png  : Canny ① 기울기 크기와 방향(화살표), ② NMS로 띠 → 1픽셀 선
- figures/mech_canny_hysteresis.png: Canny ③ 강한/약한 엣지, 이어져 살아남은 약한 엣지와 버려진 것 (#7 vs #6)
- figures/mech_dilate.png          : 3×3 팽창이 실제 끊긴 곳(#14)을 잇는 모습
- figures/mech_contours.png        : 윤곽선(볼록 껍질) 면적 순 막대그래프, 10% 기준선, 상위 10개
- figures/mech_approx.png          : Douglas–Peucker가 점을 줄여 가는 과정, 허용 오차 0.5%·2%·5% 비교
- figures/mech_warp_inverse.png    : 투시 변환의 역사상(결과 픽셀 → 원본 위치), 쌍선형 보간 2×2
- figures/mech_adaptive.png        : #6 그림자를 가로지르는 한 줄에서 전역 Otsu 기준선 vs 주변 평균 - C
- logs/exp_mechanics.log

Canny의 NMS·히스테리시스 중간 결과는 cv2.Canny에서 꺼낼 수 없어서, OpenCV 4.x/5.x의 canny.cpp와 같은 규칙
(Sobel 3×3, BORDER_REPLICATE, 기울기 크기 |gx|+|gy|, 22.5도 단위 방향, 기울기 > low 후보, > high 강한 엣지, 8방향 연결)으로
NumPy에서 다시 구현했다(설명용 재구현). 최종 결과가 cv2.Canny와 몇 % 같은지 로그에 남긴다.
"""
from __future__ import annotations

from collections import deque

import cv2
import numpy as np

from common import FIGURE_DIR, Tee, load_all
from config import DEFAULT
from geometry import order_points, output_size, warp
from pipeline import detect, scan
from plotting import rgb, save, setup_korean, show

P = DEFAULT
STRONG, KEPT, DROPPED = (230, 30, 30), (255, 210, 0), (60, 140, 255)   # RGB: 빨강, 노랑, 파랑


# ---------------------------------------------------------------- 공용 계산
def sobel16(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """cv2.Canny 안과 같은 Sobel 3×3 (16비트 정수, 가장자리 복제)."""
    gx = cv2.Sobel(img, cv2.CV_16S, 1, 0, ksize=3, borderType=cv2.BORDER_REPLICATE).astype(np.int64)
    gy = cv2.Sobel(img, cv2.CV_16S, 0, 1, ksize=3, borderType=cv2.BORDER_REPLICATE).astype(np.int64)
    return gx, gy


def canny_numpy(img: np.ndarray, low: int, high: int) -> dict:
    """설명용 Canny 재구현. 중간 결과를 모두 돌려준다.

    OpenCV canny.cpp (L2gradient=False)와 같은 규칙:
    - 크기 m = |gx| + |gy|
    - 방향: tan(22.5도)를 2^15 고정소수점으로 비교해 가로/세로/대각선 셋 중 하나로 고른다
    - 가로 방향 기울기: 왼쪽보다 크고(>) 오른쪽보다 크거나 같으면(>=) 남긴다. 세로도 위 >, 아래 >=. 대각선은 둘 다 >
    - m > low 이고 NMS를 통과하면 후보, m > high면 강한 엣지
    - 강한 엣지에서 8방향으로 이어진 후보만 최종 엣지
    """
    gx, gy = sobel16(img)
    mag = np.abs(gx) + np.abs(gy)
    H, W = mag.shape
    M = np.zeros((H + 2, W + 2), np.int64)
    M[1:-1, 1:-1] = mag               # 사진 바깥은 0 (OpenCV도 가장자리 바깥 크기를 0으로 둔다)
    c = M[1:-1, 1:-1]
    left, right, up, down = M[1:-1, :-2], M[1:-1, 2:], M[:-2, 1:-1], M[2:, 1:-1]
    ul, ur, dl, dr = M[:-2, :-2], M[:-2, 2:], M[2:, :-2], M[2:, 2:]
    shift = 15
    tg22 = int(0.4142135623730950488016887242097 * (1 << shift) + 0.5)
    ax, ay = np.abs(gx), np.abs(gy) << shift
    tg22x = ax * tg22
    tg67x = tg22x + (ax << (shift + 1))
    hor = ay < tg22x
    ver = ~hor & (ay > tg67x)
    dia = ~hor & ~ver
    opp = (gx ^ gy) < 0                # gx, gy 부호가 다르면 "/" 대각선, 같으면 "\" 대각선
    nms = (hor & (c > left) & (c >= right)) | (ver & (c > up) & (c >= down)) \
        | (dia & opp & (c > ur) & (c > dl)) | (dia & ~opp & (c > ul) & (c > dr))
    cand = nms & (c > low)
    strong = cand & (c > high)
    final = strong.copy()
    q = deque(zip(*np.nonzero(strong)))
    while q:
        y, x = q.popleft()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                yy, xx = y + dy, x + dx
                if 0 <= yy < H and 0 <= xx < W and cand[yy, xx] and not final[yy, xx]:
                    final[yy, xx] = True
                    q.append((yy, xx))
    weak = cand & ~strong
    return dict(gx=gx, gy=gy, mag=mag, nms=nms, cand=cand, strong=strong, final=final,
                kept=weak & final, dropped=weak & ~final, dir_hor=hor, dir_ver=ver)


def edge_rgb(base_gray: np.ndarray, cz: dict, dim: float = 0.35) -> np.ndarray:
    """흐린 흑백 사진 위에 강한(빨강)·살아남은 약한(노랑)·버려진 약한(파랑) 엣지를 칠한다."""
    out = np.repeat((base_gray.astype(np.float32) * dim)[..., None], 3, axis=2).astype(np.uint8)
    out[cz["dropped"]] = DROPPED
    out[cz["kept"]] = KEPT
    out[cz["strong"]] = STRONG
    return out


def zoom(img: np.ndarray, x0: int, y0: int, w: int, h: int) -> np.ndarray:
    return img[y0:y0 + h, x0:x0 + w]


def box(ax, x0, y0, w, h, color="cyan", lw=1.5):
    import matplotlib.patches as mp
    ax.add_patch(mp.Rectangle((x0 - 0.5, y0 - 0.5), w, h, fill=False, ec=color, lw=lw))


def annotate_grid(ax, arr: np.ndarray, fmt="{:d}", fontsize=7, thresh=128):
    for (yy, xx), v in np.ndenumerate(arr):
        ax.text(xx, yy, fmt.format(v), ha="center", va="center", fontsize=fontsize,
                color="black" if v >= thresh else "white")


def side_crossing_x(quad, y: float) -> float:
    """정렬된 사각형의 왼쪽 변(좌상-좌하)이 높이 y에서 지나는 x."""
    (x1, y1), (x2, y2) = quad[0], quad[3]
    return x1 + (y - y1) / (y2 - y1) * (x2 - x1)


def border_coverage(cz: dict, quad, tol: int = 4) -> list[dict]:
    """정답 사각형의 각 변을 1px씩 따라가며, 수직으로 ±tol 안에서 가장 '센' 종류를 센다.

    종류 순위: 강한 엣지 > 이어진 약한 엣지 > 버려진 약한 엣지 > NMS는 통과했지만 low 이하 > 아무것도 없음.
    """
    H, W = cz["mag"].shape
    out = []
    names = ["위", "오른쪽", "아래", "왼쪽"]
    for s in range(4):
        a, b = np.asarray(quad[s], float), np.asarray(quad[(s + 1) % 4], float)
        L = np.linalg.norm(b - a)
        d = (b - a) / L
        n = np.array([-d[1], d[0]])
        cnt = {"strong": 0, "kept": 0, "dropped": 0, "low": 0, "none": 0}
        peak = []
        ts = np.arange(6, int(L) - 6)
        for t in ts:
            best, pk = "none", 0
            for o in range(-tol, tol + 1):
                x, y = np.round(a + d * t + n * o).astype(int)
                if not (0 <= x < W and 0 <= y < H):
                    continue
                pk = max(pk, int(cz["mag"][y, x]))
                for k in ("strong", "kept", "dropped"):
                    if cz[k][y, x] and ["strong", "kept", "dropped", "low", "none"].index(k) < \
                            ["strong", "kept", "dropped", "low", "none"].index(best):
                        best = k
                if best == "none" and cz["nms"][y, x]:
                    best = "low"
            cnt[best] += 1
            peak.append(pk)
        out.append(dict(name=names[s], n=len(ts), peak_median=float(np.median(peak)), **cnt))
    return out


def douglas_peucker_steps(pts: np.ndarray, eps: float):
    """닫힌 곡선의 Douglas–Peucker를 '단계(깊이)별'로 기록한다 (설명용 재구현).

    OpenCV approxPolyDP처럼, 닫힌 곡선은 서로 멀리 떨어진 두 점에서 시작해 둘로 나눈다.
    단계마다 남은 구간 전부에서 '가장 먼 점'을 찾아, ε보다 멀면 그 점을 꼭짓점으로 추가한다.
    """
    n = len(pts)
    # 시작 두 점: 0번에서 가장 먼 점 a, a에서 가장 먼 점 b (OpenCV도 비슷하게 지름에 가까운 두 점을 고른다)
    a = int(np.argmax(np.linalg.norm(pts - pts[0], axis=1)))
    b = int(np.argmax(np.linalg.norm(pts - pts[a], axis=1)))
    keep = sorted({a, b})
    segs = [(keep[0], keep[1]), (keep[1], keep[0] + n)]
    steps = [dict(keep=list(keep), tested=[])]
    while segs:
        new_segs, tested = [], []
        for s, e in segs:
            idx = [k % n for k in range(s + 1, e)]
            if not idx:
                continue
            A, B = pts[s % n], pts[e % n]
            AB = B - A
            dist = np.abs(AB[0] * (pts[idx, 1] - A[1]) - AB[1] * (pts[idx, 0] - A[0])) / max(np.linalg.norm(AB), 1e-9)
            j = int(np.argmax(dist))
            far, dmax = idx[j], float(dist[j])
            tested.append((s % n, e % n, far, dmax, dmax > eps))
            if dmax > eps:
                m = s + 1 + j
                new_segs += [(s, m), (m, e)]
                keep.append(far)
        if not tested:
            break
        steps.append(dict(keep=sorted(set(keep)), tested=tested))
        segs = new_segs
    return steps


# ---------------------------------------------------------------- 그림 1: 흑백
def fig_gray(r7, plt):
    print("\n## 1. 흑백: 0.299R + 0.587G + 0.114B (#7, 축소 사진 800×600)")
    q = r7.search.quad
    y = 300
    xb = int(round(side_crossing_x(q, y)))            # 왼쪽 테두리가 지나는 x
    x0, y0, s = xb - 30, y - 30, 60
    crop = zoom(r7.small, x0, y0, s, s)
    gray = zoom(r7.gray, x0, y0, s, s)
    pix = [("책상", xb - 15, y), ("종이", xb + 15, y)]
    fig, axes = plt.subplots(1, 6, figsize=(21, 4.4), gridspec_kw=dict(width_ratios=[1.25, 1, 1, 1, 1, 1.35]))
    show(axes[0], r7.small, f"#7 축소 사진, 확대할 곳 {s}×{s}px", fontsize=11)
    box(axes[0], x0, y0, s, s, "cyan", 2)
    names = [("R (빨강)", 2, "Reds"), ("G (초록)", 1, "Greens"), ("B (파랑)", 0, "Blues")]
    for ax, (nm, ch, cmap) in zip(axes[1:4], names):
        ax.imshow(crop[:, :, ch], cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{nm} 채널만 (밝을수록 큰 값)", fontsize=11)
        ax.axis("off")
    axes[4].imshow(gray, cmap="gray", vmin=0, vmax=255)
    axes[4].set_title("흑백 = 0.299R + 0.587G + 0.114B", fontsize=11)
    axes[4].axis("off")
    lines = []
    for ax in axes[1:5]:
        for k, (nm, px, py) in enumerate(pix):
            ax.plot(px - x0, py - y0, "o", ms=9, mfc="none", mec=("orange", "magenta")[k], mew=2)
    for k, (nm, px, py) in enumerate(pix):
        b, g, rr = (int(v) for v in r7.small[py, px])
        f = 0.299 * rr + 0.587 * g + 0.114 * b
        cvv = int(r7.gray[py, px])
        lines.append((nm, px, py, rr, g, b, f, cvv))
        print(f"- {nm} 픽셀 (x={px}, y={py}): R={rr}, G={g}, B={b} → 0.299×{rr} + 0.587×{g} + 0.114×{b} = {f:.1f} "
              f"→ cv2.cvtColor 결과 {cvv}")
    d = lines[1][7] - lines[0][7]
    chdiff = [lines[1][3 + k] - lines[0][3 + k] for k in range(3)]
    print(f"- 종이와 책상의 차이: 흑백 {d} (R {chdiff[0]}, G {chdiff[1]}, B {chdiff[2]}). 이 차이가 다음 단계(기울기)의 재료")
    axes[5].axis("off")
    txt = ""
    for nm, px, py, rr, g, b, f, cvv in lines:
        txt += (f"{nm} 픽셀 (x={px}, y={py})\n"
                f"  R={rr}, G={g}, B={b}\n"
                f"  0.299×{rr} + 0.587×{g} + 0.114×{b}\n"
                f"  = {f:.1f} → 흑백 {cvv}\n\n")
    txt += f"종이 - 책상 = {lines[1][7]} - {lines[0][7]} = {d}\n(채널별 차이: R {chdiff[0]}, G {chdiff[1]}, B {chdiff[2]})"
    axes[5].text(0.0, 0.98, txt, va="top", ha="left", fontsize=11, transform=axes[5].transAxes,
                 bbox=dict(fc="#f6f6f6", ec="#bbbbbb"))
    axes[1].text(pix[0][1] - x0, pix[0][2] - y0 - 6, "책상", color="orange", ha="center", fontsize=10)
    axes[1].text(pix[1][1] - x0, pix[1][2] - y0 - 6, "종이", color="magenta", ha="center", fontsize=10)
    fig.suptitle("② 흑백: 픽셀마다 세 숫자(R, G, B)를 가중 평균해 숫자 하나로 만든다. 초록 비중(0.587)이 가장 크다", y=1.02, fontsize=13)
    save(fig, FIGURE_DIR / "mech_gray.png")
    return xb, y


# ---------------------------------------------------------------- 그림 2: 블러
def fig_blur(r7, xb, y, plt):
    print("\n## 2. 가우시안 블러 7×7 (앱: cv2.GaussianBlur(gray, (7, 7), 0))")
    imp = np.zeros((15, 15), np.float32)
    imp[7, 7] = 1
    kern = cv2.GaussianBlur(imp, (7, 7), 0)[4:11, 4:11]          # 앱 설정 그대로 점 하나를 흐려 커널을 꺼낸다
    k1 = cv2.getGaussianKernel(7, 0).ravel()
    k14 = cv2.getGaussianKernel(7, 1.4).ravel()
    k4096 = np.round(kern * 4096).astype(int)
    print(f"- 1차원 가중치 (sigma=0 → OpenCV가 7칸 이하에 쓰는 고정 표): {np.round(k1, 6).tolist()} "
          f"= {np.round(k1 * 64, 2).tolist()} / 64")
    print(f"- 참고: sigma=1.4 공식으로 만든 값 {np.round(k14, 4).tolist()} (최대 차이 {np.abs(k1 - k14).max():.4f})")
    print(f"- 2차원 커널 = 1차원 × 1차원. 가운데 {kern[3, 3]:.4f} ({k4096[3, 3]}/4096), 모서리 {kern[0, 0]:.5f} "
          f"({k4096[0, 0]}/4096), 합 {kern.sum():.4f}. 가운데 한 칸이 모서리 한 칸의 {kern[3, 3] / kern[0, 0]:.0f}배")
    print(f"- 가운데 3×3 합 {kern[2:5, 2:5].sum():.1%}, 바깥 테두리 한 바퀴(24칸) 합 "
          f"{kern.sum() - kern[1:6, 1:6].sum():.1%}")

    gray, bl = r7.gray.astype(int), r7.blurred.astype(int)
    xs = np.arange(xb - 90, xb + 60)
    # 숫자 표: 테두리를 가로지르는 10×8
    nx0, ny0 = xb - 5, y - 4
    g_small = gray[ny0:ny0 + 8, nx0:nx0 + 10]
    b_small = bl[ny0:ny0 + 8, nx0:nx0 + 10]
    desk = slice(xb - 80, xb - 12)
    paper = slice(xb + 8, xb + 20)
    row_g, row_b = gray[y], bl[y]
    sd_g, sd_b = row_g[desk].std(), row_b[desk].std()
    jump_g, jump_b = np.abs(np.diff(row_g[desk])).max(), np.abs(np.diff(row_b[desk])).max()
    step_g = row_g[paper].mean() - row_g[desk].mean()
    step_b = row_b[paper].mean() - row_b[desk].mean()
    print(f"- 한 줄 (y={y}, x={xs[0]}~{xs[-1]}) 책상 구간 x={desk.start}~{desk.stop - 1}: 밝기 표준편차 {sd_g:.2f} → {sd_b:.2f}, "
          f"이웃 차 최대 {jump_g} → {jump_b}")
    print(f"- 같은 줄 종이 평균 - 책상 평균 (테두리 계단 높이): {step_g:.1f} → {step_b:.1f} (블러 후에도 {step_b / step_g:.0%} 남음)")
    gx_g = np.abs(np.diff(row_g[xb - 8:xb + 9])).max()
    gx_b = np.abs(np.diff(row_b[xb - 8:xb + 9])).max()
    print(f"- 테두리 부근 이웃 차 최대 {gx_g} → {gx_b} (계단이 몇 픽셀에 걸쳐 완만해짐)")

    fig = plt.figure(figsize=(21, 9.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.95], width_ratios=[1, 1.15, 1.15])
    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(k4096, cmap="viridis")
    annotate_grid(ax, k4096, fontsize=10, thresh=200)
    ax.set_title(f"앱이 쓰는 7×7 가중치 (×1/4096)\n가운데 {k4096[3, 3]}, 모서리 {k4096[0, 0]}, 합 4096", fontsize=11)
    ax.set_xticks([]), ax.set_yticks([])
    fig.colorbar(im, ax=ax, fraction=0.046)
    for col, (arr, ttl) in enumerate([(g_small, "블러 전 (흑백) 숫자"), (b_small, "블러 후 숫자")]):
        ax = fig.add_subplot(gs[0, 1 + col])
        ax.imshow(arr, cmap="gray", vmin=0, vmax=255)
        annotate_grid(ax, arr, fontsize=10)
        ax.set_title(f"{ttl}: 테두리를 가로지르는 10×8 (x={nx0}~{nx0 + 9}, y={ny0}~{ny0 + 7})", fontsize=11)
        ax.set_xticks([]), ax.set_yticks([])
    ax = fig.add_subplot(gs[1, :])
    ax.plot(xs, row_g[xs], color="#999999", lw=1.2, marker=".", ms=4, label="블러 전 (흑백)")
    ax.plot(xs, row_b[xs], color="#1f5fbf", lw=2.2, label="블러 후 (7×7)")
    ax.axvspan(desk.start, desk.stop - 1, color="#d9a066", alpha=0.18)
    ax.axvspan(paper.start, paper.stop - 1, color="#88ccee", alpha=0.25)
    ax.text((desk.start + desk.stop) / 2, row_g[desk].max() + 8,
            f"책상: 흔들림(표준편차) {sd_g:.1f} → {sd_b:.1f}\n이웃 차 최대 {jump_g} → {jump_b}", ha="center", fontsize=11)
    ax.text(paper.stop + 2, row_b[paper].mean() - 30,
            f"종이 - 책상 계단 높이\n{step_g:.0f} → {step_b:.0f} (거의 그대로)", ha="left", fontsize=11)
    ax.axvline(xb, color="k", ls=":", lw=1)
    ax.text(xb + 1, ax.get_ylim()[0] + 5, " 테두리", fontsize=10)
    ax.set_xlabel(f"x (y={y} 한 줄)", fontsize=11)
    ax.set_ylabel("밝기", fontsize=11)
    ax.legend(loc="upper left", fontsize=11)
    ax.set_title("한 줄 밝기 프로필: 작은 흔들림(잡음)은 평평해지고, 종이와 책상 사이의 큰 계단은 남는다", fontsize=12)
    fig.suptitle("③ 가우시안 블러: 픽셀마다 주변 7×7을 가운데가 무거운 가중치로 평균한다", y=1.0, fontsize=13)
    save(fig, FIGURE_DIR / "mech_blur.png")


# ---------------------------------------------------------------- 그림 3·4: Canny 기울기와 NMS
def fig_grad_nms(r7, cz7, xb, y, plt):
    print("\n## 3·4. Canny ① 기울기 ② NMS (#7 왼쪽 테두리 확대)")
    s = 28
    x0, y0 = xb - s // 2, y - s // 2
    mag = cz7["mag"][y0:y0 + s, x0:x0 + s]
    gx = cz7["gx"][y0:y0 + s, x0:x0 + s]
    gy = cz7["gy"][y0:y0 + s, x0:x0 + s]
    nms = cz7["nms"][y0:y0 + s, x0:x0 + s]
    cand = cz7["cand"][y0:y0 + s, x0:x0 + s]
    vmax = int(np.percentile(cz7["mag"], 99.9))
    n50 = int((mag > P.canny_low).sum())
    nc = int(cand.sum())
    # 한 줄 프로필
    row = cz7["mag"][y, x0:x0 + s]
    keep_row = cz7["nms"][y, x0:x0 + s] & (row > P.canny_low)
    rmax = int(row.max())
    xm = x0 + int(row.argmax())
    gxa, gya = int(cz7["gx"][y, xm]), int(cz7["gy"][y, xm])
    print(f"- 확대 {s}×{s} (x={x0}~{x0 + s - 1}, y={y0}~{y0 + s - 1}): 기울기 > {P.canny_low}인 픽셀 {n50}개(띠) → "
          f"NMS 통과 후 {nc}개(선)")
    print(f"- y={y} 한 줄 기울기 크기: {row.tolist()}")
    print(f"- 그 줄 최대 {rmax} (x={xm}, gx={gxa}, gy={gya}, |gx|+|gy|={abs(gxa) + abs(gya)}), NMS 뒤 남은 x: "
          f"{(x0 + np.nonzero(keep_row)[0]).tolist()}")
    whole50 = int((cz7["mag"] > P.canny_low).sum())
    print(f"- 사진 전체: 기울기 > {P.canny_low} {whole50:,}px → NMS 통과 & > {P.canny_low} {int(cz7['cand'].sum()):,}px "
          f"→ 히스테리시스 뒤 {int(cz7['final'].sum()):,}px")
    print("  (exp_theory.log의 46,319px는 '50 이상'을 float Sobel·기본 가장자리 처리로 센 값이라 조금 다르다. "
          "여기서는 cv2.Canny 안과 같게 '50 초과', 가장자리 복제로 셌다)")

    fig = plt.figure(figsize=(21, 10.5))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 0.62], width_ratios=[0.9, 1, 1, 1])
    ax = fig.add_subplot(gs[0, 0])
    show(ax, r7.blurred, "#7 블러 뒤 흑백, 확대할 곳", fontsize=11)
    box(ax, x0, y0, s, s, "cyan", 2)
    ax = fig.add_subplot(gs[0, 1])
    ax.imshow(r7.blurred[y0:y0 + s, x0:x0 + s], cmap="gray", vmin=0, vmax=255)
    ax.set_title(f"확대 {s}×{s}: 왼쪽 책상, 오른쪽 종이", fontsize=11)
    ax.axis("off")
    ax = fig.add_subplot(gs[0, 2])
    im = ax.imshow(mag, cmap="magma", vmin=0, vmax=vmax)
    Y, X = np.mgrid[0:s, 0:s]
    sel = (mag > P.canny_low) & ((X + Y) % 2 == 0)
    ax.quiver(X[sel], Y[sel], gx[sel], gy[sel], color="cyan", angles="xy", scale_units="xy",
              scale=np.abs(np.r_[gx[sel], gy[sel]]).max() / 1.6, width=0.006)
    ax.set_title(f"① 기울기 크기 |gx|+|gy| (색) + 방향 (화살표)\n기울기 {P.canny_low} 초과: {n50}픽셀, 몇 픽셀 두께의 띠",
                 fontsize=11)
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax = fig.add_subplot(gs[0, 3])
    vis = np.where(nms, mag, 0)
    ax.imshow(np.where(cand, mag, 0), cmap="magma", vmin=0, vmax=vmax)
    ax.contour(mag > P.canny_low, levels=[0.5], colors="#66ccff", linewidths=0.8)
    ax.set_title(f"② NMS: 화살표 방향으로 양옆보다 큰 픽셀만\n남은 픽셀 {nc}개, 1픽셀 두께 선 (파란 테두리 = ①의 띠)",
                 fontsize=11)
    ax.axis("off")
    for a in [ax for ax in fig.axes if ax.get_label() != "<colorbar>"][1:4]:
        a.axhline(y - y0, color="lime", lw=0.8, ls="--")
    del vis
    ax = fig.add_subplot(gs[1, :])
    xs = np.arange(x0, x0 + s)
    bars = ax.bar(xs, row, color=["#e8743b" if k else "#cccccc" for k in keep_row], edgecolor="#555555")
    for xx, v in zip(xs, row):
        if v > 0:
            ax.text(xx, v + 6, str(v), ha="center", fontsize=9)
    ax.axhline(P.canny_low, color="#3b6fb6", ls="--", lw=1)
    ax.axhline(P.canny_high, color="#c0392b", ls="--", lw=1)
    ax.text(xs[-1] + 0.6, P.canny_low + 3, f"low {P.canny_low}", va="bottom", fontsize=10, color="#3b6fb6")
    ax.text(xs[-1] + 0.6, P.canny_high + 3, f"high {P.canny_high}", va="bottom", fontsize=10, color="#c0392b")
    ax.set_xlim(xs[0] - 0.8, xs[-1] + 3.5)
    ax.set_ylim(0, rmax * 1.18)
    ax.set_xlabel(f"x (초록 점선 y={y} 한 줄)", fontsize=11)
    ax.set_ylabel("기울기 크기", fontsize=11)
    ax.set_title(f"같은 줄의 기울기 크기: 테두리가 여러 픽셀 띠로 퍼져 있다. NMS는 가로 방향으로 양옆보다 큰 {rmax} 한 칸(주황)만 남긴다",
                 fontsize=12)
    del bars
    fig.suptitle("④ Canny 안 ①·②: 밝기 차를 잰 뒤(기울기), 가장 센 곳만 남겨 선을 1픽셀로 깎는다 (NumPy 설명용 재구현, cv2.Canny와 일치 확인)",
                 y=1.0, fontsize=13)
    save(fig, FIGURE_DIR / "mech_canny_grad_nms.png")


# ---------------------------------------------------------------- 그림 5: 히스테리시스
def fig_hysteresis(cases, plt):
    print(f"\n## 5. Canny ③ 히스테리시스 (low {P.canny_low}, high {P.canny_high}). OpenCV는 '> low', '> high'로 비교한다")
    fig, axes = plt.subplots(2, 3, figsize=(21, 11.5), gridspec_kw=dict(width_ratios=[1.25, 1, 1.05]))
    for row, (i, r, cz, quad, zx, label) in enumerate(cases):
        ns, nk, nd = int(cz["strong"].sum()), int(cz["kept"].sum()), int(cz["dropped"].sum())
        print(f"- #{i}: 강한 엣지 {ns:,}px, 약한 엣지 {nk + nd:,}px 중 이어져 살아남음 {nk:,}px / 버려짐 {nd:,}px → "
              f"최종 {ns + nk:,}px")
        vis = edge_rgb(r.blurred, cz)
        thick = cv2.dilate(vis, np.ones((2, 2), np.uint8))   # 전체 그림에서는 1px 선이 안 보여서 2px로 굵혀 보여 줌
        ax = axes[row][0]
        ax.imshow(thick)
        ax.plot(*np.r_[quad, quad[:1]].T, color="white", lw=0.8, ls=":")
        x0, y0, w, h = zx
        box(ax, x0, y0, w, h, "white", 1.8)
        ax.set_title(f"{label}: 강한 {ns:,} / 이어진 약한 {nk:,} / 버려진 약한 {nd:,}px\n(선은 보이게 2px로 굵힘, 흰 점선 = 정답 테두리)",
                     fontsize=11)
        ax.axis("off")
        ax = axes[row][1]
        ax.imshow(zoom(vis, x0, y0, w, h), interpolation="nearest")
        qz = np.r_[quad, quad[:1]] - [x0, y0]
        ax.plot(*qz.T, color="white", lw=1, ls=":")
        ax.set_xlim(-0.5, w - 0.5), ax.set_ylim(h - 0.5, -0.5)
        ax.set_title(f"흰 상자 확대 (x={x0}~{x0 + w - 1}, y={y0}~{y0 + h - 1}, 1px 그대로)", fontsize=11)
        ax.axis("off")
        cov = border_coverage(cz, quad)
        ax = axes[row][2]
        names = [c["name"] for c in cov]
        cats = [("strong", "강한 엣지 (기울기 150 초과)", np.array(STRONG) / 255),
                ("kept", "약한 엣지 (50 초과 150 이하), 이어져 살아남음", np.array(KEPT) / 255),
                ("dropped", "약한 엣지, 버려짐", np.array(DROPPED) / 255),
                ("low", "NMS는 통과했지만 기울기 50 이하", "#bbbbbb"),
                ("none", "엣지 후보 없음", "#eeeeee")]
        left = np.zeros(4)
        for k, lab, col in cats:
            v = np.array([100 * c[k] / c["n"] for c in cov])
            ax.barh(names, v, left=left, color=col, edgecolor="#777777", label=lab)
            left += v
        for yy, c in enumerate(cov):
            ax.text(101, yy, f"기울기 중앙값 {c['peak_median']:.0f}", va="center", fontsize=10)
            print(f"  · {c['name']} 변 ({c['n']}px 따라감): 강한 {100 * c['strong'] / c['n']:.0f}%, "
                  f"이어진 약한 {100 * c['kept'] / c['n']:.0f}%, 버려진 약한 {100 * c['dropped'] / c['n']:.0f}%, "
                  f"후보 없음(≤ low 포함) {100 * (c['low'] + c['none']) / c['n']:.0f}%, 변 근처 기울기 최댓값의 중앙값 "
                  f"{c['peak_median']:.0f}")
        ax.set_xlim(0, 130)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.invert_yaxis()
        ax.set_xlabel("정답 테두리 길이 중 비율 (%), 변에서 ±4px 안의 가장 센 종류", fontsize=10)
        ax.set_title(f"#{i} 테두리 네 변이 어떤 엣지로 덮였나", fontsize=11)
        if row == 1:
            handles, labels = ax.get_legend_handles_labels()
            fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=11, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("⑤ Canny 안 ③ 히스테리시스: 빨강(확실한 엣지)에 이어진 노랑만 살리고, 빨강과 떨어진 파랑은 버린다.\n"
                 "#7은 위·오른쪽 변이 노랑뿐이어도 빨강과 이어져 살아남고, #6은 오른쪽 변이 파랑(빨강과 안 이어짐), 위 변은 기울기가 50 근처라 끊긴다",
                 y=1.02, fontsize=13)
    save(fig, FIGURE_DIR / "mech_canny_hysteresis.png")


# ---------------------------------------------------------------- 그림 6: 팽창
def find_gap(r, quad):
    """정답 테두리 근처에서 '팽창 전에는 따로, 팽창 뒤에는 하나'인 엣지 조각 두 개 중 가장 가까운 짝."""
    band = np.zeros(r.edges.shape, np.uint8)
    cv2.polylines(band, [np.round(quad).astype(np.int32)], True, 1, 15)
    n, lab, st, _ = cv2.connectedComponentsWithStats(r.edges, connectivity=8)
    _, labc = cv2.connectedComponents(r.edges_closed, connectivity=8)
    comps = [k for k in range(1, n) if st[k, 4] >= 30 and band[lab == k].mean() > 0.7]
    best = None
    for a in range(len(comps)):
        A = np.argwhere(lab == comps[a])
        for b in range(a + 1, len(comps)):
            B = np.argwhere(lab == comps[b])
            d = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1))
            k = np.unravel_index(d.argmin(), d.shape)
            pa, pb = A[k[0]], B[k[1]]
            if labc[pa[0], pa[1]] == labc[pb[0], pb[1]] and 2 <= d.min() and (best is None or d.min() < best[0]):
                best = (float(d.min()), pa, pb, comps[a], comps[b])
    return best, lab


def fig_dilate(images, gt, plt):
    i = 14
    print(f"\n## 6. 3×3 팽창 1번 (#{i}: 팽창 0번이면 실패하는 사진)")
    r = detect(images[i], P)
    r0 = detect(images[i], P.with_(dilate_iter=0))
    quad = order_points(np.array(gt[i]["corners"]) * r.scale)
    best, lab = find_gap(r, quad)
    dist, pa, pb, ca, cb = best
    cy, cx = (pa + pb) / 2
    s = 24
    x0, y0 = int(round(cx)) - s // 2, int(round(cy)) - s // 2
    raw = r.edges[y0:y0 + s, x0:x0 + s] > 0
    clo = r.edges_closed[y0:y0 + s, x0:x0 + s] > 0
    n_raw = cv2.connectedComponents(raw.astype(np.uint8), connectivity=8)[0] - 1
    n_clo = cv2.connectedComponents(clo.astype(np.uint8), connectivity=8)[0] - 1
    print(f"- 끊긴 곳: 조각 두 개의 가장 가까운 픽셀 (x={pa[1]}, y={pa[0]})와 (x={pb[1]}, y={pb[0]}), 거리 {dist:.2f}px "
          f"(빈칸 {int(round(max(abs(pa - pb)))) - 1}칸)")
    print(f"- 확대 {s}×{s} (x={x0}~{x0 + s - 1}, y={y0}~{y0 + s - 1}): 엣지 {int(raw.sum())}px, 조각 {n_raw}개 → "
          f"팽창 뒤 {int(clo.sum())}px, 조각 {n_clo}개")
    print(f"- 사진 전체 엣지 {int((r.edges > 0).sum()):,}px → 팽창 뒤 {int((r.edges_closed > 0).sum()):,}px")
    print(f"- 팽창 0번: 면적을 통과한 껍질 {len(r0.search.contours)}개, 거절 {[(k, why) for _, k, why in r0.search.rejected]}"
          f", 찾음 {r0.found} / 팽창 1번: 찾음 {r.found}")

    fig, axes = plt.subplots(1, 5, figsize=(22, 5), gridspec_kw=dict(width_ratios=[1.35, 0.55, 1, 1, 1]))
    show(axes[0], r.small, f"#{i} 축소 사진, 확대할 곳", fontsize=11)
    box(axes[0], x0, y0, s, s, "red", 2.5)
    ax = axes[1]
    ax.imshow(np.ones((3, 3)), cmap="Greens", vmin=0, vmax=1.6)
    annotate_grid(ax, np.ones((3, 3), int), fontsize=14, thresh=2)
    ax.set_title("구조 요소 3×3\n(가운데 = 지금 픽셀)", fontsize=11)
    ax.set_xticks([]), ax.set_yticks([])
    ax.plot(1, 1, "s", ms=30, mfc="none", mec="k", mew=2)
    # 조각별 색
    sub = lab[y0:y0 + s, x0:x0 + s]
    pal = {ca: (230, 80, 60), cb: (60, 130, 230)}
    col = np.zeros((s, s, 3), np.uint8)
    for k in np.unique(sub[raw]):
        col[sub == k] = pal.get(k, (170, 170, 170))
    ax = axes[2]
    ax.imshow(col, interpolation="nearest")
    ax.plot([pa[1] - x0, pb[1] - x0], [pa[0] - y0, pb[0] - y0], "y:", lw=2)
    ax.set_title(f"팽창 전: 엣지 {int(raw.sum())}px, 조각 {n_raw}개\n빨강·파랑 조각 사이 {dist:.1f}px 끊김 (노란 점선)",
                 fontsize=11)
    ax.axis("off")
    ax = axes[3]
    col2 = np.zeros((s, s, 3), np.uint8)
    col2[clo] = (140, 140, 140)
    col2[raw] = (255, 255, 255)
    ax.imshow(col2, interpolation="nearest")
    ax.set_title(f"팽창 후: 엣지 {int(clo.sum())}px, 조각 {n_clo}개\n흰색 = 원래 엣지, 회색 = 팽창으로 새로 칠한 칸", fontsize=11)
    ax.axis("off")
    show(axes[4], r.edges_closed, f"팽창 후 전체: 0번이면 못 찾고 1번이면 찾는다\n(엣지 {int((r.edges > 0).sum()):,} → "
         f"{int((r.edges_closed > 0).sum()):,}px)", fontsize=11)
    box(axes[4], x0, y0, s, s, "red", 2.5)
    for ax in axes[2:4]:
        for k in range(s + 1):
            ax.axhline(k - 0.5, color="#333333", lw=0.3)
            ax.axvline(k - 0.5, color="#333333", lw=0.3)
    fig.suptitle("⑥ 3×3 팽창: 주변 3×3 안에 엣지가 하나라도 있으면 그 칸도 엣지로 칠한다 → 1~2칸 끊긴 테두리가 이어진다",
                 y=1.03, fontsize=13)
    save(fig, FIGURE_DIR / "mech_dilate.png")


# ---------------------------------------------------------------- 그림 7: 윤곽선 고르기
def fig_contours(images, plt):
    print(f"\n## 7. 윤곽선 고르기: 볼록 껍질 면적 순 (면적 ≥ {P.min_area_ratio:.0%}, 큰 순서 {P.top_k}개까지 검사)")
    n_show = 40
    fig, axes = plt.subplots(2, 2, figsize=(21, 10.5), gridspec_kw=dict(width_ratios=[1.5, 1]))
    for row, i in enumerate((7, 14)):
        r = detect(images[i], P)
        h, w = r.edges_closed.shape
        cnts, _ = cv2.findContours(r.edges_closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        hulls = sorted((cv2.convexHull(c) for c in cnts), key=cv2.contourArea, reverse=True)
        areas = np.array([cv2.contourArea(c) / (h * w) * 100 for c in hulls])
        npass = int((areas >= P.min_area_ratio * 100).sum())
        chosen = None
        if r.search.quad is not None:
            peri_sel = [cv2.approxPolyDP(c, P.approx_eps_ratio * cv2.arcLength(c, True), True) for c in hulls[:npass]]
            chosen = next(k for k, a in enumerate(peri_sel) if len(a) == 4)
        rej = [len(cv2.approxPolyDP(c, P.approx_eps_ratio * cv2.arcLength(c, True), True)) for c in hulls[:npass]]
        print(f"- #{i}: 윤곽선 {len(hulls)}개. 면적 상위 10개(사진 대비 %): {np.round(areas[:10], 2).tolist()}")
        print(f"  10% 이상 {npass}개, 그 근사 꼭짓점 수 {rej}, 고른 것: "
              f"{'없음' if chosen is None else f'{chosen + 1}번째 (면적 {areas[chosen]:.1f}%)'}. "
              f"면적 11번째 이하 {len(hulls) - 10}개는 보지도 않는다")
        ax = axes[row][0]
        cols = ["#2e86de" if a >= P.min_area_ratio * 100 else ("#f5a623" if k < P.top_k else "#cccccc")
                for k, a in enumerate(areas[:n_show])]
        if chosen is not None:
            cols[chosen] = "#d62728"
        ax.bar(np.arange(1, n_show + 1), areas[:n_show], color=cols, edgecolor="#666666")
        ax.set_yscale("log")
        ax.set_ylim(areas[n_show - 1] * 0.7, 160)
        ax.axhline(P.min_area_ratio * 100, color="k", ls="--", lw=1.2)
        ax.text(n_show + 0.6, P.min_area_ratio * 100, " 10%\n (R4)", va="center", fontsize=10)
        ax.axvline(P.top_k + 0.5, color="#888888", ls=":", lw=1)
        ax.text(P.top_k + 0.8, 120, "← 큰 순서 10개 (R5)", fontsize=10, va="top")
        for k in range(min(npass, n_show)):
            ax.text(k + 1.5, areas[k], f"{areas[k]:.1f}%, 꼭짓점 {rej[k]}" + ("" if rej[k] == 4 else " → R6 탈락"),
                    ha="left", va="center", fontsize=10)
        ticks = [t for t in (0.1, 0.3, 1, 3, 10, 30, 100) if t >= areas[n_show - 1] * 0.7]
        ax.set_yticks(ticks, [f"{t:g}%" for t in ticks])
        ax.minorticks_off()
        ax.set_xlim(0.3, n_show + 4)
        ax.set_xlabel(f"면적 순위 (윤곽선 {len(hulls)}개 중 상위 {n_show}개)", fontsize=11)
        ax.set_ylabel("볼록 껍질 면적 / 사진 면적, 로그 눈금", fontsize=10)
        ax.set_title(f"#{i}: 10% 넘는 것 {npass}개, 그중 꼭짓점 4개인 첫 번째를 고름 (빨강). "
                     f"파랑 = 10% 넘지만 탈락, 주황 = 상위 10개지만 10% 미만", fontsize=11)
        vis = r.small.copy()
        for k in range(min(P.top_k, len(hulls)) - 1, -1, -1):
            c = hulls[k]
            if chosen is not None and k == chosen:
                color, t = (40, 40, 214), 3
            elif areas[k] >= P.min_area_ratio * 100:
                color, t = (222, 134, 46), 3
            else:
                color, t = (35, 166, 245), 2
            cv2.drawContours(vis, [c], -1, color, t, cv2.LINE_AA)
            m = c.reshape(-1, 2).mean(axis=0).astype(int)
            cv2.putText(vis, str(k + 1), (int(m[0]) - 6, int(m[1]) + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4,
                        cv2.LINE_AA)
            cv2.putText(vis, str(k + 1), (int(m[0]) - 6, int(m[1]) + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2,
                        cv2.LINE_AA)
        show(axes[row][1], vis, f"#{i} 면적 상위 10개 볼록 껍질 (숫자 = 순위)", fontsize=11)
    fig.suptitle("⑦ 윤곽선 고르기: 수백~수천 개 윤곽선을 넓이 순으로 줄 세우면, 문서는 맨 앞 한두 개 안에 있고 나머지(글자, 무늬)는 10%에 한참 못 미친다",
                 y=1.0, fontsize=13)
    save(fig, FIGURE_DIR / "mech_contours.png")


# ---------------------------------------------------------------- 그림 8: approxPolyDP
def fig_approx(r7, plt):
    print("\n## 8. 꼭짓점 근사 approxPolyDP (#7에서 고른 볼록 껍질)")
    hull = r7.search.contours[0].reshape(-1, 2).astype(float)
    peri = cv2.arcLength(r7.search.contours[0], True)
    eps = P.approx_eps_ratio * peri
    steps = douglas_peucker_steps(hull, eps)
    final = steps[-1]["keep"]
    cvq = cv2.approxPolyDP(r7.search.contours[0], eps, True).reshape(-1, 2)
    same = set(map(tuple, hull[final].astype(int))) == set(map(tuple, cvq))
    print(f"- 껍질 점 {len(hull)}개, 둘레 {peri:.1f}px, ε = 둘레 × {P.approx_eps_ratio:.0%} = {eps:.1f}px")
    for k, st in enumerate(steps):
        info = ", ".join(f"구간 {a}-{b}에서 가장 먼 점 {f} 거리 {d:.1f}px → {'추가' if ok else '버림'}"
                         for a, b, f, d, ok in st["tested"])
        print(f"- 단계 {k}: 꼭짓점 {len(st['keep'])}개 {st['keep']}" + (f" ({info})" if info else " (서로 가장 먼 두 점에서 시작)"))
    print(f"- 재구현 결과 {len(final)}개, cv2.approxPolyDP 결과 {len(cvq)}개, 같은 점인가: {same}")
    res = {}
    for e in (0.005, 0.02, 0.05):
        a = cv2.approxPolyDP(r7.search.contours[0], e * peri, True).reshape(-1, 2)
        res[e] = a
        print(f"- ε = 둘레 × {e:.1%} = {e * peri:.1f}px → 꼭짓점 {len(a)}개")

    q = r7.search.quad
    pad = 25
    xmin, ymin = (hull.min(axis=0) - pad).astype(int).clip(0)
    xmax, ymax = (hull.max(axis=0) + pad).astype(int)
    xmax, ymax = min(xmax, r7.small.shape[1]), min(ymax, r7.small.shape[0])
    bg = r7.small[ymin:ymax, xmin:xmax]
    off = np.array([xmin, ymin])
    shown = [s for s in steps]
    fig, axes = plt.subplots(2, max(len(shown), 3), figsize=(5.2 * max(len(shown), 3), 12.5))
    for k, st in enumerate(shown):
        ax = axes[0][k]
        ax.imshow(rgb(bg), alpha=0.45)
        hp = np.r_[hull, hull[:1]] - off
        ax.plot(*hp.T, "-", color="#888888", lw=1)
        ax.plot(*(hull - off).T, ".", color="#444444", ms=5)
        kp = hull[st["keep"]] - off
        ax.plot(*np.r_[kp, kp[:1]].T, "-", color="#d62728", lw=2)
        ax.plot(*kp.T, "o", color="#d62728", ms=8)
        for a, b, f, d, ok in st["tested"]:
            A, B, F = hull[a] - off, hull[b] - off, hull[f] - off
            AB = B - A
            t = np.dot(F - A, AB) / np.dot(AB, AB)
            foot = A + t * AB
            ax.plot([A[0], B[0]], [A[1], B[1]], "--", color="#555555", lw=1.2)
            ax.plot([F[0], foot[0]], [F[1], foot[1]], "-", color="#2ca02c" if ok else "#1f77b4", lw=2)
            ax.plot(*F, "*", color="#2ca02c" if ok else "#1f77b4", ms=14)
            right = F[0] > bg.shape[1] * 0.6
            ax.text(F[0] + (-8 if right else 8), F[1] - 8, f"{d:.1f}px", fontsize=11, ha="right" if right else "left",
                    color="#2ca02c" if ok else "#1f77b4",
                    bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
        ttl = "시작: 서로 가장 먼 두 점" if k == 0 else (f"단계 {k}: 구간마다 가장 먼 점의 거리를 잼\n"
                                                    f"초록 = 허용 오차 {eps:.1f}px보다 멀어 꼭짓점 추가, 파랑 = 가까워 버림\n(회색 점선 = 양 끝을 잇는 선)")
        ax.set_title(f"{ttl}\n→ 꼭짓점 {len(st['keep'])}개", fontsize=11)
        ax.axis("off")
    for k in range(len(shown), axes.shape[1]):
        axes[0][k].axis("off")
    for k, e in enumerate((0.005, 0.02, 0.05)):
        ax = axes[1][k]
        a = res[e]
        ax.imshow(rgb(bg), alpha=0.45)
        ax.plot(*(np.r_[hull, hull[:1]] - off).T, "-", color="#888888", lw=1)
        ax.plot(*(np.r_[a, a[:1]] - off).T, "-", color="#d62728" if len(a) == 4 else "#ff7f0e", lw=2.2)
        ax.plot(*(a - off).T, "o", color="#d62728" if len(a) == 4 else "#ff7f0e", ms=8)
        ok = "4개 → 사각형 후보 통과" if len(a) == 4 else f"{len(a)}개 → R6에서 탈락"
        ax.set_title(f"허용 오차 = 둘레 × {e:.1%} = {e * peri:.1f}px\n꼭짓점 {ok}" + (" (앱 기본값)" if e == P.approx_eps_ratio else ""),
                     fontsize=11)
        ax.axis("off")
    for k in range(3, axes.shape[1]):
        axes[1][k].axis("off")
    del q
    fig.text(0.5, -0.01, f"#7 볼록 껍질: 점 {len(hull)}개, 둘레 {peri:.1f}px. 윗줄은 앱 기본값(둘레의 {P.approx_eps_ratio:.0%} = "
             f"{eps:.1f}px)으로 Douglas–Peucker를 단계별로 다시 계산한 것(설명용 재구현). 결과 {len(final)}점은 "
             f"cv2.approxPolyDP 결과와 {'같다' if same else '다르다'}.", ha="center", fontsize=12)
    fig.suptitle("⑧ 꼭짓점 근사 (Douglas–Peucker): 양 끝을 잇는 선에서 가장 먼 점이 허용 오차보다 멀면 꼭짓점으로 남기고, 가까우면 사이 점을 모두 버린다",
                 y=1.0, fontsize=13)
    fig.tight_layout(h_pad=2.5)
    save(fig, FIGURE_DIR / "mech_approx.png", tight=False)
    return len(final), len(cvq), same


# ---------------------------------------------------------------- 그림 9: 투시 변환의 역사상
def fig_warp(images, plt):
    from matplotlib.patches import ConnectionPatch
    i = 7
    print(f"\n## 9. 투시 변환의 역사상과 쌍선형 보간 (#{i}, 앱이 찾은 꼭짓점, 원본 해상도)")
    r = scan(images[i], P)
    W, H = r.warped.shape[1], r.warped.shape[0]
    Minv = np.linalg.inv(r.M)
    pts = [(int(W * fx), int(H * fy)) for fx, fy in [(0.2, 0.15), (0.8, 0.15), (0.5, 0.5), (0.2, 0.85), (0.8, 0.85)]]
    # 보간 예시용 가운데 점: 가운데 둘레에서 2×2 이웃의 밝기 차가 가장 큰 곳(글씨 가장자리)을 고른다
    vv, uu = np.mgrid[int(H * 0.4):int(H * 0.6), int(W * 0.3):int(W * 0.7)]
    S = Minv @ np.stack([uu.ravel(), vv.ravel(), np.ones(uu.size)])
    sx, sy = S[0] / S[2], S[1] / S[2]
    ix, iy = np.floor(sx).astype(int), np.floor(sy).astype(int)
    G = images[i][:, :, 1].astype(int)
    rng = np.maximum.reduce([G[iy, ix], G[iy, ix + 1], G[iy + 1, ix], G[iy + 1, ix + 1]]) - \
        np.minimum.reduce([G[iy, ix], G[iy, ix + 1], G[iy + 1, ix], G[iy + 1, ix + 1]])
    mid = (np.abs(sx - ix - 0.5) < 0.3) & (np.abs(sy - iy - 0.5) < 0.3)
    k = int(np.argmax(np.where(mid, rng, -1)))
    pts[2] = (int(uu.ravel()[k]), int(vv.ravel()[k]))
    src = []
    print(f"- 결과 크기 {W}×{H}, 꼭짓점 (원본 px) {np.round(r.quad, 1).tolist()}")
    for u, v in pts:
        X, Y, Wd = Minv @ np.array([u, v, 1.0])
        src.append((X / Wd, Y / Wd, Wd))
        print(f"- 결과 (u={u}, v={v}) ← (M의 역행렬)·[u, v, 1] = [{X:.1f}, {Y:.1f}, {Wd:.4f}] → 원본 (x={X / Wd:.2f}, y={Y / Wd:.2f})")
    wv = [s[2] for s in src]
    print(f"- 세 번째 값 w는 위치마다 {min(wv):.4f} ~ {max(wv):.4f}로 달라서, 같은 결과 간격이 원본에서 다른 간격이 된다")
    top_gap = np.hypot(src[1][0] - src[0][0], src[1][1] - src[0][1])
    bot_gap = np.hypot(src[4][0] - src[3][0], src[4][1] - src[3][1])
    print(f"- 결과에서 같은 가로 간격 {pts[1][0] - pts[0][0]}px가 원본에서 위쪽 {top_gap:.1f}px, 아래쪽 {bot_gap:.1f}px")
    # 쌍선형 보간 (가운데 점 = 글씨 가장자리, 초록 채널)
    u, v = pts[2]
    x, y = src[2][0], src[2][1]
    x0, y0 = int(np.floor(x)), int(np.floor(y))
    fx, fy = x - x0, y - y0
    ch = 1
    I = images[i][y0:y0 + 2, x0:x0 + 2, ch].astype(float)
    wts = np.array([[(1 - fx) * (1 - fy), fx * (1 - fy)], [(1 - fx) * fy, fx * fy]])
    val = float((I * wts).sum())
    actual = int(r.warped[v, u, ch])
    print(f"- 쌍선형 보간 (가운데 점 = 글씨 가장자리에서 2×2 차이가 가장 큰 곳, 초록 채널): 원본 (x={x:.2f}, y={y:.2f}) → 둘레 2×2 = {I.astype(int).tolist()}, "
          f"가중치 {np.round(wts, 3).tolist()} → {val:.2f}, warpPerspective 실제 값 {actual} "
          f"(OpenCV는 가중치를 1/32 단위로 반올림해 계산)")

    fig = plt.figure(figsize=(21, 8.8))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.45, 0.75, 0.9])
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])
    ax0.imshow(rgb(images[i]))
    ax0.plot(*np.r_[r.quad, r.quad[:1]].T, "-", color="red", lw=1.5)
    ax0.set_title(f"원본 1448×1086 (빨강 = 찾은 네 꼭짓점)", fontsize=11)
    ax0.axis("off")
    ax1.imshow(rgb(r.warped))
    ax1.set_title(f"결과 {W}×{H}: 픽셀마다 '원본의 어디?'를 거꾸로 묻는다", fontsize=11)
    ax1.axis("off")
    colors = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00"]
    for k, ((uu, vv), (sx, sy, wd)) in enumerate(zip(pts, src)):
        ax1.plot(uu, vv, "o", ms=10, mfc=colors[k], mec="white", mew=1.5)
        ax0.plot(sx, sy, "o", ms=10, mfc=colors[k], mec="white", mew=1.5)
        ax1.text(uu + 12, vv - 12, f"({uu},{vv})", color=colors[k], fontsize=10,
                 bbox=dict(fc="white", ec="none", alpha=0.75, pad=1))
        ax0.text(sx + 15, sy - 15, f"({sx:.1f}, {sy:.1f})\nw={wd:.3f}", color=colors[k], fontsize=9.5,
                 bbox=dict(fc="white", ec="none", alpha=0.75, pad=1))
        con = ConnectionPatch(xyA=(uu, vv), coordsA=ax1.transData, xyB=(sx, sy), coordsB=ax0.transData,
                              arrowstyle="->", color=colors[k], lw=1.4, mutation_scale=16)
        fig.add_artist(con)
    # 2×2 보간
    ax2.imshow(I, cmap="gray", vmin=0, vmax=255, extent=(-0.5, 1.5, 1.5, -0.5))
    for (yy, xx), vv_ in np.ndenumerate(I):
        ax2.text(xx, yy - 0.12, f"{int(vv_)}", ha="center", va="center", fontsize=16,
                 color="black" if vv_ > 128 else "white")
        ax2.text(xx, yy + 0.2, f"가중치 {wts[yy, xx]:.3f}", ha="center", va="center", fontsize=11,
                 color="black" if vv_ > 128 else "white")
    ax2.plot(fx, fy, "o", ms=12, mfc=colors[2], mec="white", mew=2)
    ax2.set_xticks([0, 1], [f"x={x0}", f"x={x0 + 1}"])
    ax2.set_yticks([0, 1], [f"y={y0}", f"y={y0 + 1}"])
    ax2.set_title(f"초록 점 (x={x:.2f}, y={y:.2f})의 값 = 둘레 2×2를 거리로 섞음\n"
                  f"가로 {fx:.2f}, 세로 {fy:.2f}만큼 떨어짐 (초록 채널)", fontsize=11)
    ax2.set_xlabel(f"Σ 값×가중치 = {val:.1f} → 결과 픽셀 {actual}\n가중치 = (1-{fx:.2f} 또는 {fx:.2f}) × (1-{fy:.2f} 또는 {fy:.2f})",
                   fontsize=11)
    fig.suptitle("⑨ 투시 변환(warpPerspective)은 거꾸로 계산한다: 결과 픽셀 (u, v)마다 M의 역행렬로 원본 위치를 구하고, "
                 "그 위치가 칸 사이면 둘레 4칸을 섞는다", y=1.0, fontsize=13)
    save(fig, FIGURE_DIR / "mech_warp_inverse.png")


# ---------------------------------------------------------------- 그림 10: 적응형 이진화
def fig_adaptive(images, gt, plt):
    i = 6
    print(f"\n## 10. 적응형 이진화 한 줄 (#{i}, exp_binarize와 같이 정답 꼭짓점으로 편 사진, 블록 {P.thresh_block}, C {P.thresh_c})")
    q = order_points(np.array(gt[i]["corners"], np.float32))
    warped, _ = warp(images[i], q, output_size(q))
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    from postprocess import adaptive_binarize
    app = adaptive_binarize(warped, P.thresh_block, P.thresh_c)
    mean = cv2.GaussianBlur(gray, (P.thresh_block, P.thresh_block), 0, borderType=cv2.BORDER_REPLICATE)
    mine = np.where(gray.astype(int) > mean.astype(int) - P.thresh_c, 255, 0).astype(np.uint8)
    agree = float((mine == app).mean())
    t_otsu, otsu = cv2.threshold(cv2.GaussianBlur(gray, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    print(f"- 결과 {gray.shape[1]}×{gray.shape[0]}, 전역 Otsu 문턱값 {t_otsu:.0f} (exp_binarize와 같이 5×5 블러 뒤 Otsu). "
          f"사진 전체 검정 비율 Otsu {(otsu == 0).mean():.1%}, 적응형 {(app == 0).mean():.1%}")
    print(f"- 기준선 '주변 21×21 가우시안 평균 - C'를 직접 계산해 이진화한 것과 앱 결과의 일치 {agree:.4%}")
    # 줄 고르기: 주변 평균(배경 밝기)이 가장 크게 오르내리는 줄, 위아래 10% 여백은 제외
    Hh = gray.shape[0]
    rows = np.arange(int(Hh * 0.1), int(Hh * 0.9))
    bg = cv2.GaussianBlur(gray, (0, 0), 25)
    spread = bg[rows].max(axis=1).astype(int) - bg[rows].min(axis=1).astype(int)
    yrow = int(rows[np.argmax(spread)])
    g = gray[yrow].astype(int)
    m = mean[yrow].astype(int) - P.thresh_c
    lo_x, hi_x = int(np.argmin(bg[yrow])), int(np.argmax(bg[yrow]))
    print(f"- 고른 줄 y={yrow}: 배경(넓게 흐린) 밝기가 x={lo_x}에서 {int(bg[yrow, lo_x])}, x={hi_x}에서 {int(bg[yrow, hi_x])}")
    print(f"- 이 줄 검정 비율: 전역 Otsu {(otsu[yrow] == 0).mean():.1%}, 적응형 {(app[yrow] == 0).mean():.1%}")
    dark_paper = (g > m) & (g < t_otsu)
    print(f"- 이 줄에서 '문턱값 {t_otsu:.0f}보다 어둡지만 주변 평균 - C보다 밝은' 픽셀(그늘진 종이) {int(dark_paper.sum())}개: "
          f"Otsu는 검정, 적응형은 흰색")

    band = 18
    y0, y1 = max(0, yrow - band), min(Hh, yrow + band + 1)
    fig = plt.figure(figsize=(21, 12))
    gs = fig.add_gridspec(4, 2, height_ratios=[1, 1.25, 0.32, 0.32], width_ratios=[0.33, 1])
    ax = fig.add_subplot(gs[:, 0])
    show(ax, warped, f"#{i} 정답 꼭짓점으로 편 사진\n(초록 선 = 아래에서 보는 줄 y={yrow})", fontsize=11)
    ax.axhline(yrow, color="lime", lw=1.5)
    ax = fig.add_subplot(gs[0, 1])
    show(ax, warped[y0:y1], f"그 줄 둘레 확대 (y={y0}~{y1 - 1})", fontsize=11)
    ax.axhline(yrow - y0, color="lime", lw=1)
    ax.set_aspect("auto")
    ax = fig.add_subplot(gs[1, 1])
    xs = np.arange(len(g))
    ax.plot(xs, g, color="#555555", lw=0.9, label="밝기 (흑백)")
    ax.axhline(t_otsu, color="#d62728", lw=1.8, ls="--", label=f"전역 Otsu 문턱값 {t_otsu:.0f} (사진 전체에 하나)")
    ax.plot(xs, m, color="#1f77b4", lw=1.8, label=f"적응형 문턱값 = 주변 {P.thresh_block}×{P.thresh_block} 가우시안 평균 - {P.thresh_c}")
    ax.fill_between(xs, 0, 255, where=dark_paper, color="#ffbf00", alpha=0.18, step="mid",
                    label="문턱값보다 어둡지만 주변보다는 밝은 곳 (그늘진 종이)")
    ax.set_xlim(0, len(g) - 1)
    ax.set_ylim(0, 255)
    ax.set_ylabel("밝기", fontsize=11)
    ax.legend(loc="lower right", fontsize=10, framealpha=0.9)
    ax.set_title(f"y={yrow} 한 줄: 회색 곡선이 빨간 선 아래면 Otsu는 검정, 파란 곡선 아래면 적응형은 검정", fontsize=12)
    for row, (img, name) in enumerate([(otsu, "전역 Otsu"), (app, "적응형 (앱)")]):
        ax = fig.add_subplot(gs[2 + row, 1])
        ax.imshow(img[y0:y1], cmap="gray", vmin=0, vmax=255, aspect="auto", interpolation="nearest")
        ax.axhline(yrow - y0, color="lime", lw=0.8)
        ax.set_yticks([])
        ax.set_xticks([] if row == 0 else ax.get_xticks()[1:-1])
        ax.set_ylabel(f"{name}\n줄 검정 {(img[yrow] == 0).mean():.0%}", rotation=0, ha="right", va="center", fontsize=11)
    fig.suptitle("⑩ 적응형 이진화: 문턱값 하나(빨강)는 그늘진 종이를 통째로 검게 만들고, 주변 평균을 따라가는 문턱값(파랑)은 글씨만 검게 남긴다",
                 y=1.0, fontsize=13)
    save(fig, FIGURE_DIR / "mech_adaptive.png")


def main():
    tee = Tee("exp_mechanics")
    setup_korean()
    import matplotlib.pyplot as plt
    images, gt = load_all()
    print(f"기본 파라미터: {P.as_dict()}")

    # Canny 재구현 확인
    print("\n## 0. Canny 설명용 재구현(NumPy) vs cv2.Canny, 앱과 같은 블러 뒤 사진에서")
    czs, rs = {}, {}
    total_same = total_px = 0
    for i in range(len(images)):
        r = detect(images[i], P)
        cz = canny_numpy(r.blurred, P.canny_low, P.canny_high)
        cvm = r.edges > 0
        same = int((cz["final"] == cvm).sum())
        total_same += same
        total_px += cvm.size
        inter, union = int((cz["final"] & cvm).sum()), int((cz["final"] | cvm).sum())
        if i in (6, 7):
            czs[i], rs[i] = cz, r
        print(f"- #{i}: cv2.Canny {int(cvm.sum()):,}px, 재구현 {int(cz['final'].sum()):,}px, 픽셀 일치 {same / cvm.size:.4%}, "
              f"엣지 겹침(IoU) {inter / union:.4%}")
    print(f"- 20장 전체 픽셀 일치 {total_same / total_px:.4%} ({total_px - total_same}px 다름)")

    xb, y = fig_gray(rs[7], plt)
    fig_blur(rs[7], xb, y, plt)
    fig_grad_nms(rs[7], czs[7], xb, y, plt)
    q7 = order_points(np.array(gt[7]["corners"]) * rs[7].scale)
    q6 = order_points(np.array(gt[6]["corners"]) * rs[6].scale)
    fig_hysteresis([(7, rs[7], czs[7], q7, (540, 380, 150, 150), "#7 영수증 (성공)"),
                    (6, rs[6], czs[6], q6, (380, 30, 150, 150), "#6 그림자 (실패)")], plt)
    fig_dilate(images, gt, plt)
    fig_contours(images, plt)
    fig_approx(rs[7], plt)
    fig_warp(images, plt)
    fig_adaptive(images, gt, plt)
    tee.close()


if __name__ == "__main__":
    main()
