"""SVD 저랭크 근사로 블러를 대신하면 어떻게 되나: 가우시안 블러와 같은 조건으로 비교한다.

    uv run python experiments/exp_svd_vs_blur.py      # 약 1분. logs/exp_svd_vs_blur.log, figures/svd_vs_blur.png

앱의 detect()와 같은 순서(긴 변 800 축소 → 흑백 → [평활] → Canny 50/150 → 팽창 → 윤곽선 규칙)에서
[평활] 자리만 바꾼다. SVD는 흑백 사진 행렬 A = UΣVᵀ에서 특이값 상위 k개만 남긴 A_k = U_k Σ_k V_kᵀ를 쓴다.
앱 코드와 기존 결과는 바꾸지 않는다.
"""
from __future__ import annotations

import time

import cv2
import matplotlib.pyplot as plt
import numpy as np

from common import FIGURE_DIR, Tee, load_all
from config import DEFAULT
from contours import find_document_quad
from edges import canny, close_gaps
from metrics import score
from plotting import save, setup_korean
from preprocess import blur, resize_for_detection, to_gray

KS = (5, 10, 20, 50, 100)


def svd_lowrank(gray: np.ndarray, k: int) -> np.ndarray:
    """특이값 상위 k개로 다시 만든 사진(uint8)."""
    U, s, Vt = np.linalg.svd(gray.astype(np.float64), full_matrices=False)
    return np.clip((U[:, :k] * s[:k]) @ Vt[:k], 0, 255).astype(np.uint8)


def run(images, gt, smooth, p=DEFAULT):
    ok, times, n_edges = 0, [], []
    for im, g in zip(images, gt):
        small, scale = resize_for_detection(im, p.detect_max_side)
        gray = to_gray(small)
        t = time.perf_counter()
        sm = smooth(gray)
        times.append((time.perf_counter() - t) * 1000)
        e = canny(sm, p.canny_low, p.canny_high)
        n_edges.append(int((e > 0).sum()))
        s = find_document_quad(close_gaps(e, p.dilate_iter), p.min_area_ratio, p.approx_eps_ratio,
                               p.top_k, p.use_hull, p.eps_max)
        quad = None if s.quad is None else (s.quad / scale).astype(np.float32)
        ok += score(quad, g).strict
    return ok, float(np.median(times)), int(np.median(n_edges))


def edge_rank_demo():
    """축에 나란한 계단과 기울어진 계단을 SVD로 나타내는 데 필요한 특이값 수."""
    n = 200
    yy, xx = np.mgrid[0:n, 0:n]
    out = []
    for name, a in [("축에 나란한 테두리 (세로선)", (xx > 100) * 255.0),
                    ("기울어진 테두리 (약 22도)", (xx + 0.4 * yy > 140) * 255.0)]:
        s = np.linalg.svd(a, compute_uv=False)
        e = np.cumsum(s**2) / np.sum(s**2)
        out.append((name, a, int(np.linalg.matrix_rank(a)), int(np.searchsorted(e, 0.99)) + 1))
    return out


def main():
    log = Tee("exp_svd_vs_blur")
    images, gt = load_all()
    p = DEFAULT
    print("SVD 저랭크 근사 vs 가우시안 블러 (20장, 나머지 단계는 앱 기본값 그대로)")
    print(f"{'평활 방법':<26}{'엄격 성공':>8}{'평활 시간 중앙값(ms)':>22}{'Canny 엣지 수 중앙값':>20}")
    rows = [("가우시안 블러 7x7 (현재)", lambda g: blur(g, p.blur_ksize)), ("블러 없음", lambda g: g)]
    rows += [(f"SVD 상위 {k}개", (lambda k: lambda g: svd_lowrank(g, k))(k)) for k in KS]
    for name, f in rows:
        ok, ms, ne = run(images, gt, f)
        print(f"{name:<26}{ok:>8}{ms:>22.2f}{ne:>20,}")

    print("\n원본 크기에서의 시간 (#7)")
    gray_full = to_gray(images[7])
    t = time.perf_counter()
    np.linalg.svd(gray_full.astype(np.float64), full_matrices=False)
    t_svd = (time.perf_counter() - t) * 1000
    t = time.perf_counter()
    cv2.GaussianBlur(gray_full, (7, 7), 0)
    t_blur = (time.perf_counter() - t) * 1000
    print(f"  {gray_full.shape[0]}x{gray_full.shape[1]}: SVD {t_svd:.0f} ms, GaussianBlur 7x7 {t_blur:.2f} ms")

    print("\n테두리 방향과 필요한 특이값 수 (200x200 합성 그림)")
    demo = edge_rank_demo()
    for name, _, rank, k99 in demo:
        print(f"  {name}: 랭크 {rank}, 에너지 99%에 필요한 특이값 {k99}개")

    # 그림: #7 축소 흑백의 테두리 부분 - 블러 vs SVD k=5/20/50, 위 = 평활 결과, 아래 = Canny 엣지
    setup_korean()
    small, _ = resize_for_detection(images[7], p.detect_max_side)
    gray = to_gray(small)
    cols = [("가우시안 블러 7×7 (현재)", blur(gray, p.blur_ksize))]
    cols += [(f"SVD 상위 {k}개", svd_lowrank(gray, k)) for k in (5, 20, 50)]
    fig, axes = plt.subplots(3, len(cols) + 1, figsize=(3.3 * (len(cols) + 1), 9.4),
                             gridspec_kw={"height_ratios": [1, 1, 0.9]})
    for j, (title, img) in enumerate(cols):
        e = canny(img, p.canny_low, p.canny_high)
        axes[0, j].imshow(img, cmap="gray", vmin=0, vmax=255)
        axes[0, j].set_title(title, fontsize=10)
        axes[1, j].imshow(e, cmap="gray")
        axes[1, j].set_title(f"Canny 엣지 {int((e > 0).sum()):,}px", fontsize=10)
    axes[0, -1].imshow(gray, cmap="gray", vmin=0, vmax=255)
    axes[0, -1].set_title("원래 흑백 (#7)", fontsize=10)
    e0 = canny(gray, p.canny_low, p.canny_high)
    axes[1, -1].imshow(e0, cmap="gray")
    axes[1, -1].set_title(f"블러 없음: 엣지 {int((e0 > 0).sum()):,}px", fontsize=10)
    for j, (name, a, rank, k99) in enumerate(demo):
        axes[2, j].imshow(a, cmap="gray")
        axes[2, j].set_title(f"{name}\n랭크 {rank}, 99%에 특이값 {k99}개", fontsize=9)
    s = np.linalg.svd(gray.astype(np.float64), compute_uv=False)
    ax = axes[2, 2]
    ax.semilogy(np.arange(1, len(s) + 1), s, color="#378ADD")
    ax.set_title("#7 흑백의 특이값 (세로 로그)", fontsize=9)
    ax.set_xlabel("순서", fontsize=8)
    for ax in list(axes[:2].ravel()) + [axes[2, 0], axes[2, 1]]:
        ax.set_xticks([]), ax.set_yticks([])
    axes[2, 3].axis("off")
    axes[2, 4].axis("off")
    fig.suptitle("SVD 저랭크 근사는 '가로·세로 줄무늬의 합'만 남긴다: 기울어진 테두리는 뭉개지거나(k 작음) 줄무늬가 새 엣지를 만든다(k 큼)",
                 fontsize=11)
    save(fig, FIGURE_DIR / "svd_vs_blur.png")
    print("\n→ figures/svd_vs_blur.png")
    log.close()


if __name__ == "__main__":
    main()
