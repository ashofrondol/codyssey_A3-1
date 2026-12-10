"""보너스 1: NumPy 가우시안 블러 — 이중 for문 vs 벡터화 속도와 정확도.

- logs/exp_bonus_conv.log, results/bonus_conv.csv, figures/bonus_conv_speed.png
"""
from __future__ import annotations

import csv
import time

import cv2
import numpy as np

from common import FIGURE_DIR, RESULT_DIR, Tee, load_all
from conv_numpy import (blur_loops, blur_loops_window, blur_separable, blur_strided, blur_vectorized,
                        gaussian_kernel_1d, to_uint8)
from plotting import save, setup_korean

K = 7
SIGMA = 1.4   # OpenCV 공식으로 7x7의 기본 sigma: 0.3*((7-1)*0.5-1)+0.8 = 1.4


def timeit(fn, *a, repeat=3):
    ts = []
    for _ in range(repeat):
        t = time.perf_counter()
        out = fn(*a)
        ts.append(time.perf_counter() - t)
    return min(ts), out


def main():
    tee = Tee("exp_bonus_conv")
    setup_korean()
    images, _ = load_all()
    gray_full = cv2.cvtColor(images[4], cv2.COLOR_BGR2GRAY)
    print(f"커널 {K}x{K}, sigma {SIGMA}, 가장자리 = 반사(REFLECT_101). 시간은 3번 중 가장 빠른 값.")
    print(f"OpenCV 기본 sigma 공식: 0.3*((k-1)*0.5-1)+0.8 = {0.3 * ((K - 1) * 0.5 - 1) + 0.8:.2f}")
    k_ours = gaussian_kernel_1d(K, 0)
    k_cv = cv2.getGaussianKernel(K, 0).ravel()
    print(f"주의: sigma=0을 주면 OpenCV는 k<=7에서 식 대신 고정 표를 쓴다. 7x7 표 {np.round(k_cv, 5).tolist()} vs 식 {np.round(k_ours, 5).tolist()} "
          f"(최대 차 {np.abs(k_ours - k_cv).max():.4f}). 그래서 비교는 sigma를 {SIGMA}로 정해서 한다.")

    methods = [
        ("이중 for문 (픽셀마다 k*k 곱셈도 for문)", blur_loops, [64, 128]),
        ("이중 for문 (픽셀마다 창 하나를 NumPy로)", blur_loops_window, [64, 128, 256]),
        ("벡터화 (커널 칸 49번만 반복)", blur_vectorized, [64, 128, 256, 512, "full"]),
        ("분리 가능 (가로 7번 + 세로 7번)", blur_separable, [64, 128, 256, 512, "full"]),
        ("sliding_window_view + einsum", blur_strided, [64, 128, 256, 512, "full"]),
        ("cv2.GaussianBlur (참고)", None, [64, 128, 256, 512, "full"]),
    ]
    rows = []
    times = {}
    for name, fn, sizes in methods:
        for sz in sizes:
            img = gray_full if sz == "full" else cv2.resize(gray_full, (sz, sz), interpolation=cv2.INTER_AREA)
            label = f"{img.shape[1]}x{img.shape[0]}"
            ref = cv2.GaussianBlur(img.astype(np.float64), (K, K), SIGMA)
            ref8 = cv2.GaussianBlur(img, (K, K), SIGMA)
            if fn is None:
                t, out = timeit(lambda x: cv2.GaussianBlur(x, (K, K), SIGMA), img)
                err, match = 0.0, 1.0
            else:
                t, out = timeit(fn, img, K, SIGMA, repeat=1 if fn is blur_loops else 3)
                err = float(np.abs(out - ref).max())
                match = float((to_uint8(out) == ref8).mean())
            times[(name, label)] = t
            rows.append([name, label, t * 1000, err, match])
    print("\n| 방법 | 사진 크기 | 시간 (ms) | float 결과와 OpenCV(float) 최대 차 | uint8로 반올림 후 OpenCV(uint8)와 같은 픽셀 |")
    print("|---|---|---|---|---|")
    for name, label, ms, err, match in rows:
        print(f"| {name} | {label} | {ms:,.2f} | {err:.1e} | {100 * match:.1f}% |")
    lab = "128x128"
    tl = times[(methods[0][0], lab)]
    print(f"\n{lab}에서 이중 for문(순수 Python) 대비 속도: " + ", ".join(
        f"{n} {tl / times[(n, lab)]:,.0f}배" for n, _, _ in methods[1:] if (n, lab) in times))
    full = f"{gray_full.shape[1]}x{gray_full.shape[0]}"
    tv = times[(methods[2][0], full)]
    # 이중 for문은 크기에 비례(픽셀 수)하므로 128x128 시간으로 원본 크기를 추정
    est = times[(methods[0][0], lab)] * (gray_full.size / (128 * 128))
    print(f"원본 {full}: 벡터화 {tv * 1000:.1f}ms. 이중 for문(순수 Python)은 128x128 시간에서 픽셀 수 비례로 추정하면 약 {est:.0f}초")
    print("uint8 결과가 OpenCV와 100% 같지 않은 이유: OpenCV는 8비트 사진을 고정소수점 정수 커널로 계산해 반올림이 0.5 근처에서 1 차이 날 수 있다. "
          "float로 계산한 값끼리는 1e-12 수준으로 같다.")

    RESULT_DIR.mkdir(exist_ok=True)
    with open(RESULT_DIR / "bonus_conv.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["method", "size", "ms", "max_abs_diff_float", "uint8_match"])
        for r in rows:
            wr.writerow([r[0], r[1], round(r[2], 3), r[3], round(r[4], 4)])

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(13, 5.5))
    for name, fn, sizes in methods:
        xs, ys = [], []
        for sz in sizes:
            img_side = gray_full.size if sz == "full" else sz * sz
            label = full if sz == "full" else f"{sz}x{sz}"
            xs.append(img_side)
            ys.append(times[(name, label)] * 1000)
        ax.plot(xs, ys, marker="o", label=name)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("픽셀 수 (로그)")
    ax.set_ylabel("시간 ms (로그)")
    sp = [tl / times[(n, lab)] for n, _, _ in methods[2:5]]
    ax.set_title(f"가우시안 블러 {K}x{K} 구현별 시간 ({lab} 기준: NumPy 벡터화 {min(sp):.0f}~{max(sp):.0f}배, "
                 f"OpenCV {tl / times[(methods[5][0], lab)]:,.0f}배 빠름)", fontsize=11)
    ax.grid(alpha=0.3, which="both")
    # 로그 눈금을 10^-1 같은 수식 대신 보통 숫자로 (한글 글꼴에서 수식 마이너스가 깨지는 것 방지)
    from matplotlib.ticker import FuncFormatter
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.legend(fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    save(fig, FIGURE_DIR / "bonus_conv_speed.png")
    tee.close()


if __name__ == "__main__":
    main()
