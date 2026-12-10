"""이미지 탐색적 분석 (EDA): 밝기 히스토그램과 엣지 검출 난이도.

- results/eda_stats.csv, logs/exp_eda.log
- figures/eda_histograms.png: 20장 각각의 밝기 히스토그램
- figures/eda_easy_vs_hard.png: 쉬운 5장 vs 어려운 15장 평균 히스토그램, 문서 테두리 대비와 성공 여부
- figures/eda_dark_edges.png: 같은 사진을 어둡게 만들수록 히스토그램이 좁아지고 엣지가 사라지는 과정
"""
from __future__ import annotations

import csv

import cv2
import numpy as np

from common import FIGURE_DIR, RESULT_DIR, ROWS, Tee, load_all
from config import DEFAULT
from metrics import score
from pipeline import detect
from plotting import save, setup_korean, show

COLORS = {ROWS[0]: "#2e7d32", ROWS[1]: "#6a1b9a", ROWS[2]: "#1565c0", ROWS[3]: "#c62828"}


def gray_small(img, max_side=800):
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA), s


def boundary_contrast(img, corners):
    """문서 테두리 바로 안쪽(10px 띠)과 바로 바깥쪽(10px 띠)의 평균 밝기 차, 그리고 테두리 위 기울기 크기 중앙값.
    사진 밖으로 나간 테두리는 빼고 사진 안에 보이는 테두리만 쓴다. (검출용 800px 크기 기준)"""
    g, s = gray_small(img)
    h, w = g.shape
    poly = np.round(np.asarray(corners, np.float64) * s).astype(np.int32)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [poly], 255)
    k = np.ones((21, 21), np.uint8)
    inner = cv2.subtract(mask, cv2.erode(mask, k))
    outer = cv2.subtract(cv2.dilate(mask, k), mask)
    # 사진 가장자리 10px 안쪽은 '사진 밖 테두리'와 구분이 안 되므로 뺀다
    frame = np.zeros((h, w), np.uint8)
    frame[10:-10, 10:-10] = 255
    inner = cv2.bitwise_and(inner, frame)
    outer = cv2.bitwise_and(outer, frame)
    edge_line = np.zeros((h, w), np.uint8)
    cv2.polylines(edge_line, [poly], True, 255, 3)
    edge_line = cv2.bitwise_and(edge_line, frame)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    if inner.sum() == 0 or outer.sum() == 0:
        return float("nan"), float("nan"), float("nan")
    contrast = float(g[inner > 0].mean() - g[outer > 0].mean())
    on_edge = mag[edge_line > 0]
    # 테두리 위에서 기울기가 Canny low(50)보다 작은 비율 = 엣지로 이어지기 어려운 테두리 비율
    weak = float((on_edge < DEFAULT.canny_low).mean())
    return contrast, float(np.median(on_edge)), weak


def main():
    tee = Tee("exp_eda")
    setup_korean()
    images, gt = load_all()
    stats = []
    for im, g in zip(images, gt):
        gr, _ = gray_small(im)
        sc = score(detect(im, DEFAULT).quad, g)
        p5, p50, p95 = np.percentile(gr, [5, 50, 95])
        c, gm, weak = boundary_contrast(im, g["corners"])
        mag = np.hypot(cv2.Sobel(gr, cv2.CV_32F, 1, 0), cv2.Sobel(gr, cv2.CV_32F, 0, 1))
        stats.append({
            "id": g["id"], "row": g["row"], "easy": g["row"] == ROWS[0], "mean": gr.mean(), "std": gr.std(),
            "p5": p5, "p50": p50, "p95": p95, "range_5_95": p95 - p5, "dark_lt50": (gr < 50).mean(),
            "bright_gt230": (gr > 230).mean(), "grad_mean": mag.mean(), "border_contrast": c,
            "border_grad_median": gm, "border_weak_ratio": weak, "strict": sc.strict,
            "hist": np.bincount(gr.ravel(), minlength=256) / gr.size,
        })
    RESULT_DIR.mkdir(exist_ok=True)
    keys = [k for k in stats[0] if k != "hist"]
    with open(RESULT_DIR / "eda_stats.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        wr.writeheader()
        for s in stats:
            wr.writerow({k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in s.items() if k != "hist"})

    print("## 사진별 밝기 통계 (흑백, 긴 변 800px)")
    print("| # | 조건 행 | 평균 | 표준편차 | 5~95% 범위 | 어두운 픽셀(<50) | 아주 밝은 픽셀(>230) | 테두리 안-밖 밝기 차 | 테두리 기울기 중앙값 | 테두리 중 기울기<50 비율 | 최종 판정 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for s in stats:
        print(f"| {s['id']} | {s['row']} | {s['mean']:.0f} | {s['std']:.0f} | {s['p5']:.0f}~{s['p95']:.0f} | {100 * s['dark_lt50']:.0f}% | "
              f"{100 * s['bright_gt230']:.0f}% | {s['border_contrast']:.0f} | {s['border_grad_median']:.0f} | {100 * s['border_weak_ratio']:.0f}% | "
              f"{'성공' if s['strict'] else '실패'} |")
    for name, grp in [("쉬운 5장", [s for s in stats if s["easy"]]), ("어려운 15장", [s for s in stats if not s["easy"]])]:
        print(f"\n{name}: 평균 밝기 {np.mean([s['mean'] for s in grp]):.0f}, 표준편차 {np.mean([s['std'] for s in grp]):.0f}, "
              f"5~95% 범위 {np.mean([s['range_5_95'] for s in grp]):.0f}, 어두운 픽셀 {100 * np.mean([s['dark_lt50'] for s in grp]):.1f}%, "
              f"테두리 안-밖 밝기 차 {np.nanmean([s['border_contrast'] for s in grp]):.0f}, "
              f"테두리 중 기울기<50 비율 {100 * np.nanmean([s['border_weak_ratio'] for s in grp]):.0f}%")
    ok = [s for s in stats if s["strict"]]
    ng = [s for s in stats if not s["strict"]]
    print(f"\n성공 {len(ok)}장: 테두리 안-밖 밝기 차 평균 {np.nanmean([s['border_contrast'] for s in ok]):.0f}, "
          f"테두리 중 약한 기울기 비율 평균 {100 * np.nanmean([s['border_weak_ratio'] for s in ok]):.0f}%")
    print(f"실패 {len(ng)}장: 테두리 안-밖 밝기 차 평균 {np.nanmean([s['border_contrast'] for s in ng]):.0f}, "
          f"테두리 중 약한 기울기 비율 평균 {100 * np.nanmean([s['border_weak_ratio'] for s in ng]):.0f}%")

    import matplotlib.pyplot as plt
    # 1) 20장 히스토그램
    fig, axes = plt.subplots(4, 5, figsize=(17, 11), sharex=True)
    for ax, s in zip(axes.ravel(), stats):
        ax.fill_between(range(256), s["hist"], color=COLORS[s["row"]], alpha=0.7, step="mid")
        ax.axvline(s["mean"], color="k", lw=0.8, ls="--")
        ax.set_title(f"#{s['id']} {s['row']} ({'성공' if s['strict'] else '실패'})\n평균 {s['mean']:.0f} · 표준편차 {s['std']:.0f}", fontsize=9.5)
        ax.set_yticks([])
        ax.set_xlim(0, 255)
    for ax in axes[-1]:
        ax.set_xlabel("밝기 (0 검정 ~ 255 흰색)")
    fig.suptitle("20장의 흑백 밝기 히스토그램 (점선 = 평균). 색 = 보고서 표의 조건 행", fontsize=13)
    save(fig, FIGURE_DIR / "eda_histograms.png")

    # 2) 쉬운 vs 어려운 + 테두리 대비 산점도
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(18, 5.2))
    for name, grp, col in [("쉬운 5장 (단순 배경 + 정면)", [s for s in stats if s["easy"]], "#2e7d32"),
                           ("어려운 15장", [s for s in stats if not s["easy"]], "#c62828")]:
        H = np.array([s["hist"] for s in grp])
        a1.plot(H.mean(0), color=col, label=name)
        a1.fill_between(range(256), H.min(0), H.max(0), color=col, alpha=0.12)
        C = np.cumsum(H, axis=1)
        a2.plot(C.mean(0), color=col, label=name)
    a1.set_title("평균 히스토그램 (띠 = 최소~최대)")
    a1.set_xlabel("밝기")
    a1.legend()
    a2.set_title("누적 분포: 어느 밝기 아래에 픽셀이 몇 %")
    a2.set_xlabel("밝기")
    a2.legend()
    for s in stats:
        a3.scatter(s["border_contrast"], 100 * s["border_weak_ratio"], s=60, color=COLORS[s["row"]],
                   marker="o" if s["strict"] else "x")
        off = {9: (5, 4), 2: (5, -11), 17: (-24, -4), 3: (5, 3)}.get(s["id"], (4, 3))
        a3.annotate(f"#{s['id']}", (s["border_contrast"], 100 * s["border_weak_ratio"]), fontsize=8, xytext=off, textcoords="offset points")
    for r, c in COLORS.items():
        a3.scatter([], [], color=c, label=r)
    a3.scatter([], [], color="gray", marker="o", label="성공")
    a3.scatter([], [], color="gray", marker="x", label="실패")
    a3.legend(fontsize=8)
    a3.set_xlabel("문서 테두리 안쪽 - 바깥쪽 평균 밝기")
    a3.set_ylabel("테두리 위 기울기가 Canny low(50)보다 약한 비율 (%)")
    mx = max(100 * s["border_weak_ratio"] for s in stats if s["strict"])
    a3.set_title(f"약한 테두리 비율이 높으면 실패한다 (성공은 모두 {mx:.0f}% 이하)")
    save(fig, FIGURE_DIR / "eda_easy_vs_hard.png")

    # 3) 어둡게 만들기 실험 (#4, 쉬운 사진)
    i = 4
    base = images[i].astype(np.float32)
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 2.0, base.shape).astype(np.float32)   # 센서 잡음: 밝기와 상관없이 일정하다고 가정
    factors = [1.0, 0.5, 0.25, 0.12, 0.06]
    print(f"\n## 어둡게 만들기 (#{i}): 밝기 x 배율 + 잡음(표준편차 2), Canny {DEFAULT.canny_low}/{DEFAULT.canny_high}")
    print("| 밝기 배율 | 평균 밝기 | 5~95% 범위 | 테두리 기울기 중앙값 | 엣지 픽셀 | 검출 |")
    print("|---|---|---|---|---|---|")
    fig, axes = plt.subplots(3, len(factors), figsize=(18, 10))
    for c, f in enumerate(factors):
        dark = np.clip(base * f + noise, 0, 255).astype(np.uint8)
        r = detect(dark, DEFAULT)
        sc = score(r.quad, gt[i])
        gr = r.gray
        con, gm, weak = boundary_contrast(dark, gt[i]["corners"])
        p5, p95 = np.percentile(gr, [5, 95])
        print(f"| x{f} | {gr.mean():.0f} | {p5:.0f}~{p95:.0f} | {gm:.0f} | {int((r.edges > 0).sum()):,} | {'성공' if sc.strict else ('틀림' if sc.found else '못 찾음')} |")
        show(axes[0, c], cv2.resize(dark, None, fx=0.35, fy=0.35), f"밝기 x{f}")
        axes[1, c].hist(gr.ravel(), bins=256, range=(0, 255), color="#555")
        axes[1, c].set_xlim(0, 255)
        axes[1, c].set_yticks([])
        axes[1, c].set_title(f"히스토그램: 5~95% = {p5:.0f}~{p95:.0f}", fontsize=10)
        show(axes[2, c], r.edges, f"Canny 엣지 {int((r.edges > 0).sum()):,}px · 테두리 기울기 {gm:.0f}\n검출: {'성공' if sc.strict else ('틀림' if sc.found else '못 찾음')}")
    fig.suptitle("같은 사진을 어둡게 하면: 분포가 왼쪽으로 몰려 폭이 좁아지고, 이웃 픽셀 차(기울기)도 같은 비율로 줄어 고정 임계값 아래로 떨어진다", fontsize=12.5)
    save(fig, FIGURE_DIR / "eda_dark_edges.png")
    tee.close()


if __name__ == "__main__":
    main()
