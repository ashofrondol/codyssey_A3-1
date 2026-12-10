"""파라미터 딜레마: 모든 사진에 맞는 값 하나가 있는가?

트랙바로 조절하는 세 값(블러 커널, Canny low, Canny high)을 격자로 바꿔 가며 20장 모두에 돌린다.
규칙(R1~R8)은 최종 설정 그대로 두고 세 값만 바꾼다.
- results/param_grid.csv: (blur, low, high, 사진 번호)마다 성공 여부·오차
- logs/exp_param_grid.log
- figures/param_success_matrix.png: 사진 x 설정 성공 행렬
- figures/param_dilemma_ab.png: 사진 A의 최적값을 B에 쓰면 왜 실패하는지 (엣지 사진)
"""
from __future__ import annotations

import csv
import itertools
import time

import cv2
import numpy as np

from common import FIGURE_DIR, RESULT_DIR, Tee, load_all
from config import DEFAULT
from metrics import score
from pipeline import detect, draw_quad
from plotting import save, setup_korean, show, thumb

BLURS = [1, 3, 5, 7, 9, 11, 15]
LOWS = [0, 10, 25, 50, 75, 100, 150]
HIGHS = [30, 50, 75, 100, 150, 200, 250, 300]


def main():
    tee = Tee("exp_param_grid")
    setup_korean()
    images, gt = load_all()
    combos = [(b, lo, hi) for b, lo, hi in itertools.product(BLURS, LOWS, HIGHS) if lo < hi]
    print(f"격자: 블러 {BLURS} x low {LOWS} x high {HIGHS} 중 low < high인 {len(combos)}개 설정 x 20장 = {len(combos) * 20}번 실행")
    t0 = time.time()
    S = np.zeros((20, len(combos)), bool)
    E = np.full((20, len(combos)), np.nan)
    rows = []
    for j, (b, lo, hi) in enumerate(combos):
        p = DEFAULT.with_(blur_ksize=b, canny_low=lo, canny_high=hi)
        for i, (im, g) in enumerate(zip(images, gt)):
            sc = score(detect(im, p).quad, g)
            S[i, j] = sc.strict
            E[i, j] = 100 * sc.max_err_ratio if sc.found else np.nan
            rows.append([b, lo, hi, i, int(sc.found), int(sc.strict), int(sc.visible_ok),
                         "" if not sc.found else round(100 * sc.max_err_ratio, 2), round(sc.iou_visible, 3)])
    print(f"걸린 시간 {time.time() - t0:.0f}초")
    RESULT_DIR.mkdir(exist_ok=True)
    with open(RESULT_DIR / "param_grid.csv", "w", newline="", encoding="utf-8") as fp:
        wr = csv.writer(fp)
        wr.writerow(["blur", "low", "high", "image", "found", "strict", "visible_ok", "max_err_pct", "iou_visible"])
        wr.writerows(rows)

    per_combo = S.sum(0)
    order = np.argsort(-per_combo, kind="stable")
    best = per_combo.max()
    best_idx = [j for j in range(len(combos)) if per_combo[j] == best]
    oracle = S.any(1)
    print(f"\n## 하나의 값으로 몇 장까지 성공하나")
    print(f"- 가장 좋은 단일 설정: {best}/20장 성공. 이 점수를 내는 설정 {len(best_idx)}개 (예: " +
          ", ".join(f"blur {combos[j][0]}/low {combos[j][1]}/high {combos[j][2]}" for j in best_idx[:5]) + ")")
    d = combos.index((DEFAULT.blur_ksize, DEFAULT.canny_low, DEFAULT.canny_high))
    print(f"- 최종 기본값 blur 7/low 50/high 150: {per_combo[d]}/20장")
    print(f"- 사진마다 따로 가장 좋은 값을 고르면(오라클): {oracle.sum()}/20장 → 사진별 최적값이 단일 최적값보다 {oracle.sum() - best}장 더 많다")
    print(f"- 어떤 설정으로도 성공하지 못한 사진: {[i for i in range(20) if not oracle[i]]}")
    print(f"- 20장 모두 성공하는 설정: {'있음' if (per_combo == 20).any() else '없음'}")
    print("\n성공 장수별 설정 개수: " + ", ".join(f"{k}장 {int((per_combo == k).sum())}개" for k in range(best, -1, -1) if (per_combo == k).any()))

    print("\n## 사진별: 성공하는 설정 수와 대표 최적값")
    print("| # | 조건 행 | 성공 설정 수 / 전체 | 오차가 가장 작은 설정 (blur/low/high) | 그때 오차 |")
    print("|---|---|---|---|---|")
    best_per_img = {}
    for i in range(20):
        n = int(S[i].sum())
        if n:
            js = np.where(S[i])[0]
            jb = js[np.nanargmin(E[i, js])]
            best_per_img[i] = jb
            print(f"| {i} | {gt[i]['row']} | {n}/{len(combos)} | {combos[jb][0]}/{combos[jb][1]}/{combos[jb][2]} | {E[i, jb]:.2f}% |")
        else:
            finite = E[i][np.isfinite(E[i])]
            m = f"최소 오차 {finite.min():.1f}%" if finite.size else "사각형을 한 번도 못 찾음"
            print(f"| {i} | {gt[i]['row']} | 0/{len(combos)} | - | ({m}) |")

    # 서로 겹치지 않는 사진 쌍 찾기: A의 성공 설정과 B의 성공 설정이 하나도 안 겹치는 쌍
    ok_ids = [i for i in range(20) if S[i].any()]
    pairs = []
    for a, b in itertools.combinations(ok_ids, 2):
        inter = int((S[a] & S[b]).sum())
        pairs.append((inter, -(S[a].sum() + S[b].sum()), a, b))
    pairs.sort()
    print("\n## 성공 설정이 겹치지 않는 사진 쌍 (A에서 되는 값이 B에서는 하나도 안 됨)")
    disjoint = [(a, b) for inter, _, a, b in pairs if inter == 0]
    for a, b in disjoint[:10]:
        print(f"- #{a}({int(S[a].sum())}개) vs #{b}({int(S[b].sum())}개)")
    print(f"겹치지 않는 쌍 {len(disjoint)}개 / 성공 설정이 있는 사진 쌍 {len(pairs)}개")

    # 행렬 그림
    import matplotlib.pyplot as plt
    rows_show = list(range(20))
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(15, 8.5), gridspec_kw={"height_ratios": [1, 3]}, sharex=True)
    ax0.bar(range(len(combos)), per_combo[order], color="#4a7ab5", width=1.0)
    ax0.axhline(best, color="#c62828", ls="--", lw=1)
    ax0.text(len(combos) * 0.55, best + 1.2, f"가장 좋은 단일 설정 = {best}장  /  사진마다 다른 값(오라클) = {oracle.sum()}장", color="#c62828", fontsize=11)
    ax0.set_ylabel("성공 장수")
    ax0.set_ylim(0, max(best, oracle.sum()) + 4)
    ax0.set_title(f"설정 {len(combos)}개(블러 x Canny low x high)를 성공 장수 순으로 정렬", fontsize=12)
    ax1.imshow(S[rows_show][:, order], aspect="auto", cmap="Greens", interpolation="nearest", vmin=0, vmax=1.3)
    ax1.set_yticks(range(20))
    ax1.set_yticklabels([f"#{i} {gt[i]['row']}" for i in rows_show], fontsize=8.5)
    ax1.set_xlabel("설정 (왼쪽일수록 여러 장에서 성공)")
    ax1.set_title("초록 = 그 설정에서 엄격 성공", fontsize=11)
    save(fig, FIGURE_DIR / "param_success_matrix.png")

    # A vs B 그림: 겹치지 않는 쌍 중 하나
    if disjoint:
        a, b = disjoint[0]
        pa, pb = combos[best_per_img[a]], combos[best_per_img[b]]
        print(f"\n## A-B 예시: A = #{a}, B = #{b}")
        fig, axes = plt.subplots(2, 4, figsize=(17, 8.5))
        for r, (pname, pv) in enumerate([("A의 최적값", pa), ("B의 최적값", pb)]):
            p = DEFAULT.with_(blur_ksize=pv[0], canny_low=pv[1], canny_high=pv[2])
            for c, i in enumerate([a, b]):
                res = detect(images[i], p)
                sc = score(res.quad, gt[i])
                vis = res.small.copy()
                if res.search.quad is not None:
                    vis = draw_quad(vis, res.search.quad, (0, 0, 255), 3, labels=False)
                verdict = "성공" if sc.strict else ("틀린 사각형" if sc.found else "못 찾음")
                show(axes[r, 2 * c], thumb(res.edges_closed, 500),
                     f"#{i}에 {pname} (blur {pv[0]}, {pv[1]}/{pv[2]})\n엣지 픽셀 {int((res.edges > 0).sum()):,}개")
                show(axes[r, 2 * c + 1], thumb(vis, 500), f"#{i} 결과: {verdict}")
                print(f"- {pname} blur {pv[0]}, low {pv[1]}, high {pv[2]} → #{i}: {verdict}, 엣지 픽셀 {int((res.edges > 0).sum())}, "
                      f"면적 조건 통과 윤곽선 {len(res.search.contours)}개")
        fig.suptitle(f"사진 A(#{a})의 최적값과 사진 B(#{b})의 최적값을 서로 바꿔 쓰면", fontsize=14)
        save(fig, FIGURE_DIR / "param_dilemma_ab.png")
    tee.close()


if __name__ == "__main__":
    main()
