"""파라미터 딜레마 재확인: 294개 격자보다 촘촘한 격자에서도 "모든 사진에 맞는 값"이 없는가?

exp_param_grid.py의 294개 격자에서는 #6과 #14의 성공 설정이 하나도 겹치지 않았다.
독립 검토에서 더 촘촘한 격자로 둘 다 성공하는 설정이 있다는 지적을 받아 직접 다시 쟀다.
- 블러: 홀수 1~15 (8가지), low: 0~150을 5씩 (31가지), high: 30~300을 10씩 (28가지), low < high
- 20장 모두 실행 (사진마다 프로세스 하나로 나눠 병렬 실행)
- logs/exp_param_fine.log, results/param_fine.csv (설정마다 성공한 사진 목록)
"""
from __future__ import annotations

import csv
import itertools
import time
from multiprocessing import Pool

import numpy as np

from common import RESULT_DIR, Tee, load_all
from config import DEFAULT
from metrics import score
from pipeline import detect

BLURS = list(range(1, 16, 2))
LOWS = list(range(0, 151, 5))
HIGHS = list(range(30, 301, 10))
COMBOS = [(b, lo, hi) for b, lo, hi in itertools.product(BLURS, LOWS, HIGHS) if lo < hi]
PAIRS = [(6, 14), (2, 17), (6, 17)]   # 294개 격자에서 성공 설정이 겹치지 않던 쌍


def run_image(i):
    images, gt = load_all()
    im, g = images[i], gt[i]
    out = np.zeros(len(COMBOS), bool)
    for j, (b, lo, hi) in enumerate(COMBOS):
        out[j] = score(detect(im, DEFAULT.with_(blur_ksize=b, canny_low=lo, canny_high=hi)).quad, g).strict
    return out


def name(c):
    return f"블러 {c[0]}, {c[1]}/{c[2]}"


def main():
    tee = Tee("exp_param_fine")
    print(f"촘촘한 격자: 블러 {BLURS[0]}~{BLURS[-1]} 홀수 {len(BLURS)}가지 x low 0~150 (5 간격) x high 30~300 (10 간격), "
          f"low < high인 {len(COMBOS)}개 설정 x 20장 = {len(COMBOS) * 20:,}번 실행")
    t0 = time.time()
    with Pool(min(16, 20)) as pool:
        S = np.stack(pool.map(run_image, range(20)))   # (20, 설정 수)
    print(f"걸린 시간 {time.time() - t0:.0f}초 (병렬)")

    per = S.sum(0)
    best = int(per.max())
    best_idx = np.flatnonzero(per == best)
    never = [i for i in range(20) if not S[i].any()]
    print(f"\n- 가장 좋은 단일 설정: {best}/20장. 이 점수를 내는 설정 {len(best_idx)}개 (예: {', '.join(name(COMBOS[j]) for j in best_idx[:5])})")
    print(f"- 사진마다 따로 고르면(오라클): {int(S.any(1).sum())}/20장")
    print(f"- 20장 모두 성공하는 설정: {'있음' if (per == 20).any() else '없음'}")
    print(f"- 어떤 설정으로도 성공하지 못한 사진: {never}")
    j_def = COMBOS.index((DEFAULT.blur_ksize, DEFAULT.canny_low, DEFAULT.canny_high))
    print(f"- 기본값 {name(COMBOS[j_def])}: {int(per[j_def])}/20장")

    print("\n## 294개 격자에서 겹치지 않던 쌍: 촘촘한 격자에서는?")
    for a, b in PAIRS:
        both = np.flatnonzero(S[a] & S[b])
        print(f"\n#{a}({int(S[a].sum())}개 설정에서 성공) & #{b}({int(S[b].sum())}개): 둘 다 성공하는 설정 {len(both)}개")
        if len(both):
            print("| 설정 | 20장 중 성공 | 성공한 사진 | 기본값(블러 7, 50/150) 대비 얻은 사진 | 잃은 사진 |")
            print("|---|---|---|---|---|")
            for j in both:
                ok = [int(x) for x in np.flatnonzero(S[:, j])]
                gain = [i for i in ok if not S[i, j_def]]
                lose = [int(i) for i in np.flatnonzero(S[:, j_def]) if not S[i, j]]
                print(f"| {name(COMBOS[j])} | {len(ok)} | {ok} | {gain} | {lose} |")

    base = S[:, j_def]
    keep = np.flatnonzero((S[base] .all(0)) & (per > per[j_def]))
    print(f"\n## 기본값이 성공한 {int(base.sum())}장을 모두 지키면서 한 장이라도 더 성공하는 설정: {len(keep)}개")
    for j in keep[:10]:
        print(f"- {name(COMBOS[j])}: {[int(x) for x in np.flatnonzero(S[:, j])]}")
    tri = np.flatnonzero(S[6] & S[14] & S[17])
    print(f"\n#6, #14, #17을 모두 성공하는 설정: {len(tri)}개")

    RESULT_DIR.mkdir(exist_ok=True)
    with open(RESULT_DIR / "param_fine.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["blur", "low", "high", "n_strict", "strict_images"])
        for j, c in enumerate(COMBOS):
            wr.writerow([*c, int(per[j]), " ".join(map(str, np.flatnonzero(S[:, j])))])
    tee.close()


if __name__ == "__main__":
    main()
