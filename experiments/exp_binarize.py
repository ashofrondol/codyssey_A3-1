"""후처리: 적응형 이진화 vs 전역 이진화(Otsu), 그림자가 있는 문서에서.

검출 성공 여부와 떼어 보려고 정답 꼭짓점으로 편 사진을 쓴다.
글씨 정답이 없으므로 '검정 픽셀 비율'을 본다. 종이는 대부분 흰색이라 정상 스캔본의 검정 비율은 10% 안팎이다.
그림자가 검정으로 뭉개지면 이 비율이 크게 오른다.
- logs/exp_binarize.log, results/binarize.csv, figures/binarize_compare.png
"""
from __future__ import annotations

import csv

import cv2
import numpy as np

from common import FIGURE_DIR, RESULT_DIR, Tee, load_all
from config import DEFAULT
from geometry import order_points, output_size, warp
from postprocess import adaptive_binarize
from plotting import save, setup_korean, show

CASES = [(4, "그림자 없음 (대조)"), (17, "줄무늬 그림자"), (6, "나뭇잎 그림자·햇빛 얼룩"), (12, "문서 절반을 가르는 강한 그림자")]
BLOCKS = [(11, 10), (21, 10), (51, 10), (101, 10)]


def main():
    tee = Tee("exp_binarize")
    setup_korean()
    images, gt = load_all()
    rows = []
    vis = []
    print("| 사진 | 상황 | 전역 Otsu 검정 비율 | " + " | ".join(f"적응형 블록 {b}, C {c}" for b, c in BLOCKS) + " |")
    print("|---|---|---|" + "---|" * len(BLOCKS))
    for i, label in CASES:
        q = order_points(np.array(gt[i]["corners"], np.float32))
        warped, _ = warp(images[i], q, output_size(q))
        gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        _, otsu = cv2.threshold(cv2.GaussianBlur(gray, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        r_otsu = float((otsu == 0).mean())
        ad = {}
        for b, c in BLOCKS:
            ad[(b, c)] = adaptive_binarize(warped, b, c)
        rs = [float((ad[k] == 0).mean()) for k in BLOCKS]
        print(f"| #{i} | {label} | {r_otsu:.1%} | " + " | ".join(f"{r:.1%}" for r in rs) + " |")
        rows.append([i, label, r_otsu, *rs])
        vis.append((i, label, warped, otsu, ad[(DEFAULT.thresh_block, DEFAULT.thresh_c)], ad[(101, 10)]))
    print(f"\n앱 기본값: 블록 {DEFAULT.thresh_block}, C {DEFAULT.thresh_c}. 전역 Otsu는 사진 전체에 문턱값 하나를 쓰므로 "
          "그림자 진 종이가 통째로 검정이 된다(#6 53%). 그림자가 없는 #4에서도 연한 표 선과 체크 상자가 흰색으로 사라진다. "
          "적응형은 주변 평균과 비교해서 그림자 속 글씨도 남는다. 블록을 101로 키우면 블록 안에 그림자 경계가 들어와 "
          "경계를 따라 검은 띠가 남는다(그림의 #17, #12).")

    with open(RESULT_DIR / "binarize.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["id", "case", "black_otsu", *[f"black_adaptive_b{b}_c{c}" for b, c in BLOCKS]])
        wr.writerows(rows)

    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(vis), 4, figsize=(15, 4.6 * len(vis)))
    for row, (i, label, w, o, a, a101) in zip(axes, vis):
        show(row[0], w, f"#{i} {label}\n정답 꼭짓점으로 편 컬러", fontsize=11)
        show(row[1], o, f"전역 Otsu: 검정 {(o == 0).mean():.0%}", fontsize=11)
        show(row[2], a, f"적응형 블록 {DEFAULT.thresh_block} (앱 기본): 검정 {(a == 0).mean():.0%}", fontsize=11)
        show(row[3], a101, f"적응형 블록 101: 검정 {(a101 == 0).mean():.0%}", fontsize=11)
    fig.suptitle("그림자 위 글씨: 전역 이진화는 그림자를 통째로 검게 만들고, 적응형은 주변과 비교해 글씨만 남긴다", y=1.0)
    save(fig, FIGURE_DIR / "binarize_compare.png")
    tee.close()


if __name__ == "__main__":
    main()
