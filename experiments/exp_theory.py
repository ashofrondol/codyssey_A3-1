"""README "왜 이렇게 구현했나: 단계별 이론" 절의 그림과 보조 숫자.

앱과 같은 코드(src/pipeline.py 등)를 그대로 돌려 단계별 중간 결과를 한 장에 모으고,
각 단계의 "다른 선택지와 비교" 숫자를 계산한다. 앱 코드와 기존 결과(logs/, results/의 다른 파일)는 바꾸지 않는다.

- figures/theory_stages.png : #7(성공), #6(그림자, 기본값 실패), #6(Canny 25/75로 성공)이 단계마다 어떻게 바뀌는지
- logs/exp_theory.log
"""
from __future__ import annotations

import csv
import time

import cv2
import numpy as np

from common import FIGURE_DIR, RESULT_DIR, Tee, load_all
from config import DEFAULT
from geometry import order_points, output_size
from metrics import score
from pipeline import detect, draw_quad, scan
from plotting import save, setup_korean, show


def grad_l1(img: np.ndarray) -> np.ndarray:
    """Canny 안에서 쓰는 것과 같은 기울기 크기 |gx| + |gy| (Sobel 3x3)."""
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    return np.abs(gx) + np.abs(gy)


def count_strict(images, gt, params) -> tuple[int, list[int], float]:
    ok, ms = [], []
    for im, g in zip(images, gt):
        t = time.perf_counter()
        r = detect(im, params)
        ms.append((time.perf_counter() - t) * 1000)
        if score(r.quad, g).strict:
            ok.append(g["id"])
    return len(ok), ok, float(np.median(ms))


def main():
    tee = Tee("exp_theory")
    setup_korean()
    import matplotlib.pyplot as plt
    images, gt = load_all()
    p = DEFAULT

    # ---------- 1) 단계별 그림 ----------
    cases = [(7, p, "#7 영수증 (기본값, 성공)"),
             (6, p, "#6 그림자 (기본값, 실패)"),
             (6, p.with_(canny_low=25, canny_high=75), "#6 그림자 (Canny 25/75, 성공)")]
    cols = ["① 축소 (긴 변 800)", "② 흑백", "③ 블러 7×7", "④ 기울기 크기\n|gx|+|gy| (Canny 안)",
            "⑤ Canny\n(NMS + 히스테리시스)", "⑥ 3×3 팽창", "⑦ 윤곽선 → 볼록 껍질\n면적 ≥ 10%, 상위 10개",
            "⑧ approxPolyDP 2%\n→ 볼록 4점", "⑨ 투시 변환", "⑩ 적응형 이진화"]
    fig, axes = plt.subplots(len(cases), len(cols), figsize=(26, 8.4))
    for row, (i, params, label) in enumerate(cases):
        r = scan(images[i], params)
        sc = score(r.quad, gt[i])
        g = grad_l1(r.blurred)
        gvis = np.clip(g / 300 * 255, 0, 255).astype(np.uint8)   # 300 이상은 흰색으로 눌러 보이게
        cont = r.small.copy()
        cv2.drawContours(cont, r.search.contours[: params.top_k], -1, (255, 200, 0), 2)
        if r.search.quad is not None:
            quad = draw_quad(r.small, r.search.quad, (0, 0, 255), 3, labels=False)
        else:
            quad = r.small.copy()
        blank = np.full((300, 220), 255, np.uint8)
        panels = [r.small, r.gray, r.blurred, gvis, r.edges, r.edges_closed, cont, quad,
                  r.warped if r.warped is not None else blank, r.scanned if r.scanned is not None else blank]
        for col, (ax, img) in enumerate(zip(axes[row], panels)):
            show(ax, img, cols[col] if row == 0 else "", fontsize=10)
        axes[row][0].text(-0.08, 0.5, label, transform=axes[row][0].transAxes, rotation=90, ha="right", va="center",
                          fontsize=11)
        n_big = len(r.search.contours)
        axes[row][4].set_xlabel(f"엣지 {int((r.edges > 0).sum()):,}px", fontsize=9)
        axes[row][4].axis("on"); axes[row][4].set_xticks([]); axes[row][4].set_yticks([])
        axes[row][6].set_xlabel(f"윤곽선 {r.search.n_all}개 중 통과 {n_big}개", fontsize=9)
        axes[row][6].axis("on"); axes[row][6].set_xticks([]); axes[row][6].set_yticks([])
        if r.found:
            verdict = f"최대 꼭짓점 오차 {100 * sc.max_err_ratio:.1f}% (≤ 2% 성공)" if sc.strict else \
                f"오차 {100 * sc.max_err_ratio:.1f}% (실패)"
        else:
            verdict = "4점 볼록 사각형 없음 → 못 찾음"
            for ax in axes[row][8:]:
                ax.text(0.5, 0.5, "결과 없음", ha="center", va="center", fontsize=11, transform=ax.transAxes)
        axes[row][7].set_xlabel(verdict, fontsize=9)
        axes[row][7].axis("on"); axes[row][7].set_xticks([]); axes[row][7].set_yticks([])
        print(f"[그림] {label}: 엣지 {int((r.edges > 0).sum())}px → 팽창 {int((r.edges_closed > 0).sum())}px, "
              f"윤곽선 {r.search.n_all}개 → 면적 통과 {n_big}개, 거절 {[(k, why) for _, k, why in r.search.rejected]}, "
              f"판정: {verdict}")
    fig.suptitle("단계별 중간 결과: 같은 코드를 성공 사진(#7)과 실패 사진(#6)에 돌린 것. "
                 "#6은 Canny 50/150에서 위·오른쪽 테두리가 끊겨 사각형이 닫히지 않고, 25/75로 낮추면 이어진다", y=1.0, fontsize=13)
    save(fig, FIGURE_DIR / "theory_stages.png")

    # ---------- 2) 단계별 비교 숫자 ----------
    print("\n## 축소: 긴 변 800 vs 축소 안 함 (원본 해상도에서 검출), 나머지 값은 기본값")
    for label, params in [("긴 변 800 (기본값)", p), ("축소 안 함", p.with_(detect_max_side=0))]:
        n, ok, med = count_strict(images, gt, params)
        print(f"- {label}: 엄격 성공 {n}/20 {ok}, 검출(전처리~윤곽선) 시간 중앙값 {med:.1f}ms")
    h, w = images[7].shape[:2]
    s = 800 / max(h, w)
    print(f"- #7 원본 {w}x{h} = {w * h:,}픽셀, 축소 {round(w * s)}x{round(h * s)} = {round(w * s) * round(h * s):,}픽셀 "
          f"({w * h / (round(w * s) * round(h * s)):.1f}배 적음)")

    print("\n## 블러: #7에서 블러 크기별 기울기 50 이상 픽셀(Canny low를 넘는 후보)과 Canny 50/150 엣지 픽셀")
    r7 = detect(images[7], p)
    for k in (1, 3, 7, 15):
        rk = detect(images[7], p.with_(blur_ksize=k))
        g = grad_l1(rk.blurred)
        print(f"- 블러 {k}: 기울기≥50 {int((g >= 50).sum()):,}px, Canny 엣지 {int((rk.edges > 0).sum()):,}px, "
              f"판정 {'성공' if score(rk.quad, gt[7]).strict else '실패'}")
    print("블러 크기별 20장 엄격 성공 (Canny 50/150 고정, results/param_grid.csv에서 셈):")
    rows = list(csv.DictReader(open(RESULT_DIR / "param_grid.csv", encoding="utf-8")))
    for k in (1, 3, 5, 7, 9, 11, 15):
        sel = [int(x["image"]) for x in rows if x["blur"] == str(k) and x["low"] == "50" and x["high"] == "150"
               and x["strict"] == "1"]
        print(f"- 블러 {k}: {len(sel)}장 {sel}")

    print("\n## Canny: #7 블러 7 뒤에서 (NMS 전 기울기 픽셀 vs Canny 결과, 임계값 하나 vs 둘)")
    g = grad_l1(r7.blurred)
    print(f"- 기울기≥50 {int((g >= 50).sum()):,}px, 기울기≥150 {int((g >= 150).sum()):,}px "
          f"(NMS·히스테리시스 전: 테두리가 여러 픽셀 두께의 띠)")
    for lo, hi, label in [(50, 150, "50/150 (기본값, 두 값)"), (150, 150, "150/150 (high 하나만)"),
                          (50, 50, "50/50 (low 하나만)")]:
        rk = detect(images[7], p.with_(canny_low=lo, canny_high=hi))
        sc = score(rk.quad, gt[7])
        print(f"- {label}: 엣지 {int((rk.edges > 0).sum()):,}px, 윤곽선 {rk.search.n_all}개, "
              f"판정 {'성공' if sc.strict else ('못 찾음' if not sc.found else '틀림')}"
              + ("" if not sc.found else f" (오차 {100 * sc.max_err_ratio:.2f}%)"))
    print("20장 전체, 임계값 하나 vs 둘 (results/param_grid.csv, 블러 7):")
    for lo, hi in [(50, 150), (150, 200), (25, 50), (0, 50)]:
        sel = [int(x["image"]) for x in rows if x["blur"] == "7" and x["low"] == str(lo) and x["high"] == str(hi)
               and x["strict"] == "1"]
        print(f"- {lo}/{hi}: {len(sel)}장 {sel}")

    print("\n## 팽창: 0번 vs 1번 (기본값) vs 3번, 20장 엄격 성공")
    for it in (0, 1, 3):
        n, ok, _ = count_strict(images, gt, p.with_(dilate_iter=it))
        print(f"- 팽창 {it}번: {n}/20 {ok}")

    print("\n## approxPolyDP: #7에서 고른 볼록 껍질의 둘레와 허용 오차")
    hull = r7.search.contours[0]
    peri = cv2.arcLength(hull, True)
    for e in (0.005, 0.01, 0.02, 0.05):
        a = cv2.approxPolyDP(hull, e * peri, True)
        print(f"- 허용 오차 둘레x{e:.1%} = {e * peri:.1f}px → 꼭짓점 {len(a)}개")
    print(f"- 껍질 점 {len(hull)}개, 둘레 {peri:.1f}px (축소 사진 800x600 기준)")

    print("\n## 투시 변환 vs 아핀: 정답 꼭짓점을 결과 직사각형에 맞출 때 꼭짓점 오차 (원본 px)")
    for i in (4, 7, 14):
        q = order_points(np.array(gt[i]["corners"], np.float32)).astype(np.float64)
        W, H = output_size(q)
        dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float64)
        # 아핀: 6개 미지수를 4점(식 8개)으로 최소제곱. 평행선은 평행선으로만 보낸다.
        A = np.hstack([q, np.ones((4, 1))])
        coef, *_ = np.linalg.lstsq(A, dst, rcond=None)
        aff_err = np.linalg.norm(A @ coef - dst, axis=1)
        # 아핀을 3점으로 정확히 맞추면 4번째 점이 얼마나 어긋나는가
        M3 = cv2.getAffineTransform(q[:3].astype(np.float32), dst[:3].astype(np.float32))
        bl = M3 @ np.array([q[3, 0], q[3, 1], 1.0])
        Mp = cv2.getPerspectiveTransform(q.astype(np.float32), dst.astype(np.float32))
        pp = cv2.perspectiveTransform(q.reshape(1, 4, 2).astype(np.float32), Mp)[0]
        per_err = np.linalg.norm(pp - dst, axis=1)
        top, bottom = np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3])
        print(f"- #{i} ({gt[i]['angle']}): 위 변 {top:.0f}px / 아래 변 {bottom:.0f}px, 결과 {W}x{H}. "
              f"아핀 최소제곱 최대 오차 {aff_err.max():.1f}px, 아핀 3점 맞춤 시 좌하 오차 {np.linalg.norm(bl - dst[3]):.1f}px, "
              f"투시 최대 오차 {per_err.max():.4f}px")
    tee.close()


if __name__ == "__main__":
    main()
