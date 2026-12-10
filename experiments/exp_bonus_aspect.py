"""보너스 2: 종횡비 자동 보정 — 고정 크기 vs 변 길이 vs 투영 기하(Zhang & He).

1) 가상 카메라: 비율을 아는 직사각형을 여러 각도로 찍어 세 방법의 비율 오차를 잰다.
2) 실제 사진: 종이 규격을 짐작할 수 있는 사진(A4, 명함)에서 정답 꼭짓점/검출 꼭짓점으로 비율을 구한다.
   주의: 데이터셋은 생성된 사진으로 보이며 실제 종이 크기가 공개되지 않았다. 'A4', '명함 90x50'은 문서 종류에서 짐작한 값이다.

- logs/exp_bonus_aspect.log, results/bonus_aspect_synthetic.csv, results/bonus_aspect_real.csv, figures/bonus_aspect.png
"""
from __future__ import annotations

import csv

import cv2
import numpy as np

from common import FIGURE_DIR, RESULT_DIR, Tee, load_all
from aspect import project_rectangle, ratio_projective, ratio_side_lengths
from geometry import order_points, warp
from pipeline import detect
from plotting import rgb, save, setup_korean

FIXED = 1000 / 1414   # 고정 크기(A4 세로)의 너비/높이

# (번호, 짐작한 실제 너비/높이, 근거)
REAL = [
    (4, 210 / 297, "A4 세로 신청서"),
    (18, 210 / 297, "A4 세로 확인서"),
    (17, 210 / 297, "A4 세로 보고서"),
    (10, 297 / 210, "가로 테스트 페이지(본문에 'A4 210x297' 표기)"),
    (13, 90 / 50, "한국 표준 명함 90x50mm"),   # 방향은 아래에서 정답 꼭짓점 기준으로 맞춘다
]


def warp_ratio(img, quad, ratio, height=600):
    q = order_points(quad)
    return warp(img, q, (int(round(height * ratio)), height))[0]


def main():
    tee = Tee("exp_bonus_aspect")
    setup_korean()
    RESULT_DIR.mkdir(exist_ok=True)

    # 1) 가상 카메라
    size = (1448, 1086)
    f_true = 1448.0
    print("[1] 가상 카메라: 직사각형을 회전해 찍은 뒤 비율 추정. 화면 크기 1448x1086, 실제 f=1448")
    print("| 실제 비율 (너비/높이) | 회전 (x, y, z도) | 고정 크기 | 변 길이 | 투영 기하 | 사진에서 구한 f |")
    print("|---|---|---|---|---|---|")
    rows = []
    cases = [(0.707, (0, 0, 0)), (0.707, (30, 0, 0)), (0.707, (45, 0, 10)), (0.707, (35, 25, 5)),
             (0.707, (55, 20, 0)), (1.8, (40, 0, 0)), (1.8, (50, 30, 15)), (1.414, (0, 45, 0)), (1.414, (30, 30, 30))]
    for r_true, rot in cases:
        h = 0.3
        q = project_rectangle(r_true * h, h, f_true, rot, 0.8, size)
        rs = ratio_side_lengths(q)
        rp, f = ratio_projective(q, size)
        err = lambda r: 100 * abs(r - r_true) / r_true  # noqa: E731
        print(f"| {r_true:.3f} | {rot} | {FIXED:.3f} ({err(FIXED):.0f}%) | {rs:.3f} ({err(rs):.1f}%) | "
              f"{rp:.3f} ({err(rp):.1f}%) | {'못 구함 → 긴 변 가정' if f is None else f'{f:.0f}'} |")
        rows.append([r_true, str(rot), FIXED, rs, rp, f])
    with open(RESULT_DIR / "bonus_aspect_synthetic.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["true_ratio", "rotation_deg", "fixed", "side", "projective", "f_estimated"])
        wr.writerows(rows)
    print("읽는 법: 괄호 안은 실제 비율 대비 오차. 두 방향으로 기울면 f를 사진에서 구할 수 있어 투영 기하가 정확히 맞힌다. "
          "한 방향으로만 기울면(마주 보는 변 한 쌍이 평행) f를 구할 수 없어 긴 변을 f로 가정하는데, 가정이 실제와 같으면 맞는다.")

    # 1b) 꼭짓점 잡음에 대한 민감도: 실제 검출/손 표시 꼭짓점에는 몇 px 오차가 있다
    rng = np.random.default_rng(0)
    print("\n[1b] 꼭짓점에 가우시안 잡음(표준편차 px)을 더했을 때 비율 오차 중앙값 / 90% 값 (200회)")
    print("| 실제 비율 | 회전 | 잡음 | 변 길이 | 투영 기하 | f를 못 구한 비율 |")
    print("|---|---|---|---|---|---|")
    noise_rows = []
    for r_true, rot in [(0.707, (35, 25, 5)), (1.8, (50, 30, 15)), (0.707, (10, 8, 0))]:
        q0 = project_rectangle(r_true * 0.3, 0.3, f_true, rot, 0.8, size)
        for sd in (0, 2, 5, 10):
            es, ep, nf = [], [], 0
            for _ in range(200):
                q = q0 + rng.normal(0, sd, q0.shape)
                es.append(100 * abs(ratio_side_lengths(q) - r_true) / r_true)
                rp, f = ratio_projective(q, size)
                ep.append(100 * abs(rp - r_true) / r_true)
                nf += f is None
            print(f"| {r_true:.3f} | {rot} | {sd} | {np.median(es):.1f} / {np.percentile(es, 90):.1f} | "
                  f"{np.median(ep):.1f} / {np.percentile(ep, 90):.1f} | {nf / 2:.0f}% |")
            noise_rows.append([r_true, str(rot), sd, np.median(es), np.percentile(es, 90), np.median(ep), np.percentile(ep, 90), nf / 200])
    with open(RESULT_DIR / "bonus_aspect_noise.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["true_ratio", "rotation_deg", "noise_sd_px", "side_med", "side_p90", "proj_med", "proj_p90", "f_fail_rate"])
        wr.writerows(noise_rows)
    print("읽는 법: 사각형 크기는 약 500px. 잡음 10px(변 길이의 2%)까지는 강하게 기운 경우 투영 기하가 변 길이 방법보다 여전히 낫다. "
          "기울기가 작으면(10도) 소실점이 멀어 f를 못 구하는 경우가 늘고(28%), 두 방법 차이가 거의 없다.")

    # 2) 실제 사진
    images, gt = load_all()
    print("\n[2] 실제 사진 (짐작한 규격 대비 오차 %)")
    print("| 사진 | 짐작한 규격 | 꼭짓점 | 고정 크기 | 변 길이 | 투영 기하 | f |")
    print("|---|---|---|---|---|---|---|")
    real_rows = []
    for i, r_true, why in REAL:
        img = images[i]
        hgt, wid = img.shape[:2]
        det = detect(img)
        # 결과 사진의 '위 변'은 order_points가 고른 좌상→우상 변이다. 명함처럼 비스듬히 놓이면 짧은 변이 위로 올 수 있으므로
        # 짐작한 비율의 방향(가로/세로)을 정답 꼭짓점의 변 길이 방향에 맞춘다. 고정 크기는 늘 A4 세로(0.707)다.
        if (ratio_side_lengths(np.array(gt[i]["corners"])) > 1) != (r_true > 1):
            r_true = 1 / r_true
        srcs = [("정답", np.array(gt[i]["corners"], np.float64))]
        if det.found:
            srcs.append(("검출", det.quad.astype(np.float64)))
        for src, q in srcs:
            rs = ratio_side_lengths(q)
            rp, f = ratio_projective(q, (wid, hgt))
            fixed = FIXED
            e = lambda r: 100 * abs(r - r_true) / r_true  # noqa: E731
            print(f"| #{i} | {why} ({r_true:.3f}) | {src} | {e(fixed):.1f} | {e(rs):.1f} | {e(rp):.1f} | "
                  f"{'가정' if f is None else f'{f:.0f}'} |")
            real_rows.append([i, why, r_true, src, fixed, rs, rp, f])
    with open(RESULT_DIR / "bonus_aspect_real.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["id", "assumed_paper", "assumed_ratio", "corners", "fixed", "side", "projective", "f_estimated"])
        wr.writerows(real_rows)
    print("비율은 결과 사진의 너비/높이 (명함 #13은 짧은 변이 위로 정렬되어 50/90 = 0.556이 정답).")
    print("결론: 고정 크기는 A4 세로가 아닌 문서(#10 가로, #13 명함)에서 27~50% 틀린다. 정면에 가까운 사진(#4, #10, #18)은 변 길이와 투영 기하가 1~5%로 비슷하다. "
          "#13 명함에서는 가상 카메라 결과와 달리 투영 기하가 변 길이보다 낫지 않았다(정답 꼭짓점 16.7% vs 14.6%). 짐작되는 이유: "
          "(1) 검출 꼭짓점 하나가 85px(대각선의 4.4%) 어긋남, (2) 사진이 1672x941로 잘린 생성 이미지라 '주점 = 사진 중앙, 핀홀 카메라' 가정이 맞는지 알 수 없음, "
          "(3) 명함이 정말 90x50인지 확인할 수 없음. 그래서 앱 기본값은 가정이 적은 변 길이 방법으로 둔다.")

    # 3) 그림: 명함 #13을 세 방법으로 편 결과
    import matplotlib.pyplot as plt
    img = images[13]
    q = np.array(gt[13]["corners"], np.float64)
    rs = ratio_side_lengths(q)
    rp, f = ratio_projective(q, (img.shape[1], img.shape[0]))
    panels = [("원본 (#13 명함, 정답 꼭짓점)", None),
              (f"고정 크기 A4 세로\n비율 {FIXED:.2f} (명함 50/90 = 0.56)", FIXED),
              (f"변 길이 방법 (앱 기본)\n비율 {rs:.2f}", rs),
              (f"투영 기하 (Zhang & He)\n비율 {rp:.2f}", rp)]
    fig, axes = plt.subplots(1, 4, figsize=(14, 5.2), gridspec_kw={"width_ratios": [img.shape[1] / img.shape[0], FIXED, rs, rp]})
    for ax, (title, ratio) in zip(axes, panels):
        if ratio is None:
            vis = img.copy()
            cv2.polylines(vis, [q.astype(np.int32)], True, (0, 0, 255), 5, cv2.LINE_AA)
            ax.imshow(rgb(vis))
        else:
            ax.imshow(rgb(warp_ratio(img, q, ratio)))
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    fig.suptitle("종횡비 보정: 같은 꼭짓점이라도 결과 크기를 어떻게 정하느냐에 따라 글자 모양이 달라진다\n"
                 "(결과가 옆으로 누운 것은 x+y가 가장 작은 점을 좌상으로 고르기 때문. 비율 = 결과 너비/높이)", y=1.04, fontsize=11)
    save(fig, FIGURE_DIR / "bonus_aspect.png")
    tee.close()


if __name__ == "__main__":
    main()
