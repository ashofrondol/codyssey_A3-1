"""구조 그림: 실제 중간 결과로 그린 파이프라인, 꼭짓점 정렬, 투시 변환 원리.

- figures/architecture_pipeline.png : #7 영수증이 단계마다 어떻게 바뀌는지 (R1~R8)
- figures/architecture_contour_rules.png : 윤곽선 → 볼록 껍질 → 근사 4점 (끊긴 테두리에서 R8이 왜 필요한가)
- figures/architecture_order_warp.png : 45도 회전 사각형에서 합/차 정렬 vs 각도 정렬, 투시 변환이 격자를 어떻게 옮기는가
- logs/exp_architecture.log
"""
from __future__ import annotations

import cv2
import numpy as np

from common import FIGURE_DIR, Tee, load_all
from config import BASELINE, DEFAULT
from geometry import order_points, order_points_sumdiff, output_size
from pipeline import draw_quad, scan
from plotting import save, setup_korean, show


def main():
    tee = Tee("exp_architecture")
    setup_korean()
    import matplotlib.pyplot as plt
    images, gt = load_all()

    # 1) 파이프라인
    i = 7
    r = scan(images[i])
    p = r.params
    cont = r.small.copy()
    cv2.drawContours(cont, r.search.contours[: p.top_k], -1, (255, 200, 0), 2)
    quad_vis = draw_quad(r.small, r.search.quad, (0, 0, 255), 3)
    steps = [
        (r.small, f"① 입력 (긴 변 {p.detect_max_side}px로 축소)"),
        (r.gray, "② 흑백"),
        (r.blurred, f"③ R1 가우시안 블러 {p.blur_ksize}x{p.blur_ksize}"),
        (r.edges, f"④ R2 Canny {p.canny_low}/{p.canny_high}"),
        (r.edges_closed, f"⑤ R3 팽창 3x3 x{p.dilate_iter} (틈 메우기)"),
        (cont, f"⑥ R4·R5·R8 볼록 껍질 면적 ≥ {p.min_area_ratio:.0%}\n큰 순서 {p.top_k}개 (하늘색)"),
        (quad_vis, f"⑦ R6·R7 근사 오차 둘레x{p.approx_eps_ratio:.0%}\n→ 4점 + 볼록 (빨강)"),
        (r.warped, f"⑧ 투시 변환 (원본 해상도)\n{r.warped.shape[1]}x{r.warped.shape[0]}"),
        (r.scanned, f"⑨ 적응형 이진화\n블록 {p.thresh_block}, C {p.thresh_c}"),
    ]
    # 두 줄로 나누고, 칸 너비를 사진 가로세로 비율에 맞춰 높이가 같게 한다
    rows_ = [steps[:5], steps[5:]]
    fig = plt.figure(figsize=(22, 7.6))
    sub = fig.subfigures(2, 1, hspace=0.02, height_ratios=[1, 1.45])
    axes = []
    for sf, row_steps in zip(sub, rows_):
        ratios = [im.shape[1] / im.shape[0] for im, _ in row_steps]
        axes += list(sf.subplots(1, len(row_steps), gridspec_kw={"width_ratios": ratios}))
    for ax, (img, title) in zip(axes, steps):
        show(ax, img, title, fontsize=10)
    fig.suptitle(f"파이프라인 단계별 실제 결과 (#{i} 영수증, 기본값). ①~⑦은 축소한 사진에서, ⑧⑨는 꼭짓점을 원본 좌표로 되돌려 원본에서 계산",
                 y=1.03)
    save(fig, FIGURE_DIR / "architecture_pipeline.png", tight=False)
    print(f"#{i}: 윤곽선 {r.search.n_all}개 → 면적 통과 {len(r.search.contours)}개 → 첫 후보에서 4점 볼록 사각형. "
          f"엣지 픽셀 {int((r.edges > 0).sum())} → 팽창 후 {int((r.edges_closed > 0).sum())}")

    # 2) R8 볼록 껍질: 처음 버전(R1~R7)이 못 찾고 최종(R1~R8)이 엄격 성공한 사진
    j = 7
    rb = scan(images[j], BASELINE)
    rf = scan(images[j], DEFAULT)
    cnts, _ = cv2.findContours(rf.edges_closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    top = max(cnts, key=lambda c: cv2.contourArea(cv2.convexHull(c)))    # 최종 설정이 고른 껍질의 원래 윤곽선
    hull = cv2.convexHull(top)
    approx = cv2.approxPolyDP(hull, p.approx_eps_ratio * cv2.arcLength(hull, True), True)
    a_raw, a_hull = cv2.contourArea(top), cv2.contourArea(hull)
    img_area = rf.small.shape[0] * rf.small.shape[1]
    v1 = rf.small.copy()
    cv2.drawContours(v1, [top], -1, (0, 200, 255), 2)
    v2 = rf.small.copy()
    cv2.drawContours(v2, [hull], -1, (255, 200, 0), 3)
    v3 = draw_quad(rf.small, order_points(approx.reshape(4, 2)) if len(approx) == 4 else rf.search.quad, (0, 0, 255), 3)
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.8))
    show(axes[0], rf.edges_closed, f"#{j} 팽창한 엣지", fontsize=10)
    show(axes[1], v1, f"껍질 면적이 가장 큰 윤곽선 (주황)\n둘레를 따라가지만 닫혀 있지 않아 면적 {a_raw / img_area:.1%}\n→ R4 면적 필터(≥10%)에서 탈락 (처음 버전 실패)", fontsize=10)
    show(axes[2], v2, f"R8 볼록 껍질 (하늘색)\n면적 {a_hull / img_area:.1%} → 통과", fontsize=10)
    show(axes[3], v3, f"껍질을 근사 → 꼭짓점 {len(approx)}개 (빨강)\n처음 버전 {'찾음' if rb.found else '못 찾음'}, 최종 {'찾음' if rf.found else '못 찾음'}",
         fontsize=10)
    fig.suptitle("왜 볼록 껍질(R8)인가: 끊긴 테두리는 윤곽선 면적이 0에 가깝다. 껍질로 감싸면 문서 크기의 면적이 나온다", y=1.06)
    save(fig, FIGURE_DIR / "architecture_contour_rules.png")
    print(f"#{j}: 껍질 면적이 가장 큰 윤곽선의 면적 {a_raw / img_area:.2%} vs 볼록 껍질 {a_hull / img_area:.2%}, 근사 꼭짓점 {len(approx)}개. "
          f"처음 버전 {'찾음' if rb.found else '못 찾음'}, 최종 {'찾음' if rf.found else '못 찾음'}")

    # 3) 꼭짓점 정렬 + 투시 변환
    # 45도 가까이 돌아간 문서를 비스듬히 찍은 모양 (마름모가 원근으로 조금 찌그러짐)
    pts = np.array([(200, 50), (330, 190), (210, 350), (60, 215)], np.float64)
    sd = order_points_sumdiff(pts)
    ap = order_points(pts)
    dup = len({tuple(np.round(q, 3)) for q in sd}) < 4
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.6))
    for ax, q, title in [(axes[0], sd, f"합/차 정렬: 같은 점을 두 번 고름 = {'예' if dup else '아니오'}"),
                         (axes[1], ap, "각도 정렬 (구현): 늘 네 점이 한 번씩")]:
        ax.scatter(pts[:, 0], pts[:, 1], s=60, c="lightgray", zorder=1)
        ax.plot(*np.vstack([q, q[:1]]).T, "-", c="tab:red", lw=2, zorder=2)
        # 같은 점에 이름이 여러 개 붙으면 한 줄로 합치고, 라벨은 중심에서 바깥쪽으로 띄워 선과 겹치지 않게 한다
        labels = {}
        for k, (name, pt) in enumerate(zip(("TL", "TR", "BR", "BL"), q)):
            labels.setdefault(tuple(np.round(pt, 3)), []).append(f"{k + 1}:{name}")
        cen = pts.mean(axis=0)
        for (x, y), names in labels.items():
            d = np.array([x, y]) - cen
            d = d / (np.linalg.norm(d) + 1e-9)
            ax.annotate(", ".join(names), (x, y), xytext=(d[0] * 22, -d[1] * 22), textcoords="offset points", fontsize=11,
                        color="tab:red", ha="left" if d[0] > 0.3 else ("right" if d[0] < -0.3 else "center"), va="center")
        missing = [tuple(pt) for pt in pts if tuple(np.round(pt, 3)) not in labels]
        for x, y in missing:
            ax.annotate("빠진 점", (x, y), xytext=(10, 0), textcoords="offset points", fontsize=11, color="gray", va="center")
        ax.set_xlim(0, 400)
        ax.set_ylim(400, 0)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=11)
        ax.grid(alpha=0.3)
    print(f"45도 근처 사각형: 합/차 정렬 결과 {np.round(sd).astype(int).tolist()} (중복 {dup}), "
          f"각도 정렬 {np.round(ap).astype(int).tolist()}")
    # 투시 변환: 정답 꼭짓점의 사각형 안쪽 격자가 결과에서 직사각형 격자가 된다
    k = 7
    q = order_points(np.array(gt[k]["corners"], np.float32))
    W, H = output_size(q)
    M = cv2.getPerspectiveTransform(q, np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]]))
    Minv = np.linalg.inv(M)
    vis = images[k].copy()
    for t in np.linspace(0, 1, 9):
        for line in ([[t * (W - 1), 0], [t * (W - 1), H - 1]], [[0, t * (H - 1)], [W - 1, t * (H - 1)]]):
            src = cv2.perspectiveTransform(np.float32([line]), Minv)[0]
            cv2.line(vis, tuple(map(int, src[0])), tuple(map(int, src[1])), (0, 200, 255), 3, cv2.LINE_AA)
    vis = draw_quad(vis, q, (0, 0, 255), 5)
    show(axes[2], vis, f"투시 변환 (#{k}): 결과의 반듯한 8x8 격자를 원본으로 되돌려 그림\n"
                       f"먼 쪽 칸이 좁아진다 → 결과 {W}x{H}로 펴면 같은 크기", fontsize=11)
    fig.suptitle("꼭짓점 정렬과 투시 변환", y=1.02)
    save(fig, FIGURE_DIR / "architecture_order_warp.png")
    print(f"투시 행렬 M (#{k}, 원본 → 결과):\n{np.round(M, 4)}")
    tee.close()


if __name__ == "__main__":
    main()
