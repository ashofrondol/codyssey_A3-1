"""R13 변 연장으로 꼭짓점 복원: 모서리가 안 잡혀 사각형이 닫히지 않을 때, 남은 곧은 변을 늘려 교점을 꼭짓점으로 삼으면 나아지는가?

비교하는 규칙 묶음
- R1~R8 (최종): 지금 앱 기본값
- R1~R8 + R13: R1~R8이 4점 볼록 사각형을 못 찾았을 때만 R13 (기존 성공 사진은 손대지 않음)
- R13만: R1~R8 결과를 무시하고 같은 엣지·같은 후보 윤곽선에서 R13만 (변 찾기 자체가 얼마나 믿을 만한지 보기)
- 문턱값 하나(지지 판정 여유 1px → 3px)를 바꿨으므로 바꾸기 전(1px)도 같이 돌린다.

문서가 없는 사진 6장은 exp_rules.py의 non_documents()를 그대로 쓴다.
- logs/exp_r13.log, results/r13_summary.csv, results/r13_per_image.csv
- figures/r13_recovery.png (복원 예: 직선·교점·펴진 결과의 빈 부분), figures/r13_failures.png (실패·오탐 예)
"""
from __future__ import annotations

import csv

import cv2
import numpy as np

from common import FIGURE_DIR, RESULT_DIR, ROWS, Tee, load_all, mark
from config import DEFAULT
from exp_rules import non_documents
from fallbacks import R13_DEFAULT, detect_with_side_extension
from metrics import corner_errors, score
from pipeline import detect
from plotting import save, setup_korean, show

R13_TOL1 = R13_DEFAULT.__class__(support_tol_px=1)   # 처음 정한 값 (바꾸기 전)


def run_set(images, kind: str, sp=R13_DEFAULT):
    """규칙 묶음 하나를 사진들에 돌려 (꼭짓점 또는 None, 쓴 규칙, R13 실패 이유) 목록을 돌려준다."""
    out = []
    for im in images:
        if kind == "R1~R8":
            r = detect(im, DEFAULT)
            out.append((r.quad, "R1~R8" if r.found else "", ""))
        else:
            r, s, used = detect_with_side_extension(im, DEFAULT, sp, only_r13=(kind == "R13만"))
            out.append((r.quad, used, "" if s is None else s.reason))
    return out


def in_frame_err(quad, g) -> float:
    """보조 지표: 정답에서 사진 안에 있는 꼭짓점만의 최대 오차 / 대각선 (화면 밖 꼭짓점 정답은 눈대중 추정이라서)."""
    if quad is None:
        return float("inf")
    e = corner_errors(quad, g["corners"])
    # corner_errors는 두 쪽을 모두 order_points로 정렬해 짝짓는다. in_frame도 같은 순서로 맞춘다.
    from geometry import order_points
    gc = np.asarray(g["corners"], np.float64)
    og = order_points(gc).astype(np.float64)
    idx = [int(np.argmin(np.linalg.norm(gc - p, axis=1))) for p in og]
    inside = [g["in_frame"][k] for k in idx]
    if not any(inside):
        return float("nan")
    return float(e[np.array(inside)].max() / np.hypot(g["width"], g["height"]))


def fmt_err(sc) -> str:
    return "-" if not sc.found else f"{sc.max_err_ratio * 100:.1f}%"


def main():
    tee = Tee("exp_r13")
    setup_korean()
    images, gt = load_all()
    nondocs = non_documents(images)
    print("R13 문턱값 (결과를 보기 전에 정함, support_tol_px만 1→3으로 한 번 바꿈):")
    print(f"  {R13_DEFAULT}")
    print("성공 기준: 네 꼭짓점 오차 모두 사진 대각선의 2% 이하 (엄격). 판정 기호: S 엄격 / v 보이는 영역만 (IoU≥0.9) / f 틀림 / . 못 찾음\n")

    sets = [
        ("R1~R8 (최종)", "R1~R8", R13_DEFAULT),
        ("R1~R8 + R13 (지지 여유 1px, 바꾸기 전)", "R8+R13", R13_TOL1),
        ("R13만 (지지 여유 1px, 바꾸기 전)", "R13만", R13_TOL1),
        ("R1~R8 + R13", "R8+R13", R13_DEFAULT),
        ("R13만", "R13만", R13_DEFAULT),
    ]
    res = {}
    for name, kind, sp in sets:
        preds = run_set(images, kind, sp)
        scs = [score(q, g) for (q, _, _), g in zip(preds, gt)]
        nd_runs = {k: run_set([im], kind, sp)[0] for k, im in nondocs.items()}
        nd = [k for k, v in nd_runs.items() if v[0] is not None]
        if name == "R13만":
            print("문서 없는 6장에서 R13만의 결과: " + ", ".join(f"{k} → {v[2] or v[1]}" for k, v in nd_runs.items()) + "\n")
        res[name] = (preds, scs, nd)

    ref = res["R1~R8 (최종)"][1]
    ref_ok = [s.strict for s in ref]
    print("## 규칙 묶음별 결과 (20장 + 문서 없는 6장)")
    print("| 규칙 묶음 | 엄격 성공 | 보이는 영역 IoU≥0.9 | 최종 대비 새로 고침 | 최종 대비 새로 깨짐 | 판정이 바뀐 사진 | 문서 없는 6장 중 '찾음' | 판정 (0..19) |")
    print("|---|---|---|---|---|---|---|---|")
    summary = []
    for name, _, _ in sets:
        preds, scs, nd = res[name]
        strict = sum(s.strict for s in scs)
        vis = sum(s.visible_ok for s in scs)
        fixed = [i for i in range(20) if scs[i].strict and not ref_ok[i]]
        broken = [i for i in range(20) if ref_ok[i] and not scs[i].strict]
        changed = [f"#{i} {mark(ref[i])}→{mark(scs[i])}" for i in range(20) if mark(ref[i]) != mark(scs[i])]
        mk = "".join(mark(s) for s in scs)
        print(f"| {name} | {strict}/20 | {vis}/20 | {fixed or '-'} | {broken or '-'} | {', '.join(changed) or '-'} | {len(nd)}/6 | `{mk}` |")
        summary.append((name, strict, vis, fixed, broken, changed, len(nd), nd, mk))
    print("\n문서 없는 사진에서 '찾음'으로 잘못 나온 것:")
    for row in summary:
        print(f"- {row[0]}: {', '.join(row[7]) if row[7] else '없음'}")

    # 사진별 (R1~R8 → R1~R8 + R13, R13만)
    comb = res["R1~R8 + R13"]
    alone = res["R13만"]
    print("\n## 사진별 변화 (오차 = 네 꼭짓점 중 최대 오차 / 대각선, IoU = 보이는 영역)")
    print("| # | 행 | 화면 밖 | R1~R8 | R1~R8 + R13 | R13이 쓰였나 / 실패 이유 | R13만 | R13만 실패 이유 |")
    print("|---|---|---|---|---|---|---|---|")
    per_rows = []
    for i, g in enumerate(gt):
        a, b, c = ref[i], comb[1][i], alone[1][i]
        oof = "out_of_frame" in g["tags"]
        used_b = comb[0][i][1]
        why_b = "R1~R8이 찾음 (R13 안 씀)" if used_b == "R1~R8" else ("R13 사각형" if used_b == "R13" else comb[0][i][2])
        why_c = "R13 사각형" if alone[0][i][1] == "R13" else alone[0][i][2]
        cell = lambda s: f"{mark(s)} {fmt_err(s)} / {s.iou_visible:.2f}"  # noqa: E731
        print(f"| {i} | {g['row']} | {'예' if oof else ''} | {cell(a)} | {cell(b)} | {why_b} | {cell(c)} | {why_c} |")
        per_rows.append([i, g["file"], g["row"], int(oof),
                         mark(a), a.max_err_ratio, a.iou_visible,
                         mark(b), b.max_err_ratio, b.iou_visible, used_b, why_b, in_frame_err(comb[0][i][0], g),
                         mark(c), c.max_err_ratio, c.iou_visible, why_c])

    # 조건별
    def group_table(title, groups):
        print(f"\n## {title}")
        print("| 조건 | 장수 | R1~R8 엄격 | R1~R8 + R13 엄격 | R13만 엄격 | R1~R8 IoU≥0.9 | R1~R8 + R13 IoU≥0.9 | R13만 IoU≥0.9 |")
        print("|---|---|---|---|---|---|---|---|")
        for gname, ids in groups:
            cnt = lambda scs, f: sum(f(scs[i]) for i in ids)  # noqa: E731
            print(f"| {gname} | {len(ids)} | {cnt(ref, lambda s: s.strict)} | {cnt(comb[1], lambda s: s.strict)} | "
                  f"{cnt(alone[1], lambda s: s.strict)} | {cnt(ref, lambda s: s.visible_ok)} | "
                  f"{cnt(comb[1], lambda s: s.visible_ok)} | {cnt(alone[1], lambda s: s.visible_ok)} |")

    oof_ids = [i for i, g in enumerate(gt) if "out_of_frame" in g["tags"]]
    groups = [("화면 밖 모서리 " + str(oof_ids), oof_ids)]
    groups += [(r, [i for i, g in enumerate(gt) if g["row"] == r]) for r in ROWS]
    groups += [("R1~R8 엄격 성공 7장", [i for i in range(20) if ref_ok[i]]), ("전체", list(range(20)))]
    group_table("조건별 (명세 4행 + 화면 밖)", groups)

    # 후보별 시도 기록 (오탐 방지 검사가 실제로 무엇을 거절했나)
    print("\n## R13 후보별 시도 (R13만 모드, 20장 모두). 형식: 후보 → 변 개수, 결과")
    for i, im in enumerate(images):
        _, s, _ = detect_with_side_extension(im, DEFAULT, R13_DEFAULT, only_r13=True)
        print(f"- #{i}: " + "; ".join(f"{nm} → 변 {n}개, {w}" for nm, n, w in s.tried) if s.tried else f"- #{i}: {s.reason}")
    rejected = []
    for i, im in enumerate(images):
        _, s, _ = detect_with_side_extension(im, DEFAULT, R13_DEFAULT, only_r13=True)
        rejected += [f"#{i} {nm}: {w}" for nm, n, w in s.tried if n == 4 and w != "ok"]
    print("변 4개로 사각형을 만들었지만 검사에서 거절된 후보: " + (", ".join(rejected) or "없음"))

    # IoU 변화
    print("\n## 보이는 영역 IoU 변화 (R1~R8 → R1~R8 + R13, 바뀐 사진만)")
    for i in range(20):
        if abs(ref[i].iou_visible - comb[1][i].iou_visible) > 1e-9:
            print(f"- #{i}: {ref[i].iou_visible:.2f} → {comb[1][i].iou_visible:.2f}")
    print(f"- 20장 평균: {np.mean([s.iou_visible for s in ref]):.3f} → {np.mean([s.iou_visible for s in comb[1]]):.3f}")

    # 보조: 사진 안 꼭짓점만 본 오차 (R13이 쓰인 사진)
    print("\n## 보조: R13이 사각형을 낸 사진의 꼭짓점별 오차 (px, 원본 크기). * = 정답에서 화면 밖(눈대중 추정) 꼭짓점")
    for i, g in enumerate(gt):
        q = comb[0][i][0]
        if comb[0][i][1] != "R13":
            continue
        from geometry import order_points
        gc = np.asarray(g["corners"], np.float64)
        og = order_points(gc)
        idx = [int(np.argmin(np.linalg.norm(gc - p, axis=1))) for p in og]
        e = corner_errors(q, g["corners"])
        tol = 0.02 * np.hypot(g["width"], g["height"])
        parts = [f"{nm} {ev:.0f}{'' if g['in_frame'][k] else '*'}" for nm, ev, k in zip(("좌상", "우상", "우하", "좌하"), e, idx)]
        print(f"- #{i}: {', '.join(parts)} (2% = {tol:.0f}px). 사진 안 꼭짓점만의 최대 오차 {in_frame_err(q, g) * 100:.1f}%")
        print(f"  R13 꼭짓점: {np.round(q).astype(int).tolist()}")
        print(f"  정답 꼭짓점: {g['corners']}")
        # 화면 밖 꼭짓점은 정답도 추정이므로, 두 사각형이 말하는 종이 가로/세로 비를 따로 본다 (A4 세로 = 1/1.414 = 0.707)
        from aspect import ratio_projective, ratio_side_lengths
        size = (g["width"], g["height"])
        for nm, qq in (("R13", q), ("정답", g["corners"])):
            rp, f = ratio_projective(np.asarray(qq, np.float64), size)
            print(f"  {nm} 사각형이 뜻하는 가로/세로: 투영 기하 {rp:.3f} ({'f 사진에서 구함' if f else 'f 가정'}), "
                  f"변 길이 {ratio_side_lengths(np.asarray(qq, np.float64)):.3f}")

    RESULT_DIR.mkdir(exist_ok=True)
    with open(RESULT_DIR / "r13_summary.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["rule_set", "strict", "visible", "fixed_vs_final", "broken_vs_final", "changed_marks",
                     "false_positive_nondoc", "marks"])
        for name, s, v, fx, br, ch, nfp, _, mk in summary:
            wr.writerow([name, s, v, " ".join(map(str, fx)), " ".join(map(str, br)), "; ".join(ch), nfp, mk])
    with open(RESULT_DIR / "r13_per_image.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["id", "file", "row", "out_of_frame",
                     "final_mark", "final_err_ratio", "final_iou",
                     "r8r13_mark", "r8r13_err_ratio", "r8r13_iou", "r8r13_used", "r8r13_note", "r8r13_inframe_err_ratio",
                     "r13only_mark", "r13only_err_ratio", "r13only_iou", "r13only_note"])
        for row in per_rows:
            wr.writerow([f"{x:.4f}" if isinstance(x, float) and np.isfinite(x) else x for x in row])
    print("\n표 저장: results/r13_summary.csv, results/r13_per_image.csv")

    figures(images, gt, comb, alone)
    tee.close()


# ---------------------------------------------------------------------------
# 그림
# ---------------------------------------------------------------------------
def padded_canvas(img, pts_list, pad_min=20):
    """사진 밖 꼭짓점도 보이게 회색 여백을 붙인다. (캔버스, 원점 이동량)."""
    h, w = img.shape[:2]
    allp = np.vstack([np.asarray(p, np.float64).reshape(-1, 2) for p in pts_list if p is not None] + [[[0, 0], [w, h]]])
    x0 = int(max(pad_min, -allp[:, 0].min() + pad_min))
    y0 = int(max(pad_min, -allp[:, 1].min() + pad_min))
    x1 = int(max(pad_min, allp[:, 0].max() - w + pad_min))
    y1 = int(max(pad_min, allp[:, 1].max() - h + pad_min))
    canvas = np.full((h + y0 + y1, w + x0 + x1, 3), 200, np.uint8)
    canvas[y0:y0 + h, x0:x0 + w] = img
    cv2.rectangle(canvas, (x0, y0), (x0 + w - 1, y0 + h - 1), (60, 60, 60), 2)
    return canvas, np.array([x0, y0], np.float64)


def draw_r13(r, s, g=None, thick=3):
    """검출용 사진 위에: 엣지(연두), R13 지지 조각(빨강), 늘린 직선(노랑 점선 대신 얇은 선), 교점(파랑), 정답(분홍)."""
    small = r.small.copy()
    small[r.edges_closed > 0] = (small[r.edges_closed > 0] * 0.4 + np.array([0, 200, 0]) * 0.6).astype(np.uint8)
    gt_small = None if g is None else np.asarray(g["corners"], np.float64) * r.scale
    quad = None if s is None or s.quad is None else s.quad
    canvas, off = padded_canvas(small, [gt_small, quad])
    if gt_small is not None:
        cv2.polylines(canvas, [np.round(gt_small + off).astype(np.int32)], True, (255, 0, 255), 2, cv2.LINE_AA)
    if s is not None:
        sides = s.lines or s.partial
        for p, d, _ in sides:
            u = d / np.linalg.norm(d)
            a, b = p - 2000 * u + off, p + 2000 * u + off
            cv2.line(canvas, tuple(np.int32(a)), tuple(np.int32(b)), (0, 220, 255), 2, cv2.LINE_AA)
        if quad is not None:
            cv2.polylines(canvas, [np.round(quad + off).astype(np.int32)], True, (255, 80, 0), 2, cv2.LINE_AA)
            for x, y in quad + off:
                cv2.circle(canvas, (int(x), int(y)), 8, (255, 80, 0), -1, cv2.LINE_AA)
        for _, _, segs in sides:   # 지지 조각은 맨 위에 (사각형에 가리지 않게)
            for p0, p1 in segs:
                cv2.line(canvas, tuple(np.int32(p0 + off)), tuple(np.int32(p1 + off)), (0, 0, 255), thick + 2, cv2.LINE_AA)
    return canvas


def warp_both(image, quad):
    """같은 꼭짓점으로 두 방식 펴기: 사진 밖은 검정(BORDER_CONSTANT) / 앱 기본(BORDER_REPLICATE, 가장자리 픽셀 늘이기)."""
    from geometry import output_size
    w, h = output_size(quad, True)
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    M = cv2.getPerspectiveTransform(np.asarray(quad, np.float32), dst)
    black = cv2.warpPerspective(image, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    rep = cv2.warpPerspective(image, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return black, rep


def figures(images, gt, comb, alone):
    import matplotlib.pyplot as plt
    # 1) 복원 예: R13이 사각형을 낸 사진 (R1~R8 + R13)
    rec = [i for i in range(20) if comb[0][i][1] == "R13"]
    if rec:
        n = len(rec)
        fig, axes = plt.subplots(n, 3, figsize=(17, 5.6 * n), squeeze=False)
        for row, i in enumerate(rec):
            r, s, _ = detect_with_side_extension(images[i], DEFAULT, R13_DEFAULT)
            sc = score(r.quad, gt[i])
            show(axes[row][0], draw_r13(r, s, gt[i]),
                 f"#{i}: R1~R8은 못 찾음 → R13\n빨강 = 지지 조각, 노랑 = 늘린 직선, 파랑 = 교점 사각형, 분홍 = 정답\n"
                 f"회색 여백 = 사진 밖. 엄격 오차 {sc.max_err_ratio * 100:.1f}%, 보이는 영역 IoU {sc.iou_visible:.2f}", fontsize=10)
            black, rep = warp_both(images[i], r.quad)
            show(axes[row][1], black, "펴진 결과 (사진 밖은 검정으로 채움)\n화면 밖 부분은 사진에 없어서 복원되지 않는다", fontsize=10)
            show(axes[row][2], rep, "같은 꼭짓점, 앱 기본 펴기 (BORDER_REPLICATE)\n빈 곳을 가장자리 픽셀을 늘여 채운다 (내용이 아님)", fontsize=10)
        save(fig, FIGURE_DIR / "r13_recovery.png")

    # 2) 실패·오탐 예
    picks = []
    for i in (0, 6, 12, 9):
        r, s, _ = detect_with_side_extension(images[i], DEFAULT, R13_DEFAULT)
        sc = score(r.quad, gt[i])
        why = ", ".join(f"{nm} {w}" for nm, _, w in s.tried) if s is not None else ""
        picks.append((i, r, s, f"#{i} (R1~R8 + R13): 실패\n{why}\n{brief(i)}"))
    # R13만 쓸 때 문서 안 표를 문서로 고른 예 (오탐)
    for i in (16,):
        r, s, _ = detect_with_side_extension(images[i], DEFAULT, R13_DEFAULT, only_r13=True)
        sc = score(r.quad, gt[i])
        picks.append((i, r, s, f"#{i} (R13만): 틀린 사각형 — 오차 {sc.max_err_ratio * 100:.1f}%\n"
                               "배경이 없어 가장 큰 곧은 네 변이 표 테두리 (R1~R8은 이 사진을 R13 없이 처리)"))
    fig, axes = plt.subplots(2, 3, figsize=(17, 11.5))
    for ax, (i, r, s, title) in zip(axes.ravel(), picks):
        show(ax, draw_r13(r, s, gt[i]), title, fontsize=10)
    ax = axes.ravel()[-1]
    ax.axis("off")
    ax.text(0.0, 0.95, "그림 읽는 법", fontsize=13, va="top")
    ax.text(0.0, 0.85,
            "연두 = 엣지 (Canny + 팽창)\n빨강 = R13이 변으로 인정한 곧은 조각\n    (실패한 사진은 변이 가장 많이 나온 후보)\n노랑 = 그 조각을 늘린 직선\n"
            "파랑 = 교점으로 만든 사각형\n분홍 = 정답 (화면 밖 꼭짓점은 눈대중 추정)\n회색 여백 = 사진 밖\n\n"
            "변이 3개 이하면 R13은 사각형을 만들지 않는다.\n문서 없는 사진 6장에서는 후보 윤곽선이\n하나도 없어 모두 '못 찾음'이었다.",
            fontsize=11, va="top", linespacing=1.6)
    save(fig, FIGURE_DIR / "r13_failures.png")


def brief(i: int) -> str:
    return {
        0: "보이는 문서 변이 위·오른쪽 2개뿐 (왼쪽·아래 변은 화면 밖)",
        6: "흰 영수증·흰 대리석: 위·오른쪽 변이 엣지로 거의 안 나온다",
        12: "그림자가 문서를 갈라 오른쪽·아래 변이 작은 윤곽선에 있어 후보(껍질 면적 ≥ 10%)가 아니다",
        9: "윤곽선 2의 네 변이 문서가 아닌 사각형: 내각 검사에서 거절",
    }.get(i, "")


if __name__ == "__main__":
    main()
