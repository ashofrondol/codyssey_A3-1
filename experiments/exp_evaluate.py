"""정량 평가: 20장 전체의 문서 검출 성공 여부와 조건별 성공률.

- 최종 설정(DEFAULT: 명세 예시값 7/50/150 + 규칙 R1~R8)과 처음 버전(BASELINE: R1~R7)을 같은 사진에 돌린다.
- 결과: results/evaluation.csv, results/evaluation_summary.json, logs/exp_evaluate.log
- 그림: figures/eval_overlay_grid.png (20장 검출 결과), figures/scan_examples.png (원본 → 펴짐 → 이진화)
- 스캔 결과 파일: outputs/eval/ (git 제외)
"""
from __future__ import annotations

import csv
import json
import time

import cv2
import numpy as np

from common import FIGURE_DIR, OUTPUT_DIR, RESULT_DIR, ROWS, Tee, load_all, mark
from config import BASELINE, DEFAULT
from io_utils import save_image
from metrics import IOU_OK, TOL_RATIO, score
from pipeline import draw_quad, scan
from plotting import save, setup_korean, show, thumb


def table(records, key, keys=None):
    keys = keys or sorted({r[key] for r in records})
    lines = []
    for k in keys:
        rs = [r for r in records if r[key] == k]
        s = sum(r["strict"] for r in rs)
        v = sum(r["visible_ok"] for r in rs)
        lines.append((k, len(rs), s, len(rs) - s, 100 * s / len(rs), v))
    return lines


def print_table(title, lines, show_visible=True):
    print(f"\n{title}")
    print("| 조건 | 테스트 수 | 성공 | 실패 | 성공률 |" + (" 보이는 영역 IoU≥0.9 |" if show_visible else ""))
    print("|---|---|---|---|---|" + ("---|" if show_visible else ""))
    tot = [0, 0, 0, 0]
    for k, n, s, f, pct, v in lines:
        print(f"| {k} | {n} | {s} | {f} | {pct:.0f}% |" + (f" {v}/{n} |" if show_visible else ""))
        tot = [tot[0] + n, tot[1] + s, tot[2] + f, tot[3] + v]
    print(f"| 전체 | {tot[0]} | {tot[1]} | {tot[2]} | {100 * tot[1] / tot[0]:.0f}% |" + (f" {tot[3]}/{tot[0]} |" if show_visible else ""))


def evaluate(images, gt, params, label, save_dir=None):
    recs, results = [], []
    for im, g in zip(images, gt):
        t = time.perf_counter()
        r = scan(im, params)
        ms = (time.perf_counter() - t) * 1000
        sc = score(r.quad, g)
        results.append(r)
        recs.append({
            "id": g["id"], "file": g["file"], "row": g["row"], "lighting": g["lighting"], "angle": g["angle"],
            "background": g["background"], "doc_type": g["doc_type"], "corners_in_frame": sum(g["in_frame"]),
            "found": sc.found, "strict": sc.strict, "visible_ok": sc.visible_ok,
            "max_err_px": None if not sc.found else round(sc.max_err, 1),
            "max_err_pct": None if not sc.found else round(100 * sc.max_err_ratio, 2),
            "iou_visible": round(sc.iou_visible, 3), "mark": mark(sc), "ms": round(ms, 1),
            "quad": None if r.quad is None else r.quad.round(1).tolist(),
        })
        if save_dir is not None and r.found:
            save_image(save_dir / f"{g['id']:02d}_scan.png", r.scanned)
            save_image(save_dir / f"{g['id']:02d}_warped.jpg", r.warped)
    print(f"\n[{label}] 판정: " + "".join(x["mark"] for x in recs) + "  (번호 0..19 순서, S 엄격 성공 / v 보이는 영역만 맞음 / f 틀린 사각형 / . 못 찾음)")
    return recs, results


def overlay_grid(images, gt, recs, path):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(4, 5, figsize=(17, 14))
    for ax, im, g, r in zip(axes.ravel(), images, gt, recs):
        vis = im.copy()
        th = max(3, im.shape[1] // 250)
        cv2.polylines(vis, [np.round(g["corners"]).astype(np.int32)], True, (0, 200, 0), th, cv2.LINE_AA)
        if r["quad"] is not None:
            vis = draw_quad(vis, r["quad"], (0, 0, 255), th, labels=False)
        err = "-" if r["max_err_pct"] is None else f"{r['max_err_pct']:.1f}%"
        res = {"S": "성공", "v": "보이는 부분만", "f": "틀린 사각형", ".": "못 찾음"}[r["mark"]]
        show(ax, thumb(vis, 700), f"#{g['id']} {g['row']}\n{res} · 최대 오차 {err} · IoU {r['iou_visible']:.2f}",
             fontsize=10)
        ax.title.set_color("#1a7f37" if r["strict"] else ("#b35900" if r["visible_ok"] else "#c62828"))
    fig.suptitle("20장 검출 결과 (초록 = 정답, 빨강 = 검출. 정답 꼭짓점이 화면 밖이면 초록 선이 잘려 보인다)", fontsize=14)
    save(fig, path)


def scan_examples(images, results, ids, path):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(ids), 3, figsize=(12, 4.2 * len(ids)))
    for row, i in zip(axes, ids):
        r = results[i]
        show(row[0], thumb(draw_quad(images[i], r.quad, thick=max(3, images[i].shape[1] // 250))), f"#{i} 원본 + 검출 꼭짓점")
        show(row[1], thumb(r.warped), f"투시 변환 {r.warped.shape[1]}x{r.warped.shape[0]}")
        show(row[2], thumb(r.scanned), "적응형 이진화 (block 21, C 10)")
    save(fig, path)


def main():
    tee = Tee("exp_evaluate")
    setup_korean()
    images, gt = load_all()
    print(f"성공 기준: 네 꼭짓점 오차가 모두 사진 대각선의 {TOL_RATIO * 100:.0f}% 이하 (엄격). 보조: 보이는 영역 IoU >= {IOU_OK}")
    print(f"최종 설정: {DEFAULT.as_dict()}")
    recs, results = evaluate(images, gt, DEFAULT, "최종 (R1~R8)", OUTPUT_DIR / "eval")
    base, _ = evaluate(images, gt, BASELINE, "처음 버전 (R1~R7, 볼록 껍질 없음)")

    print_table("## 보고서 표: 조건별 성공률 (최종 설정)", table(recs, "row", ROWS))
    print_table("## 같은 표: 처음 버전", table(base, "row", ROWS))
    print_table("## 조명별 (최종)", table(recs, "lighting"))
    print_table("## 각도별 (최종)", table(recs, "angle"))
    print_table("## 배경 복잡도별 (최종)", table(recs, "background"))
    print_table("## 문서 모서리가 사진 안에 몇 개 있나 (최종)", table(recs, "corners_in_frame"))

    print("\n## 사진별 결과 (최종)")
    print("| # | 조건 행 | 문서 | 판정 | 최대 꼭짓점 오차 | IoU | 처음 버전 판정 | 시간(ms) |")
    print("|---|---|---|---|---|---|---|---|")
    for r, b in zip(recs, base):
        err = "-" if r["max_err_px"] is None else f"{r['max_err_px']:.0f}px ({r['max_err_pct']:.1f}%)"
        print(f"| {r['id']} | {r['row']} | {r['doc_type']} | {r['mark']} | {err} | {r['iou_visible']:.2f} | {b['mark']} | {r['ms']:.0f} |")
    ms = [r["ms"] for r in recs]
    print(f"\n처리 시간(검출+변환+이진화, 사진 1장): 중앙값 {np.median(ms):.0f}ms, 최대 {max(ms):.0f}ms")

    RESULT_DIR.mkdir(exist_ok=True)
    with open(RESULT_DIR / "evaluation.csv", "w", newline="", encoding="utf-8") as fp:
        cols = [k for k in recs[0] if k != "quad"] + ["baseline_mark"]
        wr = csv.DictWriter(fp, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        for r, b in zip(recs, base):
            wr.writerow({**r, "baseline_mark": b["mark"]})
    summary = {
        "criterion": f"max corner error <= {TOL_RATIO} * diagonal",
        "final": {"params": DEFAULT.as_dict(), "strict": sum(r["strict"] for r in recs), "visible": sum(r["visible_ok"] for r in recs),
                  "found": sum(r["found"] for r in recs), "by_row": {k: [n, s] for k, n, s, *_ in table(recs, "row", ROWS)},
                  "records": recs},
        "baseline": {"params": BASELINE.as_dict(), "strict": sum(r["strict"] for r in base), "visible": sum(r["visible_ok"] for r in base),
                     "found": sum(r["found"] for r in base), "by_row": {k: [n, s] for k, n, s, *_ in table(base, "row", ROWS)}},
    }
    (RESULT_DIR / "evaluation_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    overlay_grid(images, gt, recs, FIGURE_DIR / "eval_overlay_grid.png")
    ok = [r["id"] for r in recs if r["strict"]]
    pick = [i for i in (7, 14, 11) if i in ok] or ok[:3]
    scan_examples(images, results, pick, FIGURE_DIR / "scan_examples.png")
    tee.close()


if __name__ == "__main__":
    main()
