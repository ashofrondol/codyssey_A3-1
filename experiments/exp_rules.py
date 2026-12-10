"""규칙을 추가하면 해결되는가?

규칙 묶음마다 20장 성공 수와, 최종 설정(R1~R8)과 비교해 새로 고친 사진·새로 깨진 사진을 센다.
문서가 없는 사진 6장(배경만 잘라 낸 사진 3장 + 합성 3장)에서 문서를 '찾았다'고 잘못 말하는지도 센다.
- logs/exp_rules.log, results/rules.csv, figures/rules_tradeoff.png
"""
from __future__ import annotations

import csv

import cv2
import numpy as np

from common import FIGURE_DIR, RESULT_DIR, Tee, load_all, mark
from config import BASELINE, DEFAULT
from fallbacks import color_segment_quad, min_area_rect_quad, whole_image_quad
from metrics import score
from pipeline import detect
from plotting import save, setup_korean, show, thumb


def non_documents(images):
    """문서가 없는 사진. 사진 번호와 잘라 낸 범위를 남겨 다시 만들 수 있게 한다."""
    rng = np.random.default_rng(0)
    h, w = 600, 800
    grad = np.tile(np.linspace(40, 220, w, dtype=np.float32), (h, 1))
    return {
        "나무 책상 (#13 왼쪽 아래)": images[13][700:941, 0:700].copy(),
        "대리석 (#6 왼쪽)": images[6][:, 0:380].copy(),
        "체크무늬 천 (#14 오른쪽 위)": images[14][0:450, 1150:1448].copy(),
        "회색 단색 (합성)": np.full((h, w, 3), 128, np.uint8),
        "잡음 (합성)": rng.integers(0, 256, (h, w, 3), dtype=np.uint8),
        "밝기 기울기 (합성)": cv2.cvtColor(grad.astype(np.uint8), cv2.COLOR_GRAY2BGR),
    }


def rule_sets():
    def edges_only(p):
        return lambda im: detect(im, p).quad

    def with_fallback(fb):
        def f(im):
            r = detect(im, DEFAULT)
            if r.found:
                return r.quad
            q = fb(im, r)
            return None if q is None else q
        return f

    seg = lambda im, r: None if (q := color_segment_quad(r.small)) is None else q / r.scale  # noqa: E731
    mar = lambda im, r: None if (q := min_area_rect_quad(r.search.contours)) is None else q / r.scale  # noqa: E731
    whole = lambda im, r: whole_image_quad(im.shape)  # noqa: E731

    def seg_then_whole(im):
        r = detect(im, DEFAULT)
        if r.found:
            return r.quad
        q = color_segment_quad(r.small)
        return q / r.scale if q is not None else whole_image_quad(im.shape)

    def seg_only(im):
        r = detect(im, DEFAULT)
        q = color_segment_quad(r.small)
        return None if q is None else q / r.scale

    return [
        ("R1~R7 (처음 버전)", edges_only(BASELINE)),
        ("R1~R8 (최종: + 볼록 껍질)", edges_only(DEFAULT)),
        ("+ R9 근사 허용 오차 2%→5%까지 키우기", edges_only(DEFAULT.with_(eps_max=0.05))),
        ("+ R10 밝기·채도 분할 (엣지 실패 시)", with_fallback(seg)),
        ("+ R11 최소 회전 직사각형 (실패 시)", with_fallback(mar)),
        ("+ R12 사진 전체 (실패 시)", with_fallback(whole)),
        ("+ R10 + R12", seg_then_whole),
        ("R10만 (엣지 대신 밝기·채도 분할)", seg_only),
    ]


def main():
    tee = Tee("exp_rules")
    setup_korean()
    images, gt = load_all()
    nondocs = non_documents(images)
    sets = rule_sets()
    ref = None
    rows = []
    print("| 규칙 묶음 | 엄격 성공 | 보이는 영역 | 최종 대비 새로 고침 | 최종 대비 새로 깨짐 | 문서 없는 사진 6장 중 '찾음' | 판정 (0..19) |")
    print("|---|---|---|---|---|---|---|")
    marks = {}
    for name, fn in sets:
        sc = [score(fn(im), g) for im, g in zip(images, gt)]
        strict = np.array([s.strict for s in sc])
        if name.startswith("R1~R8"):
            ref = strict
        marks[name] = (strict, sc)
        fp = [k for k, im in nondocs.items() if fn(im) is not None]
        rows.append((name, int(strict.sum()), sum(s.visible_ok for s in sc), fp, "".join(mark(s) for s in sc)))
    for name, s, v, fp, mk in rows:
        strict = marks[name][0]
        fixed = [i for i in range(20) if strict[i] and not ref[i]]
        broken = [i for i in range(20) if ref[i] and not strict[i]]
        print(f"| {name} | {s}/20 | {v}/20 | {fixed or '-'} | {broken or '-'} | {len(fp)}/6 | `{mk}` |")
    print("\n문서 없는 사진에서 '찾음'으로 잘못 나온 것:")
    for name, s, v, fp, mk in rows:
        print(f"- {name}: {', '.join(fp) if fp else '없음'}")

    RESULT_DIR.mkdir(exist_ok=True)
    with open(RESULT_DIR / "rules.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["rule_set", "strict", "visible", "false_positive_nondoc", "marks"])
        for name, s, v, fp, mk in rows:
            wr.writerow([name, s, v, len(fp), mk])

    # 그림: 규칙 묶음별 성공/오탐 막대 + R10이 고친 사진과 깨뜨린 사진 예
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(17, 9.5))
    ax = fig.add_axes([0.06, 0.55, 0.9, 0.38])
    names = [r[0] for r in rows]
    x = np.arange(len(rows))
    ax.bar(x - 0.27, [r[1] for r in rows], 0.27, label="엄격 성공 (20장 중)", color="#2e7d32")
    ax.bar(x, [r[2] for r in rows], 0.27, label="보이는 영역 IoU≥0.9 (20장 중)", color="#81c784")
    ax.bar(x + 0.27, [len(r[3]) for r in rows], 0.27, label="문서 없는 사진에서 '찾음' (6장 중)", color="#c62828")
    for xi, r in zip(x, rows):
        ax.text(xi - 0.27, r[1] + 0.2, str(r[1]), ha="center", fontsize=9)
        ax.text(xi + 0.27, len(r[3]) + 0.2, str(len(r[3])), ha="center", fontsize=9, color="#c62828")
    ax.set_xticks(x)
    short = ["R1~R7\n(처음 버전)", "R1~R8\n(최종)", "+ R9\n허용 오차 키우기", "+ R10\n밝기·채도 분할", "+ R11\n최소 회전 직사각형",
             "+ R12\n사진 전체", "+ R10 + R12", "R10만\n(엣지 대신)"]
    ax.set_xticklabels(short, fontsize=9)
    ax.set_ylim(0, 16)
    ax.legend(loc="upper left", fontsize=9, ncol=3)
    ax.set_title("규칙을 하나씩 더해 보기: 고치는 사진만큼 깨지는 사진·잘못 찾는 사진이 생긴다", fontsize=13)
    # 예시: 밝기·채도 분할만 쓸 때 고치는 사진(#6)과 깨지는 사진(#13)
    seg_name = "R10만 (엣지 대신 밝기·채도 분할)"
    seg_strict, seg_sc = marks[seg_name]
    rank = {"S": 3, "v": 2, "f": 1, ".": 0}
    ref_marks = [mark(s) for s in marks["R1~R8 (최종: + 볼록 껍질)"][1]]
    seg_marks = [mark(s) for s in seg_sc]
    ex_fixed = [i for i in range(20) if seg_strict[i] and not ref[i]][:2]
    ex_broken = [i for i in range(20) if rank[seg_marks[i]] < rank[ref_marks[i]]][:2]
    fn = dict(sets)[seg_name]
    picks = [(i, "R10만 쓰면 고쳐짐") for i in ex_fixed] + [(i, "R10만 쓰면 더 나빠짐") for i in ex_broken]
    for k, (i, label) in enumerate(picks[:4]):
        a = fig.add_axes([0.03 + k * 0.245, 0.03, 0.22, 0.42])
        vis = images[i].copy()
        q = fn(images[i])
        q0 = detect(images[i], DEFAULT).quad
        th = max(3, vis.shape[1] // 250)
        if q0 is not None:
            cv2.polylines(vis, [np.round(q0).astype(np.int32)], True, (255, 200, 0), th)
        if q is not None:
            cv2.polylines(vis, [np.round(q).astype(np.int32)], True, (0, 0, 255), th)
        show(a, thumb(vis, 600), f"#{i}: {label}\n하늘색 = 엣지 규칙(최종), 빨강 = R10", fontsize=10)
    save(fig, FIGURE_DIR / "rules_tradeoff.png", tight=False)
    print(f"\n그림 예시: R10만 쓰면 고쳐지는 사진 {ex_fixed}, 판정이 나빠지는 사진 {ex_broken} "
          f"(최종 {[ref_marks[i] for i in ex_broken]} → R10 {[seg_marks[i] for i in ex_broken]})")
    tee.close()


if __name__ == "__main__":
    main()
