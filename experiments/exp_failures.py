"""실패 원인 분석: 최종 설정에서 실패한 사진마다 파라미터를 바꿔 다시 돌려 보고 결과를 기록한다.

- logs/exp_failures.log: 사진별 시도표 (무엇을 바꿨나 → 찾았나, 오차, IoU)
- figures/failure_cases.png: 자세히 분석한 5건의 원본/엣지/결과 (기본값 vs 가장 나은 시도)
"""
from __future__ import annotations

import cv2
import numpy as np

from common import FIGURE_DIR, Tee, load_all, mark
from config import DEFAULT
from metrics import score
from pipeline import detect, draw_quad
from plotting import save, setup_korean, show, thumb

ATTEMPTS = [
    ("기본값 (blur 7, 50/150)", {}),
    ("블러 약하게 (blur 3)", {"blur_ksize": 3}),
    ("블러 없음 (blur 1)", {"blur_ksize": 1}),
    ("블러 강하게 (blur 15)", {"blur_ksize": 15}),
    ("임계값 낮춤 (25/75)", {"canny_low": 25, "canny_high": 75}),
    ("임계값 크게 낮춤 (0/50)", {"canny_low": 0, "canny_high": 50}),
    ("임계값 높임 (100/200)", {"canny_low": 100, "canny_high": 200}),
    ("임계값 크게 높임 (150/300)", {"canny_low": 150, "canny_high": 300}),
    ("팽창 3회 (끊김 잇기)", {"dilate_iter": 3}),
    ("근사 허용 오차 키움 (2%→5%)", {"eps_max": 0.05}),
    ("면적 하한 낮춤 (10%→3%)", {"min_area_ratio": 0.03}),
    ("볼록 껍질 끔 (R8 끔)", {"use_hull": False}),
]

# 자세히 볼 실패 사례와 원인 (사진을 보고 쓴 설명. 시도 결과는 실행해서 채운다)
DETAIL = {
    6: "그림자·햇빛 얼룩: 흰 영수증과 밝은 대리석의 밝기 차가 작아 위쪽·오른쪽 테두리 엣지가 약하다. 대신 나뭇잎 그림자 경계가 강한 엣지가 된다.",
    13: "색 대비: 명함 위 모서리의 파란 삼각형과 어두운 나무 책상의 밝기 차가 작아 그 부분 테두리가 안 잡힌다. 흰 부분과 파란 부분 사이 경계가 테두리 대신 잡혀 모서리가 잘린다.",
    17: "가림(집게): 왼쪽 위 모서리에 검은 집게가 물려 있다. 블러 7에서는 종이 테두리와 집게 엣지가 한 덩어리가 되고, 볼록 껍질(R8)이 집게까지 감싸 왼쪽 위 꼭짓점이 집게 위쪽으로 끌려간다. 블러를 끄면(1) 종이 테두리가 집게와 떨어져 성공하지만, 대신 바닥 질감 엣지가 크게 늘어 다른 사진에서는 깨진다.",
    1: "구겨짐 + 어지러운 배경: 종이 테두리가 곧은 선이 아니고 오른쪽 위 모서리는 접혀 있다. 배경의 포스트잇·필통 엣지가 종이 테두리와 이어진다.",
    16: "배경 없음: 종이가 화면 전체를 채워 종이 테두리 자체가 사진에 없다. 가장 큰 닫힌 사각형은 문서 안의 표 테두리다.",
}
BRIEF = {
    0: "문서의 세 모서리가 화면 밖 + 휴대폰 그림자 + 유광 테이블 반사",
    2: "왼쪽 아래 모서리가 화면 밖(아래 가장자리에 걸침) + 위쪽이 화면 끝에 닿음",
    3: "구겨짐 + 꽃무늬 천 + 세 모서리가 화면 밖. 가장 큰 사각형이 문서 안 표가 됨",
    8: "왼쪽 아래 모서리가 화면 밖. 보이는 영역은 맞게 잡음(IoU 0.95)",
    9: "손으로 들고 찍어 세 모서리가 화면 밖 + 손가락 가림 + 펜이 테두리를 가로지름",
    12: "세 모서리가 화면 밖 + 문서 절반을 가르는 강한 그림자",
    15: "두 모서리가 화면 밖 + 대각선 그림자",
    19: "사진 8장을 붙인 콜라주. 칸 사이 흰 경계선이 가장 큰 사각형이 됨",
}


def run_attempts(img, g):
    out = []
    for name, kw in ATTEMPTS:
        r = detect(img, DEFAULT.with_(**kw))
        sc = score(r.quad, g)
        out.append((name, kw, r, sc))
    return out


def main():
    tee = Tee("exp_failures")
    setup_korean()
    images, gt = load_all()
    base = [score(detect(im, DEFAULT).quad, g) for im, g in zip(images, gt)]
    fails = [i for i in range(20) if not base[i].strict]
    print(f"최종 설정에서 실패한 사진 {len(fails)}장: {fails}")
    detail_rows = []
    for i in fails:
        g = gt[i]
        att = run_attempts(images[i], g)
        cause = DETAIL.get(i) or BRIEF.get(i, "")
        print(f"\n### #{i} {g['file']} ({g['row']}, 화면 안 모서리 {sum(g['in_frame'])}개)")
        print(f"원인: {cause}")
        print("| 시도 | 판정 | 최대 꼭짓점 오차 | 보이는 영역 IoU | 면적 조건 통과 윤곽선 |")
        print("|---|---|---|---|---|")
        for name, kw, r, sc in att:
            err = "-" if not sc.found else f"{100 * sc.max_err_ratio:.1f}%"
            print(f"| {name} | {mark(sc)} | {err} | {sc.iou_visible:.2f} | {len(r.search.contours)} |")
        fixed = [name for name, kw, r, sc in att if sc.strict]
        print(f"→ 성공한 시도: {', '.join(fixed) if fixed else '없음'}")
        if i in DETAIL:
            # 기본값까지 포함한 12가지 중 가장 나은 것: 엄격 성공 > 보이는 영역 > 꼭짓점 오차 작은 순 (못 찾으면 맨 뒤)
            def rank(a):
                return (not a[3].strict, not a[3].visible_ok, a[3].max_err if a[3].found else float("inf"))
            best = min(att, key=rank)
            if best is att[0]:
                # 기본값보다 나은 시도가 없으면, 기본값 다음으로 나은 시도를 보여 주되 제목에 그렇게 적는다
                alt = min(att[1:], key=rank)
                best = (f"나아진 시도 없음. 그다음: {alt[0]}", *alt[1:])
            detail_rows.append((i, att[0], best))

    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(detail_rows), 5, figsize=(20, 3.9 * len(detail_rows)))
    for row, (i, (n0, _, r0, s0), (nb, _, rb, sb)) in zip(axes, detail_rows):
        vis = images[i].copy()
        cv2.polylines(vis, [np.round(gt[i]["corners"]).astype(np.int32)], True, (0, 200, 0), max(3, vis.shape[1] // 250))
        show(row[0], thumb(vis, 500), f"#{i} 원본 + 정답(초록)")
        for c, (name, r, sc) in enumerate([(n0, r0, s0), (nb, rb, sb)]):
            res = r.small.copy()
            cv2.drawContours(res, r.search.contours[:3], -1, (255, 200, 0), 2)
            if r.search.quad is not None:
                res = draw_quad(res, r.search.quad, (0, 0, 255), 3, labels=False)
            verdict = {"S": "성공", "v": "보이는 부분만", "f": "틀린 사각형", ".": "못 찾음"}[mark(sc)]
            show(row[1 + 2 * c], thumb(r.edges_closed, 500), f"{name}\n엣지")
            show(row[2 + 2 * c], thumb(res, 500), f"결과: {verdict}" + ("" if not sc.found else f" (오차 {100 * sc.max_err_ratio:.1f}%)"))
    fig.suptitle("실패 사례: 기본값(2~3열)과 기본값 포함 12가지 중 가장 나은 시도(4~5열). 초록 = 정답, 하늘색 = 면적 조건을 통과한 윤곽선, 빨강 = 고른 사각형", fontsize=14, y=1.01)
    save(fig, FIGURE_DIR / "failure_cases.png")
    tee.close()


if __name__ == "__main__":
    main()
