"""엣지 검출 계통도: 이 과제가 쓰는 기술이 연구 흐름의 어디쯤에 있는지 보여 주는 그림.

    uv run python experiments/exp_edge_lineage.py     # 몇 초. figures/edge_lineage.png, logs/exp_edge_lineage.log

사진이나 앱 코드는 쓰지 않는다. 아래 NODES(방법, 연도, 갈래)와 EDGES(무엇이 무엇을 이었나)를 그림으로 옮길 뿐이다.
가로축은 연도인데, 2000년 이후는 방법이 촘촘해서 1년을 2배 너비로 그린다.
글상자가 겹치지 않도록 일부 상자는 가로 위치(NODES의 세 번째 값)를 실제 연도에서 몇 년 옮겼다. 정확한 연도는 상자 글자에 있다.
이 과제가 쓰는 기술(USED)은 굵은 글씨 + 강조 색으로 표시한다.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch

from common import FIGURE_DIR, Tee
from plotting import pick_fonts, save, setup_korean

ACCENT = "#C8442B"      # 이 과제가 쓰는 기술
ACCENT_BG = "#FBE3DC"
LANE_BG = ["#EEF3FA", "#EEF7EE", "#F7F2E8"]
BOX_BG = "#FFFFFF"
BOX_EDGE = "#8A8A8A"
TEXT = "#222222"
ARROW = "#6B6B6B"

LANES = ["(1) 엣지 찾기", "(2) 엣지를 모양으로", "(3) 이진화"]
# 갈래마다 세로 위치(위가 0). 갈래 하나 안에서 줄을 나눠 글자가 겹치지 않게 한다.
LANE_TOP = [0.0, -5.4, -9.4]
LANE_H = [5.0, 3.6, 2.6]

# (키, 화면 글자, 연도, 갈래, 갈래 안 줄(0=위), 이 과제가 쓰나)
NODES = [
    # (1) 엣지 찾기
    ("roberts", "Roberts\n1963\n미분 연산자", 1963, 0, 3, False),
    ("sobel", "Sobel\n1968\n미분 연산자", 1968, 0, 1, True),
    ("prewitt", "Prewitt\n1970\n미분 연산자", 1970.5, 0, 3, False),
    ("marr", "Marr–Hildreth\n1980\nLoG 영교차", 1980, 0, 1, False),
    ("canny", "Canny\n1986\n세 기준 + 히스테리시스", 1986, 0, 3, True),
    ("deriche", "Deriche\n1987\n재귀 필터", 1992.5, 0, 4, False),
    ("perona", "Perona–Malik\n1990\n비등방 확산", 1996, 0, 1, False),
    ("pb", "Pb (Martin 외)\n2004\n사람 정답으로 학습", 2004, 0, 3, False),
    ("gpb", "gPb (Arbeláez 외)\n2011\nBSDS500", 2009.5, 0, 1, False),
    ("se", "Structured Edges\n2013 (Dollár·Zitnick)\n랜덤 포레스트", 2012, 0, 3, False),
    ("hed", "HED\n2015 (Xie·Tu)\n딥러닝 대표 출발점", 2015.5, 0, 2, False),
    ("rcf", "RCF\n2017 (Liu 외)", 2017.5, 0, 0, False),
    ("bdcn", "BDCN\n2019 (He 외)", 2019.5, 0, 2, False),
    ("dexined", "DexiNed\n2020 (Soria 외)", 2021, 0, 4, False),
    ("pidinet", "PiDiNet\n2021 (Su 외)", 2022, 0, 0, False),
    ("edter", "EDTER\n2022 (Pu 외)\n트랜스포머", 2023, 0, 2, False),
    # (2) 엣지를 모양으로
    ("hough", "허프 변환\n1962 특허 (Hough)", 1963, 1, 1, False),
    ("dudahart", "Duda & Hart\n1972\n직선 허프 (ρ, θ)", 1970, 1, 2, False),
    ("dp", "Douglas–Peucker\n1973\n꼭짓점 줄이기", 1976.5, 1, 0, True),
    ("sklansky", "Sklansky\n1982\n볼록 껍질", 1982, 1, 1, True),
    ("suzuki", "Suzuki & Abe\n1985\n경계 따라가기", 1987.5, 1, 0, True),
    ("lsd", "LSD (von Gioi 외)\n2010\n선분 검출", 2010, 1, 2, False),
    # (3) 이진화
    ("otsu", "Otsu\n1979\n전역 문턱값 (비교에만 씀)", 1976.5, 2, 0, False),
    ("niblack", "Niblack\n1986\n주변 평균 + 표준편차", 1988, 2, 1, False),
    ("sauvola", "Sauvola & Pietikäinen\n2000\n문서용 국소 문턱값", 2000, 2, 0, False),
    ("adaptive", "주변 가우시안 평균 − C\nOpenCV adaptiveThreshold\n(2000년대, 이 과제의 D 단계)", 2006, 2, 1, True),
]

# (앞, 뒤, 짧은 설명, 실선=직접 이어짐 / 점선=생각이 이어짐)
EDGES = [
    ("roberts", "sobel", "", True),
    ("roberts", "prewitt", "", True),
    ("sobel", "marr", "블러 + 미분", True),
    ("marr", "canny", "", True),
    ("canny", "deriche", "", True),
    ("marr", "perona", "", False),
    ("canny", "pb", "밝기만 보면 질감에서 틀림", False),
    ("pb", "gpb", "", True),
    ("gpb", "se", "", True),
    ("se", "hed", "", True),
    ("hed", "rcf", "", True),
    ("hed", "bdcn", "", True),
    ("hed", "dexined", "", True),
    ("rcf", "pidinet", "", True),
    ("bdcn", "edter", "", True),
    ("hough", "dudahart", "", True),
    ("dudahart", "lsd", "", False),
    ("otsu", "niblack", "전역 → 주변", False),
    ("niblack", "sauvola", "", True),
    ("niblack", "adaptive", "", False),
]


def xpos(year: float) -> float:
    """2000년 이후는 1년을 2배로 늘린다."""
    return year - 1958 if year < 2000 else 42 + 2 * (year - 2000)


def ypos(lane: int, row: int) -> float:
    rows = {0: 5, 1: 3, 2: 2}[lane]
    top, h = LANE_TOP[lane], LANE_H[lane]
    return top - h * (row + 0.5) / rows


def edge_point(ax, text, p_from, p_to):
    """p_from(글상자 가운데)에서 p_to 쪽으로 그은 직선이 글상자 테두리와 만나는 점(데이터 좌표).

    화살표를 글상자 가장자리에서 멈춰야 화살촉이 상자에 가려지지 않는다."""
    inv = ax.transData.inverted()
    (bx0, by0), (bx1, by1) = inv.transform(text.get_bbox_patch().get_window_extent())
    hw, hh = (bx1 - bx0) / 2, (by1 - by0) / 2
    dx, dy = p_to[0] - p_from[0], p_to[1] - p_from[1]
    t = min(hw / abs(dx) if dx else float("inf"), hh / abs(dy) if dy else float("inf"))
    return p_from[0] + dx * t, p_from[1] + dy * t


def main():
    tee = Tee("exp_edge_lineage")
    setup_korean()
    # AppleGothic에는 굵은 글꼴과 á·− 글자가 없어 Apple SD Gothic Neo를 먼저 쓴다
    plt.rcParams["font.family"] = pick_fonts("Apple SD Gothic Neo", "AppleGothic", "NanumGothic")
    fig, ax = plt.subplots(figsize=(21, 11.5))
    x0, x1 = xpos(1958), xpos(2025.5)

    # 갈래 배경과 이름
    for i, name in enumerate(LANES):
        top, h = LANE_TOP[i], LANE_H[i]
        ax.add_patch(plt.Rectangle((x0, top - h), x1 - x0, h, color=LANE_BG[i], zorder=0, lw=0))
        ax.text(x0 + 0.4, top - 0.18, name, fontsize=13, fontweight="bold", va="top", ha="left", color=TEXT)

    # (1) 갈래 안의 시대 구분 (무엇이 바뀌었나)
    eras = [(1960, 1972.5, "미분 연산자"), (1972.5, 1993, "블러 + 미분, '좋은 엣지'를 수식으로"),
            (1993, 2001, "잡음 줄이기"), (2001, 2014.3, "사람이 그린 정답으로 학습"), (2014.3, 2025.5, "딥러닝")]
    for a, b, label in eras:
        ax.plot([xpos(a) + 0.3, xpos(b) - 0.3], [0.45, 0.45], color="#4A6FA5", lw=2, solid_capstyle="butt")
        ax.text((xpos(a) + xpos(b)) / 2, 0.62, label, ha="center", va="bottom", fontsize=10.5, color="#4A6FA5")

    # 연도 눈금
    ticks = [1960, 1970, 1980, 1990, 2000, 2005, 2010, 2015, 2020, 2025]
    for t in ticks:
        ax.axvline(xpos(t), color="#CFCFCF", lw=0.8, zorder=0.5, ls=(0, (2, 3)))
    ax.set_xticks([xpos(t) for t in ticks], [str(t) for t in ticks], fontsize=11)
    ax.axvspan(xpos(2000), xpos(2000) + 0.001, color="#999999")
    ax.text(xpos(2000) + 0.3, LANE_TOP[2] - LANE_H[2] - 0.15, "← 2000년부터 가로 2배 →", fontsize=9.5,
            color="#666666", va="top")

    texts = {}
    for key, label, year, lane, row, used in NODES:
        t = ax.text(xpos(year), ypos(lane, row), label, ha="center", va="center", fontsize=10 if used else 9.5,
                    fontweight=800 if used else "normal", color=ACCENT if used else TEXT, zorder=3,
                    linespacing=1.25,
                    bbox=dict(boxstyle="round,pad=0.35", fc=ACCENT_BG if used else BOX_BG,
                              ec=ACCENT if used else BOX_EDGE, lw=2.2 if used else 0.9))
        texts[key] = t
        print(f"{year:7.1f}  갈래{lane + 1}  {'[이 과제]' if used else '         '}  {label.splitlines()[0]}")

    ax.set_xlim(x0, x1)
    ax.set_ylim(LANE_TOP[2] - LANE_H[2] - 0.5, 1.25)
    ax.set_yticks([])
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.set_title("엣지 검출 계통도: 이 과제가 쓰는 기술(굵은 글씨, 빨간 테두리)은 대부분 1960~80년대 고전 방법이다",
                 fontsize=15, pad=14)

    fig.tight_layout()
    fig.canvas.draw()  # 글상자 위치를 먼저 정해 두어야 화살표가 상자 가장자리에서 멈춘다
    print("\n계보 화살표")
    for a, b, note, solid in EDGES:
        ta, tb = texts[a], texts[b]
        pa, pb = ta.get_position(), tb.get_position()
        rad = 0.0 if abs(pa[1] - pb[1]) < 0.01 else (0.12 if pb[1] > pa[1] else -0.12)
        sa, sb = edge_point(ax, ta, pa, pb), edge_point(ax, tb, pb, pa)
        arr = FancyArrowPatch(sa, sb, shrinkA=2, shrinkB=2,
                              arrowstyle="-|>", mutation_scale=16, color=ARROW, lw=1.3,
                              ls="-" if solid else (0, (4, 3)), connectionstyle=f"arc3,rad={rad}", zorder=2)
        ax.add_patch(arr)
        if note:
            mx, my = (pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2
            ax.text(mx, my, note, fontsize=9, color="#555555", ha="center", va="center", zorder=2.5,
                    bbox=dict(boxstyle="round,pad=0.15", fc=LANE_BG[0] if a in ("sobel", "canny") else LANE_BG[2],
                              ec="none"))
        print(f"  {a} -> {b}  {'실선' if solid else '점선'}  {note}")

    handles = [
        Patch(fc=ACCENT_BG, ec=ACCENT, lw=2.2, label="이 과제가 쓰는 기술 (굵은 글씨)"),
        Patch(fc=BOX_BG, ec=BOX_EDGE, lw=0.9, label="이 과제가 쓰지 않는 방법"),
        Line2D([], [], color=ARROW, lw=1.3, label="직접 이어짐 (앞 방법을 고치거나 넓힘)"),
        Line2D([], [], color=ARROW, lw=1.3, ls=(0, (4, 3)), label="생각이 이어짐 (문제의식·아이디어를 물려받음)"),
    ]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, -0.045), ncol=4, fontsize=10.5,
              frameon=False)
    save(fig, FIGURE_DIR / "edge_lineage.png", tight=False)
    tee.close()


if __name__ == "__main__":
    main()
