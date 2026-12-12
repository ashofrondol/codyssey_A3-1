"""가우시안 블러가 '필터를 한 칸씩 밀며 곱하고 더하는' 슬라이딩 윈도우라는 것을 단계별로 보이는 그림.

    uv run python experiments/exp_blur_sliding.py     # 몇 초. figures/mech_blur_sliding.png, logs/exp_blur_sliding.log

#7(영수증)을 앱처럼 긴 변 800으로 줄이고 흑백으로 바꾼 사진에서, 종이 테두리를 가로지르는 8×8 조각을 잘라
3×3 가우시안 필터 [[1,2,1],[2,4,2],[1,2,1]] / 16을 세 위치에 놓고 계산한다. 실제 앱은 7×7 필터지만 방법은 같다.
마지막에 손 계산이 cv2.filter2D와 같은지 확인한다. 앱 코드와 기존 결과는 바꾸지 않는다.
"""
from __future__ import annotations

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from common import FIGURE_DIR, Tee, load_all
from config import DEFAULT
from plotting import save, setup_korean
from preprocess import resize_for_detection, to_gray

K = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float64)
N = 8  # 조각 크기


def pick_patch(gray: np.ndarray) -> tuple[int, int]:
    """y=300 줄에서 밝기 변화가 가장 큰 곳(종이 테두리)을 가운데로 하는 8×8 조각의 왼쪽 위 좌표."""
    row = gray[300].astype(int)
    x = int(np.argmax(np.abs(np.diff(row[50:-50])))) + 50
    return 300 - N // 2, x - N // 2


def draw_grid(ax, vals, title, box=None, box_color="#E24B4A", hl=None, fmt="{:.0f}", vmin=0, vmax=255, cmap="gray",
              mask=None):
    h, w = vals.shape
    shown = np.where(mask, vals, np.nan) if mask is not None else vals
    ax.imshow(shown, cmap=cmap, vmin=vmin, vmax=vmax)
    for i in range(h):
        for j in range(w):
            if mask is not None and not mask[i, j]:
                continue
            v = vals[i, j]
            dark = (v - vmin) / (vmax - vmin + 1e-9) < 0.55 if cmap == "gray" else False
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8,
                    color="white" if dark else "black", fontweight="bold" if hl == (i, j) else None)
    if box is not None:
        (r, c, s) = box
        ax.add_patch(Rectangle((c - 0.5, r - 0.5), s, s, fill=False, ec=box_color, lw=2.5))
    if hl is not None:
        ax.add_patch(Rectangle((hl[1] - 0.5, hl[0] - 0.5), 1, 1, fill=False, ec="#378ADD", lw=2.5))
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_title(title, fontsize=10)


def main():
    log = Tee("exp_blur_sliding")
    setup_korean()
    images, _ = load_all()
    small, _ = resize_for_detection(images[7], DEFAULT.detect_max_side)
    gray = to_gray(small)
    y0, x0 = pick_patch(gray)
    patch = gray[y0:y0 + N, x0:x0 + N].astype(np.float64)
    print(f"#7 축소 흑백 {gray.shape}, 조각 위치 y={y0}..{y0 + N - 1}, x={x0}..{x0 + N - 1}")
    print("조각 값:\n" + "\n".join(" ".join(f"{int(v):3d}" for v in r) for r in patch))

    # 안쪽 6×6 출력: 필터가 조각 안에 다 들어가는 칸만 (가장자리 처리 없이 보이기 위해)
    out = np.zeros((N - 2, N - 2))
    for i in range(1, N - 1):
        for j in range(1, N - 1):
            out[i - 1, j - 1] = (patch[i - 1:i + 2, j - 1:j + 2] * K).sum() / K.sum()
    ref = cv2.filter2D(patch, -1, K / K.sum(), borderType=cv2.BORDER_REFLECT_101)[1:-1, 1:-1]
    print(f"손 계산 vs cv2.filter2D (안쪽 6×6) 최대 차: {np.abs(out - ref).max():.2e}")

    # 세 위치: 첫 칸, 바로 오른쪽 칸, 테두리 위 칸
    centers = [(1, 1), (1, 2), (4, N // 2)]
    fig, axes = plt.subplots(len(centers), 4, figsize=(17, 4.4 * len(centers)),
                             gridspec_kw={"width_ratios": [1.25, 0.6, 0.6, 1.0]})
    order = [(i, j) for i in range(1, N - 1) for j in range(1, N - 1)]
    for row, (ci, cj) in enumerate(centers):
        win = patch[ci - 1:ci + 2, cj - 1:cj + 2]
        prod = win * K
        val = prod.sum() / K.sum()
        print(f"\n위치 (행 {ci}, 열 {cj}): 창 {win.astype(int).tolist()}")
        print(f"  곱의 합 {prod.sum():.0f} ÷ 16 = {val:.2f} → {int(round(val))}")
        draw_grid(axes[row, 0], patch, f"① 사진 조각 8×8 (#7 종이 테두리)\n빨간 창 = 필터를 놓은 곳, 가운데 칸 (행 {ci}, 열 {cj})",
                  box=(ci - 1, cj - 1, 3))
        draw_grid(axes[row, 1], win, "② 창 안의 값 9개")
        draw_grid(axes[row, 2], K, "③ 필터 가중치 (÷16)\n가운데일수록 크다", cmap="Oranges", vmin=0, vmax=6)
        k = order.index((ci, cj))
        full = np.zeros((N, N))
        full[1:-1, 1:-1] = out
        mask = np.zeros((N, N), dtype=bool)
        for (a_, b_) in order[:k + 1]:
            mask[a_, b_] = True
        draw_grid(axes[row, 3], full, f"④ 결과 (같은 자리에 적음): 합 {prod.sum():.0f} ÷ 16 = {val:.1f}\n"
                                      f"창 가운데 칸 자리(파랑)에 적고 한 칸 옮겨 반복 ({k + 1}/36칸)",
                  hl=(ci, cj), mask=mask)
        axes[row, 3].add_patch(Rectangle((-0.5, -0.5), N, N, fill=False, ec="#B4B2A9", lw=1, ls="--"))
        terms = " + ".join(f"{int(a)}×{int(b)}" for a, b in zip(win.ravel()[:3], K.ravel()[:3]))
        axes[row, 1].text(1, 3.1, f"{terms} + … (9개)", ha="center", va="top", fontsize=8)
    fig.suptitle("가우시안 블러 = 필터(가중치 표)를 사진 위에서 한 칸씩 밀며, 겹친 칸끼리 곱해 더하고 가중치 합으로 나누기\n"
                 "모든 칸은 원본 값으로 계산한다(앞에서 블러한 값을 다시 쓰지 않음). 바깥 한 줄은 이 그림에서 비워 두었고, 실제로는 사진을 거울처럼 접어 채운다. 앱의 7×7 필터도 같은 방법이다.",
                 fontsize=12)
    save(fig, FIGURE_DIR / "mech_blur_sliding.png")
    print("\n→ figures/mech_blur_sliding.png")
    log.close()


if __name__ == "__main__":
    main()
