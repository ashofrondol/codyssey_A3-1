"""한눈에 보기 그림: 입력 사진 → 찾은 테두리와 네 귀퉁이 → 펴진 결과 → 이진화 결과 (4칸).

- figures/overview_before_after.png : #7 영수증, 기본값 (README "한눈에 보기")
"""
from __future__ import annotations

from common import FIGURE_DIR, load_all
from pipeline import draw_quad, scan
from plotting import save, setup_korean, show, thumb


def main():
    setup_korean()
    import matplotlib.pyplot as plt
    images, _ = load_all()

    i = 7
    r = scan(images[i])
    p = r.params
    steps = [
        (thumb(images[i], 800), f"입력 사진 (#{i})"),
        (thumb(draw_quad(images[i], r.quad, (0, 0, 255), 6), 800), "A·B. 종이 테두리를 찾고\n네 귀퉁이를 고른다 (빨강)"),
        (r.warped, f"C. 잡아당겨 편다\n{r.warped.shape[1]}x{r.warped.shape[0]}"),
        (r.scanned, f"D. 흑백 복사처럼 깨끗하게\n(적응형 이진화, 블록 {p.thresh_block}, C {p.thresh_c})"),
    ]
    ratios = [im.shape[1] / im.shape[0] for im, _ in steps]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.6), gridspec_kw={"width_ratios": ratios})
    for ax, (img, title) in zip(axes, steps):
        show(ax, img, title, fontsize=11)
    save(fig, FIGURE_DIR / "overview_before_after.png")
    print(f"#{i}: 꼭짓점 {r.quad.round(1).tolist()}, 결과 크기 {r.warped.shape[1]}x{r.warped.shape[0]}")


if __name__ == "__main__":
    main()
