"""보너스 3: 스캔 결과를 PDF로 저장.

엄격 성공한 사진들의 스캔본(이진화)과 펴진 컬러 결과를 각각 여러 쪽 PDF 하나로 묶고,
PDF 원문에서 쪽 수와 각 쪽의 크기(MediaBox, 단위 pt = 1/72인치)를 읽어 맞는지 확인한다.

- outputs/pdf/scans_bw.pdf, outputs/pdf/scans_color.pdf
- logs/exp_bonus_pdf.log, figures/bonus_pdf_pages.png
"""
from __future__ import annotations

import csv
import re

from common import FIGURE_DIR, OUTPUT_DIR, RESULT_DIR, Tee, load_all
from pdf_export import count_pdf_pages, images_to_pdf
from pipeline import scan
from plotting import save, setup_korean, show

DPI = 300


def media_boxes(path):
    data = path.read_bytes()
    return [tuple(float(v) for v in m) for m in re.findall(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]", data)]


def main():
    tee = Tee("exp_bonus_pdf")
    setup_korean()
    images, gt = load_all()
    with open(RESULT_DIR / "evaluation.csv", encoding="utf-8") as f:
        ok = [int(r["id"]) for r in csv.DictReader(f) if r["strict"] == "True"]
    print(f"엄격 성공한 사진 {len(ok)}장을 PDF로 묶는다: {ok}")
    results = {i: scan(images[i]) for i in ok}
    out = OUTPUT_DIR / "pdf"
    for name, key in (("scans_bw.pdf", "scanned"), ("scans_color.pdf", "warped")):
        pages = [getattr(results[i], key) for i in ok]
        p = images_to_pdf(pages, out / name, dpi=DPI)
        n = count_pdf_pages(p)
        boxes = media_boxes(p)
        print(f"\n{p.relative_to(OUTPUT_DIR.parent)}: {p.stat().st_size / 1e6:.2f} MB, 쪽 수 {n} (기대 {len(ok)}) → {'맞음' if n == len(ok) else '틀림'}")
        print("| 쪽 | 사진 | 픽셀 (너비x높이) | PDF 쪽 크기 (pt) | 기대 크기 = 픽셀/300*72 | mm |")
        print("|---|---|---|---|---|---|")
        for k, (i, img, box) in enumerate(zip(ok, pages, boxes), 1):
            h, w = img.shape[:2]
            exp = (w / DPI * 72, h / DPI * 72)
            good = abs(box[0] - exp[0]) < 1 and abs(box[1] - exp[1]) < 1
            print(f"| {k} | #{i} | {w}x{h} | {box[0]:.1f} x {box[1]:.1f} | {exp[0]:.1f} x {exp[1]:.1f} {'✓' if good else '✗'} | "
                  f"{box[0] / 72 * 25.4:.0f} x {box[1] / 72 * 25.4:.0f} |")
        assert n == len(ok) and len(boxes) == len(ok)
    print("\nPDF 쪽 크기는 '픽셀 수 / 300dpi'로 정해진다. 원본 사진 해상도가 낮아(긴 변 약 1400px) A4(210x297mm)보다 작은 쪽이 된다. "
          "인쇄 크기를 A4로 맞추려면 dpi를 픽셀/(297/25.4)로 낮추면 된다(예: 1340px 높이 → 약 115dpi).")

    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(ok), figsize=(2.6 * len(ok), 4.2))
    for ax, i in zip(axes, ok):
        show(ax, results[i].scanned, f"{ok.index(i) + 1}쪽 (#{i})", fontsize=10)
    fig.suptitle(f"scans_bw.pdf: 엄격 성공 {len(ok)}장을 한 PDF로 (쪽 수 {count_pdf_pages(out / 'scans_bw.pdf')} 확인)", y=1.02)
    save(fig, FIGURE_DIR / "bonus_pdf_pages.png")
    tee.close()


if __name__ == "__main__":
    main()
