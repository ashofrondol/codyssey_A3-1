"""보너스 3: 스캔 결과를 PDF로 저장 (Pillow 사용. 명세가 보너스 3에 한해 허용).

쪽 크기는 '픽셀 수 / dpi'로 정해진다(기본 300dpi). 사진 해상도가 낮으면 A4보다 작은 쪽이 되므로,
인쇄 크기를 맞추려면 dpi를 낮춘다(experiments/exp_bonus_pdf.py 참고).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def to_pil(img: np.ndarray) -> Image.Image:
    if img.ndim == 2:
        return Image.fromarray(img, mode="L")
    return Image.fromarray(img[:, :, ::-1].copy(), mode="RGB")   # OpenCV는 BGR, Pillow는 RGB


def images_to_pdf(images: list[np.ndarray], path: str | Path, dpi: int = 300) -> Path:
    """여러 장을 한 PDF의 여러 쪽으로 저장한다."""
    if not images:
        raise ValueError("PDF로 만들 사진이 없습니다.")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    pages = [to_pil(im) for im in images]
    pages[0].save(p, "PDF", save_all=True, append_images=pages[1:], resolution=dpi)
    return p


def count_pdf_pages(path: str | Path) -> int:
    """만든 PDF가 몇 쪽인지 원문에서 '/Type /Page' 표시를 세어 확인한다(검증용)."""
    data = Path(path).read_bytes()
    return data.count(b"/Type /Page") - data.count(b"/Type /Pages")
