"""그림 공통 설정: 한글 글꼴(macOS AppleGothic, Ubuntu NanumGothic), 마이너스 기호 깨짐 방지, 저장."""
from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402


def pick_fonts(*names: str) -> list[str]:
    """설치된 글꼴만 순서대로 남긴다. macOS는 AppleGothic, Ubuntu는 NanumGothic(fonts-nanum)이 잡힌다."""
    installed = {f.name for f in font_manager.fontManager.ttflist}
    return [n for n in names if n in installed] + ["DejaVu Sans"]


def setup_korean() -> None:
    plt.rcParams["font.family"] = pick_fonts("AppleGothic", "NanumGothic", "Malgun Gothic")
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 110


def save(fig, path: str | Path, tight: bool = True) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if tight:
        fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    try:
        shown = path.resolve().relative_to(Path(__file__).resolve().parent.parent)
    except ValueError:
        shown = path
    print(f"그림 저장: {shown}")


def rgb(img: np.ndarray) -> np.ndarray:
    """OpenCV BGR → matplotlib RGB. 흑백은 그대로."""
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def show(ax, img: np.ndarray, title: str = "", fontsize: int = 9) -> None:
    ax.imshow(rgb(img), cmap="gray" if img.ndim == 2 else None, vmin=0, vmax=255)
    ax.set_title(title, fontsize=fontsize)
    ax.axis("off")


def thumb(img: np.ndarray, max_side: int = 600) -> np.ndarray:
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    return img if s >= 1 else cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
