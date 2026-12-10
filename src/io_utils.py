"""이미지 읽기/저장과 에러 종류.

cv2.imread는 파일이 없거나 이미지가 아니어도 예외 없이 None을 돌려준다.
그래서 여기서 경우를 나눠 이유가 담긴 예외로 바꾼다. 앱은 이 예외를 잡아 메시지를 보여 주고 끝낸다.
한글 경로에서도 동작하도록 np.fromfile + cv2.imdecode로 읽는다(Windows의 imread는 한글 경로를 못 읽는다).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from config import IMAGE_EXTS


class ScannerError(Exception):
    """앱이 사용자에게 보여 줄 에러의 공통 부모."""


class ImageNotFoundError(ScannerError):
    pass


class ImageReadError(ScannerError):
    pass


class DocumentNotFoundError(ScannerError):
    pass


def load_image(path: str | Path) -> np.ndarray:
    """BGR uint8 (H, W, 3) 배열을 돌려준다. 실패하면 ScannerError."""
    p = Path(str(path).strip().strip('"').strip("'")).expanduser()
    if not p.exists():
        raise ImageNotFoundError(f"파일이 없습니다: {p}")
    if p.is_dir():
        raise ImageReadError(f"폴더입니다. 이미지 파일 경로를 주세요: {p}")
    data = np.fromfile(str(p), dtype=np.uint8)
    if data.size == 0:
        raise ImageReadError(f"빈 파일입니다: {p}")
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ImageReadError(f"이미지로 읽을 수 없는 파일입니다 (지원 확장자 예: {', '.join(IMAGE_EXTS)}): {p}")
    # 흑백(H, W)이나 투명도가 있는 (H, W, 4)도 (H, W, 3) BGR로 맞춘다.
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    if img.dtype != np.uint8:  # 16비트 PNG 등
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if min(img.shape[:2]) < 32:
        raise ImageReadError(f"이미지가 너무 작습니다 {img.shape[1]}x{img.shape[0]}: {p}")
    return img


def save_image(path: str | Path, img: np.ndarray) -> Path:
    """확장자(.jpg/.png)에 맞춰 저장. 한글 경로도 되도록 imencode + tofile."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ext = p.suffix.lower() or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise ScannerError(f"저장 실패: {p}")
    buf.tofile(str(p))
    return p


def list_images(folder: str | Path) -> list[Path]:
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_EXTS)
