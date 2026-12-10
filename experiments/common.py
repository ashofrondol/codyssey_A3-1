"""실험 스크립트 공통: 경로, 데이터 읽기, 로그를 화면과 파일에 함께 쓰기."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from config import DATA_DIR, FIGURE_DIR, LOG_DIR, OUTPUT_DIR, RESULT_DIR  # noqa: E402,F401
from io_utils import list_images, load_image  # noqa: E402
from metrics import load_gt  # noqa: E402

ROWS = ["단순 배경 + 정면", "그림자", "45도 이상 기울어짐", "복잡한 배경"]


def load_all():
    """(사진 목록, 정답 목록). 번호 = 파일 이름 정렬 순서."""
    files = list_images(DATA_DIR)
    if len(files) != 20:
        raise SystemExit(f"data/images에 사진 20장이 있어야 합니다 (지금 {len(files)}장). README '데이터셋' 절을 보세요.")
    gt = load_gt()
    assert [g["file"] for g in gt] == [f.name for f in files], "정답 파일과 사진 이름이 다릅니다"
    return [load_image(f) for f in files], gt


class Tee:
    """print 출력을 logs/<name>.log에도 쓴다."""

    def __init__(self, name: str):
        LOG_DIR.mkdir(exist_ok=True)
        self.f = open(LOG_DIR / f"{name}.log", "w", encoding="utf-8")
        self.out = sys.stdout
        sys.stdout = self

    def write(self, s):
        self.out.write(s)
        self.f.write(s)

    def flush(self):
        self.out.flush()
        self.f.flush()

    def close(self):
        sys.stdout = self.out
        self.f.close()


def mark(s) -> str:
    """판정 기호: S 엄격 성공, v 보이는 영역만 맞음, f 찾았지만 틀림, . 못 찾음."""
    return "S" if s.strict else ("v" if s.visible_ok else ("f" if s.found else "."))
