"""데이터셋 내려받기: cv19_test_images.zip → data/images/ (사진 20장).

  uv run python scripts/download_data.py

- 압축 파일은 data/raw/에 두고, SHA-256으로 내려받은 파일이 문서 작성 때와 같은지 확인한다.
- 파일 이름(한글)은 NFC로 맞춘다. macOS에서 만든 zip은 NFD(자모 분리)일 수 있어 정답 파일 이름과 어긋나기 때문이다.
- 압축 안의 경로는 쓰지 않고 파일 이름만 꺼내 data/images/ 아래에만 쓴다(압축 밖으로 쓰는 경로 차단).
"""
from __future__ import annotations

import hashlib
import sys
import unicodedata
import urllib.request
import zipfile
from pathlib import Path

URL = "https://download.codyssey.kr/cv19_test_images.zip"
SHA256 = "5a89619ffa06914ed232b7a6f3285954b5dc1c1e1bf6a07906a322c82d1973a6"
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "cv19_test_images.zip"
OUT = ROOT / "data" / "images"
EXTS = {".png", ".jpg", ".jpeg"}


def main() -> int:
    if not RAW.exists():
        RAW.parent.mkdir(parents=True, exist_ok=True)
        print(f"내려받는 중: {URL}")
        urllib.request.urlretrieve(URL, RAW)
    digest = hashlib.sha256(RAW.read_bytes()).hexdigest()
    if digest != SHA256:
        print(f"[경고] SHA-256이 다릅니다 ({digest}). 데이터가 바뀌었으면 결과 수치가 문서와 다를 수 있습니다.")
    OUT.mkdir(parents=True, exist_ok=True)
    n = 0
    with zipfile.ZipFile(RAW) as z:
        for info in z.infolist():
            name = unicodedata.normalize("NFC", Path(info.filename).name)
            if info.is_dir() or name.startswith(".") or Path(name).suffix.lower() not in EXTS:
                continue
            (OUT / name).write_bytes(z.read(info))
            n += 1
    print(f"{OUT.relative_to(ROOT)}에 사진 {n}장")
    return 0 if n == 20 else 1


if __name__ == "__main__":
    sys.exit(main())
