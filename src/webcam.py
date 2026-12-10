"""웹캠 모드 (선택 과제).

실시간 프레임마다 문서 사각형을 찾아 초록 선으로 표시한다.
  s: 현재 프레임을 펴고 이진화해 outputs/webcam/에 저장
  q 또는 ESC: 종료

실행 예
  uv run python src/webcam.py                 # 0번 카메라
  uv run python src/webcam.py --source 1      # 1번 카메라
  uv run python src/webcam.py --source video.mp4 --keys "20:s,40:q" --no-window   # 카메라 없이 시험
macOS에서 처음 실행하면 터미널의 카메라 접근 허용을 물어본다.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DEFAULT, OUTPUT_DIR  # noqa: E402
from io_utils import save_image  # noqa: E402
from pipeline import detect, draw_quad, rectify  # noqa: E402

WIN = "Webcam Scanner (s: save, q: quit)"


def open_source(src: str):
    """숫자면 카메라 번호, 아니면 동영상/사진 파일."""
    if src.isdigit():
        cap = cv2.VideoCapture(int(src))
    else:
        if not Path(src).exists():
            raise FileNotFoundError(f"파일이 없습니다: {src}")
        cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"카메라/영상을 열 수 없습니다: {src} (카메라 권한, 번호를 확인하세요)")
    return cap


def parse_keys(spec: str) -> dict[int, str]:
    """'20:s,40:q' → {20: 's', 40: 'q'} (몇 번째 프레임에서 어떤 키를 누른 것으로 칠지)."""
    out = {}
    for part in filter(None, spec.split(",")):
        n, k = part.split(":")
        out[int(n)] = k
    return out


def process_frame(frame: np.ndarray, params=DEFAULT):
    r = detect(frame, params)
    vis = frame.copy()
    if r.found:
        vis = draw_quad(vis, r.quad, (0, 255, 0), 3, labels=False)
    return r, vis


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0")
    ap.add_argument("--out", default=str(OUTPUT_DIR / "webcam"))
    ap.add_argument("--keys", default="", help="(시험용) '프레임번호:키' 목록")
    ap.add_argument("--no-window", action="store_true", help="(시험용) 창을 띄우지 않음")
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args(argv)
    # 파이프로 받을 때도 stdout(진행)과 stderr(에러) 순서가 섞이지 않게 줄마다 내보낸다
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    try:
        cap = open_source(args.source)
    except (FileNotFoundError, RuntimeError) as e:
        print(f"[에러] {e}", file=sys.stderr)
        return 2
    scripted = parse_keys(args.keys)
    n, saved, found_frames, fps = 0, 0, 0, 0.0
    last = time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            print("영상이 끝났거나 프레임을 읽지 못했습니다.")
            break
        n += 1
        r, vis = process_frame(frame)
        found_frames += r.found
        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6)) if n > 1 else 0.0
        last = now
        cv2.putText(vis, f"{'DOCUMENT' if r.found else 'searching...'}  FPS {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0) if r.found else (0, 200, 255), 2)
        key = -1
        if not args.no_window:
            cv2.imshow(WIN, vis)
            key = cv2.waitKey(1) & 0xFF
        if n in scripted:
            key = ord(scripted[n])
        if key == ord("s"):
            if r.found:
                rectify(frame, r)
                stamp = f"{time.strftime('%Y%m%d_%H%M%S')}_{n:05d}"
                save_image(Path(args.out) / f"capture_{stamp}_scan.png", r.scanned)
                save_image(Path(args.out) / f"capture_{stamp}_frame.jpg", vis)
                saved += 1
                print(f"[s] 프레임 {n} 저장: {args.out}/capture_{stamp}_scan.png")
            else:
                print(f"[s] 프레임 {n}: 문서를 찾지 못해 저장하지 않음")
        if key in (ord("q"), 27):
            print(f"[q] 프레임 {n}에서 종료")
            break
        if args.max_frames and n >= args.max_frames:
            break
    cap.release()
    cv2.destroyAllWindows()
    cv2.waitKey(1)
    print(f"읽은 프레임 {n}, 문서 검출 프레임 {found_frames}, 저장 {saved}장")
    return 0


if __name__ == "__main__":
    sys.exit(main())
