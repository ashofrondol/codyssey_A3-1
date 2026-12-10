"""문서 스캐너 앱.

실행 예
  uv run python src/scanner.py data/images/사진.png          # 창 5개 + 트랙바
  uv run python src/scanner.py                              # 경로를 물어본다
  uv run python src/scanner.py 사진.png --no-gui            # 창 없이 결과만 저장 (Colab 등)
  uv run python src/scanner.py 사진.png --no-gui --blur 5 --low 30 --high 120 --pdf

창에서 쓰는 키: s = 결과 저장, p = PDF로 저장, q 또는 ESC = 종료
종료 코드: 0 성공, 2 파일 없음, 3 이미지로 못 읽음, 4 문서를 못 찾음(--no-gui), 1 그 밖의 에러
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DEFAULT, OUTPUT_DIR, TRACKBARS, ScanParams  # noqa: E402
from io_utils import (DocumentNotFoundError, ImageNotFoundError, ImageReadError,  # noqa: E402
                      ScannerError, load_image, save_image)
from pipeline import ScanResult, draw_quad, scan  # noqa: E402

EXIT = {ImageNotFoundError: 2, ImageReadError: 3, DocumentNotFoundError: 4}
STAGE_WINDOWS = ["1 Original", "2 Preprocessed", "3 Edges", "4 Contours", "5 Result"]
CONTROL_WINDOW = "Controls"
VIEW_MAX = 520  # 창 하나의 긴 변 (화면에 5개가 들어가게)


def save_results(image: np.ndarray, r: ScanResult, stem: str, out_dir: Path, fmt: str = "png", stages: bool = False) -> list[Path]:
    """스캔본(이진화)과 펴진 컬러 결과, 검출 표시 사진을 저장한다."""
    if not r.found:
        raise DocumentNotFoundError("문서 사각형을 찾지 못해 저장할 결과가 없습니다. 블러·Canny 값을 바꿔 보세요.")
    ext = "." + fmt.lower().lstrip(".")
    paths = [
        save_image(out_dir / f"{stem}_scan{ext}", r.scanned),
        save_image(out_dir / f"{stem}_warped{ext}", r.warped),
        save_image(out_dir / f"{stem}_detected.jpg", draw_quad(image, r.quad, thick=max(3, image.shape[1] // 300))),
    ]
    if stages:
        for name, img in r.stages.items():
            paths.append(save_image(out_dir / f"{stem}_stage{name.split()[0]}.png", img))
    return paths


def save_pdf(r: ScanResult, path: Path) -> Path:
    from pdf_export import images_to_pdf
    if not r.found:
        raise DocumentNotFoundError("문서를 찾지 못해 PDF를 만들 수 없습니다.")
    return images_to_pdf([r.scanned], path)


def fit(img: np.ndarray, max_side: int = VIEW_MAX) -> np.ndarray:
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    return img if s >= 1 else cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)


class ScannerApp:
    """창 5개와 트랙바. 트랙바를 움직이면 on_change가 불려 처음부터 다시 계산해 모든 창을 바꾼다."""

    def __init__(self, image: np.ndarray, params: ScanParams, stem: str, out_dir: Path, fmt: str):
        self.image, self.params, self.stem, self.out_dir, self.fmt = image, params, stem, out_dir, fmt
        self.result: ScanResult | None = None
        self.n_updates = 0
        self.ready = False   # 트랙바 3개를 다 만들기 전에 불리는 콜백은 무시한다

    # 트랙바 값 <-> 파라미터
    def read_trackbars(self) -> ScanParams:
        v = cv2.getTrackbarPos("Blur (2v+1)", CONTROL_WINDOW)
        lo = cv2.getTrackbarPos("Canny Low", CONTROL_WINDOW)
        hi = cv2.getTrackbarPos("Canny High", CONTROL_WINDOW)
        return self.params.with_(blur_ksize=2 * v + 1, canny_low=lo, canny_high=hi)

    def on_change(self, _=None) -> None:
        # createTrackbar가 만들자마자 콜백을 부르는 환경이 있다. 그때는 아직 없는 트랙바를 읽게 되므로 건너뛴다.
        if not self.ready:
            return
        self.params = self.read_trackbars()
        self.update()

    def update(self) -> None:
        t = time.perf_counter()
        self.result = scan(self.image, self.params)
        ms = (time.perf_counter() - t) * 1000
        self.n_updates += 1
        for name in STAGE_WINDOWS:
            cv2.imshow(name, fit(self.result.stages[name]))
        p = self.params
        panel = np.full((90, 520, 3), 40, np.uint8)
        status = "FOUND" if self.result.found else "NOT FOUND"
        cv2.putText(panel, f"blur={p.blur_ksize} low={p.canny_low} high={p.canny_high}  {status}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if self.result.found else (0, 200, 255), 2)
        cv2.putText(panel, f"{ms:.0f} ms   s:save  p:pdf  q:quit", (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1)
        cv2.imshow(CONTROL_WINDOW, panel)

    def build(self) -> None:
        for i, name in enumerate(STAGE_WINDOWS):
            cv2.namedWindow(name, cv2.WINDOW_AUTOSIZE)
            cv2.moveWindow(name, 20 + (i % 3) * (VIEW_MAX + 20), 40 + (i // 3) * (VIEW_MAX + 60))
        cv2.namedWindow(CONTROL_WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.moveWindow(CONTROL_WINDOW, 20 + 2 * (VIEW_MAX + 20), 40 + VIEW_MAX + 60)
        init = {"Blur (2v+1)": self.params.blur_ksize // 2, "Canny Low": self.params.canny_low, "Canny High": self.params.canny_high}
        for name, mx in TRACKBARS.items():
            cv2.createTrackbar(name, CONTROL_WINDOW, min(init[name], mx), mx, self.on_change)
        self.ready = True
        self.update()   # 트랙바를 다 만든 뒤 한 번만 그린다

    def handle_key(self, key: int) -> bool:
        """False를 돌려주면 종료."""
        if key in (ord("q"), 27):
            return False
        try:
            if key == ord("s"):
                for p in save_results(self.image, self.result, self.stem, self.out_dir, self.fmt):
                    print(f"저장: {p}")
            elif key == ord("p"):
                print(f"PDF 저장: {save_pdf(self.result, self.out_dir / f'{self.stem}_scan.pdf')}")
        except ScannerError as e:
            print(f"[알림] {e}")
        return True

    def run(self, auto_close_ms: int = 0, demo_trackbars: bool = False) -> None:
        self.build()
        if auto_close_ms > 0:
            # 시험용: 사람이 트랙바를 움직인 것처럼 값을 바꿔 보고, 바뀐 결과를 출력한 뒤 닫는다.
            if demo_trackbars:
                for v, lo, hi in [(3, 50, 150), (0, 10, 60), (7, 120, 250), (3, 50, 150)]:
                    cv2.setTrackbarPos("Blur (2v+1)", CONTROL_WINDOW, v)
                    cv2.setTrackbarPos("Canny Low", CONTROL_WINDOW, lo)
                    cv2.setTrackbarPos("Canny High", CONTROL_WINDOW, hi)
                    cv2.waitKey(50)
                    r = self.result
                    print(f"트랙바 blur={2 * v + 1} low={lo} high={hi} → 엣지 픽셀 {int((r.edges > 0).sum())}, "
                          f"문서 {'찾음' if r.found else '못 찾음'}, 화면 갱신 누적 {self.n_updates}회")
            cv2.waitKey(auto_close_ms)
            cv2.destroyAllWindows()
            cv2.waitKey(1)
            return
        while True:
            key = cv2.waitKey(30) & 0xFF
            if key != 255 and not self.handle_key(key):
                break
            # 창의 닫기 버튼을 눌러도 끝나게 한다.
            if cv2.getWindowProperty(CONTROL_WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
        cv2.destroyAllWindows()
        cv2.waitKey(1)


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="비스듬히 찍힌 문서를 찾아 반듯하게 펴는 스캐너")
    ap.add_argument("path", nargs="?", help="이미지 경로 (생략하면 실행 후 입력받음)")
    ap.add_argument("--no-gui", action="store_true", help="창 없이 결과만 저장 (Colab, 서버)")
    ap.add_argument("--blur", type=int, default=DEFAULT.blur_ksize, help="가우시안 커널 크기 (홀수로 맞춤)")
    ap.add_argument("--low", type=int, default=DEFAULT.canny_low, help="Canny 낮은 임계값")
    ap.add_argument("--high", type=int, default=DEFAULT.canny_high, help="Canny 높은 임계값")
    ap.add_argument("--fixed-size", action="store_true", help="종횡비 자동 보정을 끄고 A4 세로 크기로 편다")
    ap.add_argument("--match-orientation", action="store_true",
                    help="결과의 가로/세로를 사진 속 문서 모양에 맞춘다 (비스듬한 명함이 세로로 누워 나오는 것 방지)")
    ap.add_argument("--out", default=str(OUTPUT_DIR), help="저장 폴더")
    ap.add_argument("--format", default="png", choices=["png", "jpg"], help="저장 형식")
    ap.add_argument("--pdf", action="store_true", help="스캔본을 PDF로도 저장 (보너스 3)")
    ap.add_argument("--stages", action="store_true", help="단계별 사진도 저장")
    ap.add_argument("--auto-close", type=int, default=0, metavar="MS", help="(시험용) 창을 띄우고 MS 밀리초 뒤 닫는다")
    ap.add_argument("--demo-trackbars", action="store_true", help="(시험용) 트랙바 값을 바꿔 가며 결과가 바뀌는지 출력")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    # 파이프로 받을 때도 stdout(진행)과 stderr(에러) 순서가 섞이지 않게 줄마다 내보낸다
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    path = args.path
    if not path:
        try:
            path = input("이미지 경로를 입력하세요: ").strip()
        except EOFError:
            path = ""
        if not path:
            print("[에러] 경로가 비어 있습니다.", file=sys.stderr)
            return 2
    params = DEFAULT.with_(blur_ksize=args.blur, canny_low=args.low, canny_high=args.high, auto_aspect=not args.fixed_size,
                           match_orientation=args.match_orientation)
    out_dir = Path(args.out)
    try:
        image = load_image(path)
        stem = Path(path).stem
        print(f"읽음: {path}  크기 {image.shape[1]}x{image.shape[0]}  배열 모양 {image.shape} {image.dtype}")
        if args.no_gui:
            r = scan(image, params)
            if not r.found:
                raise DocumentNotFoundError(
                    f"문서 사각형을 찾지 못했습니다 (윤곽선 {r.search.n_all}개 중 면적 조건 통과 {len(r.search.contours)}개, "
                    "4꼭짓점 볼록 사각형 0개). 문서가 아닌 사진이거나, 문서 테두리가 화면 밖에 있거나, 배경과 구분되지 않습니다. "
                    "--blur/--low/--high를 바꿔 보세요.")
            q = r.quad.round().astype(int).tolist()
            print(f"꼭짓점(좌상, 우상, 우하, 좌하): {q}  결과 크기 {r.warped.shape[1]}x{r.warped.shape[0]}")
            for p in save_results(image, r, stem, out_dir, args.format, args.stages):
                print(f"저장: {p}")
            if args.pdf:
                print(f"PDF 저장: {save_pdf(r, out_dir / f'{stem}_scan.pdf')}")
            return 0
        app = ScannerApp(image, params, stem, out_dir, args.format)
        app.run(args.auto_close, args.demo_trackbars)
        return 0
    except ScannerError as e:
        print(f"[에러] {e}", file=sys.stderr)
        return EXIT.get(type(e), 1)
    except cv2.error as e:  # GUI를 띄울 수 없는 환경 등
        print(f"[에러] OpenCV: {e}. 화면이 없는 환경이면 --no-gui를 쓰세요.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
