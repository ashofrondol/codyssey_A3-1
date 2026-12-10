"""앱 동작 확인: 에러 처리, 저장 형식, 경로 입력, GUI 트랙바 실시간 갱신, 웹캠 모드.

앱(src/scanner.py, src/webcam.py)을 사용자가 실행하듯 별도 프로세스로 띄워 종료 코드와 출력을 확인한다.
- logs/exp_app_demo.log, results/app_errors.csv, figures/app_windows.png
- outputs/app_demo/ (시험 입력과 저장 결과)
"""
from __future__ import annotations

import csv
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np

from common import FIGURE_DIR, OUTPUT_DIR, RESULT_DIR, ROOT, Tee, load_all
from exp_rules import non_documents
from io_utils import list_images, load_image, save_image
from pipeline import scan
from plotting import save, setup_korean, show

PY = sys.executable
SCANNER = str(ROOT / "src" / "scanner.py")
WEBCAM = str(ROOT / "src" / "webcam.py")
DEMO = OUTPUT_DIR / "app_demo"


def rel(p) -> str:
    """로그에 개인 경로가 남지 않게 저장소 기준 상대 경로로 넘긴다."""
    return os.path.relpath(p, ROOT)


def run(args, stdin=None, timeout=120):
    args = [rel(a) if isinstance(a, str) and a.startswith(str(ROOT)) else a for a in args]
    try:
        p = subprocess.run([PY, *args], input=stdin, capture_output=True, text=True, timeout=timeout, cwd=ROOT)
    except subprocess.TimeoutExpired as e:
        # 창을 띄울 화면(윈도 서버)에 접근할 수 없는 환경에서는 GUI가 멈출 수 있다
        out = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        return None, out.strip(), f"{timeout}초 안에 끝나지 않음 (화면에 창을 띄울 수 없는 환경일 수 있음)"
    return p.returncode, p.stdout.strip(), p.stderr.strip()


def first(s: str) -> str:
    line = s.splitlines()[0] if s else ""
    return line if len(line) < 150 else line[:147] + "..."


def make_inputs(images):
    inp = DEMO / "inputs"
    if inp.exists():
        shutil.rmtree(inp)
    inp.mkdir(parents=True)
    (inp / "text_renamed.png").write_text("이것은 사진이 아니라 글자 파일입니다.\n", encoding="utf-8")
    (inp / "empty.png").write_bytes(b"")
    (inp / "broken.jpg").write_bytes(cv2.imencode(".jpg", images[4])[1].tobytes()[:300])   # 앞부분만 남은 jpg
    (inp / "a_folder.png").mkdir()
    (inp / "tiny.png").write_bytes(cv2.imencode(".png", np.zeros((10, 10, 3), np.uint8))[1].tobytes())
    nd = {}
    for k, (name, img) in enumerate(non_documents(images).items()):
        p = inp / f"nondoc_{k}.png"
        save_image(p, img)
        nd[p.name] = name
    return inp, nd


def main():
    tee = Tee("exp_app_demo")
    setup_korean()
    images, gt = load_all()
    files = list_images(ROOT / "data" / "images")
    inp, nd = make_inputs(images)
    out = DEMO / "saved"
    if out.exists():
        shutil.rmtree(out)

    # 1) 에러 처리
    print("[1] 잘못된 입력 (--no-gui). 종료 코드: 0 성공, 2 파일 없음, 3 이미지로 못 읽음, 4 문서를 못 찾음")
    cases = [
        ("없는 경로", str(inp / "no_such_file.png"), 2),
        ("글자 파일을 .png로 이름만 바꿈", str(inp / "text_renamed.png"), 3),
        ("빈 파일 (0바이트)", str(inp / "empty.png"), 3),
        ("앞부분만 남은 jpg", str(inp / "broken.jpg"), 3),
        ("폴더 경로", str(inp / "a_folder.png"), 3),
        ("너무 작은 사진 (10x10)", str(inp / "tiny.png"), 3),
    ] + [(f"문서가 아닌 사진: {name}", str(inp / fn), 4) for fn, name in nd.items()] + [
        ("정상 문서 (#4)", str(files[4]), 0),
    ]
    rows = []
    print("| 입력 | 기대 코드 | 실제 코드 | 결과 | 사용자에게 보이는 메시지 (첫 줄) |")
    print("|---|---|---|---|---|")
    for label, path, want in cases:
        code, so, se = run([SCANNER, path, "--no-gui", "--out", str(out)])
        msg = first(se) if code else first(so)
        ok = code == want
        print(f"| {label} | {want} | {code} | {'✓' if ok else '✗'} | {msg} |")
        rows.append([label, want, code, ok, msg])
    n_ok = sum(r[3] for r in rows)
    print(f"→ {n_ok}/{len(rows)} 기대대로. 어떤 경우에도 파이썬 Traceback 없이 메시지와 종료 코드로 끝난다: "
          f"{'예' if all('Traceback' not in r[4] for r in rows) else '아니오'}")
    RESULT_DIR.mkdir(exist_ok=True)
    with open(RESULT_DIR / "app_errors.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["case", "expected_exit", "exit", "ok", "message"])
        wr.writerows(rows)

    # 2) 경로를 실행 중에 입력받기
    print("\n[2] 경로 없이 실행 → 입력 요청")
    code, so, se = run([SCANNER, "--no-gui", "--out", str(out)], stdin=rel(files[18]) + "\n")
    print(f"표준 입력으로 #18 경로를 넣음 → 종료 코드 {code}, 출력: {first(so)}")
    code2, _, se2 = run([SCANNER, "--no-gui"], stdin="\n")
    print(f"빈 줄 입력 → 종료 코드 {code2}, 메시지: {first(se2)}")

    # 3) 저장 형식
    print("\n[3] 저장 형식 (png, jpg) 과 PDF")
    for fmt in ("png", "jpg"):
        code, so, _ = run([SCANNER, str(files[10]), "--no-gui", "--format", fmt, "--out", str(out / fmt), "--pdf", "--stages"])
        saved = sorted((out / fmt).iterdir())
        readable = []
        for p in saved:
            if p.suffix in (".png", ".jpg"):
                im = load_image(p)
                readable.append(f"{p.name} {im.shape[1]}x{im.shape[0]}")
            else:
                readable.append(f"{p.name} {p.stat().st_size // 1024}KB")
        print(f"--format {fmt}: 종료 코드 {code}, 저장 {len(saved)}개, 다시 읽어 확인: " + ", ".join(readable))

    # 4) GUI: 창 5개 + 트랙바 실시간 갱신
    print("\n[4] GUI: 창 5개 + Controls 창의 트랙바. 프로그램이 트랙바 값을 바꾸고(사람이 움직인 것과 같은 콜백이 불림) 결과를 출력한다.")
    code, so, se = run([SCANNER, str(files[4]), "--auto-close", "800", "--demo-trackbars"], timeout=60)
    print(f"종료 코드 {code}")
    for line in so.splitlines():
        print("  " + line)
    if code != 0:
        print("  (stderr) " + first(se))

    # 5) 웹캠 모드: 카메라 대신 합성 영상(사진 #4를 조금씩 기울이며 이동 + 문서 없는 장면)으로 시험
    print("\n[5] 웹캠 모드 (카메라 대신 합성 영상, 창 없이)")
    vid = DEMO / "webcam_test.mp4"
    base = cv2.resize(images[4], (543, 724))
    H, W = 480, 640
    vw = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 15, (W, H))
    bg = np.full((H, W, 3), (90, 100, 110), np.uint8)
    for t in range(60):
        if 20 <= t < 30:
            frame = bg.copy()                      # 문서가 화면에서 빠진 장면
        else:
            a = 0.25 * np.sin(t / 8)
            cx, cy = W / 2 + 40 * np.sin(t / 10), H / 2
            sw, sh = 260, 360
            dst = np.float32([[cx - sw / 2 + 30 * a, cy - sh / 2], [cx + sw / 2 + 30 * a, cy - sh / 2 + 40 * a],
                              [cx + sw / 2 - 20 * a, cy + sh / 2], [cx - sw / 2, cy + sh / 2 - 30 * a]])
            src = np.float32([[0, 0], [543, 0], [543, 724], [0, 724]])
            M = cv2.getPerspectiveTransform(src, dst)
            frame = cv2.warpPerspective(base, M, (W, H), borderMode=cv2.BORDER_CONSTANT, borderValue=(90, 100, 110))
        vw.write(frame)
    vw.release()
    wc_out = DEMO / "webcam"
    if wc_out.exists():
        shutil.rmtree(wc_out)
    code, so, se = run([WEBCAM, "--source", str(vid), "--keys", "10:s,25:s,40:s,50:q", "--no-window", "--out", str(wc_out)])
    print(f"합성 영상 60프레임(21~30번째는 문서 없음), 10·25·40번째에 s, 50번째에 q → 종료 코드 {code}")
    for line in so.splitlines():
        print("  " + line)
    code, _, se = run([WEBCAM, "--source", str(inp / "no_video.mp4"), "--no-window"])
    print(f"없는 영상 파일 → 종료 코드 {code}, 메시지: {first(se)}")

    # 6) 그림: 창 5개에 띄우는 사진 (앱의 stage_images와 같은 사진을 이어 붙인 것. 화면 캡처는 아님)
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 5, figsize=(20, 8.6))
    for row, (i, params_note) in enumerate([(4, "기본값 blur 7, Canny 50/150"), (13, "기본값 (#13 명함)")]):
        r = scan(images[i])
        for ax, (name, img) in zip(axes[row], r.stages.items()):
            show(ax, img, f"#{i} 창 '{name}'", fontsize=10)
    fig.suptitle("앱이 띄우는 창 5개의 내용 (pipeline.stage_images 출력을 이어 붙임). 4번 창의 초록 선 = 후보 윤곽선, 빨간 선 = 고른 사각형", y=1.01)
    save(fig, FIGURE_DIR / "app_windows.png")
    tee.close()


if __name__ == "__main__":
    main()
