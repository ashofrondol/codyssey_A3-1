"""핵심 함수 테스트. 데이터셋 없이 돌아가게 합성 사진을 쓴다(데이터가 있으면 마지막 테스트도 돈다).

  uv run pytest -q
  uv run python tests/test_core.py     # pytest 없이도 실행 가능
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from aspect import project_rectangle, ratio_projective, ratio_side_lengths  # noqa: E402
from config import DATA_DIR, DEFAULT  # noqa: E402
from conv_numpy import (blur_loops, blur_loops_window, blur_separable, blur_strided, blur_vectorized,  # noqa: E402
                        gaussian_kernel_1d, to_uint8)
from geometry import (is_convex_quad, match_source_orientation, order_points, order_points_sumdiff,  # noqa: E402
                      output_size, polygon_area, warp)
from io_utils import ImageNotFoundError, ImageReadError, load_image, save_image  # noqa: E402
from metrics import iou_visible, score  # noqa: E402
from pdf_export import count_pdf_pages, images_to_pdf  # noqa: E402
from pipeline import scan  # noqa: E402

TL_TR_BR_BL = np.array([[100, 80], [500, 120], [480, 600], [90, 560]], np.float64)


def synthetic_document(angle_deg: float = 0.0):
    """회색 배경 위 흰 종이(글자 줄 포함)를 투시 변형해 붙인 사진과 그 정답 꼭짓점."""
    page = np.full((700, 500, 3), 245, np.uint8)
    for y in range(60, 660, 40):
        cv2.line(page, (50, y), (450, y), (40, 40, 40), 3)
    H, W = 900, 1200
    c = np.array([600.0, 450.0])
    base = np.array([[-230, -320], [230, -300], [250, 330], [-240, 310]], np.float64)
    t = np.deg2rad(angle_deg)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    dst = (base @ R.T + c).astype(np.float32)
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [499, 0], [499, 699], [0, 699]]), dst)
    img = cv2.warpPerspective(page, M, (W, H), borderMode=cv2.BORDER_CONSTANT, borderValue=(90, 95, 100))
    return img, dst


# ---------- 꼭짓점 정렬 ----------
def test_order_points_any_input_order():
    rng = np.random.default_rng(0)
    for _ in range(20):
        shuffled = TL_TR_BR_BL[rng.permutation(4)]
        assert np.allclose(order_points(shuffled), TL_TR_BR_BL)


def test_order_points_rotations_are_permutations():
    for deg in range(0, 360, 5):
        t = np.deg2rad(deg)
        R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        pts = (TL_TR_BR_BL - 300) @ R.T + 300
        out = order_points(pts)
        assert len({tuple(np.round(p, 4)) for p in out}) == 4          # 네 점이 한 번씩
        assert is_convex_quad(out)                                     # 순서대로 이으면 꼬이지 않음
        assert out.sum(axis=1).argmin() == 0                           # 첫 점은 x+y 최소


def test_sumdiff_can_pick_same_point_twice_but_angle_sort_cannot():
    kite = np.array([(200, 50), (330, 190), (210, 350), (60, 215)], np.float64)
    sd = order_points_sumdiff(kite)
    assert len({tuple(p) for p in sd}) < 4
    assert len({tuple(p) for p in order_points(kite)}) == 4


def test_order_points_rejects_wrong_shape():
    try:
        order_points(np.zeros((3, 2)))
    except ValueError:
        return
    raise AssertionError("점 3개에 ValueError가 나야 함")


# ---------- 기하 ----------
def test_convexity_and_area():
    assert is_convex_quad(order_points(TL_TR_BR_BL))
    dart = np.array([[0, 0], [100, 0], [30, 30], [0, 100]], np.float64)   # 오목
    assert not is_convex_quad(dart)
    assert polygon_area([[0, 0], [10, 0], [10, 5], [0, 5]]) == 50


def test_output_size_and_warp_roundtrip():
    q = order_points(TL_TR_BR_BL)
    w, h = output_size(q)
    assert (w, h) == (int(round(max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3])))),
                      int(round(max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1])))))
    assert output_size(q, auto_aspect=False) == (1000, 1414)
    img = np.zeros((700, 700, 3), np.uint8)
    out, M = warp(img, q, (w, h))
    assert out.shape[:2] == (h, w)
    corners = cv2.perspectiveTransform(q.reshape(1, 4, 2).astype(np.float32), M)[0]
    assert np.allclose(corners, [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], atol=1e-3)


def test_match_orientation_turns_sideways_card_to_landscape():
    card = np.array([[208, 354], [646, 164], [1400, 421], [1151, 865]], np.float64)   # #13 정답 꼭짓점
    w, h = output_size(order_points(card))
    assert w < h                                     # 기본: 세로로 펴짐 (짧은 변이 위)
    q = match_source_orientation(card)
    w2, h2 = output_size(q)
    assert w2 > h2                                   # 사진 속 모양처럼 가로로
    assert np.allclose(q[0], [646, 164])             # 위 변이 왼쪽에서 오른쪽으로 (새 좌상 = x+y가 작은 후보)
    assert sorted(map(tuple, q)) == sorted(map(tuple, card))   # 네 점이 그대로 한 번씩
    # 이미 방향이 맞는 세로 문서는 그대로
    assert np.allclose(match_source_orientation(TL_TR_BR_BL), order_points(TL_TR_BR_BL))


# ---------- 종횡비 ----------
def test_aspect_projective_recovers_ratio_on_synthetic_camera():
    for ratio, rot in [(0.707, (35, 25, 5)), (1.8, (50, 30, 15)), (1.414, (30, 30, 30))]:
        q = project_rectangle(ratio * 0.3, 0.3, 1448, rot, 0.8, (1448, 1086))
        r, f = ratio_projective(q, (1448, 1086))
        assert f is not None and abs(f - 1448) < 1
        assert abs(r - ratio) / ratio < 1e-6


def test_aspect_single_vanishing_point_uses_guess():
    q = project_rectangle(0.707 * 0.3, 0.3, 1448, (30, 0, 0), 0.8, (1448, 1086))
    r, f = ratio_projective(q, (1448, 1086))
    assert f is None and abs(r - 0.707) < 1e-6           # f 가정(긴 변 1448)이 실제와 같아서 맞음
    assert abs(ratio_side_lengths(q) - 0.707) > 0.1     # 변 길이 방법은 틀어짐


# ---------- 보너스 1: NumPy 블러 ----------
def test_numpy_blur_matches_opencv():
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, (40, 52), dtype=np.uint8)
    for k, sigma in [(3, 0.8), (5, 1.1), (7, 1.4)]:
        ref = cv2.GaussianBlur(img.astype(np.float64), (k, k), sigma)
        for fn in (blur_loops, blur_loops_window, blur_vectorized, blur_separable, blur_strided):
            out = fn(img, k, sigma)
            assert out.shape == img.shape
            assert np.abs(out - ref).max() < 1e-9, fn.__name__
        ref8 = cv2.GaussianBlur(img, (k, k), sigma)
        assert np.abs(to_uint8(blur_vectorized(img, k, sigma)).astype(int) - ref8).max() <= 1


def test_gaussian_kernel_sums_to_one_and_matches_formula_for_large_k():
    for k in (3, 7, 11, 21):
        g = gaussian_kernel_1d(k)
        assert abs(g.sum() - 1) < 1e-12 and g.argmax() == k // 2
    assert np.abs(gaussian_kernel_1d(11) - cv2.getGaussianKernel(11, 0).ravel()).max() < 1e-9


# ---------- 입력 에러 ----------
def test_load_image_errors():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        cases = {}
        (d / "text.png").write_text("not an image")
        (d / "empty.jpg").write_bytes(b"")
        (d / "folder.png").mkdir()
        cv2.imwrite(str(d / "tiny.png"), np.zeros((8, 8), np.uint8))
        for name in ("text.png", "empty.jpg", "folder.png", "tiny.png"):
            try:
                load_image(d / name)
                cases[name] = "no error"
            except ImageReadError:
                cases[name] = "ok"
        assert all(v == "ok" for v in cases.values()), cases
        try:
            load_image(d / "missing.png")
            raise AssertionError("없는 파일에 에러가 나야 함")
        except ImageNotFoundError:
            pass


def test_load_image_normalizes_formats_and_korean_path():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        gray = np.tile(np.arange(64, dtype=np.uint8), (64, 1))
        save_image(d / "흑백 사진.png", gray)
        bgra = np.zeros((64, 64, 4), np.uint8)
        save_image(d / "투명.png", bgra)
        cv2.imwrite(str(d / "16bit.png"), (gray.astype(np.uint16) * 256))
        for name in ("흑백 사진.png", "투명.png", "16bit.png"):
            im = load_image(d / name)
            assert im.ndim == 3 and im.shape[2] == 3 and im.dtype == np.uint8, name


# ---------- 파이프라인 ----------
def test_pipeline_finds_synthetic_document():
    for angle in (0, 15, 40):
        img, gt = synthetic_document(angle)
        r = scan(img)
        assert r.found, angle
        s = score(r.quad, {"width": img.shape[1], "height": img.shape[0], "corners": gt.tolist()})
        assert s.strict, (angle, s)
        assert set(r.stages) == {"1 Original", "2 Preprocessed", "3 Edges", "4 Contours", "5 Result"}
        assert r.scanned.ndim == 2 and set(np.unique(r.scanned)) <= {0, 255}


def test_pipeline_reports_no_document():
    rng = np.random.default_rng(0)
    for img in (np.full((600, 800, 3), 128, np.uint8), rng.integers(0, 256, (600, 800, 3), dtype=np.uint8)):
        r = scan(img)
        assert not r.found and r.warped is None
        assert set(r.stages) == {"1 Original", "2 Preprocessed", "3 Edges", "4 Contours", "5 Result"}


# ---------- 평가 지표 ----------
def test_metrics():
    gt = {"width": 1000, "height": 800, "corners": [[100, 100], [900, 100], [900, 700], [100, 700]]}
    assert score(None, gt).found is False
    s = score(np.array([[110, 95], [905, 100], [900, 700], [100, 705]]), gt)
    assert s.strict and s.visible_ok and s.max_err < 12
    far = score(np.array([[300, 300], [900, 100], [900, 700], [100, 700]]), gt)
    assert not far.strict
    # 화면 밖 정답: 보이는 부분만 비교하므로 사진 테두리에 맞춘 검출은 IoU 1
    out = [[-100, -100], [1100, -100], [1100, 900], [-100, 900]]
    assert iou_visible([[0, 0], [999, 0], [999, 799], [0, 799]], out, 1000, 800) > 0.99


# ---------- 보너스 3: PDF ----------
def test_pdf_pages():
    with tempfile.TemporaryDirectory() as d:
        pages = [np.full((300, 200), 255, np.uint8), np.zeros((100, 150, 3), np.uint8), np.full((50, 60), 9, np.uint8)]
        p = images_to_pdf(pages, Path(d) / "out.pdf")
        assert p.read_bytes()[:5] == b"%PDF-"
        assert count_pdf_pages(p) == 3


# ---------- 데이터셋이 있으면: 최종 설정 결과가 문서와 같은지 ----------
def test_dataset_strict_successes_if_available():
    if not DATA_DIR.exists() or len(list(DATA_DIR.glob("*.png"))) != 20:
        print("  (데이터셋 없음: 건너뜀)")
        return
    from io_utils import list_images
    from metrics import load_gt
    files, gt = list_images(DATA_DIR), load_gt()
    ok = [i for i, f in enumerate(files) if score(scan(load_image(f), DEFAULT).quad, gt[i]).strict]
    assert ok == [4, 5, 7, 10, 11, 14, 18], ok


if __name__ == "__main__":
    tests = [(n, f) for n, f in list(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} 통과")
    sys.exit(1 if failed else 0)
