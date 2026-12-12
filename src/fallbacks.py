"""규칙을 더 붙여 보는 실험용 대체 규칙들 (최종 앱 기본값에는 넣지 않았다. 이유는 report.md 4절).

R10 color_segment_quad: "문서는 밝고 채도가 낮다" — 밝기(V) - 채도(S) 점수를 Otsu로 둘로 나눠 가장 큰 덩어리를 문서로 본다.
R11 min_area_rect_quad: 4꼭짓점 근사에 실패하면 가장 큰 윤곽선을 감싸는 최소 회전 직사각형을 쓴다.
R12 whole_image_quad: 아무것도 못 찾으면 사진 전체를 문서로 본다 (배경 없이 꽉 찬 사진 대응).
"""
from __future__ import annotations

import cv2
import numpy as np

from geometry import is_convex_quad, order_points


def color_segment_quad(small: np.ndarray, min_area_ratio: float = 0.10) -> np.ndarray | None:
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    score = np.clip(hsv[..., 2].astype(np.int16) - hsv[..., 1].astype(np.int16), 0, 255).astype(np.uint8)
    score = cv2.GaussianBlur(score, (7, 7), 0)
    _, m = cv2.threshold(score, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = cv2.convexHull(max(cnts, key=cv2.contourArea))
    if cv2.contourArea(c) < min_area_ratio * m.size:
        return None
    peri = cv2.arcLength(c, True)
    for e in (0.02, 0.03, 0.04, 0.05):
        a = cv2.approxPolyDP(c, e * peri, True)
        if len(a) <= 4:
            break
    if len(a) != 4:
        return None
    q = order_points(a.reshape(4, 2))
    return q if is_convex_quad(q) else None


def min_area_rect_quad(contours: list) -> np.ndarray | None:
    if not contours:
        return None
    return order_points(cv2.boxPoints(cv2.minAreaRect(contours[0])))


def whole_image_quad(shape) -> np.ndarray:
    h, w = shape[:2]
    return np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)


# ---------------------------------------------------------------------------
# R13 변 연장으로 꼭짓점 복원 (실험용, 기본 꺼짐)
# ---------------------------------------------------------------------------
# 모서리가 화면 밖에 있거나 그림자로 테두리가 끊기면 R6(꼭짓점 4개)·R7(볼록)에서 떨어진다.
# 그래도 문서의 곧은 변이 사진에 조금씩 남아 있으면, 그 변을 직선으로 늘려 이웃한 두 직선이 만나는 점을
# 꼭짓점으로 삼는다(사진 밖이어도 된다). 사진 전체 허프 변환은 쓰지 않고, 후보 윤곽선의 볼록 껍질 위에서만 변을 찾는다.

from dataclasses import dataclass, field  # noqa: E402


@dataclass(frozen=True)
class SideParams:
    """R13 문턱값. 모두 R13 결과를 보기 전에 정해 고정했다 (근거는 report.md R13 절).

    길이·거리는 검출용 사진(긴 변 800px) 기준이다.
    """
    hull_eps_ratio: float = 0.01   # 볼록 껍질을 곧은 조각으로 나눌 때 approxPolyDP 허용 오차 = 둘레 × 이 값 (R6의 절반)
    min_seg_ratio: float = 0.10    # 곧은 조각 최소 길이 = 사진 짧은 변 × 이 값 (600px 사진이면 60px)
    border_px: int = 5             # 조각의 양 끝이 같은 사진 가장자리에서 이 거리 안이면 화면 테두리로 보고 버린다
    support_min: float = 0.6       # 조각 위 점 중 엣지 근처에 있는 비율. 이보다 낮으면 빈 곳을 건너지른 선(껍질의 지름길)
    support_tol_px: int = 3        # "엣지 근처" = 엣지에서 이 거리 안 (처음엔 1px였다. 바꾼 이유는 report.md R13 절)
    merge_deg: float = 5.0         # 이웃한 두 조각의 각도 차가 이 안이고
    merge_px: float = 10.0         # 서로의 직선까지 거리가 이 안이면 같은 변으로 합친다
    min_area_ratio: float = 0.10   # 복원한 사각형의 사진 안 면적 ≥ 사진의 10% (R4와 같은 값)
    angle_min: float = 40.0        # 내각 범위 (도)
    angle_max: float = 140.0
    max_outside: float = 0.5       # 꼭짓점이 사진 밖으로 나가도 되는 거리 ≤ 사진 너비(높이) × 이 값
    min_opp_ratio: float = 0.5     # 마주 보는 두 변의 길이 비 (짧은 쪽 / 긴 쪽) 하한


R13_DEFAULT = SideParams()


@dataclass
class SideSearch:
    quad: np.ndarray | None                  # 정렬된 꼭짓점 (검출용 사진 좌표, 사진 밖일 수 있음) 또는 None
    lines: list = field(default_factory=list)       # 채택한 변: (점, 방향, 지지 조각 [(p0, p1), ...])
    reason: str = ""                         # 실패 이유 (마지막 후보 기준) 또는 "ok"
    tried: list = field(default_factory=list)       # 후보별 (설명, 변 개수, 결과/이유)
    partial: list = field(default_factory=list)     # 실패했을 때 변이 가장 많이 나온 후보의 변 (그림용, lines와 같은 형식)


def _line_intersection(p1, d1, p2, d2):
    """점 p, 방향 d로 나타낸 두 직선의 교점. 거의 평행이면 None."""
    a = np.array([[d1[0], -d2[0]], [d1[1], -d2[1]]], np.float64)
    det = np.linalg.det(a)
    if abs(det) < 1e-9:
        return None
    t = np.linalg.solve(a, np.asarray(p2, np.float64) - np.asarray(p1, np.float64))
    return np.asarray(p1, np.float64) + t[0] * np.asarray(d1, np.float64)


def _on_border(p0, p1, w: int, h: int, m: int) -> bool:
    """두 끝이 모두 같은 사진 가장자리(위/아래/왼쪽/오른쪽)에서 m px 안에 있나."""
    xs, ys = (p0[0], p1[0]), (p0[1], p1[1])
    return (max(xs) <= m or min(xs) >= w - 1 - m or max(ys) <= m or min(ys) >= h - 1 - m)


def _support(edges_near: np.ndarray, p0, p1) -> float:
    """선분 위에 1px 간격으로 찍은 점 중 엣지(edges_near는 여유만큼 팽창한 엣지) 위에 있는 비율."""
    n = max(int(np.hypot(*(np.subtract(p1, p0)))), 2)
    t = np.linspace(0.0, 1.0, n)
    xs = np.clip(np.round(p0[0] + t * (p1[0] - p0[0])).astype(int), 0, edges_near.shape[1] - 1)
    ys = np.clip(np.round(p0[1] + t * (p1[1] - p0[1])).astype(int), 0, edges_near.shape[0] - 1)
    return float((edges_near[ys, xs] > 0).mean())


def _fit_segment(points: np.ndarray, p0, p1, tol: float = 3.0):
    """선분 근처(tol px)의 윤곽선 점에 cv2.fitLine으로 직선을 맞춘다. 점이 적으면 선분 자체를 쓴다."""
    p0 = np.asarray(p0, np.float64)
    p1 = np.asarray(p1, np.float64)
    d = p1 - p0
    L = np.linalg.norm(d)
    u = d / L
    rel = points - p0
    along = rel @ u
    across = np.abs(rel[:, 0] * u[1] - rel[:, 1] * u[0])
    sel = points[(across <= tol) & (along >= 0) & (along <= L)]
    if len(sel) < 10:
        return (p0 + p1) / 2, u
    vx, vy, x0, y0 = cv2.fitLine(sel.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    v = np.array([vx, vy], np.float64)
    if v @ u < 0:
        v = -v
    return np.array([x0, y0], np.float64), v


def _angle_deg(d1, d2) -> float:
    """두 방향 사이의 각 (0~90도, 방향 부호 무시)."""
    c = abs(float(np.dot(d1, d2)) / (np.linalg.norm(d1) * np.linalg.norm(d2)))
    return float(np.degrees(np.arccos(min(1.0, c))))


def _dist_point_line(q, p, d) -> float:
    d = np.asarray(d, np.float64) / np.linalg.norm(d)
    r = np.asarray(q, np.float64) - p
    return float(abs(r[0] * d[1] - r[1] * d[0]))


def _sides_from_points(points: np.ndarray, edges_near: np.ndarray, sp: SideParams):
    """점 묶음의 볼록 껍질 → 곧은 조각 → (가장자리·지름길 제거) → 같은 직선끼리 합친 변 목록 (껍질 순서)."""
    h, w = edges_near.shape[:2]
    hull = cv2.convexHull(points.astype(np.int32))
    peri = cv2.arcLength(hull, True)
    poly = cv2.approxPolyDP(hull, sp.hull_eps_ratio * peri, True).reshape(-1, 2).astype(np.float64)
    min_len = sp.min_seg_ratio * min(h, w)
    segs = []
    for i in range(len(poly)):
        p0, p1 = poly[i], poly[(i + 1) % len(poly)]
        if np.linalg.norm(p1 - p0) < min_len:
            continue
        if _on_border(p0, p1, w, h, sp.border_px):
            continue
        if _support(edges_near, p0, p1) < sp.support_min:
            continue
        c, d = _fit_segment(points, p0, p1)
        segs.append({"p": c, "d": d, "segs": [(p0, p1)], "len": float(np.linalg.norm(p1 - p0))})
    # 껍질 순서로 이웃한 조각이 같은 직선이면 합친다 (처음과 끝도 이웃)
    merged: list = []
    for s in segs:
        if merged:
            m = merged[-1]
            if (_angle_deg(m["d"], s["d"]) <= sp.merge_deg
                    and _dist_point_line(s["p"], m["p"], m["d"]) <= sp.merge_px):
                m["segs"] += s["segs"]
                m["len"] += s["len"]
                continue
        merged.append(s)
    if len(merged) >= 2:
        a, b = merged[-1], merged[0]
        if _angle_deg(a["d"], b["d"]) <= sp.merge_deg and _dist_point_line(b["p"], a["p"], a["d"]) <= sp.merge_px:
            b["segs"] = a["segs"] + b["segs"]
            b["len"] += a["len"]
            merged.pop()
    # 합친 변의 직선은 지지 조각 전체 점으로 다시 맞춘다
    for m in merged:
        if len(m["segs"]) > 1:
            ends = np.array([p for seg in m["segs"] for p in seg])
            u = m["d"] / np.linalg.norm(m["d"])
            proj = (ends - m["p"]) @ u
            m["p"], m["d"] = _fit_segment(points, m["p"] + proj.min() * u, m["p"] + proj.max() * u)
    return merged


def _check_quad(q: np.ndarray, w: int, h: int, sp: SideParams) -> str:
    """오탐 방지 검사. 통과하면 "ok", 아니면 이유."""
    from geometry import polygon_area
    if not is_convex_quad(q):
        return "볼록 아님"
    for i in range(4):
        u, v = q[i - 1] - q[i], q[(i + 1) % 4] - q[i]
        ang = np.degrees(np.arccos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)), -1, 1)))
        if not sp.angle_min <= ang <= sp.angle_max:
            return f"내각 {ang:.0f}도"
    if (q[:, 0].min() < -sp.max_outside * w or q[:, 0].max() > (1 + sp.max_outside) * w
            or q[:, 1].min() < -sp.max_outside * h or q[:, 1].max() > (1 + sp.max_outside) * h):
        return "꼭짓점이 사진 밖으로 너무 멂"
    L = [np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)]
    if min(L[0], L[2]) / max(L[0], L[2]) < sp.min_opp_ratio or min(L[1], L[3]) / max(L[1], L[3]) < sp.min_opp_ratio:
        return "마주 보는 변 길이 차가 큼"
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.round(q).astype(np.int32)], 1)   # 사진 밖 부분은 잘린다
    if m.sum() < sp.min_area_ratio * w * h:
        return "사진 안 면적 < 10%"
    if polygon_area(q) <= 0:
        return "면적 0"
    return "ok"


def side_extension_quad(edges: np.ndarray, min_area_ratio: float = 0.10, top_k: int = 10,
                        sp: SideParams = R13_DEFAULT) -> SideSearch:
    """R13: 후보 윤곽선의 곧은 변을 늘려 교점으로 꼭짓점을 만든다.

    edges: 윤곽선 찾기에 쓴 엣지 사진(팽창 후, 검출용 크기).
    후보 = 볼록 껍질 면적이 사진의 min_area_ratio 이상인 윤곽선 (R4·R5와 같은 기준) 각각,
           그리고 그 후보들의 점을 모두 합친 것 하나 (그림자로 한 테두리가 두 조각 난 경우).
    변이 정확히 4개일 때만 사각형을 만든다. 3개 이하면 실패로 둔다 (네 번째 변이 사진에 없으면 근거가 없다).
    변이 5개 이상이면 지지 길이가 긴 4개를 껍질 순서대로 쓴다.
    """
    h, w = edges.shape[:2]
    res = SideSearch(quad=None)
    k = 2 * sp.support_tol_px + 1
    edges_near = cv2.dilate(edges, np.ones((k, k), np.uint8))   # support_tol_px 여유
    cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    big = [c for c in cnts if cv2.contourArea(cv2.convexHull(c)) >= min_area_ratio * h * w]
    big.sort(key=lambda c: cv2.contourArea(cv2.convexHull(c)), reverse=True)
    big = big[:top_k]
    cands = [(f"윤곽선 {k + 1}", c.reshape(-1, 2).astype(np.float64)) for k, c in enumerate(big)]
    if len(big) >= 2:
        cands.append(("상위 후보 합침", np.vstack([c for _, c in cands])))
    if not cands:
        res.reason = "후보 윤곽선 없음"
        return res
    for name, pts in cands:
        sides = _sides_from_points(pts, edges_near, sp)
        if len(sides) > len(res.partial):
            res.partial = [(sd["p"], sd["d"], sd["segs"]) for sd in sides]
        if len(sides) < 4:
            res.tried.append((name, len(sides), f"변 {len(sides)}개 (4개 필요)"))
            res.reason = f"변 {len(sides)}개"
            continue
        if len(sides) > 4:
            keep = sorted(np.argsort([-s["len"] for s in sides])[:4])
            sides = [sides[i] for i in keep]
        corners = []
        for i in range(4):
            a, b = sides[i - 1], sides[i]   # 껍질 순서로 이웃한 두 변
            x = _line_intersection(a["p"], a["d"], b["p"], b["d"])
            if x is None:
                break
            corners.append(x)
        if len(corners) != 4:
            res.tried.append((name, 4, "평행한 이웃 변"))
            res.reason = "평행한 이웃 변"
            continue
        q = order_points(np.array(corners))
        why = _check_quad(q.astype(np.float64), w, h, sp)
        res.tried.append((name, 4, why))
        if why != "ok":
            res.reason = why
            continue
        res.quad = q
        res.lines = [(s["p"], s["d"], s["segs"]) for s in sides]
        res.reason = "ok"
        return res
    return res


def detect_with_side_extension(image: np.ndarray, p=None, sp: SideParams = R13_DEFAULT, only_r13: bool = False):
    """R1~R8로 찾고, 못 찾았을 때만 R13을 쓴다 (only_r13=True면 R1~R8 결과를 무시하고 R13만).

    돌려주는 값: (ScanResult, SideSearch 또는 None, 사용한 규칙 "R1~R8" / "R13" / "")
    ScanResult.quad에 원본 좌표 꼭짓점이 들어간다 (R13이면 사진 밖 좌표일 수 있음). 기존 detect()는 바꾸지 않는다.
    """
    from config import DEFAULT
    from pipeline import detect
    r = detect(image, DEFAULT if p is None else p)
    if r.found and not only_r13:
        return r, None, "R1~R8"
    s = side_extension_quad(r.edges_closed, r.params.min_area_ratio, r.params.top_k, sp)
    r.quad = None if s.quad is None else (s.quad / r.scale).astype(np.float32)
    return r, s, ("R13" if s.quad is not None else "")
