"""스캐너의 모든 조절값을 한곳에 모은다.

코드 안에 숫자를 흩어 두지 않고 여기서만 바꾸게 한 이유:
- 트랙바, 명령줄 인자, 실험 스크립트(격자 탐색)가 같은 값을 같은 이름으로 바꾼다.
- 기본값이 어디서 왔는지(명세 예시인지, 실험으로 정했는지)를 한곳에 적어 둘 수 있다.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "images"          # 표준 테스트 이미지 20장 (git 제외)
ANNOT_DIR = ROOT / "annotations"             # 정답 꼭짓점, 촬영 조건 (git 포함)
OUTPUT_DIR = ROOT / "outputs"                # 앱이 저장하는 스캔 결과
FIGURE_DIR = ROOT / "figures"
RESULT_DIR = ROOT / "results"
LOG_DIR = ROOT / "logs"

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")


@dataclass(frozen=True)
class ScanParams:
    # --- 전처리 ---
    detect_max_side: int = 800   # 검출은 긴 변 800px로 줄인 사진에서 한다. 꼭짓점은 원본 크기로 되돌린다.
    blur_ksize: int = 7          # 가우시안 블러 커널 크기 (홀수). 명세 실행 화면 예시값
    # --- 엣지 ---
    canny_low: int = 50          # 이보다 약한 기울기는 버린다. 명세 예시값
    canny_high: int = 150        # 이보다 강한 기울기는 확실한 엣지. 명세 예시값
    dilate_iter: int = 1         # 끊긴 엣지를 잇기 위해 3x3 팽창을 몇 번 할지 (0이면 안 함)
    # --- 윤곽선 ---
    min_area_ratio: float = 0.10  # 사진 면적의 10%보다 작은 윤곽선은 문서가 아니라고 본다
    approx_eps_ratio: float = 0.02  # approxPolyDP 허용 오차 = 둘레 × 이 값
    top_k: int = 10              # 면적이 큰 윤곽선 몇 개까지 사각형인지 검사할지
    use_hull: bool = True        # R8 볼록 껍질로 면적을 재고 근사한다 (끊긴 테두리·구겨짐 대응). False면 R1~R7만
    eps_max: float | None = None  # 4개가 안 나오면 허용 오차를 여기까지 키워 본다 (None이면 한 번만)
    # --- 후처리 (적응형 이진화) ---
    thresh_block: int = 21       # 주변 몇 x 몇 픽셀의 평균을 기준으로 삼을지 (홀수)
    thresh_c: int = 10           # 주변 평균보다 이만큼 더 어두워야 글씨(검정)로 본다
    # --- 결과 크기 ---
    auto_aspect: bool = True     # 보너스 2: 꼭짓점 거리로 결과 가로/세로를 정한다
    match_orientation: bool = False  # 결과 방향을 사진 속 문서 모양(가로로 길면 가로)에 맞춘다. 기본은 끔 (보고한 수치는 모두 끈 상태)

    def with_(self, **kw) -> "ScanParams":
        return replace(self, **kw)

    def as_dict(self) -> dict:
        return asdict(self)


DEFAULT = ScanParams()
# 비교 기준: 명세 예시값(7, 50, 150)에 R1~R7만 쓴 처음 버전 (R8 볼록 껍질 없음)
BASELINE = ScanParams(use_hull=False)

# 트랙바 범위 (이름, 최댓값). 블러는 트랙바 값 v를 커널 2v+1로 바꿔 항상 홀수가 되게 한다.
TRACKBARS = {
    "Blur (2v+1)": 15,
    "Canny Low": 500,
    "Canny High": 500,
}
