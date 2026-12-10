# A3-1 : 휴대폰으로 찍은 종이를 똑바르게 펴서 스캔하게 만들기

> 분야: AI/SW 심화 · 컴퓨터 비전 · 학습시간: 60시간 · 필수
>
> 과제 명세 원문: [docs/A3-1.pdf](docs/A3-1.pdf) · 분석 보고서: [report.md](report.md) · 공부 순서와 개념 정리: [STUDY.md](STUDY.md)

## 목차

- [프로젝트 개요](#프로젝트-개요)
- [결과 요약](#결과-요약)
- [설치 방법](#설치-방법)
- [실행 방법](#실행-방법)
- [재현 방법](#재현-방법)
- [모듈 구조](#모듈-구조)
- [핵심 동작 설명](#핵심-동작-설명)
- [구조와 동작 원리](#구조와-동작-원리)
- [실제 프레임워크와 비교](#실제-프레임워크와-비교)
- [파라미터 관리](#파라미터-관리)
- [요구 사항별 위치](#요구-사항별-위치)
- [할 일](#할-일)
- [보너스 과제](#보너스-과제)
- [데이터셋](#데이터셋)
- [명세에서 확인할 점](#명세에서-확인할-점)
- [관련 논문](#관련-논문)
- [참고 자료](#참고-자료)

## 프로젝트 개요

딥러닝 없이 OpenCV와 NumPy만으로 **비스듬히 찍힌 문서를 찾아 정면에서 본 것처럼 펴고, 그림자가 있어도 글씨가 남도록 이진화하는** 문서 스캐너를 만들었다. 그리고 사람이 정한 규칙이 어디서 왜 무너지는지 표준 테스트 사진 20장에 손으로 표시한 정답 꼭짓점과 비교해 숫자로 측정했다.

| 단계 | 방법 | 코드 |
|---|---|---|
| 읽기 | 한글 경로도 읽히게 `np.fromfile` + `cv2.imdecode`. 없는 파일, 빈 파일, 이미지가 아닌 파일, 폴더, 너무 작은 사진은 알아듣는 메시지로 끝낸다 | [`src/io_utils.py`](src/io_utils.py) |
| 전처리 | 긴 변 800px로 축소 → 흑백 → 가우시안 블러 | [`src/preprocess.py`](src/preprocess.py) |
| 엣지 | Canny(low, high) → 3x3 팽창으로 끊긴 곳 잇기 | [`src/edges.py`](src/edges.py) |
| 윤곽선 | `findContours` → 볼록 껍질 → 면적 10% 이상 → 큰 순서 10개 → `approxPolyDP`(둘레 2%)로 꼭짓점 4개 → 볼록 검사 | [`src/contours.py`](src/contours.py) |
| 변환 | 꼭짓점 정렬(직접 구현, 무게중심 기준 각도) → 변 길이로 결과 크기 결정 → `getPerspectiveTransform` + `warpPerspective` | [`src/geometry.py`](src/geometry.py) |
| 후처리 | 적응형 가우시안 이진화(블록 21, C 10) | [`src/postprocess.py`](src/postprocess.py) |
| 앱 | 창 5개(원본, 전처리, 엣지, 윤곽선, 결과) + 트랙바 3개(블러, Canny Low, Canny High). `s` 저장(png/jpg), `p` PDF, `q` 종료 | [`src/scanner.py`](src/scanner.py), [`src/webcam.py`](src/webcam.py) |
| 측정 | 정답 꼭짓점과 비교: 네 꼭짓점 오차가 모두 사진 대각선의 2% 이하면 성공 | [`src/metrics.py`](src/metrics.py), [`annotations/`](annotations/) |

![파이프라인 단계별 실제 결과](figures/architecture_pipeline.png)

## 결과 요약

### 명세 기준 통과 여부

| 항목 | 명세 기준 | 결과 | 통과 |
|---|---|---|---|
| 앱 시작 | 이미지 경로를 입력하면 즉시 동작 | 명령줄 인자로 주거나, 생략하면 실행 후 경로를 물어본다. 두 방식 모두 [로그](logs/exp_app_demo.log)로 확인 | ✅ |
| 단계별 창 | 원본 → 전처리 → 엣지 → 윤곽선 → 변환 결과 | 창 5개 `1 Original`~`5 Result` + `Controls` 창. 문서를 못 찾으면 4·5번 창에 "Document not found" 안내 | ✅ |
| 트랙바 실시간 반영 | 블러 강도, Canny low/high | 트랙바를 움직이면 콜백이 처음부터 다시 계산해 창 5개를 모두 바꾼다. 시험에서 값을 4번 바꾸자 엣지 픽셀 13,481 → 34,314 → 173 → 13,481로 바뀌고 화면 갱신이 4 → 13회로 늘었다 ([로그](logs/exp_app_demo.log)) | ✅ |
| 사각형 검출, 원본 위 표시 | 닫힌 윤곽선, 면적 필터, `approxPolyDP` 4점 | `4 Contours` 창에 후보 윤곽선(초록)과 고른 사각형(빨강, TL/TR/BR/BL 표시) | ✅ |
| 좌표 정렬 직접 구현 | 좌상-우상-우하-좌하, 라이브러리 없이 | 무게중심 기준 각도 정렬 + x+y 최소를 좌상으로. 흔한 합/차 방법이 같은 점을 두 번 고르는 경우도 테스트 | ✅ |
| 반듯한 직사각형 변환 | `getPerspectiveTransform` + `warpPerspective` | 20장 중 7장 엄격 성공(꼭짓점 오차 대각선 2% 이하). 결과 크기는 변 길이로 자동 결정(보너스 2) | ✅ |
| 적응형 이진화 | 그림자·얼룩에도 글씨 선명 | 그림자 사진에서 전역 Otsu는 종이의 25~53%가 검정, 적응형은 6~8% ([비교](#적응형-이진화-vs-전역-이진화)) | ✅ |
| 결과 저장 | jpg/png | `--format png|jpg`, 창에서 `s`. 저장한 파일을 다시 읽어 크기 확인 ([로그](logs/exp_app_demo.log)) | ✅ |
| 에러 처리 | 없는 경로, 문서가 아닌 이미지 등 | 잘못된 입력 12가지(+ 정상 1가지 대조) 모두 Traceback 없이 메시지와 종료 코드로 끝남 ([표](#에러-처리)) | ✅ |
| 20장 성공률 표 | 조건별(조명, 각도, 배경) | 아래 표 + 조명별·각도별·배경별 표 ([report.md 1절](report.md#1-테스트-결과-요약)) | ✅ |
| 실패 원인 분석 | 최소 3건 | 실패 13장 모두, 사진마다 기본값 + 한 가지씩 바꾼 시도 11가지 기록 ([report.md 2절](report.md#2-실패-원인-분석)) | ✅ |
| EDA | 히스토그램, 쉬운/어려운 차이, 어두운 사진의 엣지 | [report.md 0절](report.md#0-데이터와-측정-방법), [figures/eda_histograms.png](figures/eda_histograms.png) | ✅ |
| 웹캠 모드 (선택) | 실시간 검출, `s` 캡처, `q` 종료 | [`src/webcam.py`](src/webcam.py). **실제 카메라로는 실행해 보지 못했다.** 카메라 대신 합성 영상으로 같은 코드 경로를 시험: 문서 있는 40프레임 모두 검출, `s` 2번 저장, 문서 없을 때 `s`는 저장 안 함, `q`로 종료 | ✅ (영상 파일로 확인) |
| 분석 보고서 | 결과 요약, 실패 분석, 파라미터 딜레마, 규칙의 한계, 학습 기반 가설 | [report.md](report.md) | ✅ |

### 조건별 성공률 (최종 설정: 명세 예시값 블러 7, Canny 50/150 + 규칙 R1~R8)

| 조건 | 테스트 수 | 성공 | 실패 | 성공률 | 보이는 영역 IoU≥0.9 |
|---|---|---|---|---|---|
| 단순 배경 + 정면 | 5 | 4 | 1 | 80% | 4/5 |
| 그림자 있음 | 5 | 0 | 5 | **0%** | 2/5 |
| 45도 이상 기울어짐 | 5 | 2 | 3 | 40% | 3/5 |
| 복잡한 배경 | 5 | 1 | 4 | 20% | 1/5 |
| 전체 | 20 | **7** | 13 | 35% | 10/20 |

성공 = 네 꼭짓점 오차가 모두 사진 대각선의 2% 이하(1448×1086 사진이면 36px). 결과를 보기 전에 정했다. "보이는 영역 IoU"는 문서 일부가 화면 밖으로 나간 사진(20장 중 7장)을 위한 보조 지표다. 처음 버전(R1~R7, 볼록 껍질 없음)은 5/20이었다. 출처: [logs/exp_evaluate.log](logs/exp_evaluate.log)

![20장 검출 결과](figures/eval_overlay_grid.png)

### 핵심 결론 ([report.md](report.md))

- **하나의 값으로는 안 된다**: 블러 7가지 × low 7가지 × high 8가지 = 294개 설정을 20장에 모두 돌렸다. 가장 좋은 단일 설정이 8장, 사진마다 가장 좋은 값을 따로 고르면 10장이다. #6에서 되는 값(블러 3, 0/75)은 #14를 틀리게 잡고, #14에서 되는 값(블러 1, 25/150)은 #6에서 문서를 못 찾는다. 294개 격자 안에서는 성공 설정이 하나도 겹치지 않는 사진 쌍이 3개였다. 5,592개로 촘촘히 바꾸면 #6과 #14를 함께 살리는 좁은 구간(블러 3, low 30, high 230~300)이 나오지만 그 값은 #7을 잃고, 최고는 여전히 8장, 20장 모두 되는 값은 없다([report.md 3절](report.md#3-파라미터-딜레마)).
- **어떤 값으로도 안 되는 사진이 10장**이다. 원인은 값이 아니라 가정에 있다. 문서 모서리가 화면 밖(7장), 종이가 화면을 꽉 채워 테두리가 없음(#16), 콜라주라 정답 칸이 사진의 6.9%뿐이라 면적 규칙(10%)에 걸림(#19), 명함 모서리 색이 책상과 비슷함(#13).
- **규칙을 더하면 고치는 만큼 깨진다**: "밝기·채도로 종이 찾기"(R10)만 쓰면 9장으로 늘지만, 문서가 없는 사진 6장 중 3장에서 문서를 찾았다고 거짓말한다. "못 찾으면 사진 전체를 문서로"(R12)는 6장 모두에서 거짓말하고 성공은 하나도 늘지 않는다.
- **어두우면 엣지가 사라진다**: #4를 0.5배 어둡게 하면 테두리 밝기 기울기가 73 → 37로 절반이 되어 Canny 50/150에서 엣지가 13,548 → 4,442픽셀로 줄고 검출에 실패한다. 0.25배에서는 엣지가 0개다.

## 설치 방법

Python 3.8 이상(명세). Python 3.8(NumPy 1.24)과 3.13(NumPy 2.5)에서 테스트 18개가 모두 통과했다. 의존성은 OpenCV(`opencv-python`), NumPy, Matplotlib(그림), Pillow(보너스 3 PDF 전용)뿐이다. 딥러닝 프레임워크, OCR, 외부 기하 라이브러리는 쓰지 않는다.

```bash
pip install -r requirements.txt
```

[uv](https://docs.astral.sh/uv/)를 쓰면 가상 환경 생성과 설치를 한 번에 한다.

```bash
uv sync
```

데이터 받기 (표준 테스트 이미지 20장 → `data/images/`, git 제외):

```bash
uv run python scripts/download_data.py
```

## 실행 방법

창 5개와 트랙바로 실행 (트랙바를 움직이면 바로 다시 계산한다):

```bash
uv run python src/scanner.py "data/images/마켓24 서울역점 구매 영수증-2.png"
```

경로를 생략하면 실행 후 물어본다:

```bash
uv run python src/scanner.py
```

창 없이 결과만 저장 (Colab, 서버. 명세 "실행 환경 안내"의 대안):

```bash
uv run python src/scanner.py 사진.png --no-gui --blur 7 --low 50 --high 150 --format jpg --pdf
```

웹캠 (macOS는 처음 실행할 때 터미널의 카메라 권한을 물어본다):

```bash
uv run python src/webcam.py --source 0
```

| 키 | 스캐너 창 | 웹캠 창 |
|---|---|---|
| `s` | `outputs/<이름>_scan.png`(이진화), `_warped.png`(컬러), `_detected.jpg`(검출 표시) 저장 | 현재 프레임을 펴고 이진화해 `outputs/webcam/`에 저장 |
| `p` | `outputs/<이름>_scan.pdf` 저장 (보너스 3) | |
| `q` 또는 ESC, 창 닫기 | 종료 | 종료 |

| 트랙바 (`Controls` 창) | 범위 | 뜻 |
|---|---|---|
| `Blur (2v+1)` | 0~15 → 커널 1~31 | 값 v를 커널 2v+1로 바꿔 항상 홀수가 되게 한다 |
| `Canny Low` | 0~500 | 이보다 약한 기울기는 버린다 |
| `Canny High` | 0~500 | 이보다 강한 기울기는 확실한 엣지. low > high로 두면 코드가 두 값을 바꿔 쓴다 |

주요 옵션: `--fixed-size`(종횡비 보정 끄고 A4 세로로), `--match-orientation`(결과의 가로/세로를 사진 속 문서 모양에 맞춤. 아래 한계 참고), `--stages`(단계별 사진도 저장), `--out 폴더`. 종료 코드: 0 성공, 2 파일 없음, 3 이미지로 못 읽음, 4 문서를 못 찾음(`--no-gui`), 1 그 밖의 에러. 전체는 `--help`.

## 재현 방법

모든 로그, 표(CSV), 그림을 처음부터 다시 만든다. 데이터를 받은 뒤 약 10분 걸렸다(촘촘한 격자가 그중 5~7분). 결과는 `logs/`, `results/`, `figures/`에 생긴다. 창을 띄우는 시험(트랙바)이 들어 있으므로 **화면이 있는 터미널에서 직접 실행한다**(창을 띄울 수 없는 백그라운드 실행에서는 그 시험이 멈췄다).

```bash
bash scripts/run_all.sh
```

| 단계 | 명령 | 결과 |
|---|---|---|
| 정답 꼭짓점과 촬영 조건 | `uv run python scripts/build_annotations.py` | [annotations/ground_truth.json](annotations/ground_truth.json), [annotations/conditions.csv](annotations/conditions.csv) |
| 핵심 로직 검사 18개 | `uv run pytest -q` 또는 `uv run python tests/test_core.py` | [logs/test_core.log](logs/test_core.log) |
| EDA (히스토그램, 어두운 사진) | `uv run python experiments/exp_eda.py` | [logs/exp_eda.log](logs/exp_eda.log), `figures/eda_*.png` |
| 20장 성공률 | `uv run python experiments/exp_evaluate.py` | [logs/exp_evaluate.log](logs/exp_evaluate.log), [results/evaluation.csv](results/evaluation.csv) |
| 파라미터 격자 294개 | `uv run python experiments/exp_param_grid.py` | [logs/exp_param_grid.log](logs/exp_param_grid.log), `figures/param_*.png` |
| 촘촘한 격자 5,592개 (병렬, 약 5~7분) | `uv run python experiments/exp_param_fine.py` | [logs/exp_param_fine.log](logs/exp_param_fine.log), [results/param_fine.csv](results/param_fine.csv) |
| 실패 원인과 조정 시도 | `uv run python experiments/exp_failures.py` | [logs/exp_failures.log](logs/exp_failures.log), [figures/failure_cases.png](figures/failure_cases.png) |
| 규칙 추가 실험 | `uv run python experiments/exp_rules.py` | [logs/exp_rules.log](logs/exp_rules.log), [figures/rules_tradeoff.png](figures/rules_tradeoff.png) |
| 이진화 비교 | `uv run python experiments/exp_binarize.py` | [logs/exp_binarize.log](logs/exp_binarize.log), [figures/binarize_compare.png](figures/binarize_compare.png) |
| 보너스 1·2·3 | `uv run python experiments/exp_bonus_conv.py` (`_aspect`, `_pdf`) | `logs/exp_bonus_*.log`, `figures/bonus_*.png` |
| 구조 그림 | `uv run python experiments/exp_architecture.py` | [logs/exp_architecture.log](logs/exp_architecture.log), `figures/architecture_*.png` |
| 앱 동작 (에러, 저장, 트랙바, 웹캠) | `uv run python experiments/exp_app_demo.py` | [logs/exp_app_demo.log](logs/exp_app_demo.log), [results/app_errors.csv](results/app_errors.csv) |

**결정성**: 학습이나 무작위 초기화가 없다. 무작위는 합성 잡음 사진(seed 0)과 테스트의 섞기(seed 0, 1)뿐이고 모두 고정했다. 성공 수, 오차, 엣지 픽셀 수는 실행마다 같았다. **처리 시간만 컴퓨터 부하에 따라 달라진다**(보너스 1 표의 ms 값은 실행마다 많게는 두 배 가까이 바뀌었다. 표는 현재 로그의 값이다).

## 모듈 구조

```
codyssey_A3-1/
├── src/
│   ├── scanner.py       # 앱: 경로 입력, 창 5개 + 트랙바, 키(s/p/q), --no-gui, 종료 코드
│   ├── webcam.py        # 웹캠 모드: 프레임마다 검출 표시, s 캡처, q 종료
│   ├── pipeline.py      # detect → rectify → stage_images. 앱·웹캠·실험이 모두 이 함수를 쓴다
│   ├── config.py        # 모든 조절값 (ScanParams dataclass), 트랙바 범위, 경로
│   ├── io_utils.py      # 읽기·저장, 에러 종류 (ImageNotFound, ImageRead, DocumentNotFound)
│   ├── preprocess.py    # 축소, 흑백, 블러
│   ├── edges.py         # Canny, 팽창
│   ├── contours.py      # 문서 사각형 찾기 (규칙 R4~R9)
│   ├── geometry.py      # 꼭짓점 정렬(직접 구현), 볼록 검사, 결과 크기, 투시 변환
│   ├── postprocess.py   # 적응형 이진화
│   ├── conv_numpy.py    # 보너스 1: NumPy 가우시안 블러 5가지
│   ├── aspect.py        # 보너스 2 확장: 투영 기하로 종횡비 추정 (Zhang & He)
│   ├── pdf_export.py    # 보너스 3: Pillow로 PDF
│   ├── fallbacks.py     # 실험용 추가 규칙 R10~R12
│   ├── metrics.py       # 정답 비교 (꼭짓점 오차, 보이는 영역 IoU)
│   └── plotting.py      # 그림 공통 설정 (AppleGothic, 저장)
├── experiments/         # exp_eda, exp_evaluate, exp_param_grid, exp_param_fine, exp_failures, exp_rules, exp_binarize,
│                        # exp_bonus_conv/aspect/pdf, exp_architecture, exp_app_demo, common.py
├── scripts/             # download_data.py, build_annotations.py, run_all.sh
├── tests/test_core.py   # 정렬, 기하, 블러 일치, 에러 처리, 파이프라인, 지표, PDF
├── annotations/         # 정답 꼭짓점 20장, 촬영 조건 (git 포함)
├── logs/  results/  figures/   # 실행 결과 (git 포함)
├── data/  outputs/      # 사진, 앱이 저장한 결과 (git 제외)
├── report.md  STUDY.md  docs/A3-1.pdf  docs/dataset_survey.md
└── pyproject.toml  requirements.txt  uv.lock
```

**나눈 기준**: 처리 단계마다 파일 하나다(전처리 → 엣지 → 윤곽선 → 기하 → 후처리). 각 함수는 NumPy 배열을 받아 배열을 돌려주고, 창이나 파일은 모른다. 창과 키는 `scanner.py`, 웹캠은 `webcam.py`에만 있다. 그래서

- 실험 스크립트가 창 없이 같은 `pipeline.detect()`를 5,880번(294설정 × 20장) 돌릴 수 있다.
- 한 단계만 바꿔 비교할 수 있다. 예: 윤곽선 규칙만 R1~R7 ↔ R1~R8로 바꾸거나, `fallbacks.py`의 규칙을 끼워 넣는 실험(`exp_rules.py`)은 다른 파일을 고치지 않았다.
- 새 조건을 추가할 곳이 분명하다. 예: 그림자 제거 전처리는 `preprocess.py`에 함수 하나 + `ScanParams` 값 하나, 새 문서 찾기 방법은 `contours.py`나 `fallbacks.py`에 함수 하나를 넣고 `pipeline.detect()`에서 고른다. 새 이미지 유형으로 성공률을 재려면 `annotations/`에 정답만 추가하면 된다.

## 핵심 동작 설명

**한 번의 스캔** ([`src/pipeline.py`](src/pipeline.py))

```
scanner.py                         pipeline.scan(image, params)
  load_image(path) ────────────▶  detect():  축소(긴 변 800) → 흑백 → 블러 → Canny → 팽창
  (트랙바 콜백이 params를 바꿈)              → find_document_quad (윤곽선 규칙) → 꼭짓점을 원본 좌표로
                                  rectify(): output_size(변 길이) → warp(투시 변환) → adaptive_binarize
  imshow ×5  ◀───────────────────  stage_images(): 창 5개에 띄울 사진
```

**문서 사각형 찾기** ([`src/contours.py`](src/contours.py)) — 규칙 번호는 보고서와 같다.

| 번호 | 규칙 | 기본값 | 가정 |
|---|---|---|---|
| R1 | 가우시안 블러 | 7×7 | 종이 질감·글자 잡음은 작고, 테두리는 크다 |
| R2 | Canny low/high | 50/150 | 종이 테두리는 배경과 밝기 차가 크다 |
| R3 | 3×3 팽창 1번 | 1 | 테두리는 조금 끊겨도 거의 이어져 있다 |
| R4 | 면적 하한 | 사진의 10% | 문서는 사진에서 크게 찍힌다 |
| R5 | 큰 순서 상위 | 10개 | 문서가 가장 큰 사각형이다 |
| R6 | `approxPolyDP` 꼭짓점 4개 | 둘레 × 2% | 문서는 사각형이다 (구겨지지 않았다) |
| R7 | 볼록 사각형 | | 네 모서리가 모두 보인다 |
| R8 | 볼록 껍질로 면적·근사 (최종 설정에서 추가) | 켬 | 끊기거나 오목하게 패인 테두리도 문서 모양을 감싼다 |

**R8을 넣은 이유**: 처음 버전(R1~R7)은 20장 중 5장만 성공했다. #7에서 종이 테두리를 따라가는 윤곽선은 한 군데가 끊겨 있어 `contourArea`가 0.95%로 나왔고 R4(10%)에서 탈락했다. 볼록 껍질로 감싸면 34.15%가 되어 통과한다([그림](figures/architecture_contour_rules.png)). R8을 넣자 #7, #14가 성공해 7장이 됐고, 문서가 없는 사진 6장에서의 오탐은 0개 그대로였다.

**꼭짓점 정렬** ([`src/geometry.py`](src/geometry.py) `order_points`): 네 점의 무게중심에서 각 점까지의 각도 `atan2(y−cy, x−cx)`를 재서 작은 순으로 놓으면 화면에서 시계 방향으로 한 바퀴 돈다(화면 y축이 아래로 커지므로). 그중 x+y가 가장 작은 점(원점에 가장 가까운 점)을 좌상으로 삼아 돌린다. 볼록 사각형이면 순서가 꼬이지 않고, 네 점이 늘 한 번씩만 나온다. 흔한 "x+y 최소 = 좌상, y−x 최소 = 우상" 방법은 45도 가까이 돌아간 마름모에서 같은 점을 좌상과 우상으로 두 번 고른다(테스트 `test_sumdiff_can_pick_same_point_twice_but_angle_sort_cannot`, [그림](figures/architecture_order_warp.png)).

**한계: 결과가 옆으로 누울 수 있다.** 정렬은 x+y가 가장 작은 점을 좌상으로 고르므로 문서의 "위쪽"을 모른다. 비스듬히 놓인 명함 #13은 짧은 변이 위로 와서 552×1082 세로로 펴지고 글씨가 90도 눕는다([보너스 2 그림](figures/bonus_aspect.png)). `--match-orientation`을 켜면 사진 속 문서를 감싼 상자가 가로로 길 때 결과도 가로가 되도록 시작 꼭짓점을 한 칸 돌려, #13이 1082×552로 바르게 나온다(테스트 `test_match_orientation_turns_sideways_card_to_landscape`). 글씨 방향 자체를 보는 것은 아니라서 거꾸로(180도) 놓인 문서는 고치지 못한다. 보고한 수치는 모두 이 옵션을 끈 기본 상태이고, 꼭짓점 오차는 결과 방향과 상관없다.

**에러 처리** ([`src/io_utils.py`](src/io_utils.py), [`src/scanner.py`](src/scanner.py)): 읽기 단계에서 원인별 예외를 던지고, 앱 맨 바깥에서 받아 메시지와 종료 코드로 바꾼다. 문서가 아닌 사진은 "못 찾음"으로 처리한다. 창 모드에서는 4·5번 창에 "Document not found - adjust trackbars"를 띄우고 계속 트랙바를 움직일 수 있게 한다.

## 구조와 동작 원리

이 프로젝트에는 **학습된 모델이 없다.** 사람이 정한 처리 단계가 순서대로 이어진 고정된 파이프라인이고, 조절 값은 [`src/config.py`](src/config.py)의 `ScanParams` 13개가 전부다. 기본값은 명세 예시값(7, 50, 150)이고 나머지는 사람이 정했다. 아래 그림과 숫자는 앱과 같은 코드를 실제 사진에 돌려 중간값을 꺼낸 것이다(출처 [logs/exp_architecture.log](logs/exp_architecture.log)).

**사진은 (H, W, C) 배열이다.** #7은 `(1086, 1448, 3)` uint8 배열이다. 이 성질을 이렇게 썼다.

| 쓴 곳 | 배열 연산 |
|---|---|
| 축소와 좌표 되돌리기 | `scale = 800 / max(H, W)`. 축소 사진에서 찾은 꼭짓점을 `/ scale`로 원본 좌표로 되돌려 원본 해상도로 편다 |
| 흑백 | C=3 축을 가중합해 (H, W) 2차원으로 |
| 블러 (보너스 1) | 커널 칸마다 사진 전체를 한 칸씩 민 배열 × 가중치를 더한다(`img[dy:dy+H, dx:dx+W]`) |
| EDA | `gray.ravel()` 히스토그램, `(gray < 50).mean()` 어두운 픽셀 비율 |
| 꼭짓점 | (4, 2) 배열. `p.sum(axis=1)`로 x+y, `np.arctan2`로 각도 |
| 이진화 결과 | (H, W) 값이 0 또는 255. `(scan == 0).mean()`으로 검정 비율 |
| PDF | OpenCV BGR을 `img[:, :, ::-1]`로 RGB로 바꿔 Pillow에 넘긴다 |

**투시 변환**: `getPerspectiveTransform(src 4점, dst 4점)`이 3×3 행렬 M(호모그래피)을 계산하고, `warpPerspective`가 결과 사진의 각 픽셀 (u, v)마다 M의 역변환으로 원본 위치를 구해 그 색을 가져온다(보간). 행렬 곱 `[x' y' w']ᵀ = M [x y 1]ᵀ` 뒤에 w'로 나누는 것이 "먼 쪽이 작게 보이는" 원근을 되돌린다. #7에서 M의 마지막 행은 `[0, 0.0004, 1]`로, y가 클수록(사진 아래, 카메라에 가까운 쪽) w'가 커져 축소 비율이 달라진다. 결과의 반듯한 8×8 격자를 원본으로 되돌려 그리면 먼 쪽 칸이 좁아진다. 점 하나를 직접 계산해 보는 숫자 예시는 [STUDY 6단계](STUDY.md#6단계-투시-변환--행렬-곱으로-사진-펴기)에 있다.

![꼭짓점 정렬과 투시 변환](figures/architecture_order_warp.png)

## 실제 프레임워크와 비교

직접 구현한 부분을 실제 라이브러리나 원 논문과 같은 입력으로 비교했다.

**1. 가우시안 블러: `src/conv_numpy.py` vs `cv2.GaussianBlur`** (보너스 1, 출처 [logs/exp_bonus_conv.log](logs/exp_bonus_conv.log), 7×7, sigma 1.4)

| 구현 | 128×128 | 원본 1086×1448 | OpenCV(float)와 최대 차 |
|---|---|---|---|
| 이중 for문 (순수 Python) | 286ms | 약 27초 (픽셀 수 비례 추정) | 2.3e-13 |
| 이중 for문 (창 하나를 NumPy로) | 75.6ms | | 1.4e-13 |
| 벡터화 (커널 칸 49번 반복) | 1.21ms (235배) | 276ms | 2.6e-13 |
| 분리 가능 (가로 7 + 세로 7) | 0.46ms (618배) | 92.9ms | 1.7e-13 |
| `sliding_window_view` + `einsum` | 1.54ms (186배) | 97.0ms | 1.7e-13 |
| `cv2.GaussianBlur` | 0.12ms (2,305배) | 0.63ms | 0 |

- float끼리는 소수점 아래 12자리까지 같은 계산이다. 가장자리 처리도 OpenCV 기본값(`BORDER_REFLECT_101`)과 같은 `np.pad(mode="reflect")`를 썼다.
- uint8로 반올림하면 96.5~97.8% 픽셀만 같다. OpenCV는 8비트 사진을 고정소수점 정수 커널로 계산해 0.5 근처에서 1이 차이 난다(최대 1, 테스트로 확인).
- `sigma=0`을 주면 OpenCV는 커널 크기 7 이하에서 식 대신 고정 표를 쓴다. 7×7 표와 식의 차는 최대 0.0068이라서 비교는 sigma를 1.4로 정해서 했다.
- OpenCV는 같은 수학을 C++로 최적화해 원본 크기에서 NumPy 벡터화보다 약 440배, 분리 가능 버전보다 약 150배 빠르다.

**2. 종횡비: 이 구현 vs Zhang & He (2007) 논문의 식과 결과** (보너스 2, 출처 [logs/exp_bonus_aspect.log](logs/exp_bonus_aspect.log))

| | 이 프로젝트 | 논문 |
|---|---|---|
| 기본 방법 | 마주 보는 변 중 긴 쪽 (앱 기본) | 투영 기하: 사각형이 실제로 직사각형이라는 조건으로 f와 비율을 함께 구함 |
| 투영 기하 구현 | 논문 식 (11)~(21)을 그대로 옮김 (`src/aspect.py`) | |
| 가정 | 정사각형 화소, 주점 = 사진 중앙 | 같음 (p.422) |
| 가상 카메라 (꼭짓점 정확) | 투영 기하 오차 0.0%, f 1448 정확히 복원. 변 길이 방법은 0~62% 틀림 (정면이면 0%, 기울수록 커짐) | |
| 실제 사진 비율 오차 | 정면에 가까운 #4·#10·#18: 1~5% (두 방법 비슷). 명함 #13: 변 길이 14.6%, 투영 기하 16.7% | 화이트보드 6장: 1.4~5.7% (Table 1, p.424) |
| 한 방향으로만 기울어 f를 못 구할 때 | f = 사진 긴 변으로 가정 (논문에 없는 처리) | 사각형의 상이 직사각형인 경우를 특이 경우로 다룸 (p.423) |

명함 #13에서 투영 기하가 나아지지 않은 이유로 짐작되는 것: 검출 꼭짓점 하나가 85px 어긋남, 사진이 1672×941로 잘린 생성 이미지라 "주점 = 중앙" 가정을 확인할 수 없음, 명함이 정말 90×50mm인지 모름. 그래서 앱 기본값은 가정이 적은 변 길이 방법으로 두었다.

**3. 이진화: 적응형(`cv2.adaptiveThreshold`) vs 전역 Otsu(`cv2.threshold`)** — 아래 [적응형 이진화 vs 전역 이진화](#적응형-이진화-vs-전역-이진화).

**4. 학습 기반 문서 검출과의 차이** (측정하지 않음, 개념 비교)

| 항목 | 이 프로젝트 | 학습 기반 방법 (예: 문서 분할 CNN, 꼭짓점 회귀) |
|---|---|---|
| 문서인지 판단 | "밝기 차가 큰 닫힌 볼록 사각형 중 가장 큰 것" | 수많은 문서 사진으로 배운 "종이다움" (질감, 글자, 그림자 모양 포함) |
| 테두리가 화면 밖 | 4점 사각형이 안 나오면 실패 | 보이는 부분에서 바깥 꼭짓점을 추정하도록 학습 가능 |
| 그림자 경계 vs 종이 경계 | 둘 다 같은 "밝기 차" | 그림자 사진을 학습하면 구분 가능 |
| 조절 값 | 13개를 사람이 정함 | 수백만 개 가중치를 데이터로 학습 |

## 파라미터 관리

모든 값은 [`src/config.py`](src/config.py)의 `ScanParams`(frozen dataclass) 한 곳에 있다. 알고리즘 파일에는 숫자를 직접 쓰지 않고 `params`를 받는다. 트랙바, 명령줄 인자, 격자 실험이 모두 `DEFAULT.with_(blur_ksize=..., ...)`로 **같은 이름의 값을** 바꾼다. 그래서

- 트랙바로 찾은 값을 `--blur --low --high`로 그대로 재현하고, 격자 실험의 한 칸과 같은지 확인할 수 있다.
- "이 값 하나만 바꾼 결과"를 비교할 수 있다(실패 분석의 시도 11가지, 규칙 실험).
- 값마다 출처(명세 예시인지, 실험으로 정했는지)를 한곳에 주석으로 남긴다.

| 파라미터 | 기본값 | 근거 | 바꾸면 |
|---|---|---|---|
| `blur_ksize` | 7 | 명세 실행 화면 예시 | 작으면 배경 질감까지 엣지가 되고, 크면 약한 테두리가 사라짐(블러 15에서 #17·#13 실패) |
| `canny_low` / `canny_high` | 50 / 150 | 명세 예시. Canny 논문의 권장 비율 2:1~3:1 안 | [파라미터 딜레마](report.md#3-파라미터-딜레마) |
| `dilate_iter` | 1 | | 3번으로 늘려도 실패 13장 중 고친 것 0장, #19는 아예 못 찾게 됨 |
| `min_area_ratio` | 0.10 | 문서는 크게 찍는다는 가정 | 3%로 낮춰도 실패 13장 중 고친 것 0장 |
| `approx_eps_ratio` | 0.02 | 사람이 정함 | 5%까지 키우면 #5가 깨짐 |
| `top_k` | 10 | | |
| `use_hull` | True | R8 실험 (5 → 7장) | |
| `thresh_block` / `thresh_c` | 21 / 10 | 이진화 비교 | 101이면 그림자 경계에 검은 띠 |
| `detect_max_side` | 800 | 속도 (사진 1장 중앙값 14ms) | |

**테스트셋에 맞춰 고르지 않았다.** 격자에서 가장 좋은 설정(블러 1, 25/150 등)은 8장으로 기본값(7장)보다 1장 많지만, 같은 20장에서 고른 값이라 새 사진에서도 낫다는 근거가 없다. 그래서 기본값은 명세 예시값으로 두고, 격자 최고값과 사진별 최고값(오라클)은 따로 보고했다.

## 요구 사항별 위치

| 요구 사항 | 코드 | 결과 |
|---|---|---|
| 1. 데이터 20장, 촬영 조건 기록 | `scripts/download_data.py`, `scripts/build_annotations.py` | [annotations/conditions.csv](annotations/conditions.csv), [report.md 0절](report.md#0-데이터와-측정-방법) |
| 2. EDA (히스토그램, 쉬운/어려운, 어두운 사진) | `experiments/exp_eda.py` | [figures/eda_histograms.png](figures/eda_histograms.png), [figures/eda_easy_vs_hard.png](figures/eda_easy_vs_hard.png), [figures/eda_dark_edges.png](figures/eda_dark_edges.png) |
| 3. 흑백, 블러, Canny, 트랙바 | `src/preprocess.py`, `src/edges.py`, `src/scanner.py` `ScannerApp` | [logs/exp_app_demo.log](logs/exp_app_demo.log), [figures/app_windows.png](figures/app_windows.png) |
| 4. 닫힌 윤곽선, 면적 필터, approxPolyDP, 원본 위 표시 | `src/contours.py`, `src/pipeline.py` `draw_quad()` | [figures/architecture_contour_rules.png](figures/architecture_contour_rules.png) |
| 5. 꼭짓점 정렬(직접), 투시 변환 | `src/geometry.py` `order_points()`, `warp()` | [figures/architecture_order_warp.png](figures/architecture_order_warp.png), [logs/test_core.log](logs/test_core.log) |
| 6. 적응형 이진화, jpg/png 저장 | `src/postprocess.py`, `src/scanner.py` `save_results()` | [figures/binarize_compare.png](figures/binarize_compare.png), [figures/scan_examples.png](figures/scan_examples.png) |
| 7. 20장 성공 여부, 조건별 표, 실패 3건 이상 | `src/metrics.py`, `experiments/exp_evaluate.py`, `exp_failures.py` | [report.md 1·2절](report.md#1-테스트-결과-요약), [results/evaluation.csv](results/evaluation.csv) |
| 8. 분석 보고서 | | [report.md](report.md) |
| 웹캠 모드 (선택) | `src/webcam.py` | [logs/exp_app_demo.log](logs/exp_app_demo.log) |
| 에러 처리 | `src/io_utils.py`, `src/scanner.py` `main()` | [results/app_errors.csv](results/app_errors.csv) |
| 모듈 분리, 파라미터 관리 | `src/pipeline.py`, `src/config.py` | [모듈 구조](#모듈-구조), [파라미터 관리](#파라미터-관리) |

### 에러 처리

`--no-gui`로 앱을 별도 프로세스로 띄워 확인했다(출처 [logs/exp_app_demo.log](logs/exp_app_demo.log)). 13가지 모두 기대한 종료 코드로, Traceback 없이 끝났다.

| 입력 | 종료 코드 | 사용자에게 보이는 메시지 |
|---|---|---|
| 없는 경로 | 2 | `[에러] 파일이 없습니다: ...` |
| 글자 파일을 `.png`로 이름만 바꿈 / 앞부분만 남은 jpg | 3 | `[에러] 이미지로 읽을 수 없는 파일입니다 (지원 확장자 예: .png, .jpg, ...)` |
| 빈 파일 (0바이트) | 3 | `[에러] 빈 파일입니다: ...` |
| 폴더 경로 | 3 | `[에러] 폴더입니다. 이미지 파일 경로를 주세요: ...` |
| 10×10 사진 | 3 | `[에러] 이미지가 너무 작습니다 10x10: ...` |
| 문서가 아닌 사진 6장 (나무 책상, 대리석, 체크무늬 천, 회색 단색, 잡음, 밝기 기울기) | 4 | `[에러] 문서 사각형을 찾지 못했습니다 (윤곽선 N개 중 면적 조건 통과 0개, 4꼭짓점 볼록 사각형 0개). 문서가 아닌 사진이거나, ... --blur/--low/--high를 바꿔 보세요.` |
| 경로를 묻는 질문에 빈 줄 | 2 | `[에러] 경로가 비어 있습니다.` |
| 정상 문서 (#4) | 0 | `읽음: ... 크기 1086x1448 배열 모양 (1448, 1086, 3) uint8` |

흑백, 투명도(4채널), 16비트 PNG와 한글 경로는 3채널 uint8로 맞춰 읽는다(테스트 `test_load_image_normalizes_formats_and_korean_path`).

### 적응형 이진화 vs 전역 이진화

정답 꼭짓점으로 편 사진에서 비교했다(검출 성공 여부와 떼어 보기 위해). 종이는 대부분 흰색이라 정상 스캔본의 검정 비율은 10% 안팎이다. 출처: [logs/exp_binarize.log](logs/exp_binarize.log)

| 사진 | 상황 | 전역 Otsu | 적응형 블록 21 (앱) | 적응형 블록 101 |
|---|---|---|---|---|
| #4 | 그림자 없음 (대조) | 4.5% | 6.2% | 8.9% |
| #17 | 줄무늬 그림자 | 24.8% | 5.8% | 8.6% |
| #6 | 나뭇잎 그림자·햇빛 얼룩 | **53.3%** | 7.8% | 9.7% |
| #12 | 문서 절반을 가르는 강한 그림자 | 31.8% | 6.9% | 10.5% |

전역 Otsu는 문턱값 하나를 쓰므로 그림자 진 종이가 통째로 검게 뭉개진다. 그림자가 없는 #4에서도 연한 표 선과 체크 상자가 사라진다. 적응형은 주변 21×21 평균과 비교하므로 그림자 속 글씨가 남는다. 블록을 101로 키우면 블록 안에 그림자 경계가 들어와 경계를 따라 검은 띠가 남는다.

![이진화 비교](figures/binarize_compare.png)

## 할 일

명세의 기능 요구 사항이다.

### 1. 데이터 수집

- [x] 문서 사진 20장 (본인 촬영이 어려워 명세가 허용한 표준 테스트셋 `cv19_test_images.zip` 사용)
- [x] 쉬운 케이스 5장 + 어려운 케이스 15장 (보고서 표의 4개 행 × 5장으로 나눔)
- [x] 이미지마다 촬영 조건(조명, 각도, 배경 복잡도) 기록 ([annotations/conditions.csv](annotations/conditions.csv))

### 2. 이미지 탐색적 분석 (EDA)

- [x] 이미지마다 픽셀 히스토그램과 밝기 통계
- [x] 쉬운 케이스와 어려운 케이스의 히스토그램 차이 시각화
- [x] "왜 어두운 이미지에서 엣지 검출이 어려운지"를 분포 관점에서 설명 ([report.md 0절](report.md#왜-어두운-사진에서-엣지-검출이-어려운가))

### 3. 이미지 전처리 및 엣지 검출

- [x] 흑백 변환, 가우시안 블러
- [x] Canny로 문서 외곽선 검출
- [x] 트랙바로 블러 커널 크기, Canny low·high 실시간 조절

### 4. 문서 윤곽선 추출

- [x] 닫힌 윤곽선 찾기, 면적 필터
- [x] `approxPolyDP`로 꼭짓점 4개 사각형
- [x] 검출한 사각형을 원본 위에 표시

### 5. 기하학적 변환

- [x] 네 좌표를 좌상-우상-우하-좌하로 정렬 (라이브러리 없이 NumPy 연산으로 직접)
- [x] `getPerspectiveTransform` + `warpPerspective`

### 6. 이미지 후처리

- [x] 적응형 이진화
- [x] jpg/png로 저장

### 7. 정량적 성능 평가

- [x] 20장 전체 검출 성공 여부 (정답 꼭짓점과 비교)
- [x] 조건별(조명, 각도, 배경) 성공률 표
- [x] 실패 3건 이상 원인 분석 (실패 13장 모두)

### 8. 분석 보고서

- [x] ① 테스트 결과 요약 ② 실패 원인 분석 ③ 파라미터 딜레마 ④ 규칙 기반의 한계 ⑤ 학습 기반 접근이 필요한 이유 ([report.md](report.md))

### 9. 웹캠 모드 (선택)

- [x] 실시간 프레임에서 문서 검출·윤곽선 표시, `s` 캡처·변환 저장, `q` 종료 (합성 영상으로 확인. 실제 카메라는 실행해 보지 못함)

## 보너스 과제

| 보너스 | 구현 | 결과 |
|---|---|---|
| 1. 컨볼루션 직접 구현 | [`src/conv_numpy.py`](src/conv_numpy.py): 이중 for문 2가지, 벡터화, 분리 가능, `sliding_window_view` | OpenCV와 float 차 1e-13. 128×128에서 벡터화가 이중 for문보다 235배, 분리 가능이 618배 빠름 ([위 표](#실제-프레임워크와-비교), [그림](figures/bonus_conv_speed.png)) |
| 2. 종횡비 자동 보정 | [`src/geometry.py`](src/geometry.py) `output_size()` (앱 기본), [`src/aspect.py`](src/aspect.py) 투영 기하 (실험) | 고정 A4 크기는 가로 문서 #10에서 50%, 명함 #13에서 27% 틀린다. 변 길이 방법은 #4·#10·#18에서 1~5% ([그림](figures/bonus_aspect.png)) |
| 3. PDF 내보내기 | [`src/pdf_export.py`](src/pdf_export.py) (Pillow, 명세가 허용), 창에서 `p`, `--pdf` | 엄격 성공 7장을 7쪽 PDF로 묶고 쪽 수와 각 쪽 크기(픽셀/300dpi)를 PDF 원문에서 읽어 확인 ([로그](logs/exp_bonus_pdf.log), [그림](figures/bonus_pdf_pages.png)) |
| 가점: 추가 촬영 이미지 | 하지 않음 | 촬영한 사진이 없다. 이 저장소의 코드는 `data/images/`에 사진을 넣고 `annotations/`에 정답을 추가하면 같은 측정을 한다 |

![종횡비 보정](figures/bonus_aspect.png)

## 데이터셋

| 데이터 | 출처 | 라이선스 | 받는 방법 |
|---|---|---|---|
| 표준 테스트 이미지 20장 (`cv19_test_images.zip`, PNG, 약 157만 화소) | 코디세이 과정 제공 ([다운로드](https://download.codyssey.kr/cv19_test_images.zip)), 명세 "[LMS] > 과제자료" | 과정 제공 자료 (별도 표기 없음) | `uv run python scripts/download_data.py` (SHA-256 확인, 한글 파일 이름 NFC) |
| 정답 꼭짓점 20장, 촬영 조건 | 직접 표시 | 이 저장소 | [annotations/](annotations/) |

- 사진은 `data/`에 받고 `.gitignore`로 제외했다. `figures/`에는 이 사진에 표시를 그린 그림이 들어 있다.
- **사진은 실제 휴대폰 촬영이 아니라 생성된 이미지로 보인다**(확인은 못 함). 근거: 20장 모두 PNG이고 카메라 EXIF가 없다. 크기가 1448×1086, 1536×1024, 1672×941 등 모두 약 157만 화소로 같다. 날짜가 2026년이고 이름·회사가 가상(홍길동, CodiSay Lab)이다. 그래서 실제 렌즈 왜곡, 흔들림, 초점 흐림은 거의 없다.
- **정답 꼭짓점**: 사진을 3배 확대해 모서리를 눈으로 찍었다. 화면 밖으로 나간 모서리는 보이는 두 변을 연장해 추정하고 `in_frame=false`로 표시했다. #16은 배경이 없어 사진 네 귀퉁이, #19는 8장 콜라주라 네 모서리가 모두 보이는 "교육 수료증" 칸을 정답으로 삼았다. 방법과 사진별 메모는 [annotations/ground_truth.json](annotations/ground_truth.json).
- **조건 행 나누기**: 명세 표의 4개 행에 5장씩 넣었다. 구겨짐(#1, #2, #3), 가림(#9 손가락, #17 집게)은 별도 행이 없어 가장 두드러진 조건의 행에 넣고 `tags`에 적었다. 기준은 [report.md 0절](report.md#0-데이터와-측정-방법).
- 구현 전에 조사한 공개 데이터셋 후보(SmartDoc 2015 등)는 [docs/dataset_survey.md](docs/dataset_survey.md)로 옮겼다. 쓰지는 않았다.

## 명세에서 확인할 점

| 명세 내용 | 확인할 점 | 이 저장소의 해석 |
|---|---|---|
| 보고서 절 제목 "보고서 요구 사항(확인 필요)" | 최종본인지 분명하지 않다 | 적힌 5개 항목을 모두 작성했다 |
| 성공 기준 "4개의 꼭짓점이 올바르게 검출되어 문서가 반듯하게 변환됨" | "올바르게"의 허용 오차가 없다 | 네 꼭짓점 모두 대각선의 2% 이하. 결과를 보기 전에 정했다. 보조로 보이는 영역 IoU ≥ 0.9도 적었다 |
| 문서 모서리가 화면 밖인 사진 | 표준 테스트셋 20장 중 7장이 그렇다. "4개의 꼭짓점 검출"이 원리상 불가능하다 | 엄격 기준에서는 실패로 셌다. 보이는 영역 IoU로 "보이는 부분은 맞게 잡았나"를 따로 보였다(#8 0.95) |
| 보고서 표 4개 행 vs 기능 요구 7 "조건별(조명, 각도, 배경)" | 행 구분이 다르다 | 둘 다 냈다: 4개 행 표 + 조명별·각도별·배경별 표 |
| 어려운 케이스 "구겨짐, 부분 가림" | 보고서 표에 행이 없다 | 가장 두드러진 조건 행에 넣고 태그로 남겼다 |
| "그림자 있음" 행 | 표준 테스트셋에 그림자 사진이 6장(#15는 45도 행) | 5장을 그림자 행에 넣었다. #15는 기울기가 더 두드러져 45도 행에 넣었다 |
| "본인 스마트폰으로 20장 직접 촬영" | 촬영할 수 없는 환경이었다 | 명세가 허용한 표준 테스트셋을 썼다. 추가 촬영(가점)은 하지 않았다 |
| "웹캠 보드 (선택)" | "웹캠 모드"의 오타로 보인다 | 웹캠 모드로 구현했다 |
| 결과물 파일 이름, 보고서 형식 | 정하지 않았다 | 앱 `src/scanner.py`, 보고서 Markdown `report.md` |
| 개발 환경 "Python 3.8 이상" | 최소 버전만 정했다 | `pyproject.toml`도 Python 3.8 이상, 의존성은 명세의 최소 버전(NumPy 1.20, OpenCV 4.5, Matplotlib 3.3)으로 적었다. 3.8 + NumPy 1.24와 3.13 + NumPy 2.5에서 테스트 18개 통과, 3.8에서 앱 실행도 확인 |

## 관련 논문

원문 PDF를 내려받아 텍스트를 추출한 뒤 아래 인용문이 원문에 있는지 확인했다(띄어쓰기와 줄바꿈 하이픈만 정리). 원문을 구하지 못한 논문은 인용 없이 서지 정보와 요약만 적었다. 각 방법을 처음부터 숫자로 설명한 내용은 [STUDY.md](STUDY.md)에 있다.

| 방법 | 코드 | 원전 | 원문 확인 |
|---|---|---|---|
| 가우시안 블러 + 기울기 + 두 임계값 | `cv2.GaussianBlur`, `cv2.Canny` | Canny 1986 | 확인 |
| 경계 따라가기 | `cv2.findContours` | Suzuki & Abe 1985 | 못 함 |
| 볼록 껍질 | `cv2.convexHull` (R8) | Sklansky 1982 | 못 함 |
| 다각형 근사 | `cv2.approxPolyDP` (R6) | Douglas & Peucker 1973 | 못 함 |
| 동차 좌표와 호모그래피 | `cv2.getPerspectiveTransform`, `cv2.warpPerspective` | Hartley & Zisserman 2004 | 1장만 확인 |
| 종횡비 복원 (보너스 2) | `src/aspect.py` | Zhang & He 2007 | 확인 |
| 전역 이진화 (비교용) | `cv2.threshold(..., THRESH_OTSU)` | Otsu 1979 | 확인 |

**J. Canny, "A Computational Approach to Edge Detection," IEEE TPAMI, vol. PAMI-8, no. 6, pp. 679–698, 1986.** (확인한 사본: [CMU 강의 자료](https://www.andrew.cmu.edu/course/42-731/handouts/canny1986.pdf))

> "The optimal detector has a simple approximate implementation in which edges are marked at maxima in gradient magnitude of a Gaussian-smoothed image." (p.679, 초록)

→ 블러(R1) 뒤에 Canny(R2)를 거는 이유. 블러와 기울기 최대점이 한 묶음이다.

> "there is an uncertainty principle relating detection and localization of noisy step edges, and that there is a direct tradeoff between the two." (p.679)

→ 블러를 키우면 잡음 엣지는 줄지만 위치가 흐려지고 약한 테두리가 사라진다. [파라미터 딜레마](report.md#3-파라미터-딜레마)의 이론적 바탕이다.

> "It is very difficult to set a threshold so that there is small probability of marking noise edges while retaining high sensitivity." (p.690)

> "Instead the thresholding is done with hysteresis. If any part of a contour is above a high threshold, those points are immediately output, as is the entire connected segment of contour which contains the points and which lies above a low threshold." (p.690)

> "The ratio of the high to low threshold in the implementation is in the range two or three to one." (p.690)

→ low/high 두 값이 필요한 이유. high는 "확실한 엣지의 씨앗", low는 "씨앗에 이어진 약한 부분까지 따라갈 한계"다. 명세 예시 50/150은 3:1이다.

**Z. Zhang, L.-W. He, "Whiteboard scanning and image enhancement," Digital Signal Processing, vol. 17, pp. 414–432, 2007.** (확인한 사본: [Microsoft Research 저자 사본](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/11/Digital-Signal-Processing.pdf))

> "Whiteboard Photo uses either the original image size or the aspect ratio of the bounding box for the final image, therefore aspect ratio of the final image does not correspond to the actual aspect ratio of the whiteboard." (p.415)

→ 보너스 2의 문제 그 자체. 고정 크기로 펴면 가로 문서(#10)가 50% 찌그러졌다.

> "If a whiteboard does not have strong edges, a GUI (graphical user interface) is provided for the user to manually specify the quadrangle." (p.415)

→ 실제 제품도 엣지 규칙이 실패하는 경우를 사람 손에 맡겼다. 이 프로젝트의 그림자·저대비 실패와 같은 한계다.

> "it is very reasonable to assume that the pixels are square (i.e., s = 1) and the principal point is at the image center (i.e., known u0 and v0)." (p.422)

> "In summary, the degenerate case for estimating the focal length when k2 = 1 is when the projection of the rectangle onto the image plane is a rectangle." (p.423)

→ `src/aspect.py`가 쓰는 가정과 특이 경우. 식 (11), (12), (14), (16), (20), (21)과 코드를 대조했다.

**N. Otsu, "A Threshold Selection Method from Gray-Level Histograms," IEEE Trans. Systems, Man, and Cybernetics, vol. SMC-9, no. 1, pp. 62–66, 1979.** (확인한 사본: [체코공대(CTU) 강의 자료](https://cw.fel.cvut.cz/old/_media/courses/a6m33bio/otsu.pdf). 스캔본이라 텍스트 층의 띄어쓰기와 인식 오타 한 곳(p.66 "i.e.." → "i.e.,")을 정리했다)

> "An optimal threshold is selected by the discriminant criterion, namely, so as to maximize the separability of the resultant classes in gray levels." (p.62, 초록)

→ 히스토그램만 보고 "두 무리가 가장 잘 갈리는" 문턱값 하나를 고른다. [이진화 비교](#적응형-이진화-vs-전역-이진화)의 "전역 Otsu"와 실험용 대체 규칙 R10(`src/fallbacks.py`, 최종 앱에는 넣지 않음)이 이 방법을 쓴다.

> "In an ideal case, the histogram has a deep and sharp valley between two peaks representing objects and background" (p.62)

> "not based on the differentiation (i.e., a local property such as valley), but on the integration (i.e., a global property) of the histogram." (p.66)

→ Otsu는 "글씨 / 종이" 두 무리를 가정하고 사진 전체를 한 번에 본다. 그림자가 지면 "그늘진 종이"라는 세 번째 무리가 생겨 문턱값이 그늘진 종이와 밝은 종이 사이로 가 버린다. 그래서 #6에서 종이의 53.3%가 검게 칠해졌다. 앱이 주변 블록만 보는 적응형 이진화를 쓰는 이유다([STUDY 8단계](STUDY.md#8단계-적응형-이진화)).

**R. Hartley, A. Zisserman, *Multiple View Geometry in Computer Vision*, 2nd ed., Cambridge University Press, 2004.** (확인한 부분: 저자가 공개한 [1장 Introduction](https://www.robots.ox.ac.uk/~vgg/hzbook/hzbook2/HZintroduction.pdf))

> "Angles, distance, ratios of distances – none of these are preserved" (p.1, 1.1절)

> "a property that is preserved is that of straightness." (p.1, 1.1절)

→ 투시 변환은 각도·길이·비율을 바꾸지만 직선은 직선으로 남긴다. 그래서 종이의 곧은 네 변은 사진에서도 곧은 변이고, `approxPolyDP`로 꼭짓점 4개를 찾는 규칙(R6)이 성립한다. 반대로 사진 속 변 길이만으로는 원래 종횡비를 알 수 없다는 것이 [보너스 2](#보너스-과제)의 출발점이다.

> "Given a coordinate triple (kx, ky, k), we can get the original coordinates back by dividing by k to get (x, y)." (p.2, 1.1절)

> "If the space points are coplanar then there is a projective transformation between the world and image planes" (p.8, 그림 1.1 설명)

→ 앞 문장이 `[x' y' w']ᵀ = M [x y 1]ᵀ` 뒤에 w'로 나누는 이유(동차 좌표)이고, 뒤 문장이 평면인 종이 한 장을 3×3 행렬 하나로 펼 수 있는 이유다. 구겨진 종이(#1)는 평면이 아니라서 행렬 하나로 반듯하게 펴지지 않는다. 점 대응으로 행렬을 구하는 방법(DLT, 4장)은 공개된 장이 아니라 원문을 확인하지 못했다. `getPerspectiveTransform`은 점이 정확히 4쌍이므로 미지수 8개짜리 연립방정식을 그대로 푼다([STUDY 6단계](STUDY.md#6단계-투시-변환--행렬-곱으로-사진-펴기)).

**원문을 확인하지 못한 논문** (인용 없음, 요약만)

- S. Suzuki, K. Abe, "Topological structural analysis of digitized binary images by border following," Computer Vision, Graphics, and Image Processing, vol. 30, no. 1, pp. 32–46, 1985. — `cv2.findContours`의 알고리즘(설치한 OpenCV의 함수 설명에 `Suzuki85`로 적혀 있다). 흑백 사진에서 흰 덩어리의 바깥 경계와 구멍 경계를 따라가 점 목록과 포함 관계(어느 경계가 어느 경계 안에 있는지)를 만든다. 이 프로젝트는 `RETR_LIST`로 포함 관계는 버리고 점 목록만 쓴다. 다시 찾았지만 무료 원문을 찾지 못했다.
- D. H. Douglas, T. K. Peucker, "Algorithms for the reduction of the number of points required to represent a digitized line or its caricature," The Canadian Cartographer, vol. 10, no. 2, pp. 112–122, 1973. — `cv2.approxPolyDP`의 알고리즘. 양 끝을 잇는 선에서 가장 먼 점이 허용 오차보다 멀면 남기고 둘로 나눠 반복한다([STUDY 4단계](STUDY.md#4단계-윤곽선-면적-볼록-껍질-approxpolydp)). 다시 찾았지만 무료 원문을 찾지 못했다.
- J. Sklansky, "Finding the convex hull of a simple polygon," Pattern Recognition Letters, vol. 1, no. 2, pp. 79–83, 1982. — R8의 `cv2.convexHull`이 쓰는 알고리즘(OpenCV 함수 설명에 `Sklansky82`). 무료 원문을 찾지 못했다.

**원전을 넣지 않은 표준 방법**: Sobel 미분(Canny 안에서, 그리고 EDA의 테두리 기울기 측정에 씀)은 널리 알려진 출처가 1968년 발표라 인용할 학술지 원문이 없다. 적응형 이진화는 OpenCV의 "주변 가우시안 가중 평균 − C" 방식이다. Sauvola & Pietikäinen(2000)이나 Bradley & Roth(2007)처럼 이름 붙은 방법과 식이 달라 그 논문들은 넣지 않았다.

## 참고 자료

- 과제 명세: [docs/A3-1.pdf](docs/A3-1.pdf)
- 표준 테스트 이미지: [cv19_test_images.zip](https://download.codyssey.kr/cv19_test_images.zip)
- OpenCV 문서: [Canny](https://docs.opencv.org/4.x/da/d22/tutorial_py_canny.html), [Contours](https://docs.opencv.org/4.x/d4/d73/tutorial_py_contours_begin.html), [Geometric Transformations](https://docs.opencv.org/4.x/da/d6e/tutorial_py_geometric_transformations.html), [Image Thresholding](https://docs.opencv.org/4.x/d7/d4d/tutorial_py_thresholding.html), [getGaussianKernel](https://docs.opencv.org/4.x/d4/d86/group__imgproc__filter.html)
- 논문 사본: [Canny 1986](https://www.andrew.cmu.edu/course/42-731/handouts/canny1986.pdf), [Zhang & He 2007](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/11/Digital-Signal-Processing.pdf), [Otsu 1979](https://cw.fel.cvut.cz/old/_media/courses/a6m33bio/otsu.pdf), [Hartley & Zisserman 1장](https://www.robots.ox.ac.uk/~vgg/hzbook/hzbook2/HZintroduction.pdf)
- [NumPy sliding_window_view](https://numpy.org/doc/stable/reference/generated/numpy.lib.stride_tricks.sliding_window_view.html)
- [Pillow PDF 저장](https://pillow.readthedocs.io/en/stable/handbook/image-file-formats.html#pdf)
- 데이터셋 후보 조사: [docs/dataset_survey.md](docs/dataset_survey.md)
