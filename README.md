# A3-1 : 휴대폰으로 찍은 종이를 똑바르게 펴서 스캔하게 만들기

> 분야: AI/SW 심화 · 컴퓨터 비전 · 학습시간: 60시간 · 필수
>
> 분석 보고서: [report.md](report.md) · 공부용 문서: [아래 표](#공부용-문서) · 발표 자료: [docs/presentation.html](docs/presentation.html) (브라우저로 열기, ← → 이동, N 발표자 노트)

## 목차

1. [한눈에 보기](#한눈에-보기) — 무엇을 하는 프로그램인지, 결과 모습, 빠른 실행
2. [어떻게 동작하나](#어떻게-동작하나) — 처리 과정 12단계, 사진 번호와 성공 기준, 규칙 번호
3. [얼마나 잘 되나](#얼마나-잘-되나) — 테스트 사진 20장 결과와 결론
4. [공부용 문서](#공부용-문서) — 단계별 원리, 실험, 논문을 나눠 담은 문서 안내
5. [요구 사항별 위치](#요구-사항별-위치) — 명세 항목마다 코드와 결과, [보너스 과제](#보너스-과제), [데이터셋](#데이터셋), [명세에서 확인할 점](#명세에서-확인할-점)
6. [코드 구조](#코드-구조) — [모듈 구조](#모듈-구조), [파라미터 관리](#파라미터-관리), [에러 처리](#에러-처리)
7. [실행 방법](#실행-방법) — [설치](#설치-방법), [앱 실행](#앱-실행), [재현](#재현-방법)

## 한눈에 보기

> **이 절에서 알 수 있는 것**: 이 프로그램이 무엇을 하는지, 결과가 어떤 모습인지, 바로 실행해 보는 명령.

휴대폰으로 비스듬히 찍은 종이 사진을 넣으면, 사진 속에서 종이를 찾아 **정면에서 본 것처럼 똑바로 펴고**, 그림자가 있어도 글씨만 남도록 **검정·흰색 두 가지로 된 스캔본**으로 만들어 주는 프로그램이다. 딥러닝(사진을 많이 보여 주고 스스로 배우게 하는 방법) 없이 OpenCV와 NumPy만으로, 사람이 정한 규칙만 써서 만들었다. 그리고 그 규칙이 어디서 왜 무너지는지, 표준 테스트 사진 20장에 손으로 표시한 정답 꼭짓점과 비교해 숫자로 측정했다.

사람이 종이를 스캔할 때와 순서가 같다.

> **① 종이 테두리 찾기 → ② 네 귀퉁이 고르기 → ③ 잡아당겨 펴기 → ④ 흑백 복사처럼 깨끗하게**

이 네 단계가 아래 [어떻게 동작하나](#어떻게-동작하나)의 A\~D이고, 단계마다 [공부용 문서](#공부용-문서)가 하나씩 있다. 기울여 찍은 영수증(#7) 한 장이 실제로 이렇게 바뀐다.

![입력 사진 → 찾은 테두리와 네 귀퉁이 → 펴진 결과 → 이진화 결과](figures/overview_before_after.png)

**빠른 실행** (설치, 사진 받기, 창 띄우기를 한 줄로. 자세한 것은 [실행 방법](#실행-방법)):

```bash
source ./setup.sh && uv run python scripts/download_data.py && uv run python src/scanner.py "data/images/마켓24 서울역점 구매 영수증-2.png"
```

## 어떻게 동작하나

> **이 절에서 알 수 있는 것**: 사진 한 장이 결과가 될 때까지 거치는 12개 세부 단계를 큰 단계 4개(A 테두리 찾기, B 네 귀퉁이 고르기, C 펴기, D 깨끗하게)로 묶어 한 표로 본다. 단계마다 왜 그렇게 작동하는지, 언제 깨지는지는 표의 링크를 따라간 문서에 있다. 뒤의 결과 절에서 쓰는 사진 번호(#7), 성공 기준, 규칙 번호(R1\~R8)도 여기서 정한다.

### 전체 흐름

이 프로젝트에는 **학습된 모델이 없다.** 사람이 정한 처리 단계가 순서대로 이어진 고정된 파이프라인(공장의 컨베이어처럼 앞 단계 결과가 다음 단계 재료가 되는 흐름)이고, 조절 값은 [`src/config.py`](src/config.py)의 `ScanParams` 13개가 전부다. 기본값은 명세 예시값(7, 50, 150)이고 나머지는 사람이 정했다.

**한 번의 스캔** ([`src/pipeline.py`](src/pipeline.py))

```
scanner.py                         pipeline.scan(image, params)
  load_image(path) ────────────▶  detect():  축소(긴 변 800) → 흑백 → 블러 → Canny → 팽창
  (트랙바 콜백이 params를 바꿈)              → find_document_quad (윤곽선 규칙) → 꼭짓점을 원본 좌표로
                                  rectify(): output_size(변 길이) → warp(투시 변환) → adaptive_binarize
  imshow ×5  ◀───────────────────  stage_images(): 창 5개에 띄울 사진
```

| 큰 단계 | 세부 단계 | 한 줄 요약 | 코드 | 자세히 |
|---|---|---|---|---|
| **A. 테두리 찾기** | [1. 축소](docs/01_find_edges.md#1-축소-긴-변-800px) | 작게 줄여 찾고, 원본에서 편다 | [`src/preprocess.py`](src/preprocess.py) | [사진은 배열이다](docs/00_image_basics.md#사진은-h-w-c-배열이다) |
| | [2. 흑백](docs/01_find_edges.md#2-흑백) | 테두리는 밝기 차이로 찾는다 | [`src/preprocess.py`](src/preprocess.py) | [사진은 배열이다](docs/00_image_basics.md#사진은-h-w-c-배열이다) |
| | [3. 가우시안 블러](docs/01_find_edges.md#3-가우시안-블러-77) | 미분 전에 잡음을 지운다 | [`src/preprocess.py`](src/preprocess.py) | [숫자로 따라가기: 블러](docs/01_find_edges.md#숫자로-따라가기-컨볼루션과-가우시안-블러) |
| | [4. Canny](docs/01_find_edges.md#4-canny-50150-기울기--nms--히스테리시스) | 기울기 → 가장 센 곳만 → 이어진 약한 곳까지 | [`src/edges.py`](src/edges.py) | [숫자로 따라가기: Canny](docs/01_find_edges.md#숫자로-따라가기-canny와-두-임계값) |
| | [5. 팽창](docs/01_find_edges.md#5-33-팽창-1번) | 1\~2픽셀 끊긴 곳을 잇는다 | [`src/edges.py`](src/edges.py) | [숫자로 따라가기: Canny](docs/01_find_edges.md#숫자로-따라가기-canny와-두-임계값) |
| **B. 네 귀퉁이 고르기** | [6. 윤곽선 찾기](docs/04_find_corners.md#6-윤곽선-찾기-findcontours) | 엣지를 점 목록(닫힌 모양)으로 | [`src/contours.py`](src/contours.py) | [숫자로 따라가기: 윤곽선](docs/04_find_corners.md#숫자로-따라가기-윤곽선-면적-볼록-껍질-꼭짓점-근사) |
| | [7. 꼭짓점 근사](docs/04_find_corners.md#7-꼭짓점-근사-approxpolydp-둘레의-2) | 곡선을 꼭짓점 몇 개로 줄인다 | [`src/contours.py`](src/contours.py) | [숫자로 따라가기: 윤곽선](docs/04_find_corners.md#숫자로-따라가기-윤곽선-면적-볼록-껍질-꼭짓점-근사) |
| | [8. 사각형 고르기 R4\~R8](docs/04_find_corners.md#8-사각형-고르기-규칙-r4r8) | "문서다움"을 규칙으로 | [`src/contours.py`](src/contours.py) | [숫자로 따라가기: 윤곽선](docs/04_find_corners.md#숫자로-따라가기-윤곽선-면적-볼록-껍질-꼭짓점-근사) |
| | [9. 꼭짓점 정렬](docs/04_find_corners.md#9-꼭짓점-정렬-atan2) | 좌상-우상-우하-좌하 순서로 | [`src/geometry.py`](src/geometry.py) | [숫자로 따라가기: 꼭짓점 정렬](docs/04_find_corners.md#숫자로-따라가기-꼭짓점-정렬) |
| **C. 펴기** | [10. 투시 변환](docs/05_flatten.md#10-투시-변환-getperspectivetransform--warpperspective) | 사다리꼴을 직사각형으로 | [`src/geometry.py`](src/geometry.py) | [숫자로 따라가기: 투시 변환](docs/05_flatten.md#숫자로-따라가기-투시-변환) |
| | [11. 출력 크기](docs/05_flatten.md#11-출력-크기-종횡비) | 결과를 얼마나 크게 펼까 | [`src/geometry.py`](src/geometry.py) | [숫자로 따라가기: 결과 크기](docs/05_flatten.md#숫자로-따라가기-결과-크기를-정하는-세-방법) |
| **D. 깨끗하게** | [12. 적응형 이진화](docs/06_binarize.md#12-적응형-이진화-블록-21-c-10) | 그림자가 있어도 글씨만 검게 | [`src/postprocess.py`](src/postprocess.py) | [숫자로 따라가기: 이진화](docs/06_binarize.md#숫자로-따라가기-otsu와-적응형-이진화) |

이 앞뒤로 사진 읽기([`src/io_utils.py`](src/io_utils.py), [에러 처리](#에러-처리)), 창 5개와 트랙바를 띄우는 앱([`src/scanner.py`](src/scanner.py), [`src/webcam.py`](src/webcam.py), [앱 실행](#앱-실행)), 정답과 비교하는 측정([`src/metrics.py`](src/metrics.py), 아래 성공 기준)이 붙는다.

아래 그림은 #7 영수증이 단계마다 어떻게 바뀌는지 실제 중간 결과를 꺼내 그린 것이다(출처 [logs/exp_architecture.log](logs/exp_architecture.log)).

![파이프라인 단계별 실제 결과](figures/architecture_pipeline.png)

### 먼저 알아 둘 것: 사진 번호, 성공 기준, 규칙 번호

**사진은 (H, W, C) 배열이다.** 사진은 세로 H × 가로 W 칸의 숫자 표이고, 칸마다 색 숫자가 C개(컬러면 파랑·초록·빨강 3개, 흑백이면 1개, 0\~255) 들어 있다. #7은 `(1086, 1448, 3)` uint8 배열이다. 이 성질을 이렇게 썼다.

| 쓴 곳 | 배열 연산 |
|---|---|
| 축소와 좌표 되돌리기 | `scale = 800 / max(H, W)`. 축소 사진에서 찾은 꼭짓점을 `/ scale`로 원본 좌표로 되돌려 원본 해상도로 편다 |
| 흑백 | C=3 축을 가중합해 (H, W) 2차원으로 |
| 블러 (보너스 1) | 커널 칸마다 사진 전체를 한 칸씩 민 배열 × 가중치를 더한다(`img[dy:dy+H, dx:dx+W]`) |
| EDA | `gray.ravel()` 히스토그램, `(gray < 50).mean()` 어두운 픽셀 비율 |
| 꼭짓점 | (4, 2) 배열. `p.sum(axis=1)`로 x+y, `np.arctan2`로 각도 |
| 이진화 결과 | (H, W) 값이 0 또는 255. `(scan == 0).mean()`으로 검정 비율 |
| PDF | OpenCV BGR을 `img[:, :, ::-1]`로 RGB로 바꿔 Pillow에 넘긴다 |

**사진 번호 #0\~#19**: 테스트 사진 20장을 `data/images/`의 파일 이름 순서대로 0번부터 센 번호다. 예를 들어 #7은 기울여 찍은 영수증, #6은 그림자 진 대리석 위 영수증, #14는 무늬 매트 위 운송장이다. 사진마다 무엇이 찍혔고 어떤 조건인지는 [report.md 0절의 표](report.md#사진-20장과-촬영-조건)와 [annotations/conditions.csv](annotations/conditions.csv)에 있다.

**성공 기준** ([`src/metrics.py`](src/metrics.py), [annotations/](annotations), [성공을 어떻게 셀까](docs/00_image_basics.md#성공을-어떻게-셀까)):

- **엄격 성공** (줄여서 "성공"): 프로그램이 찾은 네 꼭짓점과 사람이 손으로 찍은 정답 꼭짓점을 비교해, **네 꼭짓점 오차가 모두 사진 대각선의 2% 이하**면 성공이다. 1448×1086 사진이면 36px다. 결과를 보기 전에 정했다.
- **보이는 영역 IoU** (보조 지표): IoU는 "겹친 넓이 ÷ 합친 넓이"로, 두 사각형이 똑같으면 1, 전혀 안 겹치면 0이다. 문서 일부가 화면 밖으로 나간 사진(20장 중 7장)은 네 꼭짓점을 모두 맞히기가 거의 불가능하므로(모서리가 18px만 벗어난 #2만 일부 설정에서 성공), 화면 안에 보이는 부분만 잘라 0.9 이상이면 "보이는 부분은 맞게 잡음"으로 따로 센다.

**규칙 번호 R1\~R8** ([`src/contours.py`](src/contours.py) 등) — 번호는 보고서와 같다. 규칙마다 "사진이 이럴 것이다"라는 가정이 하나씩 있고, 그 가정이 틀린 사진에서 실패한다.

| 번호 | 규칙 | 기본값 | 가정 | 단계 |
|---|---|---|---|---|
| R1 | 가우시안 블러 | 7×7 | 종이 질감·글자 잡음은 작고, 테두리는 크다 | A |
| R2 | Canny low/high | 50/150 | 종이 테두리는 배경과 밝기 차가 크다 | A |
| R3 | 3×3 팽창 1번 | 1 | 테두리는 조금 끊겨도 거의 이어져 있다 | A |
| R4 | 면적 하한 | 사진의 10% | 문서는 사진에서 크게 찍힌다 | B |
| R5 | 큰 순서 상위 | 10개 | 문서가 가장 큰 사각형이다 | B |
| R6 | `approxPolyDP` 꼭짓점 4개 | 둘레 × 2% | 문서는 사각형이다 (구겨지지 않았다) | B |
| R7 | 볼록 사각형 | | 네 모서리가 모두 보인다 | B |
| R8 | 볼록 껍질로 면적·근사 (최종 설정에서 추가) | 켬 | 끊기거나 오목하게 패인 테두리도 문서 모양을 감싼다 | B |

## 얼마나 잘 되나

> **이 절에서 알 수 있는 것**: 테스트 사진 20장 중 몇 장에서 성공했는지, 어떤 조건(그림자, 기울기, 복잡한 배경)에서 약한지, 그리고 "값을 잘 고르거나 규칙을 더하면 해결되지 않는가?"에 대한 답. 성공 기준과 사진 번호는 [앞 절](#먼저-알아-둘-것-사진-번호-성공-기준-규칙-번호)에서 정한 그대로다.

### 테스트 사진 20장

명세가 허용한 표준 테스트 사진 20장을 썼고, 명세의 결과 표에 맞춰 **조건 4가지 × 5장**으로 나눴다: 단순 배경 + 정면(쉬운 케이스) 5장, 그림자 있음 5장, 45도 이상 기울어짐 5장, 복잡한 배경 5장. 사진마다 손으로 정답 꼭짓점을 찍어 두고, 프로그램이 찾은 꼭짓점과 비교했다. 사진 출처와 나눈 기준은 [데이터셋](#데이터셋), 사진별 조건은 [report.md 0절](report.md#0-데이터와-측정-방법)에 있다.

### 조건별 성공률 (최종 설정: 명세 예시값 블러 7, Canny 50/150 + 규칙 R1\~R8)

| 조건 | 테스트 수 | 성공 | 실패 | 성공률 | 보이는 영역 IoU≥0.9 |
|---|---|---|---|---|---|
| 단순 배경 + 정면 | 5 | 4 | 1 | 80% | 4/5 |
| 그림자 있음 | 5 | 0 | 5 | **0%** | 2/5 |
| 45도 이상 기울어짐 | 5 | 2 | 3 | 40% | 3/5 |
| 복잡한 배경 | 5 | 1 | 4 | 20% | 1/5 |
| 전체 | 20 | **7** | 13 | 35% | 10/20 |

성공 = 네 꼭짓점 오차가 모두 사진 대각선의 2% 이하(1448×1086 사진이면 36px). 결과를 보기 전에 정했다. "보이는 영역 IoU"는 문서 일부가 화면 밖으로 나간 사진(20장 중 7장)을 위한 보조 지표다. 처음 버전(R1\~R7, 볼록 껍질 없음)은 5/20이었다. 출처: [logs/exp_evaluate.log](logs/exp_evaluate.log)

![20장 검출 결과](figures/eval_overlay_grid.png)

### 핵심 결론 ([report.md](report.md))

- **하나의 값으로는 안 된다**: 블러 7가지 × low 7가지 × high 8가지 = 294개 설정을 20장에 모두 돌렸다. 가장 좋은 단일 설정이 8장, 사진마다 가장 좋은 값을 따로 고르면 10장이다. #6에서 되는 값(블러 3, 0/75)은 #14를 틀리게 잡고, #14에서 되는 값(블러 1, 25/150)은 #6에서 문서를 못 찾는다. 294개 격자 안에서는 성공 설정이 하나도 겹치지 않는 사진 쌍이 3개였다. 5,592개로 촘촘히 바꾸면 #6과 #14를 함께 살리는 좁은 구간(블러 3, low 30, high 230\~300)이 나오지만 그 값은 #7을 잃고, 최고는 여전히 8장, 20장 모두 되는 값은 없다([report.md 3절](report.md#3-파라미터-딜레마)).
- **어떤 값으로도 안 되는 사진이 10장**이다. 원인은 값이 아니라 가정에 있다. 문서 모서리가 화면 밖(6장: #0, #3, #8, #9, #12, #15), 종이가 심하게 구겨지고 접힘(#1), 종이가 화면을 꽉 채워 테두리가 없음(#16), 콜라주라 정답 칸이 사진의 6.9%뿐이라 면적 규칙(10%)에 걸림(#19), 명함 모서리 색이 책상과 비슷함(#13). 화면 밖 7장 중 #2는 25/75 같은 일부 설정에서만 성공한다.
- **규칙을 더하면 고치는 만큼 깨진다**: "밝기·채도로 종이 찾기"(R10)만 쓰면 9장으로 늘지만, 문서가 없는 사진 6장 중 3장에서 문서를 찾았다고 거짓말한다. "못 찾으면 사진 전체를 문서로"(R12)는 6장 모두에서 거짓말하고 성공은 하나도 늘지 않는다.
- **어두우면 엣지가 사라진다**: #4를 0.5배 어둡게 하면 테두리 밝기 기울기가 73 → 37로 절반이 되어 Canny 50/150에서 엣지가 13,548 → 4,442픽셀로 줄고 검출에 실패한다. 0.25배에서는 엣지가 0개다.
- **그래서 학습 기반이 필요하다**: 위 한계(화면 밖 모서리, 그림자, 구겨짐, 규칙 추가의 오탐)가 연구에서는 어떻게 풀려 왔는지, 대표 모델(DocUNet, DewarpNet, DocTr, DocTr++, UVDoc 등)과 원문 발췌는 [왜 학습 기반이 필요한가](docs/07_why_learning.md)와 B·C·D 문서 끝의 계보 절에 정리했다.

### 명세 기준 통과 여부

| 항목 | 명세 기준 | 결과 | 통과 |
|---|---|---|---|
| 앱 시작 | 이미지 경로를 입력하면 즉시 동작 | 명령줄 인자로 주거나, 생략하면 실행 후 경로를 물어본다. 두 방식 모두 [로그](logs/exp_app_demo.log)로 확인 | ✅ |
| 단계별 창 | 원본 → 전처리 → 엣지 → 윤곽선 → 변환 결과 | 창 5개 `1 Original`\~`5 Result` + `Controls` 창. 문서를 못 찾으면 4·5번 창에 "Document not found" 안내 | ✅ |
| 트랙바 실시간 반영 | 블러 강도, Canny low/high | 트랙바를 움직이면 콜백이 처음부터 다시 계산해 창 5개를 모두 바꾼다. 시험에서 값을 4번 바꾸자 엣지 픽셀 13,481 → 34,314 → 173 → 13,481로 바뀌고 화면 갱신이 4 → 13회로 늘었다 ([로그](logs/exp_app_demo.log)) | ✅ |
| 사각형 검출, 원본 위 표시 | 닫힌 윤곽선, 면적 필터, `approxPolyDP` 4점 | `4 Contours` 창에 후보 윤곽선(초록)과 고른 사각형(빨강, TL/TR/BR/BL 표시) | ✅ |
| 좌표 정렬 직접 구현 | 좌상-우상-우하-좌하, 라이브러리 없이 | 무게중심 기준 각도 정렬 + x+y 최소를 좌상으로. 흔한 합/차 방법이 같은 점을 두 번 고르는 경우도 테스트 ([9. 꼭짓점 정렬](docs/04_find_corners.md#9-꼭짓점-정렬-atan2)) | ✅ |
| 반듯한 직사각형 변환 | `getPerspectiveTransform` + `warpPerspective` | 20장 중 7장 엄격 성공(꼭짓점 오차 대각선 2% 이하). 결과 크기는 변 길이로 자동 결정(보너스 2) | ✅ |
| 적응형 이진화 | 그림자·얼룩에도 글씨 선명 | 그림자 사진에서 전역 Otsu는 종이의 25\~53%가 검정, 적응형은 6\~8% ([비교](docs/06_binarize.md#적응형-이진화-vs-전역-이진화)) | ✅ |
| 결과 저장 | jpg/png | `--format png|jpg`, 창에서 `s`. 저장한 파일을 다시 읽어 크기 확인 ([로그](logs/exp_app_demo.log)) | ✅ |
| 에러 처리 | 없는 경로, 문서가 아닌 이미지 등 | 잘못된 입력 12가지(+ 정상 1가지 대조) 모두 Traceback 없이 메시지와 종료 코드로 끝남 ([표](#에러-처리)) | ✅ |
| 20장 성공률 표 | 조건별(조명, 각도, 배경) | 위 표 + 조명별·각도별·배경별 표 ([report.md 1절](report.md#1-테스트-결과-요약)) | ✅ |
| 실패 원인 분석 | 최소 3건 | 실패 13장 모두, 사진마다 기본값 + 한 가지씩 바꾼 시도 11가지 기록 ([report.md 2절](report.md#2-실패-원인-분석)) | ✅ |
| EDA | 히스토그램, 쉬운/어려운 차이, 어두운 사진의 엣지 | [report.md 0절](report.md#0-데이터와-측정-방법), [figures/eda_histograms.png](figures/eda_histograms.png) | ✅ |
| 웹캠 모드 (선택) | 실시간 검출, `s` 캡처, `q` 종료 | [`src/webcam.py`](src/webcam.py). **실제 카메라로는 실행해 보지 못했다.** 카메라 대신 합성 영상으로 같은 코드 경로를 시험: 문서 있는 40프레임 모두 검출, `s` 2번 저장, 문서 없을 때 `s`는 저장 안 함, `q`로 종료 | ✅ (영상 파일로 확인) |
| 분석 보고서 | 결과 요약, 실패 분석, 파라미터 딜레마, 규칙의 한계, 학습 기반 가설 | [report.md](report.md) | ✅ |

요구 사항마다 코드와 결과 파일의 위치는 [요구 사항별 위치](#요구-사항별-위치)에 있다.

## 공부용 문서

처음이면 필수만 번호 순서대로 읽고, 심화는 7까지 읽은 뒤에 본다. 시간이 없으면 0 → 1의 2\~5단계 → 4의 6\~9단계 → 5의 10\~11단계 → 6 → [report.md](report.md) 2\~4절만 읽는다. 문서마다 쉬운 설명, 작은 숫자 예시, 이 저장소에서 잰 결과, 코드 위치가 함께 있다.

| 문서 | 구분 | 무엇을 알 수 있나 |
|---|---|---|
| [0. 준비 지식](docs/00_image_basics.md) | 필수 | 사진은 (H, W, C) 숫자 배열이라는 것, 히스토그램, 성공을 세는 법, 읽는 순서 |
| [1. A. 테두리 찾기](docs/01_find_edges.md) | 필수 | 축소, 흑백, 가우시안 블러, Canny(low/high 두 값이 필요한 이유), 팽창 |
| [2. 2차 미분으로 테두리 찾기](docs/02_edge_second_derivative.md) | 심화 | 1차 미분의 봉우리와 2차 미분의 0 통과가 왜 같은 자리인지, 어떻게 쓰는 것이 더 나은지 (20장과 합성 그림 실험) |
| [3. 엣지 검출 계통도](docs/03_edge_lineage.md) | 심화 | Sobel에서 딥러닝까지 60년 흐름과 이 과제의 위치 |
| [4. B. 네 귀퉁이 고르기](docs/04_find_corners.md) | 필수 | 윤곽선, 꼭짓점 근사, 규칙 R4\~R8과 R13, 꼭짓점 정렬 원리, 문서 위치 찾기 연구 |
| [5. C. 펴기](docs/05_flatten.md) | 필수 | 투시 변환 계산, `getPerspectiveTransform`과 `warpPerspective`의 역할, 결과 크기, 문서 펴기 연구 |
| [6. D. 깨끗하게](docs/06_binarize.md) | 필수 | 적응형 이진화와 전역(Otsu) 이진화, 그림자 제거 연구 |
| [7. 왜 학습 기반이 필요한가](docs/07_why_learning.md) | 필수 | 규칙이 막힌 곳을 이 프로젝트의 숫자로 정리하고 대표 모델과 짝지은 표 |
| [8. 참고 자료](docs/08_reference.md) | 찾아보기 | 라이브러리와 직접 구현 비교, 할 일 체크리스트, 논문 목록, 복습 질문 |
| [데이터셋 후보 조사](docs/dataset_survey.md) | 심화 | 구현 전에 살펴본 공개 데이터셋 (쓰지는 않았다) |
| [발표 자료](docs/presentation.html) | 찾아보기 | 브라우저로 여는 슬라이드 |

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

통과 여부는 [명세 기준 통과 여부](#명세-기준-통과-여부) 표에 있다.

### 보너스 과제

| 보너스 | 구현 | 결과 |
|---|---|---|
| 1. 컨볼루션 직접 구현 | [`src/conv_numpy.py`](src/conv_numpy.py): 이중 for문 2가지, 벡터화, 분리 가능, `sliding_window_view` | OpenCV와 float 차 1e-13. 128×128에서 벡터화가 이중 for문보다 235배, 분리 가능이 618배 빠름 ([비교 표](docs/08_reference.md#실제-프레임워크와-비교), [그림](figures/bonus_conv_speed.png)) |
| 2. 종횡비 자동 보정 | [`src/geometry.py`](src/geometry.py) `output_size()` (앱 기본), [`src/aspect.py`](src/aspect.py) 투영 기하 (실험) | 고정 A4 크기는 가로 문서 #10에서 50%, 명함 #13에서 27% 틀린다. 변 길이 방법은 #4·#10·#18에서 1\~5% ([그림](figures/bonus_aspect.png)) |
| 3. PDF 내보내기 | [`src/pdf_export.py`](src/pdf_export.py) (Pillow, 명세가 허용), 창에서 `p`, `--pdf` | 엄격 성공 7장을 7쪽 PDF로 묶고 쪽 수와 각 쪽 크기(픽셀/300dpi)를 PDF 원문에서 읽어 확인 ([로그](logs/exp_bonus_pdf.log), [그림](figures/bonus_pdf_pages.png)) |
| 가점: 추가 촬영 이미지 | 하지 않음 | 촬영한 사진이 없다. 이 저장소의 코드는 `data/images/`에 사진을 넣고 `annotations/`에 정답을 추가하면 같은 측정을 한다 |

![종횡비 보정](figures/bonus_aspect.png)

### 데이터셋

| 데이터 | 출처 | 라이선스 | 받는 방법 |
|---|---|---|---|
| 표준 테스트 이미지 20장 (`cv19_test_images.zip`, PNG, 약 157만 화소) | 코디세이 과정 제공 ([다운로드](https://download.codyssey.kr/cv19_test_images.zip)), 명세 "[LMS] > 과제자료" | 과정 제공 자료 (별도 표기 없음) | `uv run python scripts/download_data.py` (SHA-256 확인, 한글 파일 이름 NFC) |
| 정답 꼭짓점 20장, 촬영 조건 | 직접 표시 | 이 저장소 | [annotations/](annotations) |

- 사진은 `data/`에 받고 `.gitignore`로 제외했다. `figures/`에는 이 사진에 표시를 그린 그림이 들어 있다.
- **사진은 실제 휴대폰 촬영이 아니라 생성된 이미지로 보인다**(확인은 못 함). 근거: 20장 모두 PNG이고 카메라 EXIF가 없다. 크기가 1448×1086, 1536×1024, 1672×941 등 모두 약 157만 화소로 같다. 날짜가 2026년이고 이름·회사가 가상(홍길동, CodiSay Lab)이다. 그래서 실제 렌즈 왜곡, 흔들림, 초점 흐림은 거의 없다.
- **정답 꼭짓점**: 사진을 3배 확대해 모서리를 눈으로 찍었다. 화면 밖으로 나간 모서리는 보이는 두 변을 연장해 추정하고 `in_frame=false`로 표시했다. #16은 배경이 없어 사진 네 귀퉁이, #19는 8장 콜라주라 네 모서리가 모두 보이는 "교육 수료증" 칸을 정답으로 삼았다. 방법과 사진별 메모는 [annotations/ground_truth.json](annotations/ground_truth.json).
- **조건 행 나누기**: 명세 표의 4개 행에 5장씩 넣었다. 구겨짐(#1, #2, #3), 가림(#9 손가락, #17 집게)은 별도 행이 없어 가장 두드러진 조건의 행에 넣고 `tags`에 적었다. 기준은 [report.md 0절](report.md#0-데이터와-측정-방법).
- 구현 전에 조사한 공개 데이터셋 후보(SmartDoc 2015 등)는 [docs/dataset_survey.md](docs/dataset_survey.md)로 옮겼다. 쓰지는 않았다.

### 명세에서 확인할 점

| 명세 내용 | 확인할 점 | 이 저장소의 해석 |
|---|---|---|
| 보고서 절 제목 "보고서 요구 사항(확인 필요)" | 최종본인지 분명하지 않다 | 적힌 5개 항목을 모두 작성했다 |
| 성공 기준 "4개의 꼭짓점이 올바르게 검출되어 문서가 반듯하게 변환됨" | "올바르게"의 허용 오차가 없다 | 네 꼭짓점 모두 대각선의 2% 이하. 결과를 보기 전에 정했다. 보조로 보이는 영역 IoU ≥ 0.9도 적었다 |
| 문서 모서리가 화면 밖인 사진 | 표준 테스트셋 20장 중 7장이 그렇다. 사진에 없는 꼭짓점은 엣지로 찾을 수 없다(모서리가 18px만 벗어난 #2만 일부 설정에서 허용 오차 안에 든다) | 기본 설정에서는 7장 모두 엄격 기준으로 실패했다. 보이는 영역 IoU로 "보이는 부분은 맞게 잡았나"를 따로 보였다(#8 0.95) |
| 보고서 표 4개 행 vs 기능 요구 7 "조건별(조명, 각도, 배경)" | 행 구분이 다르다 | 둘 다 냈다: 4개 행 표 + 조명별·각도별·배경별 표 |
| 어려운 케이스 "구겨짐, 부분 가림" | 보고서 표에 행이 없다 | 가장 두드러진 조건 행에 넣고 태그로 남겼다 |
| "그림자 있음" 행 | 표준 테스트셋에 그림자 사진이 6장(#15는 45도 행) | 5장을 그림자 행에 넣었다. #15는 기울기가 더 두드러져 45도 행에 넣었다 |
| "본인 스마트폰으로 20장 직접 촬영" | 촬영할 수 없는 환경이었다 | 명세가 허용한 표준 테스트셋을 썼다. 추가 촬영(가점)은 하지 않았다 |
| "웹캠 보드 (선택)" | "웹캠 모드"의 오타로 보인다 | 웹캠 모드로 구현했다 |
| 결과물 파일 이름, 보고서 형식 | 정하지 않았다 | 앱 `src/scanner.py`, 보고서 Markdown `report.md` |
| 개발 환경 "Python 3.8 이상" | 최소 버전만 정했다 | `pyproject.toml`도 Python 3.8 이상, 의존성은 명세의 최소 버전(NumPy 1.20, OpenCV 4.5, Matplotlib 3.3)으로 적었다. 3.8 + NumPy 1.24와 3.13 + NumPy 2.5에서 테스트 18개 통과, 3.8에서 앱 실행도 확인 |

## 코드 구조

> **이 절에서 알 수 있는 것**: 코드가 어떻게 나뉘어 있는지, 조절 값을 어디서 바꾸는지, 잘못된 입력을 어떻게 처리하는지.

### 모듈 구조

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
│   ├── fallbacks.py     # 실험용 추가 규칙 R10~R13
│   ├── metrics.py       # 정답 비교 (꼭짓점 오차, 보이는 영역 IoU)
│   └── plotting.py      # 그림 공통 설정 (AppleGothic, 저장)
├── experiments/         # exp_eda, exp_evaluate, exp_param_grid, exp_param_fine, exp_failures, exp_rules, exp_binarize,
│                        # exp_bonus_conv/aspect/pdf, exp_architecture, exp_theory, exp_mechanics, exp_blur_sliding, exp_svd_vs_blur, exp_r13, exp_app_demo,
│                        # exp_edge_lineage, exp_second_derivative, exp_overview, common.py
├── scripts/             # download_data.py, build_annotations.py, run_all.sh
├── tests/              # test_core.py (정렬, 기하, 블러 일치, 에러 처리, 파이프라인, 지표, PDF), test_r13.py (R13)
├── annotations/         # 정답 꼭짓점 20장, 촬영 조건 (git 포함)
├── logs/  results/  figures/   # 실행 결과 (git 포함)
├── data/  outputs/      # 사진, 앱이 저장한 결과 (git 제외)
├── docs/                # 공부용 문서 00~08, dataset_survey.md (데이터셋 후보 조사), presentation.html (발표 자료)
├── report.md            # 분석 보고서
├── setup.sh            # 준비 스크립트 (source ./setup.sh)
└── pyproject.toml  requirements.txt  uv.lock
```

**나눈 기준**: 처리 단계마다 파일 하나다(전처리 → 엣지 → 윤곽선 → 기하 → 후처리). 각 함수는 NumPy 배열을 받아 배열을 돌려주고, 창이나 파일은 모른다. 창과 키는 `scanner.py`, 웹캠은 `webcam.py`에만 있다. 그래서

- 실험 스크립트가 창 없이 같은 `pipeline.detect()`를 5,880번(294설정 × 20장) 돌릴 수 있다.
- 한 단계만 바꿔 비교할 수 있다. 예: 윤곽선 규칙만 R1\~R7 ↔ R1\~R8로 바꾸거나, `fallbacks.py`의 규칙을 끼워 넣는 실험(`exp_rules.py`)은 다른 파일을 고치지 않았다.
- 새 조건을 추가할 곳이 분명하다. 예: 그림자 제거 전처리는 `preprocess.py`에 함수 하나 + `ScanParams` 값 하나, 새 문서 찾기 방법은 `contours.py`나 `fallbacks.py`에 함수 하나를 넣고 `pipeline.detect()`에서 고른다. 새 이미지 유형으로 성공률을 재려면 `annotations/`에 정답만 추가하면 된다.

### 파라미터 관리

모든 값은 [`src/config.py`](src/config.py)의 `ScanParams`(frozen dataclass) 한 곳에 있다. 알고리즘 파일에는 숫자를 직접 쓰지 않고 `params`를 받는다. 트랙바, 명령줄 인자, 격자 실험이 모두 `DEFAULT.with_(blur_ksize=..., ...)`로 **같은 이름의 값을** 바꾼다. 그래서

- 트랙바로 찾은 값을 `--blur --low --high`로 그대로 재현하고, 격자 실험의 한 칸과 같은지 확인할 수 있다.
- "이 값 하나만 바꾼 결과"를 비교할 수 있다(실패 분석의 시도 11가지, 규칙 실험).
- 값마다 출처(명세 예시인지, 실험으로 정했는지)를 한곳에 주석으로 남긴다.

| 파라미터 | 기본값 | 근거 | 바꾸면 |
|---|---|---|---|
| `blur_ksize` | 7 | 명세 실행 화면 예시 | 작으면 배경 질감까지 엣지가 되고, 크면 약한 테두리가 사라짐(블러 15에서 #17·#13 실패) |
| `canny_low` / `canny_high` | 50 / 150 | 명세 예시. Canny 논문의 권장 비율 2:1\~3:1 안 | [파라미터 딜레마](report.md#3-파라미터-딜레마) |
| `dilate_iter` | 1 | | 3번으로 늘려도 실패 13장 중 고친 것 0장, #19는 아예 못 찾게 됨 |
| `min_area_ratio` | 0.10 | 문서는 크게 찍는다는 가정 | 3%로 낮춰도 실패 13장 중 고친 것 0장 |
| `approx_eps_ratio` | 0.02 | 사람이 정함 | 5%까지 키우면 #5가 깨짐 |
| `top_k` | 10 | | |
| `use_hull` | True | R8 실험 (5 → 7장) | |
| `thresh_block` / `thresh_c` | 21 / 10 | 이진화 비교 | 101이면 그림자 경계에 검은 띠 |
| `detect_max_side` | 800 | 속도 (사진 1장 중앙값 14ms) | |

**테스트셋에 맞춰 고르지 않았다.** 격자에서 가장 좋은 설정(블러 1, 25/150 등)은 8장으로 기본값(7장)보다 1장 많지만, 같은 20장에서 고른 값이라 새 사진에서도 낫다는 근거가 없다. 그래서 기본값은 명세 예시값으로 두고, 격자 최고값과 사진별 최고값(오라클)은 따로 보고했다.

### 에러 처리

**구조** ([`src/io_utils.py`](src/io_utils.py), [`src/scanner.py`](src/scanner.py)): 사진은 한글 경로도 읽히게 `np.fromfile` + `cv2.imdecode`로 읽는다. 읽기 단계에서 원인별 예외를 던지고, 앱 맨 바깥에서 받아 메시지와 종료 코드로 바꾼다. 문서가 아닌 사진은 "못 찾음"으로 처리한다. 창 모드에서는 4·5번 창에 "Document not found - adjust trackbars"를 띄우고 계속 트랙바를 움직일 수 있게 한다.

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

## 실행 방법

> **이 절에서 알 수 있는 것**: 설치하고, 앱을 띄우고(창 5개·트랙바·키), 모든 숫자와 그림을 다시 만드는 방법.

### 설치 방법

Python 3.8 이상(명세). Python 3.8(NumPy 1.24)과 3.13(NumPy 2.5)에서 테스트 18개가 모두 통과했다. 의존성은 OpenCV(`opencv-python`), NumPy, Matplotlib(그림), Pillow(보너스 3 PDF 전용)뿐이다. 딥러닝 프레임워크, OCR, 외부 기하 라이브러리는 쓰지 않는다.

**한 번에 준비하기 (Mac의 zsh·bash)**: 저장소 맨 위 폴더에서 실행한다.

```bash
source ./setup.sh
```

[setup.sh](setup.sh)는 [CabinMacSetupFile](https://github.com/Rara-rookie/CabinMacSetupFile)을 `~/.cache/codyssey`에 클론하고, 그 안의 `uv.sh`로 [uv](https://docs.astral.sh/uv/)를 활성화한 뒤 `uv sync --locked`로 라이브러리를 설치한다. uv가 없으면 관리자 권한 없이 `~/.local/bin`에 설치한다. Python은 `.python-version`에 적힌 버전을 uv가 받는다. 터미널 설정을 바꾸므로 `bash`가 아니라 `source`로 실행한다. 준비가 끝나면 이 문서의 `uv run ...` 명령을 그대로 쓴다. 새 터미널을 열어 `uv`를 찾지 못하면 같은 명령을 다시 실행한다.

`uv.sh`는 Python 3.12와 그 pip도 준비하고, 현재 터미널에 바탕 화면으로 가는 별칭 `d`를 만든다. 잠시 꺼 둔 `python`·`pip` 별칭은 `source ./setup.sh off`로 되돌린다.

pip을 쓰면 가상 환경을 먼저 만든다.

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```

uv가 이미 있으면 아래 명령만으로 가상 환경 생성과 설치를 한 번에 한다.

```bash
uv sync
```

**Ubuntu 24.04 LTS (OrbStack 등 리눅스)**: 시스템 패키지와 uv를 먼저 설치하고 `uv sync --locked`를 쓴다. `fonts-nanum`은 그림의 한글(NanumGothic), `libgl1`·`libglib2.0-0t64`는 OpenCV, `libgomp1`은 병렬 계산용이다. 리눅스 가상 머신에는 창과 카메라가 없으므로 `src/scanner.py 사진.png --no-gui`, `src/webcam.py --source 영상.mp4 --no-window`로 실행해 결과 파일을 본다.

```bash
sudo apt-get update && sudo apt-get install -y git curl ca-certificates fontconfig fonts-nanum libgl1 libglib2.0-0t64 libgomp1
```

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.local/bin/env && uv sync --locked
```

**OrbStack으로 자동 시연 (Mac)**: [OrbStack](https://orbstack.dev/download)을 설치하고 앱을 한 번 실행해 두면, 이 폴더에서 아래 한 줄로 Ubuntu 24.04 LTS 머신 `codyssey`를 만들고(처음 한 번), 이 저장소를 머신 안 `~/codyssey/` 아래로 복사해 위의 설치와 시연을 차례로 한다. Mac 쪽 파일은 바꾸지 않고, 끝나면 머신 안 결과 폴더를 Finder로 연다(`~/OrbStack/codyssey/home/<사용자>/codyssey/codyssey_A3-1`). 이 저장소를 만든 Mac에서 설치를 뺀 시연 시간은 약 40초였다(대부분 테스트). `--full`은 나머지 실험까지 전체를 다시 만든다.

```bash
bash scripts/orbstack_demo.sh
```

시연 단계 ([scripts/orbstack_demo.sh](scripts/orbstack_demo.sh)):

1. 표준 테스트 이미지 20장 받기
2. 핵심 테스트 18개
3. 영수증 사진 스캔 (창 없이, 단계별 사진과 PDF 저장 → outputs/demo/)
4. 다른 문서 3장 스캔 (신청서, 명함, 운송장)
5. 한계 사례: 광택 테이블 위 거래명세서 (기본값으로는 문서 사각형을 못 찾는 것이 정상)

데이터 받기 (표준 테스트 이미지 20장 → `data/images/`, git 제외):

```bash
uv run python scripts/download_data.py
```

### 앱 실행

창 5개(원본, 전처리, 엣지, 윤곽선, 결과)와 트랙바 3개(블러, Canny Low, Canny High)로 실행 (트랙바를 움직이면 바로 다시 계산한다, [`src/scanner.py`](src/scanner.py)):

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

웹캠 (macOS는 처음 실행할 때 터미널의 카메라 권한을 물어본다, [`src/webcam.py`](src/webcam.py)):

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
| `Blur (2v+1)` | 0\~15 → 커널 1\~31 | 값 v를 커널 2v+1로 바꿔 항상 홀수가 되게 한다 |
| `Canny Low` | 0\~500 | 이보다 약한 기울기는 버린다 |
| `Canny High` | 0\~500 | 이보다 강한 기울기는 확실한 엣지. low > high로 두면 코드가 두 값을 바꿔 쓴다 |

주요 옵션: `--fixed-size`(종횡비 보정 끄고 A4 세로로), `--match-orientation`(결과의 가로/세로를 사진 속 문서 모양에 맞춤. 한계는 [9. 꼭짓점 정렬](docs/04_find_corners.md#9-꼭짓점-정렬-atan2) 참고), `--stages`(단계별 사진도 저장), `--out 폴더`. 종료 코드: 0 성공, 2 파일 없음, 3 이미지로 못 읽음, 4 문서를 못 찾음(`--no-gui`), 1 그 밖의 에러. 전체는 `--help`.

### 재현 방법

모든 로그, 표(CSV), 그림을 처음부터 다시 만든다. 데이터를 받은 뒤 약 10분 걸렸다(촘촘한 격자가 그중 5\~7분). 결과는 `logs/`, `results/`, `figures/`에 생긴다. 창을 띄우는 시험(트랙바)이 들어 있으므로 **화면이 있는 터미널에서 직접 실행한다**(창을 띄울 수 없는 백그라운드 실행에서는 그 시험이 멈췄다).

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
| 촘촘한 격자 5,592개 (병렬, 약 5\~7분) | `uv run python experiments/exp_param_fine.py` | [logs/exp_param_fine.log](logs/exp_param_fine.log), [results/param_fine.csv](results/param_fine.csv) |
| 실패 원인과 조정 시도 | `uv run python experiments/exp_failures.py` | [logs/exp_failures.log](logs/exp_failures.log), [figures/failure_cases.png](figures/failure_cases.png) |
| 규칙 추가 실험 | `uv run python experiments/exp_rules.py` | [logs/exp_rules.log](logs/exp_rules.log), [figures/rules_tradeoff.png](figures/rules_tradeoff.png) |
| 이진화 비교 | `uv run python experiments/exp_binarize.py` | [logs/exp_binarize.log](logs/exp_binarize.log), [figures/binarize_compare.png](figures/binarize_compare.png) |
| 보너스 1·2·3 | `uv run python experiments/exp_bonus_conv.py` (`_aspect`, `_pdf`) | `logs/exp_bonus_*.log`, `figures/bonus_*.png` |
| 구조 그림 | `uv run python experiments/exp_architecture.py` | [logs/exp_architecture.log](logs/exp_architecture.log), `figures/architecture_*.png` |
| 단계별 이론 숫자와 그림 | `uv run python experiments/exp_theory.py` | [logs/exp_theory.log](logs/exp_theory.log), [figures/theory_stages.png](figures/theory_stages.png) |
| 단계 안의 원리 그림 (Canny 설명용 재구현 일치 확인 포함) | `uv run python experiments/exp_mechanics.py` | [logs/exp_mechanics.log](logs/exp_mechanics.log), `figures/mech_*.png` |
| 블러의 슬라이딩 윈도우 계산 그림 | `uv run python experiments/exp_blur_sliding.py` | [logs/exp_blur_sliding.log](logs/exp_blur_sliding.log), [figures/mech_blur_sliding.png](figures/mech_blur_sliding.png) |
| 블러 대신 SVD 저랭크 근사 비교 | `uv run python experiments/exp_svd_vs_blur.py` | [logs/exp_svd_vs_blur.log](logs/exp_svd_vs_blur.log), [figures/svd_vs_blur.png](figures/svd_vs_blur.png) |
| 1차 미분과 2차 미분 비교 (합성 그림, 20장, 약 20초) | `uv run python experiments/exp_second_derivative.py` | [logs/exp_second_derivative.log](logs/exp_second_derivative.log), `figures/second_derivative_*.png` |
| 실험 규칙 R13 (변 연장으로 꼭짓점 복원) | `uv run python experiments/exp_r13.py` | [logs/exp_r13.log](logs/exp_r13.log), `results/r13_*.csv`, `figures/r13_*.png` |
| 앱 동작 (에러, 저장, 트랙바, 웹캠) | `uv run python experiments/exp_app_demo.py` | [logs/exp_app_demo.log](logs/exp_app_demo.log), [results/app_errors.csv](results/app_errors.csv) |
| 엣지 검출 계통도 (사진 없이 그림만) | `uv run python experiments/exp_edge_lineage.py` | [logs/exp_edge_lineage.log](logs/exp_edge_lineage.log), [figures/edge_lineage.png](figures/edge_lineage.png) |
| 한눈에 보기 그림 (`run_all.sh`에는 없음, 따로 실행) | `uv run python experiments/exp_overview.py` | [figures/overview_before_after.png](figures/overview_before_after.png) |

**결정성**: 학습이나 무작위 초기화가 없다. 무작위는 합성 잡음 사진(seed 0)과 테스트의 섞기(seed 0, 1)뿐이고 모두 고정했다. 성공 수, 오차, 엣지 픽셀 수는 실행마다 같았다. **처리 시간만 컴퓨터 부하에 따라 달라진다**(보너스 1 표의 ms 값은 실행마다 많게는 두 배 가까이 바뀌었다. 표는 현재 로그의 값이다).
