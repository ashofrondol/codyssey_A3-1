# 참고 자료: 비교, 할 일, 논문, 복습 질문

직접 구현한 부분과 실제 라이브러리·논문의 비교, 명세 체크리스트, 각 방법의 원 논문이 어디에 설명돼 있는지, 스스로 확인해 볼 질문을 찾아볼 수 있다.

[← 이전: 왜 학습 기반이 필요한가](07_why_learning.md) · [README](../README.md)

## 목차

- [실제 프레임워크와 비교](#실제-프레임워크와-비교)
- [할 일](#할-일)
  - [1. 데이터 수집](#1-데이터-수집)
  - [2. 이미지 탐색적 분석 (EDA)](#2-이미지-탐색적-분석-eda)
  - [3. 이미지 전처리 및 엣지 검출](#3-이미지-전처리-및-엣지-검출)
  - [4. 문서 윤곽선 추출](#4-문서-윤곽선-추출)
  - [5. 기하학적 변환](#5-기하학적-변환)
  - [6. 이미지 후처리](#6-이미지-후처리)
  - [7. 정량적 성능 평가](#7-정량적-성능-평가)
  - [8. 분석 보고서](#8-분석-보고서)
  - [9. 웹캠 모드 (선택)](#9-웹캠-모드-선택)
- [관련 논문](#관련-논문)
- [참고 자료](#참고-자료)
- [복습: 질문과 짧은 답](#복습-질문과-짧은-답)

## 실제 프레임워크와 비교

직접 구현한 부분을 실제 라이브러리나 원 논문과 같은 입력으로 비교했다.

**1. 가우시안 블러: `src/conv_numpy.py` vs `cv2.GaussianBlur`** (보너스 1, 출처 [logs/exp_bonus_conv.log](../logs/exp_bonus_conv.log), 7×7, sigma 1.4)

| 구현 | 128×128 | 원본 1086×1448 | OpenCV(float)와 최대 차 |
|---|---|---|---|
| 이중 for문 (순수 Python) | 286ms | 약 27초 (픽셀 수 비례 추정) | 2.3e-13 |
| 이중 for문 (창 하나를 NumPy로) | 75.6ms | | 1.4e-13 |
| 벡터화 (커널 칸 49번 반복) | 1.21ms (235배) | 276ms | 2.6e-13 |
| 분리 가능 (가로 7 + 세로 7) | 0.46ms (618배) | 92.9ms | 1.7e-13 |
| `sliding_window_view` + `einsum` | 1.54ms (186배) | 97.0ms | 1.7e-13 |
| `cv2.GaussianBlur` | 0.12ms (2,305배) | 0.63ms | 0 |

- float끼리는 소수점 아래 12자리까지 같은 계산이다. 가장자리 처리도 OpenCV 기본값(`BORDER_REFLECT_101`)과 같은 `np.pad(mode="reflect")`를 썼다.
- uint8로 반올림하면 96.5\~97.8% 픽셀만 같다. OpenCV는 8비트 사진을 고정소수점 정수 커널로 계산해 0.5 근처에서 1이 차이 난다(최대 1, 테스트로 확인).
- `sigma=0`을 주면 OpenCV는 커널 크기 7 이하에서 식 대신 고정 표를 쓴다. 7×7 표와 식의 차는 최대 0.0068이라서 비교는 sigma를 1.4로 정해서 했다.
- OpenCV는 같은 수학을 C++로 최적화해 원본 크기에서 NumPy 벡터화보다 약 440배, 분리 가능 버전보다 약 150배 빠르다.

**2. 종횡비: 이 구현 vs Zhang & He (2007) 논문의 식과 결과** (보너스 2, 출처 [logs/exp_bonus_aspect.log](../logs/exp_bonus_aspect.log))

| | 이 프로젝트 | 논문 |
|---|---|---|
| 기본 방법 | 마주 보는 변 중 긴 쪽 (앱 기본) | 투영 기하: 사각형이 실제로 직사각형이라는 조건으로 f와 비율을 함께 구함 |
| 투영 기하 구현 | 논문 식 (11)\~(21)을 그대로 옮김 (`src/aspect.py`) | |
| 가정 | 정사각형 화소, 주점 = 사진 중앙 | 같음 (p.422) |
| 가상 카메라 (꼭짓점 정확) | 투영 기하 오차 0.0%, f 1448 정확히 복원. 변 길이 방법은 0\~62% 틀림 (정면이면 0%, 기울수록 커짐) | |
| 실제 사진 비율 오차 | 정면에 가까운 #4·#10·#18: 1\~5% (두 방법 비슷). 명함 #13: 변 길이 14.6%, 투영 기하 16.7% | 화이트보드 6장: 1.4\~5.7% (Table 1, p.424) |
| 한 방향으로만 기울어 f를 못 구할 때 | f = 사진 긴 변으로 가정 (논문에 없는 처리) | 사각형의 상이 직사각형인 경우를 특이 경우로 다룸 (p.423) |

명함 #13에서 투영 기하가 나아지지 않은 이유로 짐작되는 것: 검출 꼭짓점 하나가 85px 어긋남, 사진이 1672×941로 잘린 생성 이미지라 "주점 = 중앙" 가정을 확인할 수 없음, 명함이 정말 90×50mm인지 모름. 그래서 앱 기본값은 가정이 적은 변 길이 방법으로 두었다.

**3. 이진화: 적응형(`cv2.adaptiveThreshold`) vs 전역 Otsu(`cv2.threshold`)** — D단계의 [적응형 이진화 vs 전역 이진화](06_binarize.md#적응형-이진화-vs-전역-이진화).

**4. 학습 기반 문서 검출과의 차이** (측정하지 않음, 개념 비교)

| 항목 | 이 프로젝트 | 학습 기반 방법 (예: 문서 분할 CNN, 꼭짓점 회귀) |
|---|---|---|
| 문서인지 판단 | "밝기 차가 큰 닫힌 볼록 사각형 중 가장 큰 것" | 수많은 문서 사진으로 배운 "종이다움" (질감, 글자, 그림자 모양 포함) |
| 테두리가 화면 밖 | 4점 사각형이 안 나오면 실패 | 보이는 부분에서 바깥 꼭짓점을 추정하도록 학습 가능 |
| 그림자 경계 vs 종이 경계 | 둘 다 같은 "밝기 차" | 그림자 사진을 학습하면 구분 가능 |
| 조절 값 | 13개를 사람이 정함 | 수백만 개 가중치를 데이터로 학습 |

## 할 일

명세의 기능 요구 사항이다.

### 1. 데이터 수집

- [x] 문서 사진 20장 (본인 촬영이 어려워 명세가 허용한 표준 테스트셋 `cv19_test_images.zip` 사용)
- [x] 쉬운 케이스 5장 + 어려운 케이스 15장 (보고서 표의 4개 행 × 5장으로 나눔)
- [x] 이미지마다 촬영 조건(조명, 각도, 배경 복잡도) 기록 ([annotations/conditions.csv](../annotations/conditions.csv))

### 2. 이미지 탐색적 분석 (EDA)

- [x] 이미지마다 픽셀 히스토그램과 밝기 통계
- [x] 쉬운 케이스와 어려운 케이스의 히스토그램 차이 시각화
- [x] "왜 어두운 이미지에서 엣지 검출이 어려운지"를 분포 관점에서 설명 ([report.md 0절](../report.md#왜-어두운-사진에서-엣지-검출이-어려운가))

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

- [x] ① 테스트 결과 요약 ② 실패 원인 분석 ③ 파라미터 딜레마 ④ 규칙 기반의 한계 ⑤ 학습 기반 접근이 필요한 이유 ([report.md](../report.md))

### 9. 웹캠 모드 (선택)

- [x] 실시간 프레임에서 문서 검출·윤곽선 표시, `s` 캡처·변환 저장, `q` 종료 (합성 영상으로 확인. 실제 카메라는 실행해 보지 못함)

## 관련 논문

원 논문 발췌와 설명은 그 방법을 처음 설명하는 단계 안("이 방법은 어디서 왔나")과 계보 절에 있다. 이 절은 어디에 있는지 찾아가는 목록이다.

원문 PDF를 내려받아 텍스트를 추출한 뒤 본문의 인용문이 원문에 있는지 확인했다(띄어쓰기와 줄바꿈 하이픈만 정리). 원문을 구하지 못한 논문은 인용 없이 서지 정보와 요약만 적었다. 각 방법을 작은 숫자로 따라가는 계산은 A\~D 문서의 "숫자로 따라가기"에 있다.

| 방법 | 코드 | 원전 | 원문 확인 | 본문 위치 |
|---|---|---|---|---|
| 가우시안 블러 + 기울기 + 두 임계값 | `cv2.GaussianBlur`, `cv2.Canny` | Canny 1986 | 확인 | [3. 가우시안 블러](01_find_edges.md#3-가우시안-블러-77), [4. Canny](01_find_edges.md#4-canny-50150-기울기--nms--히스테리시스) |
| 경계 따라가기 | `cv2.findContours` | Suzuki & Abe 1985 | 못 함 | [6. 윤곽선 찾기](04_find_corners.md#6-윤곽선-찾기-findcontours) |
| 볼록 껍질 | `cv2.convexHull` (R8) | Sklansky 1982 | 못 함 | [8. 사각형 고르기](04_find_corners.md#8-사각형-고르기-규칙-r4r8) |
| 다각형 근사 | `cv2.approxPolyDP` (R6) | Douglas & Peucker 1973 | 못 함 | [7. 꼭짓점 근사](04_find_corners.md#7-꼭짓점-근사-approxpolydp-둘레의-2) |
| 동차 좌표와 호모그래피 | `cv2.getPerspectiveTransform`, `cv2.warpPerspective` | Hartley & Zisserman 2004 | 1장만 확인 | [7. 꼭짓점 근사](04_find_corners.md#7-꼭짓점-근사-approxpolydp-둘레의-2), [10. 투시 변환](05_flatten.md#10-투시-변환-getperspectivetransform--warpperspective) |
| 종횡비 복원 (보너스 2) | `src/aspect.py` | Zhang & He 2007 | 확인 | [11. 출력 크기](05_flatten.md#11-출력-크기-종횡비) |
| 전역 이진화 (비교용) | `cv2.threshold(..., THRESH_OTSU)` | Otsu 1979 | 확인 | [적응형 이진화 vs 전역 이진화](06_binarize.md#적응형-이진화-vs-전역-이진화) |

그 방법 뒤로 이어진 연구(원문 인용 포함)는 다음 계보 절에 있다.

- [엣지 검출 계통도](03_edge_lineage.md): Marr–Hildreth, Martin 외(Pb), HED, PiDiNet과 BSDS500 점수표
- [문서 위치 찾기의 계보](04_find_corners.md#문서-위치-찾기의-계보-규칙에서-학습으로): Zhang & He, SmartDoc 2015, Javed & Shafait, OctHU-PageScan, HoughEncoder, 개선된 허프 방법, LDRNet
- [문서 펴기의 계보](05_flatten.md#문서-펴기의-계보-행렬-하나에서-학습한-펴기-지도로): DocUNet, DewarpNet, DocProj, DocTr, DocScanner, DocGeoNet, PaperEdge, DocTr++, UVDoc, DocRes
- [이진화와 그림자 제거의 계보](06_binarize.md#이진화와-그림자-제거의-계보): Niblack, Sauvola, BEDSR-Net, DocShadow
- 한눈에 보는 표와 한계: [왜 학습 기반이 필요한가](07_why_learning.md)

**원전을 넣지 않은 표준 방법**: Sobel 미분(Canny 안에서, 그리고 EDA의 테두리 기울기 측정에 씀)은 널리 알려진 출처가 1968년 발표라 인용할 학술지 원문이 없다. 적응형 이진화는 OpenCV의 "주변 가우시안 가중 평균 − C" 방식이다. Sauvola & Pietikäinen(2000)이나 Bradley & Roth(2007)처럼 이름 붙은 방법과 식이 달라 그 논문들은 넣지 않았다.

## 참고 자료

- 과제 명세: Codyssey 과제 원문 (저장소에 올리지 않음)
- 표준 테스트 이미지: [cv19_test_images.zip](https://download.codyssey.kr/cv19_test_images.zip)
- OpenCV 문서: [Canny](https://docs.opencv.org/4.x/da/d22/tutorial_py_canny.html), [Contours](https://docs.opencv.org/4.x/d4/d73/tutorial_py_contours_begin.html), [Geometric Transformations](https://docs.opencv.org/4.x/da/d6e/tutorial_py_geometric_transformations.html), [Image Thresholding](https://docs.opencv.org/4.x/d7/d4d/tutorial_py_thresholding.html), [getGaussianKernel](https://docs.opencv.org/4.x/d4/d86/group__imgproc__filter.html)
- 논문 사본: [Canny 1986](https://www.andrew.cmu.edu/course/42-731/handouts/canny1986.pdf), [Zhang & He 2007](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/11/Digital-Signal-Processing.pdf), [Otsu 1979](https://cw.fel.cvut.cz/old/_media/courses/a6m33bio/otsu.pdf), [Hartley & Zisserman 1장](https://www.robots.ox.ac.uk/~vgg/hzbook/hzbook2/HZintroduction.pdf)
- [NumPy sliding_window_view](https://numpy.org/doc/stable/reference/generated/numpy.lib.stride_tricks.sliding_window_view.html)
- [Pillow PDF 저장](https://pillow.readthedocs.io/en/stable/handbook/image-file-formats.html#pdf)
- 데이터셋 후보 조사: [docs/dataset_survey.md](dataset_survey.md)

## 복습: 질문과 짧은 답

| 질문 | 짧은 답 |
|---|---|
| 사진이 (H, W, C) 배열이라는 것을 어디에 썼나? | 축소 후 좌표 되돌리기, 슬라이스로 배경 잘라 내기, 밝기 통계, 벡터화 블러, BGR↔RGB 뒤집기 |
| 블러 커널을 왜 홀수로? | 가운데 픽셀이 있어야 결과가 한쪽으로 밀리지 않는다. 트랙바 값 v를 2v+1로 바꾼다 |
| Canny low와 high의 역할은? | high = 확실한 엣지(씨앗), low = 씨앗에 이어진 약한 부분을 어디까지 따라갈지 |
| 왜 두 개가 필요한가? | 하나면 "끊김 없이"와 "잡음 없이"를 동시에 못 맞춘다 |
| `getPerspectiveTransform` vs `warpPerspective`? | 앞은 점 4쌍으로 3×3 행렬을 계산, 뒤는 그 행렬로 모든 픽셀을 옮긴다 |
| 동차 좌표에서 왜 마지막 숫자로 나누나? | (x, y, 1)을 행렬에 곱한 결과 (x', y', w')는 w'배 된 점이라, w'로 나눠야 실제 위치가 나온다. 위치마다 w'가 달라서 원근이 펴진다(#7에서 1.04\~1.4) |
| Otsu가 그림자 사진에서 무너지는 이유? | 사진 전체에 문턱값 하나를 고르는데, 그늘진 종이가 밝은 종이보다 어두워 글씨 쪽으로 분류된다 |
| 꼭짓점 정렬 원리? | 무게중심 기준 각도로 둘레 순서, x+y 최소를 좌상으로 |
| 같은 값이 어떤 사진은 되고 어떤 사진은 안 되는 예? | 블러 3, 0/75는 #6 성공·#14 실패, 블러 1, 25/150은 그 반대. 둘 다 살리는 좁은 값(블러 3, 30/230\~300)은 촘촘한 격자에서 찾았지만 그 값은 #7을 잃는다 |
| 왜 단계를 모듈로 나눴나? | 한 단계만 바꿔 비교하고, 창 없이 실험하고, 새 조건을 한 곳에 추가하려고 |
| 왜 파라미터를 설정으로 뺐나? | 트랙바·명령줄·실험이 같은 이름으로 바꾸고, 값의 출처를 한곳에 남기려고 |

---

[← 이전: 왜 학습 기반이 필요한가](07_why_learning.md) · [README](../README.md)
