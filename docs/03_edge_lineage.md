# 엣지 검출 계통도: 이 과제의 기술은 어디쯤인가

이 과제가 쓰는 기술(Sobel, Canny, findContours, approxPolyDP, convexHull, 적응형 이진화)이 60년 동안의 연구 흐름에서 어디에 있는지, 그 뒤에 무엇이 바뀌었는지, 그리고 이 과제의 실패가 그 뒤 연구가 풀려던 문제와 어떻게 이어지는지 알 수 있다.

[← 이전: 2차 미분으로 테두리 찾기](02_edge_second_derivative.md) · [README](../README.md) · [다음: B. 네 귀퉁이 고르기 →](04_find_corners.md)

## 목차

- [1. 엣지 찾기가 학습으로 넘어가다](#1-엣지-찾기가-학습으로-넘어가다)
- [2. 원문에서 확인한 핵심 문장](#2-원문에서-확인한-핵심-문장)
- [3. 숫자로 본 흐름: BSDS500 ODS 점수](#3-숫자로-본-흐름-bsds500-ods-점수)
- [4. 이 과제의 실패와 학습 기반 엣지 연구의 연결](#4-이-과제의-실패와-학습-기반-엣지-연구의-연결)

![엣지 검출 계통도](../figures/edge_lineage.png)

*그림: 가로축은 발표 연도(2000년 이후는 방법이 많아 1년을 2배 너비로 그림). 글상자가 겹치지 않게 가로 위치를 몇 년씩 옮긴 것이 있으니, 정확한 연도는 상자 안 숫자를 본다. 빨간 테두리 + 굵은 글씨가 이 과제가 쓰는 기술이다. 실선 화살표는 앞 방법을 직접 고치거나 넓힌 관계, 점선은 문제의식이나 아이디어를 물려받은 관계다. 화살표는 대표적인 연결만 골랐고 모든 영향 관계를 그린 것은 아니다. 그림은 `uv run python experiments/exp_edge_lineage.py`로 다시 만든다.*

**이 과제는 1980년대에 서 있다.** 앱이 쓰는 Canny(1986)와 Suzuki & Abe(1985)를 비롯해 Douglas–Peucker(1973), Sklansky(1982), Sobel(1968)이 모두 1960\~80년대 방법이다. 적응형 이진화(주변 가우시안 평균 − C)만 OpenCV에 들어 있는 방식이고, 생각 자체는 Niblack(1986)의 "주변만 보고 문턱값을 정한다"와 같다. 각 방법의 원전과 원문 인용은 그 방법을 설명한 단계 안의 "이 방법은 어디서 왔나"에 있다([3. 블러](01_find_edges.md#3-가우시안-블러-77), [4. Canny](01_find_edges.md#4-canny-50150-기울기--nms--히스테리시스), [6. 윤곽선](04_find_corners.md#6-윤곽선-찾기-findcontours), [7. 꼭짓점 근사](04_find_corners.md#7-꼭짓점-근사-approxpolydp-둘레의-2), [8. 볼록 껍질](04_find_corners.md#8-사각형-고르기-규칙-r4r8), [12. 이진화](06_binarize.md#적응형-이진화-vs-전역-이진화)).

그림의 세 갈래도 그 기술을 쓰는 단계에서 나눠 설명한다.

- **(1) 엣지 찾기의 앞부분** (미분 연산자 → 블러 + 미분 → Canny, 그리고 Perona–Malik): [3. 가우시안 블러](01_find_edges.md#3-가우시안-블러-77), [4. Canny](01_find_edges.md#4-canny-50150-기울기--nms--히스테리시스)
- **(2) 엣지를 모양으로** (허프 변환, LSD, 경계 따라가기, 다각형 근사, 볼록 껍질): [6. 윤곽선 찾기](04_find_corners.md#6-윤곽선-찾기-findcontours), [7. 꼭짓점 근사](04_find_corners.md#7-꼭짓점-근사-approxpolydp-둘레의-2), [8. 사각형 고르기](04_find_corners.md#8-사각형-고르기-규칙-r4r8)
- **(3) 이진화** (Otsu → Niblack → Sauvola): [이진화와 그림자 제거의 계보](06_binarize.md#이진화와-그림자-제거의-계보)

아래는 (1)의 뒷부분, 엣지 찾기가 "밝기 차"에서 "사람이 그린 정답으로 배우기"로 넘어간 이야기다.

## 1. 엣지 찾기가 학습으로 넘어가다

- **사람이 그린 정답으로 학습 (Pb 2004, gPb 2011, Structured Edges 2013)**: 여기서 질문이 바뀐다. "밝기 차가 큰 곳"이 아니라 "**사람이 테두리라고 그린 곳**"을 맞히려 한다. Martin 외는 사진마다 여러 사람이 경계를 그린 데이터(BSDS)를 만들고, 밝기·색·질감 차이를 함께 보는 분류기를 그 정답으로 학습했다(Pb). gPb는 사진 전체의 구조를 더했고, Structured Edges는 랜덤 포레스트로 같은 일을 훨씬 빠르게 했다.
- **딥러닝 (HED 2015 → RCF, BDCN, DexiNed, PiDiNet, EDTER)**: 사람이 특징(밝기·색·질감 차이)을 정해 주지 않고, 신경망이 사진 전체에서 특징을 스스로 배운다. HED가 그 출발점이고, 뒤 모델들은 여러 층의 정보를 더 잘 합치거나(RCF, BDCN), 가볍게 하거나(PiDiNet), 사진 전체를 한 번에 보는 트랜스포머를 쓴다(EDTER). PiDiNet은 Sobel 같은 "옆 픽셀과의 차" 계산을 신경망 필터 안에 다시 넣었다.

## 2. 원문에서 확인한 핵심 문장

원문 PDF를 내려받아 텍스트를 뽑고 아래 문장이 그대로 있는지 확인했다(띄어쓰기와 줄바꿈 하이픈만 정리). 쪽 번호는 학술지 쪽이 인쇄된 경우 그 쪽, 아니면 PDF 쪽이다. Marr–Hildreth와 Canny의 원문 문장은 [3](01_find_edges.md#3-가우시안-블러-77)·[4](01_find_edges.md#4-canny-50150-기울기--nms--히스테리시스)단계의 "이 방법은 어디서 왔나"에 있다.

**D. R. Martin, C. C. Fowlkes, J. Malik, "Learning to Detect Natural Image Boundaries Using Local Brightness, Color, and Texture Cues," IEEE TPAMI, vol. 26, no. 5, 2004** (확인한 사본: [Berkeley 저자 사본](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/papers/mfm-pami-boundary.pdf))

> "The Canny detector fires wildly inside textured regions where high-contrast edges are present, but no boundary exists." (PDF p.1)

> "it is unable to detect the boundary between textured regions when there is only a subtle change in average image brightness." (PDF p.1)

→ 학습 기반 엣지 연구가 시작된 이유가 이 두 문장이다. 앞 문장은 #14(매트 무늬가 테두리에 붙음), 뒤 문장은 #6·#13(밝기 차가 작은 테두리가 사라짐)과 같은 현상이다. 같은 논문은 사람끼리 서로 비교한 F 점수의 중앙값이 0.80이라고 적었다(PDF p.4, BSDS300).

**S. Xie, Z. Tu, "Holistically-Nested Edge Detection," ICCV 2015** ([arXiv:1504.06375](https://arxiv.org/abs/1504.06375))

> "while different subjects do have somewhat different preferences regarding where to place the edges and boundaries, there was nonetheless impressive consistency between subjects" (PDF p.1)

→ 사람마다 테두리를 조금씩 다르게 그리지만 꽤 일치한다. 그래서 "사람끼리의 일치도(약 0.80)"가 아래 표에서 기계가 넘어야 할 기준선 역할을 한다.

**Z. Su 외, "Pixel Difference Networks for Efficient Edge Detection," ICCV 2021** ([arXiv:2108.07009](https://arxiv.org/abs/2108.07009))

> "the previous wisdom from the traditional edge detectors, such as Canny, Sobel, and LBP are rarely investigated in the rapid-developing deep learning era." (PDF p.1, 초록)

→ 딥러닝 시대에도 Sobel의 "옆 픽셀과의 차"는 버려진 것이 아니라 신경망 안으로 들어갔다.

## 3. 숫자로 본 흐름: BSDS500 ODS 점수

**ODS가 무엇인가**: BSDS500은 동물·사람·풍경 같은 자연 사진 500장(시험용 200장)에 여러 사람이 경계를 손으로 그려 둔 데이터다. 검출기가 그은 선이 사람의 선과 얼마나 겹치는지를 정밀도(그은 선 중 맞은 비율)와 재현율(사람 선 중 찾은 비율)로 재고, 둘을 합친 F 점수(0\~1, 높을수록 좋음)를 낸다. **ODS**는 "시험 사진 전체에 같은 문턱값 하나를 쓸 때 나오는 가장 좋은 F 점수"다. 이 과제가 모든 사진에 Canny 50/150 하나를 쓰는 것과 같은 조건이다.

**값을 고른 방법**: 아래 숫자는 모두 해당 논문의 표나 본문에서 직접 확인했다(괄호 안이 출처, 쪽은 PDF 쪽). **같은 모델도 논문마다 값이 다르다.** 학습 데이터(BSDS만 / PASCAL VOC 사진 추가), 여러 크기로 돌려 합쳤는지(multi-scale), 반올림 자릿수, 모델의 판(학회판·학술지판)이 달라서다. 그래서 "자기 논문 값"과 "다른 논문이 옮겨 적은 값"을 함께 적었다.

| 방법 | 연도 | 종류 | BSDS500 ODS (자기 논문) | 다른 논문 표의 값 | 메모 |
|---|---|---|---|---|---|
| **Canny** (이 과제) | 1986 | 블러 + 미분 | (BSDS500 이전 논문) | 0.60 (Arbeláez 외 2011 표 1, p.12; Dollár & Zitnick 2013 표 1, p.6), .600 (HED 표 4, p.7; EDTER 표 3, p.7), 0.611 (RCF 그림 4 표, p.4; PiDiNet 표 5, p.7) | 사람의 약 3/4 수준 |
| Pb (Martin 외) | 2004 | 사람 정답으로 학습 | (자기 논문은 BSDS300으로 평가) | 0.672 (RCF 그림 4 표, p.4; PiDiNet 표 5, p.7) | |
| gPb (Arbeláez 외) | 2011 | 사람 정답으로 학습 | 0.71, 분할까지 한 gPb-owt-ucm 0.73 (표 1, p.12) | gPb-owt-ucm .726 (HED 표 4; EDTER 표 3) | BSDS500을 처음 낸 논문 |
| Structured Edges (Dollár & Zitnick) | 2013 | 랜덤 포레스트 | SE-MS 0.74 (ICCV 2013 표 1, p.6) | SE-Var .746 (HED 표 4), SE .743 (RCF; PiDiNet 표 5), SE .746 (EDTER 표 3, 학술지판) | |
| HED (Xie & Tu) | 2015 | 딥러닝 | .782 (표 4, p.7) | .788 (RCF, BDCN 표 3, PiDiNet 표 5, EDTER 표 3) | 왜 .788로 옮겨 적었는지는 확인 못 함 |
| RCF (Liu 외) | 2017 | 딥러닝 | 0.806, 여러 크기 0.811 (학술지판 그림 4 표, p.4. VOC 추가 학습) | BSDS만 .798 (BDCN 표 3, p.6) | |
| BDCN (He 외) | 2019 | 딥러닝 | BSDS만 .806, VOC 추가 .820, 여러 크기 .828 (표 3, p.6) | .820 (PiDiNet 표 5), .828 (EDTER 표 3) | |
| DexiNed (Soria 외) | 2020 | 딥러닝 | .729 (표 2, p.6) | .729 (EDTER 표 3) | **BSDS로 학습하지 않음**(자체 데이터 BIPED로만 학습). 그래서 다른 행과 바로 비교하면 안 된다 |
| PiDiNet (Su 외) | 2021 | 딥러닝 (가벼움) | .807 (표 5, p.7. VOC 추가), BSDS만 0.789 (본문 p.7) | .807 (EDTER 표 3) | |
| EDTER (Pu 외) | 2022 | 트랜스포머 | 0.824, VOC 추가 0.832, 여러 크기 0.840, 둘 다 0.848 (표 3, p.7) | | |
| **사람** (Human) | | 사람끼리 비교 | | 0.80 (Arbeláez 외 표 1; HED 표 4; Dollár & Zitnick 표 1), .803 (RCF 본문 p.3; BDCN 표 3; PiDiNet 표 5) | EDTER 표 3에는 사람 행이 없다 |

**표에서 읽을 것**

- Canny(0.60)에서 사람이 그린 정답으로 학습한 방법(0.67\~0.74)까지 약 25년, 딥러닝으로 사람 수준(약 0.80)에 닿기까지 다시 약 5년이 걸렸다. BDCN은 BSDS 데이터만으로 학습해 .806을 내며 사람 점수(.803)를 넘었다고 적었다(BDCN p.2).
- 그러나 **이 표는 자연 사진에서 "사람이 그린 경계"를 얼마나 따라 그리는지**이다. 문서 사진에서 종이 테두리를 찾는 이 과제의 성공률(20장 중 7장)과 같은 잣대가 아니므로 숫자를 바로 비교할 수 없다. DexiNed처럼 다른 데이터로 학습한 모델은 BSDS 점수가 낮게 나오는 것도 같은 이유다.

## 4. 이 과제의 실패와 학습 기반 엣지 연구의 연결

이 과제가 깨진 곳은 모두 **"엣지 = 밝기 차가 문턱값보다 큰 곳"**이라는 1986년식 정의의 경계에 있다.

| 이 과제에서 잰 것 | 고전 방법이 가정한 것 | 학습 기반 엣지 연구가 바꾼 것 |
|---|---|---|
| 그림자 #6: 위 변 근처 최대 기울기의 중앙값이 **48**로 low(**50**)보다 작아 61%가 후보조차 아니고, 오른쪽 변은 약한 엣지가 강한 엣지와 이어지지 않아 전부 버려져 테두리가 닫히지 않았다([Canny 단계 설명](01_find_edges.md#4-canny-50150-기울기--nms--히스테리시스)) | 테두리는 밝기 차가 크다. 문턱값 두 개(50/150)가 모든 사진에 맞는다 | 문턱값을 사람이 정하지 않고, 사람이 테두리라고 그린 곳을 맞히도록 학습한다(Pb 이후). 밝기 차가 작아도 색·질감·주변 모양이 경계를 말해 주면 잡는다 |
| 그림자 경계도 밝기 차라서 종이 테두리와 구분이 안 됨(그림자 행 0/5) | 밝기 변화 = 물체 경계 | Marr–Hildreth도 밝기 변화에 조명 경계가 섞인다고 적었다. "물체 경계"와 "밝기 변화"를 구분하는 일이 학습 기반 연구의 출발점이다(Martin 외는 이를 boundary와 edge로 나눴다) |
| 밝기 차가 작은 테두리: 명함 #13(파란 모서리와 어두운 책상), #4를 0.5배 어둡게 하면 기울기 73 → 37 | 종이와 배경의 밝기 차가 충분하다 | Martin 외가 Canny의 약점으로 짚은 "평균 밝기 차가 작은 경계"를 질감·색 특징과 학습으로 메우려 했다 |
| low를 낮추면 #14처럼 매트 무늬가 테두리에 붙음 | 블러 한 번이면 무늬 잡음이 사라진다 | Martin 외가 지적한 "질감 안에서 마구 반응"하는 문제. 딥러닝은 여러 크기의 특징을 합쳐 무늬와 경계를 구분한다(HED 이후) |

다만 BSDS로 학습한 엣지 검출기는 "자연 사진의 물체 경계"를 배운 것이라 **문서 테두리만** 골라 주지는 않는다(책상 모서리, 글자 줄도 경계다). 그래서 문서 스캐너 연구는 엣지 검출기를 그대로 바꿔 끼우기보다 "문서 영역" 자체를 학습하는 쪽으로 갔다. 그 흐름은 [문서 위치 찾기의 계보](04_find_corners.md#문서-위치-찾기의-계보-규칙에서-학습으로)에, 이 프로젝트의 숫자와 대표 모델을 한 표로 모은 정리는 [왜 학습 기반이 필요한가](07_why_learning.md)에 있다.

**원문을 확인하지 못한 것**: Roberts(1963), Sobel(1968), Prewitt(1970), Deriche(1987), Perona–Malik(1990), Hough(1962 특허), Duda & Hart(1972), LSD(2010), Niblack(1986), Sauvola & Pietikäinen(2000)은 이번에 원문을 읽지 않았다. 그림에는 널리 알려진 발표 연도와 핵심 아이디어만 적었고 인용하지 않았다. Suzuki & Abe, Douglas–Peucker, Sklansky는 [6](04_find_corners.md#6-윤곽선-찾기-findcontours)·[7](04_find_corners.md#7-꼭짓점-근사-approxpolydp-둘레의-2)·[8](04_find_corners.md#8-사각형-고르기-규칙-r4r8)단계의 "이 방법은 어디서 왔나"에 적은 대로 무료 원문을 찾지 못했다.

---

[← 이전: 2차 미분으로 테두리 찾기](02_edge_second_derivative.md) · [README](../README.md) · [다음: B. 네 귀퉁이 고르기 →](04_find_corners.md)
