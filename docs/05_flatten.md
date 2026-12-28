# C. 펴기

네 귀퉁이로 사다리꼴 종이를 직사각형으로 펴는 계산(투시 변환)과 결과 크기를 정하는 법, 그리고 구겨진 종이까지 펴려는 연구의 흐름을 알 수 있다.

[← 이전: B. 네 귀퉁이 고르기](04_find_corners.md) · [README](../README.md) · [다음: D. 깨끗하게 →](06_binarize.md)

## 목차

- [10. 투시 변환 (getPerspectiveTransform + warpPerspective)](#10-투시-변환-getperspectivetransform--warpperspective)
  - [숫자로 따라가기: 투시 변환](#숫자로-따라가기-투시-변환)
- [11. 출력 크기 (종횡비)](#11-출력-크기-종횡비)
  - [숫자로 따라가기: 결과 크기를 정하는 세 방법](#숫자로-따라가기-결과-크기를-정하는-세-방법)
- [문서 펴기의 계보: 행렬 하나에서 학습한 펴기 지도로](#문서-펴기의-계보-행렬-하나에서-학습한-펴기-지도로)

**쉬운 말로**: 비스듬히 찍혀 사다리꼴로 보이는 종이를, 네 귀퉁이를 잡고 잡아당겨 반듯한 직사각형으로 편다(10). 이 계산을 **투시 변환**이라 한다. 펼 직사각형의 가로·세로 길이는 사진 속 변 길이로 정한다(11).

## 10. 투시 변환 (getPerspectiveTransform + warpPerspective)

- **목적**: 비스듬히 찍혀 사다리꼴로 보이는 종이를 정면에서 본 직사각형으로 편다.
- **원리**: 3×3 행렬(호모그래피)의 마지막 칸을 1로 두면 **미지수가 8개**다. 점 한 쌍(원본 (x, y) → 결과 (x', y'))이 식 2개를 주므로 **점 4쌍 = 식 8개**로 행렬이 하나로 정해진다. 행렬을 곱한 뒤 세 번째 값 w'로 나누는데, w'가 위치마다 달라서 카메라에 가까워 크게 찍힌 쪽을 더 많이 줄인다. #7에서는 원본 점 (600, 100)의 w'가 1.04, (600, 1000)은 1.4다(계산: [숫자로 따라가기: 투시 변환](#숫자로-따라가기-투시-변환), 행렬: 아래 "OpenCV 함수가 하는 일").
- **왜 이 방법인가**: 회전·확대·기울임만 하는 **아핀 변환**은 미지수가 6개(점 3쌍)이고, 마지막 행이 (0, 0, 1)이라 w'가 늘 1이다. 그래서 **평행한 선은 평행한 채로** 보낸다. 비스듬히 찍은 종이는 원래 평행한 위·아래 변이 사진에서 길이가 다른 사다리꼴이므로, 평행선을 유지하는 변환으로는 직사각형이 될 수 없다. 원근(먼 쪽이 작게 보임)을 되돌리려면 위치에 따라 축소 비율이 바뀌는 투시 변환이 필요하다(아래 "이 방법은 어디서 왔나", Hartley & Zisserman: 평면과 사진 사이는 투시 변환 하나로 연결된다).
- **실제 효과**: 정답 꼭짓점을 같은 결과 직사각형에 맞출 때, 투시 변환은 네 점을 오차 0으로 보낸다. 아핀으로 네 점을 가장 잘 맞춰도(최소제곱) 정면 사진 #4(위 변 960px, 아래 변 958px)는 최대 2.1px 어긋나는 데 그치지만, 강한 원근인 #7(위 변 475px, 아래 변 643px)은 59.3px, #14는 167.0px 어긋난다. 성공 기준(사진 대각선의 2%, 1448×1086이면 36px)보다 크다([logs/exp_theory.log](../logs/exp_theory.log)).
- **깨지는 조건**: 종이가 평면이 아니면 행렬 하나로 펼 수 없다(구겨진 #1, #3). 꼭짓점 하나가 틀리면 행렬 전체가 틀려 결과 전체가 비틀린다(#13은 꼭짓점 하나가 85px 어긋남). 꼭짓점이 화면 밖인 사진(7장)은 맞는 점 4쌍을 얻기 어렵다(모서리가 18px만 벗어난 #2만 일부 설정에서 성공).

**OpenCV 함수가 하는 일**: `getPerspectiveTransform(src 4점, dst 4점)`이 3×3 행렬 M(호모그래피)을 계산하고, `warpPerspective`가 결과 사진의 각 픽셀 (u, v)마다 M의 역변환으로 원본 위치를 구해 그 색을 가져온다(보간). 행렬 곱 `[x' y' w']ᵀ = M [x y 1]ᵀ` 뒤에 w'로 나누는 것이 "먼 쪽이 작게 보이는" 원근을 되돌린다. #7에서 M의 마지막 행은 `[0, 0.0004, 1]`로, y가 클수록(사진 아래, 카메라에 가까운 쪽) w'가 커져 축소 비율이 달라진다. 결과의 반듯한 8×8 격자를 원본으로 되돌려 그리면 먼 쪽 칸이 좁아진다. 점 하나를 직접 계산해 보는 숫자 예시는 [숫자로 따라가기: 투시 변환](#숫자로-따라가기-투시-변환)에 있다.

![꼭짓점 정렬과 투시 변환](../figures/architecture_order_warp.png)

**단계 안에서 일어나는 일** ([logs/exp_mechanics.log](../logs/exp_mechanics.log)): `warpPerspective`는 결과 654×953의 픽셀 (u, v)마다 M의 역행렬을 곱하고 세 번째 값 w로 나눠 "원본의 어디서 색을 가져올지"를 거꾸로 구한다. 결과에서 같은 가로 간격 393px가 원본에서는 위쪽 297.4px, 아래쪽 371.9px로 달라지는데, w가 위치마다 0.73\~0.96으로 달라서다(아래쪽이 카메라에 가까워 크게 찍혔다). 원본 위치는 보통 칸 사이(예: x=757.51, y=395.43)라서 둘레 4칸 255, 129, 99, 12를 거리에 따라 0.277, 0.293, 0.209, 0.221로 섞어 131.7을 만들고(쌍선형 보간), 실제 결과 픽셀은 132였다(OpenCV는 가중치를 1/32 단위로 반올림해 계산).

![투시 변환의 역사상과 쌍선형 보간](../figures/mech_warp_inverse.png)

**이 방법은 어디서 왔나** (원 논문에서: Hartley & Zisserman 2004, 1장)

**R. Hartley, A. Zisserman, 2004** (서지와 확인한 부분은 [7. 꼭짓점 근사](04_find_corners.md#7-꼭짓점-근사-approxpolydp-둘레의-2)의 "이 방법은 어디서 왔나")

> "Given a coordinate triple (kx, ky, k), we can get the original coordinates back by dividing by k to get (x, y)." (p.2, 1.1절)

> "If the space points are coplanar then there is a projective transformation between the world and image planes" (p.8, 그림 1.1 설명)

→ 앞 문장이 `[x' y' w']ᵀ = M [x y 1]ᵀ` 뒤에 w'로 나누는 이유(동차 좌표)이고, 뒤 문장이 평면인 종이 한 장을 3×3 행렬 하나로 펼 수 있는 이유다. 구겨진 종이(#1)는 평면이 아니라서 행렬 하나로 반듯하게 펴지지 않는다. 점 대응으로 행렬을 구하는 방법(DLT, 4장)은 공개된 장이 아니라 원문을 확인하지 못했다. `getPerspectiveTransform`은 점이 정확히 4쌍이므로 미지수 8개짜리 연립방정식을 그대로 푼다([숫자로 따라가기: 투시 변환](#숫자로-따라가기-투시-변환)).

### 숫자로 따라가기: 투시 변환

코드: [`src/geometry.py`](../src/geometry.py) `warp()`

**동차 좌표를 숫자로 먼저**: 점 (x, y)에 1을 붙여 (x, y, 1)로 쓴다. 그리고 세 숫자를 모두 같은 수배 한 것은 같은 점으로 친다. (3, 2, 1), (6, 4, 2), (30, 20, 10)은 모두 점 (3, 2)다. 되돌릴 때는 **마지막 숫자로 나눈다**: (6, 4, 2) → (6÷2, 4÷2) = (3, 2). 이렇게 하면 "나누기"가 들어간 원근 변환도 행렬 곱 한 번으로 쓸 수 있다.

**#7의 실제 행렬로 계산**([logs/exp_architecture.log](../logs/exp_architecture.log), 소수 넷째 자리까지 반올림한 값):

```
M = [ 1.3093  -0.3011  -412.8896 ]
    [ 0.2976   1.4119  -304.0511 ]
    [ 0        0.0004     1      ]
```

원본의 점 (600, 500)을 넣으면 x' = 1.3093 × 600 − 0.3011 × 500 − 412.89 = 222.14, y' = 0.2976 × 600 + 1.4119 × 500 − 304.05 = 580.46, w' = 0.0004 × 500 + 1 = **1.2**. 결과 위치 = (222.14 ÷ 1.2, 580.46 ÷ 1.2) ≈ (185.1, 483.7).

| 원본 점 | w' | 결과 위치 |
|---|---|---|
| (600, 100) 사진 위쪽 = 카메라에서 먼 쪽 | 1.04 | (329.4, 15.1) |
| (600, 500) | 1.2 | (185.1, 483.7) |
| (600, 1000) 사진 아래쪽 = 가까운 쪽 | 1.4 | (51.1, 918.9) |

w'는 y만 보고 정해지므로 아래쪽 점일수록 더 큰 수로 나눠 더 많이 줄인다. 가까워서 크게 찍힌 쪽을 줄여 먼 쪽과 크기를 맞추는 것이 "펴기"다. 마지막 행이 (0, 0, 1)이면 w'가 늘 1이라 나누기가 없고, 그때는 회전·확대·이동(아핀)뿐이다.

비스듬히 찍은 평면은 **호모그래피** H(3×3 행렬)로 정면 사진과 연결된다.

```
[x']   [h11 h12 h13] [x]
[y'] = [h21 h22 h23] [y]      결과 좌표 = (x'/w', y'/w')
[w']   [h31 h32  1 ] [1]
```

- 미지수가 8개라서 점 4쌍(각 쌍이 식 2개)으로 정해진다. `getPerspectiveTransform(src 4점, dst 4점)`이 이 연립방정식을 풀어 H를 준다.
- 마지막 행 (h31, h32)이 0이 아니면 w'가 위치에 따라 바뀐다. **w'로 나누는 것이 원근(먼 것이 작게 보임)을 만들고 되돌린다.** #7은 h32 = 0.0004라서 아래쪽(카메라에 가까워 크게 찍힌 쪽)일수록 w'가 커져 더 많이 줄인다. 그래서 먼 쪽(위)과 가까운 쪽(아래)이 같은 크기로 펴진다.
- `warpPerspective`는 결과 사진의 픽셀 (u, v)마다 H⁻¹로 원본 위치를 구해 주변 픽셀을 보간해 색을 가져온다(역방향 사상. 정방향으로 하면 결과에 구멍이 생긴다).
- 회전·확대·이동(아핀)은 마지막 행이 (0, 0, 1)인 특수한 경우다.

**그림으로 보기**: 결과 픽셀이 원본 어디서 색을 가져오는지(역방향 계산)와 쌍선형 보간 2×2 예시는 [figures/mech_warp_inverse.png](../figures/mech_warp_inverse.png).

## 11. 출력 크기 (종횡비)

- **목적**: 펼 직사각형의 가로·세로를 정해 결과가 찌그러지지 않게 한다. 종횡비는 가로와 세로 길이의 비율이다.
- **원리**: 너비 = max(위 변, 아래 변), 높이 = max(왼 변, 오른 변). 비스듬히 찍으면 먼 변이 짧아 보이므로 가까운(긴) 변이 실제 크기에 더 가깝다. #7은 위 변 475px, 아래 변 643px이라 너비 643이 된다.
- **왜 이 방법인가**: 늘 A4 세로(1000×1414) 같은 고정 크기로 펴면 A4가 아닌 문서가 찌그러진다. 사진 네 꼭짓점만으로 카메라 초점 거리까지 풀어 정확한 비율을 구하는 투영 기하 방법(Zhang & He 2007, `src/aspect.py`)도 구현했지만, 실제 사진에서는 꼭짓점 오차와 카메라 가정에 민감해 앱 기본값은 가정이 적은 변 길이 방법으로 두었다.
- **실제 효과**: 고정 크기는 가로 문서 #10에서 50.0%, 명함 #13에서 27.3% 비율이 틀렸다. 변 길이 방법은 정면에 가까운 #4·#10·#18에서 0.8\~5.2%였다([logs/exp_bonus_aspect.log](../logs/exp_bonus_aspect.log)).
- **깨지는 조건**: 강하게 기울어질수록 "긴 변 = 실제 크기"가 틀린다. 가상 카메라로 A4를 (55, 20, 0)도 돌려 찍으면 변 길이 방법의 비율 오차가 61.7%까지 커진다(같은 로그). 실제 사진에서는 명함 #13이 14.6%로 가장 많이 틀렸다.

**이 방법은 어디서 왔나** (원 논문에서: Zhang & He 2007)

**Z. Zhang, L.-W. He, "Whiteboard scanning and image enhancement," Digital Signal Processing, vol. 17, pp. 414–432, 2007.** (확인한 사본: [Microsoft Research 저자 사본](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/11/Digital-Signal-Processing.pdf))

> "Whiteboard Photo uses either the original image size or the aspect ratio of the bounding box for the final image, therefore aspect ratio of the final image does not correspond to the actual aspect ratio of the whiteboard." (p.415)

→ 보너스 2의 문제 그 자체. 고정 크기로 펴면 가로 문서(#10)가 50% 찌그러졌다.

> "If a whiteboard does not have strong edges, a GUI (graphical user interface) is provided for the user to manually specify the quadrangle." (p.415)

→ 실제 제품도 엣지 규칙이 실패하는 경우를 사람 손에 맡겼다. 이 프로젝트의 그림자·저대비 실패와 같은 한계다.

> "it is very reasonable to assume that the pixels are square (i.e., s = 1) and the principal point is at the image center (i.e., known u0 and v0)." (p.422)

> "In summary, the degenerate case for estimating the focal length when k2 = 1 is when the projection of the rectangle onto the image plane is a rectangle." (p.423)

→ `src/aspect.py`가 쓰는 가정과 특이 경우. 식 (11), (12), (14), (16), (20), (21)과 코드를 대조했다.

이 구현과 논문의 식·결과를 나란히 놓은 표는 [실제 프레임워크와 비교](08_reference.md#실제-프레임워크와-비교)의 2번에 있다.

**C의 코드**: [`src/geometry.py`](../src/geometry.py) 변 길이로 결과 크기 결정(`output_size()`) → `getPerspectiveTransform` + `warpPerspective`(`warp()`).

### 숫자로 따라가기: 결과 크기를 정하는 세 방법

코드: [`src/geometry.py`](../src/geometry.py) `output_size()`, [`src/aspect.py`](../src/aspect.py) (보너스 2)

투시 변환의 목적지 크기(dst 4점)를 정해야 한다.

| 방법 | 계산 | 결과 |
|---|---|---|
| 고정 크기 | 늘 A4 세로 1000×1414 | 가로 문서 #10이 50%, 명함 #13이 27% 찌그러짐 |
| 변 길이 (앱 기본) | 너비 = max(위 변, 아래 변), 높이 = max(왼 변, 오른 변) | 정면에 가까우면 1\~5%. 비스듬할수록 먼 변이 짧아 비율이 틀어짐 |
| 투영 기하 (Zhang & He 2007) | "실제로는 직사각형"이라는 조건으로 카메라 초점 거리 f를 먼저 구하고 비율 계산 | 가상 카메라에서는 오차 0%. 실제 명함 #13에서는 꼭짓점 오차·가정 문제로 개선 없음 |

## 문서 펴기의 계보: 행렬 하나에서 학습한 펴기 지도로

**행렬 하나 → 픽셀마다의 지도 → 3D 모양 → 실제 사진 → 경계 없는 문서.** 여기서도 모델을 돌려 보지는 않았고, 인용을 확인한 방법과 쪽 번호 기준은 [문서 위치 찾기의 계보](04_find_corners.md#문서-위치-찾기의-계보-규칙에서-학습으로)와 같다.

이 프로젝트의 C단계는 3×3 행렬 하나로 편다. 종이가 평면이면 이것으로 충분하지만([Hartley & Zisserman 인용](#10-투시-변환-getperspectivetransform--warpperspective)), 구겨진 #1·#3에서는 안 된다. 아래 논문들은 "행렬 하나" 대신 **사진의 픽셀마다 "펴진 결과의 어느 자리로 보낼지"를 적은 지도**(변위 지도, warping flow)를 신경망이 그리게 한다.

이 분야의 숫자 두 가지를 먼저 설명한다. 둘 다 DocUNet이 만든 **DocUNet 벤치마크**(실제 문서 65장 × 2가지로 구김 = 130장, 정답은 평판 스캐너 스캔본)에서 잰다.

- **MS-SSIM** (0\~1, 클수록 좋음): 편 결과와 스캔본이 여러 크기로 봤을 때 얼마나 닮았나.
- **LD**, Local Distortion (픽셀, 작을수록 좋음): 편 결과의 점들이 스캔본의 제자리에서 평균 몇 픽셀 어긋났나.

**① 2018, 첫 학습 기반 펴기: DocUNet** (원문 확인. K. Ma 외, "DocUNet: Document Image Unwarping via A Stacked U-Net," CVPR 2018)

> "we develop the first learning-based method to achieve this goal." (p.1, 초록)

> "Because large-scale real-world data with ground truth deformation is difficult to obtain, we create a synthetic dataset with approximately 100 thousand images" (p.1, 초록)

→ 그전에는 스테레오 카메라·구조광 같은 장비를 쓰거나, 글자 줄을 따라가는 손으로 만든 규칙을 썼다. DocUNet은 평평한 문서 사진을 컴퓨터로 2D로 구겨 **약 10만 장**을 만들고, U-Net 두 개를 쌓아 픽셀별 지도를 배우게 했다. 글자 줄 규칙 방법(Tian & Narasimhan)이 MS-SSIM **0.13**, LD **33.69**, 212초였던 것을 **0.41, 14.08, 4초**로 바꿨다(Table 1). 규칙 방법은 글자 줄이 없는 그림·표 영역에서 무너졌다고 원문이 설명한다.

**② 2019, 종이의 3D 모양을 먼저 맞히다: DewarpNet + Doc3D 데이터** (원문 확인. S. Das 외, "DewarpNet: Single-Image Document Unwarping With Stacked 3D and 2D Regression Networks," ICCV 2019)

> "the 3D geometry of the document not only determines the warping of its texture but also causes the illumination effects." (p.1, 초록)

→ 종이가 어떻게 휘었는지(3D 모양)가 글자의 찌그러짐과 **그늘** 둘 다를 만든다. 그래서 3D 좌표를 먼저 예측하고 그다음 펴기 지도를, 마지막에 그늘 제거를 한다. 실제로 구긴 종이의 3D 모양을 깊이 카메라로 잰 뒤 문서 그림을 입혀 렌더링한 **Doc3D 약 100,000장**을 만들었다(어디까지나 합성 사진이다). DocUNet 벤치마크에서 MS-SSIM **0.41 → 0.4735**, LD **14.08 → 8.95**, 글자 인식 오류율(CER) **0.6178(원본) → 0.2692**(Table 2·3).

**③ 2019, 작은 조각으로 나눠 펴고 조명도 고치다: DocProj** (원문 확인. X. Li 외, "Document Rectification and Illumination Correction using a Patch-based CNN," SIGGRAPH Asia 2019, arXiv:1909.09470)

> "our approach seeks to first learn the distortion flow on input image patches rather than the entire image." (p.1)

→ 사진 전체의 복잡한 구김보다 **작은 조각의 구김이 단순하다**는 생각. 조각별로 지도를 구해 이어 붙이고, 두 번째 신경망으로 고르지 않은 조명을 고친다.

**④ 2021, 트랜스포머로 사진 전체를 한 번에 보다: DocTr** (원문 확인. H. Feng 외, "DocTr: Document Image Transformer for Geometric Unwarping and Illumination Correction," ACM MM 2021, arXiv:2110.12942)

> "DocTr consists of a geometric unwarping transformer and an illumination correction transformer." (p.1, 초록)

→ 트랜스포머(사진의 먼 곳끼리도 서로 참고하는 구조)로 펴기와 조명 보정을 두 단계로 한다. DocUNet 벤치마크에서 펴기만 LD **8.38**, 조명까지 MS-SSIM **0.4970**, CER **0.20**(Table 1). 같은 표의 DewarpNet(+조명)은 CER 0.35다.

**⑤ 2021, 찾기와 펴기를 한 모델에: DocScanner** (원문 확인. H. Feng 외, "DocScanner: Robust Document Image Rectification with Progressive Learning," arXiv:2110.14968. 실린 학술지·학회는 확인 못 함)

> "DocScanner maintains a single estimate of the rectified image, which is progressively corrected with a recurrent architecture." (p.1, 초록)

→ 먼저 **문서 위치 모듈**이 배경을 지우는 마스크를 만들고(2-a의 일), 그다음 펴기 지도를 여러 번 조금씩 고친다. 이 프로젝트처럼 "찾기 → 펴기"를 잇되, 두 단계 모두 학습한다.

**⑥ 2022, 3D 모양 + 글자 줄: DocGeoNet** (원문 확인. H. Feng 외, "Geometric Representation Learning for Document Image Rectification," ECCV 2022, arXiv:2210.08161)

→ 3D 모양(전체 휨)과 **글자 줄**(펴면 곧아야 하는 선, 부분 휨)을 함께 배운다. 배경이 복잡하고 조명이 다양한 실제 사진 300장 벤치마크 **DIR300**을 새로 냈다. DIR300에서 DocTr MS-SSIM 0.6160 / LD 7.21 → DocGeoNet **0.6380 / 6.40**(Table 2).

> "when increasing the camera distance, the background area becomes larger and the performance drops." (arXiv 판 보충 자료, PDF p.24)

→ 펴기 모델들은 **문서가 사진을 거의 채운 경우**로 학습했다. 멀리서 찍어 배경이 넓으면 나빠진다. 그래서 2-a의 위치 찾기가 여전히 필요하다.

**⑦ 2022, 합성 데이터의 벽을 실제 사진으로: PaperEdge** (원문 확인. K. Ma 외, "Learning From Documents in the Wild to Improve Document Unwarping," SIGGRAPH 2022)

> "The state-of-the-art approach relies on purely synthetic data to train deep networks for unwarping." (p.1, 초록)

→ 합성 사진으로만 배운 모델은 실제 사진에서 약하다. 실제 문서 사진 **5,000장**(DIW)을 모으고, 정답 펴기 지도 대신 쉽게 표시할 수 있는 **종이 테두리만** 표시했다. 1단계(Enet)는 테두리로 큰 모양을 펴고, 2단계(Tnet)는 글자 무늬로 세부를 편다. 이 프로젝트에서 사람이 꼭짓점 20장을 찍은 것과 비슷한 "싼 정답"으로 배우는 방식이다. 또 기존 숫자의 약점도 지적했다.

> "MS-SSIM is very sensitive to perceptually negligible perturbations" (p.2)

→ 논문 그림(Fig. 6)의 예에서, 눈으로는 차이가 없는 결과를 10픽셀 위로 옮기기만 했는데 MS-SSIM이 0.67과 0.49로 크게 갈렸다. 그래서 새 지표 AD(Aligned Distortion)를 냈다.

**⑧ 2023, 경계가 잘리거나 아예 없는 문서: DocTr++** (원문 확인. H. Feng 외, "Deep Unrestricted Document Image Rectification," IEEE TMM 2023, arXiv:2304.08796)

> "existing advanced algorithms are limited to processing restricted document images, i.e., the input images must incorporate a complete document." (p.1, 초록)

→ 이 프로젝트의 **화면 밖 모서리 7장**과 가장 직접 연결되는 논문이다. 사진을 (가) 경계가 다 보임, (나) 경계 일부만 보임, (다) 경계가 하나도 안 보임(글자 영역만 찍음)으로 나누고, Doc3D 10만 장을 이 세 경우가 되도록 무작위로 잘라 학습했다. 세 경우를 섞은 새 실제 사진 벤치마크 **UDIR**에서 DocTr의 MS-SSIM 0.38 / LD 18.80을 **0.45 / 12.47**로, 글자 오류율을 **39.86% → 22.88%**로 낮췄다(Table II, PDF p.11). 꼭짓점을 찾지 않고 **보이는 글자 줄과 모양에서 휨을 바로 푼다**는 점이 규칙(꼭짓점 4개가 있어야 행렬을 만든다)과 근본적으로 다르다.

**⑨ 2023, 격자 하나로 가볍게: UVDoc** (원문 확인. F. Verhoeven 외, "UVDoc: Neural Grid-based Document Unwarping," SIGGRAPH Asia 2023, arXiv:2302.02887)

> "implicitly encoding the coupling between the shape of a 3D piece of paper and its 2D image." (p.1, 초록)

→ 픽셀마다가 아니라 **성긴 격자**의 3D 위치와 2D 펴기 위치를 함께 예측한다. 합성이지만 실제 종이를 구겨 3D를 잰 더 사실적인 UVDoc 데이터를 냈다. 학습할 값이 **8M**(백만 개)로, DewarpNet의 86.9M보다 10배 이상 작다. 아래 표는 이 논문이 **같은 조건으로 다시 잰** DocUNet 벤치마크 결과다(Table 2, 64번 문서 2장 제외).

| 모델 | MS-SSIM ↑ | LD ↓ | CER ↓ | 학습할 값 |
|---|---|---|---|---|
| DewarpNet (2019) | 0.472 | 8.38 | 0.217 | 86.9M |
| DocTr (2021) | 0.509 | 7.78 | 0.181 | 26.9M |
| PaperEdge (2022) | 0.472 | 7.98 | 0.193 | 36.6M |
| DocGeoNet (2022) | 0.504 | 7.70 | 0.190 | 24.8M |
| UVDoc (2023) | **0.544** | **6.83** | 0.172 | **8M** |

같은 DewarpNet이 자기 논문에서는 0.4692 / 8.98, 여기서는 0.472 / 8.38이다. **같은 모델도 재는 방식(MATLAB 버전, 제외한 사진)에 따라 숫자가 바뀐다.** 논문끼리 숫자를 비교할 때는 한 논문 안의 표끼리만 보는 것이 안전하다.

**⑩ 2024, 한 모델로 다섯 가지 복원: DocRes** (원문 확인. J. Zhang 외, "DocRes: A Generalist Model Toward Unifying Document Image Restoration Tasks," CVPR 2024, arXiv:2405.04408)

> "a generalist model that unifies five document image restoration tasks including dewarping, deshadowing, appearance enhancement, deblurring, and binarization." (p.1, 초록)

→ 이 프로젝트의 C단계(펴기)와 D단계(이진화)를 **한 모델**이 한다. 어떤 일을 할지는 입력 사진에서 뽑은 보조 정보(프롬프트)로 정한다.

---

[← 이전: B. 네 귀퉁이 고르기](04_find_corners.md) · [README](../README.md) · [다음: D. 깨끗하게 →](06_binarize.md)
