# DinoAR

NCDinosAR는 체스보드를 활용한 카메라 캘리브레이션을 기반으로, 실시간으로 카메라의 자세를 추정하고 체스보드 위에 NC 다이노스 로고를 AR로 표시합니다.

## Demo

### [Video](ar_results/nc_dinos_ar.mp4)

### Image

<table>
  <tr>
    <td><img src="ar_results/ar_screenshot_01.png" width="380"/></td>
    <td><img src="ar_results/ar_screenshot_02.png" width="380"/></td>
  </tr>
  <tr>
    <td><img src="ar_results/ar_screenshot_03.png" width="380"/></td>
    <td><img src="ar_results/ar_screenshot_04.png" width="380"/></td>
  </tr>
</table>

## 주요 기능

* **카메라 캘리브레이션**: 체스보드 영상으로 카메라 내부 파라미터(K, dist)를 추출합니다.
* **왜곡 보정**: 캘리브레이션 결과를 이용해 영상의 렌즈 왜곡을 보정합니다.
* **카메라 자세 추정**: `solvePnP`로 매 프레임마다 카메라의 위치와 방향을 추정합니다.
* **AR 로고 오버레이**: NC 다이노스 로고를 호모그래피로 체스보드 평면에 실시간 합성합니다.
* **3D 좌표축 표시**: 체스보드 원점에 X/Y/Z 축을 시각화합니다.

## 설치 및 실행

1. 필수 라이브러리를 설치합니다.

```
pip install opencv-python numpy
```

2. 카메라 캘리브레이션을 수행합니다.

```
python camera_calibration.py --video ChessBoard.mp4 --pattern-cols 9 --pattern-rows 6
```

3. AR을 실행합니다.

```
python Pose_estimation.py
```

## 파일 구성

```
.
├── camera_calibration.py     # 체스보드 영상으로 카메라 캘리브레이션
├── distortion_correction.py  # 왜곡 보정
├── Pose_estimation.py        # 카메라 자세 추정 + AR 오버레이
├── NC.png                    # AR에 사용할 로고 이미지
└── ar_results/
    ├── nc_dinos_ar.mp4
    └── ar_screenshot_01~04.png
```