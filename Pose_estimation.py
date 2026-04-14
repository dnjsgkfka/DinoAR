import cv2
import numpy as np
import os

# ===== 설정 =====
BOARD_SIZE  = (10, 7)   # 체스보드 내부 코너 수 (가로 x 세로)
SQUARE_SIZE = 1.0      # 한 칸 크기 (단위 임의)

# ─────────────────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
def overlay_logo(frame, rvec, tvec, K, dist, logo):
    """체스보드 평면에 로고를 호모그래피로 투영·합성."""
    h_frame, w_frame = frame.shape[:2]
    h_logo,  w_logo  = logo.shape[:2]

    # 체스보드 4 꼭짓점 (3D 좌표)
    bw = (BOARD_SIZE[0] - 1) * SQUARE_SIZE
    bh = (BOARD_SIZE[1] - 1) * SQUARE_SIZE
    board_3d = np.array([
        [0,  0,  0],
        [bw, 0,  0],
        [bw, bh, 0],
        [0,  bh, 0],
    ], dtype=np.float32)

    # 3D → 이미지 평면 투영
    img_pts, _ = cv2.projectPoints(board_3d, rvec, tvec, K, dist)
    img_pts = img_pts.reshape(-1, 2).astype(np.float32)

    # 로고 모서리 (소스)
    logo_pts = np.array([
        [0,      0],
        [w_logo, 0],
        [w_logo, h_logo],
        [0,      h_logo],
    ], dtype=np.float32)

    H, _ = cv2.findHomography(logo_pts, img_pts)
    if H is None:
        return frame

    # 로고 와핑
    warped_bgr   = cv2.warpPerspective(logo[:, :, :3], H, (w_frame, h_frame))
    warped_alpha = cv2.warpPerspective(logo[:, :,  3], H, (w_frame, h_frame))

    # 알파 블렌딩
    a = warped_alpha.astype(np.float32)[..., None] / 255.0
    result = (frame.astype(np.float32) * (1 - a) +
              warped_bgr.astype(np.float32) * a).astype(np.uint8)
    return result


def draw_axes(frame, rvec, tvec, K, dist, length=1.5):
    """원점에 3D 좌표축 표시 (X=빨강, Y=초록, Z=파랑)."""
    axis_3d = np.float32([
        [0, 0, 0],
        [length, 0, 0],
        [0, length, 0],
        [0, 0, -length],
    ])
    pts, _ = cv2.projectPoints(axis_3d, rvec, tvec, K, dist)
    pts = pts.reshape(-1, 2).astype(int)
    o = tuple(pts[0])
    cv2.arrowedLine(frame, o, tuple(pts[1]), (0,   0,   255), 3, tipLength=0.25)  # X
    cv2.arrowedLine(frame, o, tuple(pts[2]), (0,   255,   0), 3, tipLength=0.25)  # Y
    cv2.arrowedLine(frame, o, tuple(pts[3]), (255,   0,   0), 3, tipLength=0.25)  # Z
    cv2.putText(frame, 'X', tuple(pts[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
    cv2.putText(frame, 'Y', tuple(pts[2]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
    cv2.putText(frame, 'Z', tuple(pts[3]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,0,0), 2)


# ─────────────────────────────────────────────────────────────────────────────
def main():
    # ── 캘리브레이션 결과 로드 (JSON) ──
    import json
    calib_path = 'output/calibration_result.json'
    if not os.path.exists(calib_path):
        print(f"Error: {calib_path} 없음.")
        print("먼저 실행: py camera_calibration.py --video ChessBoard.mp4 --pattern-cols 9 --pattern-rows 4")
        return
    with open(calib_path, 'r') as f:
        calib = json.load(f)
    K    = np.array(calib['camera_matrix'], dtype=np.float64)
    dist = np.array(calib['dist_coeff'],    dtype=np.float64)
    print("캘리브레이션 로드 완료")
    print(f"  K =\n{K}")

    # ── 객체 포인트 준비 ──
    objp = np.zeros((BOARD_SIZE[0] * BOARD_SIZE[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:BOARD_SIZE[0], 0:BOARD_SIZE[1]].T.reshape(-1, 2)
    objp *= SQUARE_SIZE
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    # ── NC.png 로고 로드 ──
    logo_raw = cv2.imread('NC.png', cv2.IMREAD_UNCHANGED)
    if logo_raw is None:
        print("Error: NC.png를 찾을 수 없습니다.")
        return
    if logo_raw.shape[2] == 3:
        b, g, r = cv2.split(logo_raw)
        white_mask = (b > 240) & (g > 240) & (r > 240)
        alpha = np.where(white_mask, 0, 255).astype(np.uint8)
        logo = cv2.merge([b, g, r, alpha])
    else:
        logo = logo_raw
    print("NC.png 로드 완료")

    # ── 동영상 열기 ──
    video_path = 'ChessBoard.mp4'
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: {video_path}를 열 수 없습니다.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"동영상 정보: {w}x{h}, {fps:.1f}fps")

    os.makedirs('ar_results', exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter('ar_results/nc_dinos_ar.mp4', fourcc, fps, (w, h))

    frame_num = 0
    detected  = 0
    screenshot_saved = False

    print("\nAR 처리 중...\n")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_num += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        ret_cb, corners = cv2.findChessboardCorners(gray, BOARD_SIZE, None)

        if ret_cb:
            corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            ret_pnp, rvec, tvec = cv2.solvePnP(objp, corners2, K, dist)

            if ret_pnp:
                detected += 1
                # 로고 오버레이
                frame = overlay_logo(frame, rvec, tvec, K, dist, logo)
                # 좌표축 표시
                draw_axes(frame, rvec, tvec, K, dist)

                # README 용 스크린샷 저장 (첫 감지 시)
                if not screenshot_saved:
                    cv2.imwrite('ar_results/ar_screenshot.jpg', frame)
                    screenshot_saved = True
                    print(f"  스크린샷 저장: ar_results/ar_screenshot.jpg")

        # 상태 텍스트
        label = f"Frame {frame_num}  |  Detected: {detected}"
        cv2.putText(frame, label, (12, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA)

        out.write(frame)

        if frame_num % 60 == 0:
            print(f"  {frame_num}프레임 처리 (감지: {detected})")

    cap.release()
    out.release()

    print(f"\n===== 완료 =====")
    print(f"  총 {frame_num}프레임 처리 / {detected}프레임 감지")
    print(f"  ar_results/nc_dinos_ar.mp4    - AR 동영상")
    print(f"  ar_results/ar_screenshot.jpg  - 스크린샷 (README 용)")


if __name__ == '__main__':
    main()