import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def extract_frames(video_file, board_pattern):
    cap = cv2.VideoCapture(video_file)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_file}")

    frames = []
    last_center = None
    min_dist = 40.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, board_pattern)

        if found:
            corners = cv2.cornerSubPix(
                gray, corners, (11, 11), (-1, -1),
                (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            )
            center = corners.reshape(-1, 2).mean(axis=0)
            if last_center is None or np.linalg.norm(center - last_center) > min_dist:
                frames.append(frame.copy())
                last_center = center
                print(f"  Captured: {len(frames)}")

    cap.release()

    if not frames:
        raise RuntimeError("No chessboard detected in video.")
    return frames


def calibrate(frames, board_pattern, cell_size):
    obj_pts_single = np.array(
        [[c, r, 0] for r in range(board_pattern[1]) for c in range(board_pattern[0])],
        dtype=np.float32
    ) * cell_size

    obj_points, img_points = [], []
    img_size = None

    for frame in frames:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, board_pattern)
        if found:
            corners = cv2.cornerSubPix(
                gray, corners, (11, 11), (-1, -1),
                (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            )
            obj_points.append(obj_pts_single)
            img_points.append(corners)
            img_size = gray.shape[::-1]

    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj_points, img_points, img_size, None, None)
    return rms, K, dist, img_size


def save_results(output_dir, rms, K, dist, img_size, n):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    result = {
        "image_width": img_size[0],
        "image_height": img_size[1],
        "num_images": n,
        "rms": round(float(rms), 6),
        "fx": round(float(K[0, 0]), 6),
        "fy": round(float(K[1, 1]), 6),
        "cx": round(float(K[0, 2]), 6),
        "cy": round(float(K[1, 2]), 6),
        "camera_matrix": K.tolist(),
        "dist_coeff": dist.reshape(-1).tolist(),
    }

    with open(output_dir / "calibration_result.json", "w") as f:
        json.dump(result, f, indent=2)


def save_demo(frames, video_file, K, dist, output_dir):
    output_dir = Path(output_dir)
    demo_dir = output_dir / "demo"
    demo_dir.mkdir(parents=True, exist_ok=True)

    # 이미지 데모
    for i, frame in enumerate(frames[:3]):
        undist = cv2.undistort(frame, K, dist)
        side = np.hstack([frame, undist])
        cv2.putText(side, "Original", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 200, 0), 2)
        cv2.putText(side, "Undistorted", (frame.shape[1] + 20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 200, 0), 2)
        cv2.imwrite(str(demo_dir / f"demo_{i}.png"), side)

    # 동영상 데모
    cap = cv2.VideoCapture(video_file)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    ret, frame = cap.read()
    if ret:
        h, w = frame.shape[:2]
        out = cv2.VideoWriter(
            str(output_dir / "rectified_demo.mp4"),
            cv2.VideoWriter_fourcc(*"mp4v"), fps, (w * 2, h)
        )
        while ret:
            undist = cv2.undistort(frame, K, dist)
            side = np.hstack([frame, undist])
            cv2.putText(side, "Original", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 200, 0), 2)
            cv2.putText(side, "Undistorted", (w + 20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 200, 0), 2)
            out.write(side)
            ret, frame = cap.read()
        out.release()
    cap.release()


def main():
    parser = argparse.ArgumentParser(description="Camera calibration from chessboard video")
    parser.add_argument("--video", required=True)
    parser.add_argument("--pattern-cols", type=int, default=10)
    parser.add_argument("--pattern-rows", type=int, default=6)
    parser.add_argument("--cell-size", type=float, default=0.025)
    parser.add_argument("--output-dir", default="output")
    args = parser.parse_args()

    board_pattern = (args.pattern_cols, args.pattern_rows)

    print("Extracting frames...")
    frames = extract_frames(args.video, board_pattern)
    print(f"Total captured: {len(frames)}\n")

    print("Calibrating...")
    rms, K, dist, img_size = calibrate(frames, board_pattern, args.cell_size)

    save_results(args.output_dir, rms, K, dist, img_size, len(frames))
    save_demo(frames, args.video, K, dist, args.output_dir)

    print("\n===== Calibration Results =====")
    print(f"  Images used : {len(frames)}")
    print(f"  RMS error   : {rms:.6f}")
    print(f"  fx = {K[0,0]:.4f}, fy = {K[1,1]:.4f}")
    print(f"  cx = {K[0,2]:.4f}, cy = {K[1,2]:.4f}")
    print(f"  dist = {dist.reshape(-1).tolist()}")
    print(f"  Saved to: {Path(args.output_dir).resolve()}")


if __name__ == "__main__":
    main()