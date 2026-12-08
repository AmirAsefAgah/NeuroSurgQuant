"""Generate a synthetic 10-second microsurgical sample video for immediate local testing."""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np


def generate_demo_video(
    out_path: str | Path = "data/sample/demo_microsurgery.mp4",
    width: int = 640,
    height: int = 480,
    fps: int = 25,
    duration_sec: int = 10,
) -> Path:
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_file), fourcc, fps, (width, height))

    rng = np.random.default_rng(42)
    canvas_h, canvas_w = height + 160, width + 160
    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    canvas[:, :] = (135, 145, 205)  # Warm pinkish-tan parenchyma (BGR)

    noise = rng.integers(-18, 19, size=(canvas_h, canvas_w, 3), dtype=np.int16)
    canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    for _ in range(45):
        p1 = (int(rng.integers(20, canvas_w - 20)), int(rng.integers(20, canvas_h - 20)))
        p2 = (int(p1[0] + rng.integers(-90, 90)), int(p1[1] + rng.integers(-90, 90)))
        cv2.line(canvas, p1, p2, (75, 70, 175), thickness=int(rng.integers(2, 5)))
    for _ in range(90):
        c = (int(rng.integers(20, canvas_w - 20)), int(rng.integers(20, canvas_h - 20)))
        cv2.circle(canvas, c, int(rng.integers(2, 6)), (110, 120, 180), -1)

    yy, xx = np.ogrid[:height, :width]
    vignette = ((xx - width / 2) ** 2 + (yy - height / 2) ** 2) <= (min(width, height) * 0.47) ** 2

    n_frames = fps * duration_sec
    for idx in range(n_frames):
        t = idx / fps
        # Simulated gentle pulsation + deliberate microscope pan sweep between t=3.0s and t=4.0s
        pan_offset = 0.0
        if 3.0 <= t <= 4.0:
            pan_offset = 45.0 * (t - 3.0)
        elif t > 4.0:
            pan_offset = 45.0
        cam_x = int(50 + 6 * np.sin(0.5 * t) + pan_offset)
        cam_y = int(60 + 6 * np.cos(0.4 * t))
        frame = canvas[cam_y : cam_y + height, cam_x : cam_x + width].copy()

        # Simulated transient micro-bleeding pool between t=5.0s and t=7.0s
        if 5.0 <= t <= 7.0:
            radius = int(42 * np.sin(np.pi * (t - 5.0) / 2.0) + 12)
            cv2.circle(frame, (width // 2 + 10, height // 2 + 15), radius, (20, 20, 200), -1)

        # Left instrument (suction tube)
        l_tip = (int(255 + 25 * np.sin(2.0 * t)), int(245 + 18 * np.cos(1.6 * t)))
        cv2.line(frame, (40, height - 20), l_tip, (205, 205, 210), 12)
        cv2.circle(frame, l_tip, 5, (230, 230, 235), -1)

        # Right instrument (bipolar forceps)
        r_tip = (int(375 + 22 * np.cos(2.3 * t)), int(235 + 20 * np.sin(2.1 * t)))
        cv2.line(frame, (width - 35, height - 15), r_tip, (195, 200, 205), 10)
        cv2.line(frame, (width - 25, height - 35), (r_tip[0] + 6, r_tip[1] - 4), (195, 200, 205), 8)

        frame[~vignette] = 0
        writer.write(frame)

    writer.release()
    return out_file


if __name__ == "__main__":
    path = generate_demo_video()
    print(f"Generated synthetic microsurgical video at: {path}")
