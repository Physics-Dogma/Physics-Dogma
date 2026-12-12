"""Track the yellow ping-pong ball in Robot_video/experiments/BeerPong.mp4 (portrait 1080x1920 after rotation, 29.97 fps).

Yellow mask (R, G high, B low) outside the cup box; centroid of the largest blob per frame. Writes track.npz
(frame, t [s], x_px, y_px, area_px). The scale (mm per px) comes from the ball: 40 mm over its measured diameter.

    python examples/c_beer_pong/video_analysis/track_ball.py [video]
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

VIDEO = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/home/jinu/workspace/Robot_video/experiments/BeerPong.mp4")
FF = "/home/jinu/.local/lib/python3.13/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2"
W, H, FPS = 1080, 1920, 29.97
out = Path(__file__).with_name("track.npz")
p = subprocess.Popen([FF, "-loglevel", "error", "-i", str(VIDEO), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
rows = []
k = 0
while True:
    buf = p.stdout.read(W * H * 3)
    if len(buf) < W * H * 3:
        break
    im = np.frombuffer(buf, np.uint8).reshape(H, W, 3).astype(np.int16)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    m = (r > 150) & (g > 130) & (b < 130) & (r - b > 60)
    m[:, 880:] = False                # the thrower (skin) at the right edge
    m[1130:1340, 0:260] = False        # cup and beer (amber), left edge
    lab, n = ndimage.label(m)
    if n:
        areas = ndimage.sum(m, lab, range(1, n + 1))
        j = int(np.argmax(areas)) + 1
        if areas[j - 1] > 60:
            cy, cx = ndimage.center_of_mass(m, lab, j)
            rows.append((k, k / FPS, cx, cy, areas[j - 1]))
    k += 1
np.savez(out, track=np.array(rows))
print(k, "frames,", len(rows), "detections ->", out)
