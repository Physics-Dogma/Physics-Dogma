"""Per-frame difference scan of a video: the ratio of each frame difference to the mean of the two neighbouring differences (a view jump shows as a spike).

    python examples/c_beer_pong/video_analysis/scan_jumps.py results/throw_dx3mm/video_clean.mp4 [--from 170]
"""
import subprocess
import sys

import numpy as np

FF = "/home/jinu/.local/lib/python3.13/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2"


def frames(path, width=480):
    h = int(round(width * 9 / 16))
    p = subprocess.Popen([FF, "-loglevel", "error", "-i", str(path), "-vf", f"scale={width}:{h}", "-f", "rawvideo", "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE)
    n = width * h
    out = []
    while True:
        b = p.stdout.read(n)
        if len(b) < n:
            break
        out.append(np.frombuffer(b, np.uint8).reshape(h, width).astype(np.float32))
    p.wait()
    return out


def scan(path, start=0, top=8):
    G = frames(path)
    d = np.array([np.abs(G[k + 1] - G[k]).mean() for k in range(len(G) - 1)])
    ratio = np.zeros_like(d)
    for k in range(1, len(d) - 1):
        ratio[k] = d[k] / max(0.5 * (d[k - 1] + d[k + 1]), 1e-3)
    idx = [k for k in np.argsort(-ratio) if k >= start][:top]
    return d, ratio, idx


if __name__ == "__main__":
    path = sys.argv[1]
    start = int(sys.argv[sys.argv.index("--from") + 1]) if "--from" in sys.argv else 0
    d, ratio, idx = scan(path, start)
    print(f"{path}: {len(d) + 1} frames, median difference {np.median(d):.2f}")
    for k in idx:
        print(f"  frames {k} to {k + 1}: difference {d[k]:.2f}, neighbours {d[k - 1]:.2f} and {d[k + 1]:.2f}, ratio {ratio[k]:.2f}")
