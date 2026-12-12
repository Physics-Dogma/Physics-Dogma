"""Outer width of the goblet in BeerPong.mp4 versus height (frames at 6.7, 8.8 and 11.0 s, ball 40 mm as the scale).

Scale: the rim's outer width is 89 px = 95 mm (1.067 mm/px; the ball is 35 to 39 px = 40 mm, 1.03 to 1.14 mm/px). Camera elevation 21 deg
from the rim ellipse (31 / 88 px): a vertical length is drawn with cos(21 deg). Height z = 140 mm at the rim centre row. The width is that of the
pixels that differ from the table colour (glass edge, beer); the shadow at the foot spoils the rows below about 25 mm. Writes goblet_widths.csv.
"""
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

FF = "/home/jinu/.local/lib/python3.13/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2"
VIDEO = "/home/jinu/workspace/Robot_video/experiments/BeerPong.mp4"
HERE = Path(__file__).parent
MM_PX, ELEV, Y_RIM, RIM_MM = 95.0 / 89.0, np.radians(21.0), 1192.0, 140.0
ims = []
for t in (6.7, 8.8, 11.0):
    tmp = HERE / f"_f{t}.png"
    subprocess.run([FF, "-loglevel", "error", "-y", "-ss", str(t), "-i", VIDEO, "-frames:v", "1", str(tmp)], check=True)
    ims.append(np.asarray(Image.open(tmp).convert("RGB"), float)[1130:1340, 0:260])
    tmp.unlink()
rows = []
for im in ims:
    ref = im[:, 235:255].mean(axis=1, keepdims=True)
    m = np.abs(im - ref).sum(axis=2) > 45
    for y in range(m.shape[0]):
        xs = np.where(m[y, :230])[0]
        if len(xs) > 10:
            rows.append((RIM_MM - (y + 1130 - Y_RIM) * MM_PX / np.cos(ELEV), (xs.max() - xs.min()) * MM_PX))
rows = np.array(rows)
zb = np.arange(0, 150, 4.0)
out = []
for z0 in zb:
    s = rows[(rows[:, 0] >= z0) & (rows[:, 0] < z0 + 4)]
    if len(s) > 2:
        out.append((z0 + 2, np.median(s[:, 1]), s[:, 1].std()))
np.savetxt(HERE / "goblet_widths.csv", np.array(out), delimiter=",", header="z_mm,width_mm,std_mm", fmt="%.2f")
print(np.array(out).round(1))
