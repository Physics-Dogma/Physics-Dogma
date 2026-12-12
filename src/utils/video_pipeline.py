"""Video pipeline helpers: simulate once, render clips from saved states, assemble one video (see CLAUDE.md).

Step 1, states: ``save_states`` writes per-frame arrays as compressed float32 npz chunks plus ``index.json`` (frame times, slow-motion
factor per frame, phase names, units, free metadata) into ``results/<case>/states/``; ``StateReader`` reads them back by frame.
Step 2, clips: ``ClipWriter`` streams RGB frames into an mp4 (``results/<case>/clips/*.mp4``), same encoder settings as ``RGBVideoWriter``.
Step 3, assembly: ``assemble`` cuts clips in sequence from an edit list of ``Cut`` and burns an optional caption bar into each cut
(no picture-in-picture, no plot overlay); clips of any size are scaled to the output size (letterboxed).

    save_states(dir, {"x": (n, N, 3) float32, "q": (n, 7)}, times=..., slow=..., phases=..., units={...}, static={"tri": ...})
    r = StateReader(dir); r.n; r.index["times"]; r.frame(i) -> {"x": (N, 3), "q": (7,)}; r.static["tri"]
    with ClipWriter("clips/main.mp4", fps=30) as w: w.write(rgb_uint8)
    assemble([Cut("clips/main.mp4", 0, 2.0, caption="approach"), Cut("clips/contact.mp4", speed=0.5, hold=1.0)], "video.mp4")
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ENCODER = ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]


def ffmpeg_path() -> str:
    p = shutil.which("ffmpeg")
    if p is None:
        cand = Path(sys.executable).parent / "ffmpeg"
        if cand.exists():
            return str(cand)
        raise RuntimeError("ffmpeg not found (put it on PATH)")
    return p


# ------------------------------------------------------------------------------------------------------------ states
def save_states(directory, arrays: dict, *, times=None, slow=None, phases=None, phase_ids=None, units: dict | None = None,
                static: dict | None = None, meta: dict | None = None, chunk_bytes: int = 64_000_000) -> dict:
    """Write per-frame ``arrays`` (every array has the frame count n as its first axis; floats are stored as float32) in chunks of about
    ``chunk_bytes`` (compressed npz) and ``index.json``. ``times``: (n,) time of every frame [s]; ``slow``: (n,) slow-motion factor
    (displayed time per simulated time; 1 = real time); ``phases``: list of phase names with ``phase_ids`` (n,) the name of each
    frame; ``units``: {array: unit text}; ``static``: arrays without frame axis (meshes), saved as ``static.npz``; ``meta``: json
    serialisable extras. Returns the index (with ``mb`` the size on disk)."""
    d = Path(directory)
    if d.exists():
        for f in d.glob("states_*.npz"):
            f.unlink()
    d.mkdir(parents=True, exist_ok=True)
    arrays = {k: (np.asarray(v, np.float32) if np.issubdtype(np.asarray(v).dtype, np.floating) else np.asarray(v)) for k, v in arrays.items()}
    n = len(next(iter(arrays.values())))
    assert all(len(v) == n for v in arrays.values()), "all arrays need the same frame count"
    per_frame = sum(v[0].nbytes for v in arrays.values())
    k = max(1, int(chunk_bytes // max(per_frame, 1)))
    chunks = []
    for ci, s in enumerate(range(0, n, k)):
        e = min(n, s + k)
        name = f"states_{ci:04d}.npz"
        np.savez_compressed(d / name, **{key: v[s:e] for key, v in arrays.items()})
        chunks.append({"file": name, "start": s, "end": e})
    if static:
        np.savez_compressed(d / "static.npz", **{key: np.asarray(v) for key, v in static.items()})
    index = {"n_frames": n, "chunks": chunks, "keys": {key: {"shape": list(v.shape[1:]), "dtype": str(v.dtype)} for key, v in arrays.items()},
             "times": None if times is None else np.asarray(times, float).tolist(),
             "slow": None if slow is None else np.asarray(slow, float).tolist(),
             "phases": list(phases) if phases is not None else None,
             "phase_ids": None if phase_ids is None else np.asarray(phase_ids, int).tolist(),
             "units": units or {}, "meta": meta or {}}
    index["mb"] = round(sum(f.stat().st_size for f in d.iterdir()) / 1e6, 1)
    (d / "index.json").write_text(json.dumps(index))
    return index


class StateWriter:
    """Incremental ``save_states`` for runs whose frames do not fit in memory: ``add`` one frame (dict of arrays, same keys and shapes
    every time) at a time; a compressed chunk file is written every ``chunk_frames`` frames; ``close`` writes ``index.json`` (same layout
    as ``save_states``, so ``StateReader`` reads it)."""

    def __init__(self, directory, *, chunk_frames: int = 100) -> None:
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        for f in self.dir.glob("states_*.npz"):
            f.unlink()
        self.chunk_frames = int(chunk_frames)
        self._buf: list[dict] = []
        self._chunks: list[dict] = []
        self._n = 0
        self._keys: dict | None = None

    def add(self, frame: dict) -> None:
        f = {k: (np.asarray(v, np.float32) if np.issubdtype(np.asarray(v).dtype, np.floating) else np.asarray(v)) for k, v in frame.items()}
        if self._keys is None:
            self._keys = {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in f.items()}
        self._buf.append(f)
        self._n += 1
        if len(self._buf) >= self.chunk_frames:
            self._flush()

    def _flush(self) -> None:
        if not self._buf:
            return
        s = self._n - len(self._buf)
        name = f"states_{len(self._chunks):04d}.npz"
        np.savez_compressed(self.dir / name, **{k: np.stack([b[k] for b in self._buf]) for k in self._buf[0]})
        self._chunks.append({"file": name, "start": s, "end": self._n})
        self._buf = []

    def close(self, *, times=None, slow=None, phases=None, phase_ids=None, units: dict | None = None, static: dict | None = None,
              meta: dict | None = None) -> dict:
        self._flush()
        if static:
            np.savez_compressed(self.dir / "static.npz", **{key: np.asarray(v) for key, v in static.items()})
        index = {"n_frames": self._n, "chunks": self._chunks, "keys": self._keys or {},
                 "times": None if times is None else np.asarray(times, float).tolist(),
                 "slow": None if slow is None else np.asarray(slow, float).tolist(),
                 "phases": list(phases) if phases is not None else None,
                 "phase_ids": None if phase_ids is None else np.asarray(phase_ids, int).tolist(),
                 "units": units or {}, "meta": meta or {}}
        index["mb"] = round(sum(f.stat().st_size for f in self.dir.iterdir()) / 1e6, 1)
        (self.dir / "index.json").write_text(json.dumps(index))
        return index


class StateReader:
    """Random access to the frames of ``save_states`` (keeps the last chunk in memory)."""

    def __init__(self, directory) -> None:
        self.dir = Path(directory)
        self.index = json.loads((self.dir / "index.json").read_text())
        self.n = int(self.index["n_frames"])
        self._ci = -1
        self._data = None
        p = self.dir / "static.npz"
        self.static = dict(np.load(p, allow_pickle=False)) if p.exists() else {}

    def __len__(self) -> int:
        return self.n

    def _chunk(self, i: int) -> int:
        for ci, c in enumerate(self.index["chunks"]):
            if c["start"] <= i < c["end"]:
                return ci
        raise IndexError(i)

    def frame(self, i: int) -> dict:
        i = int(i)
        ci = self._chunk(i)
        if ci != self._ci:
            self._data = dict(np.load(self.dir / self.index["chunks"][ci]["file"], allow_pickle=False))
            self._ci = ci
        j = i - self.index["chunks"][ci]["start"]
        return {k: v[j] for k, v in self._data.items()}

    def array(self, key: str) -> np.ndarray:
        """The whole array ``key`` (all frames; reads every chunk)."""
        return np.concatenate([np.load(self.dir / c["file"], allow_pickle=False)[key] for c in self.index["chunks"]])

    def size_mb(self) -> float:
        return sum(f.stat().st_size for f in self.dir.iterdir()) / 1e6


# ------------------------------------------------------------------------------------------------------------ clips
class ClipWriter:
    """Stream (H, W, 3) uint8 frames into an mp4 (libx264, crf 18, yuv420p, faststart). Frame size is fixed by the first frame."""

    def __init__(self, path, fps: float = 30.0, crf: int = 18, preset: str = "medium") -> None:
        self.path, self.fps, self.crf, self.preset = Path(path), float(fps), crf, preset
        self.n_frames = 0
        self._proc = None
        self._size = None

    def write(self, frame: np.ndarray) -> None:
        f = np.ascontiguousarray(frame, dtype=np.uint8)
        h, w = f.shape[:2]
        if self._proc is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._size = (w, h)
            self._proc = subprocess.Popen(
                [ffmpeg_path(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{self.fps:.6f}", "-i", "-",
                 "-an", "-c:v", "libx264", "-preset", self.preset, "-crf", str(self.crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.path)],
                stdin=subprocess.PIPE)
        elif (w, h) != self._size:
            raise ValueError(f"frame size {w}x{h} differs from the first frame {self._size}")
        self._proc.stdin.write(f.tobytes())
        self.n_frames += 1

    def close(self) -> Path:
        if self._proc is not None:
            self._proc.stdin.close()
            if self._proc.wait() != 0:
                raise RuntimeError(f"ffmpeg failed writing {self.path}")
            self._proc = None
        return self.path

    def __enter__(self) -> "ClipWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def probe(path) -> dict:
    """Size, frame rate and duration of a video (from the ffmpeg banner)."""
    r = subprocess.run([ffmpeg_path(), "-hide_banner", "-i", str(path)], capture_output=True, text=True)
    t = r.stderr
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", t)
    dur = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)) if m else float("nan")
    s = re.search(r"Video:.*?, (\d{2,5})x(\d{2,5})", t)
    f = re.search(r"([\d.]+) fps", t)
    return {"width": int(s.group(1)), "height": int(s.group(2)), "fps": float(f.group(1)) if f else float("nan"), "duration": dur}


# ------------------------------------------------------------------------------------------------------------ assembly
@dataclass
class Cut:
    """One piece of the final video: ``clip[start:end]`` in clip seconds (end None: to the end of the clip), played at ``speed`` (0.5:
    half speed), then the last frame held for ``hold`` seconds; ``caption`` is burned in as a text bar."""

    clip: str
    start: float = 0.0
    end: float | None = None
    speed: float = 1.0
    hold: float = 0.0
    caption: str | None = None


def _caption(frame: np.ndarray, text: str, font, bar: int, y: int = 64) -> np.ndarray:
    from PIL import Image, ImageDraw

    im = Image.fromarray(frame)
    dr = ImageDraw.Draw(im, "RGBA")
    dr.rectangle([0, y, im.width, y + bar], fill=(255, 255, 255, 235))
    dr.text((24, y + (bar - font.size) // 2 - 2), text, fill=(150, 0, 0), font=font)
    return np.asarray(im)


def _decode(path, start: float, dur: float, speed: float, size, fps: float):
    """Frames of a clip piece as uint8 arrays, scaled and padded to ``size``, resampled to ``fps`` after the speed change."""
    w, h = size
    vf = f"setpts=PTS/{speed:.9f},fps={fps:.6f},scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=white"
    cmd = [ffmpeg_path(), "-loglevel", "error", "-ss", f"{start:.6f}", "-t", f"{dur:.6f}", "-i", str(path), "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    n = w * h * 3
    while True:
        buf = p.stdout.read(n)
        if len(buf) < n:
            break
        yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    p.wait()


def assemble(edit: list, out, size=(1920, 1080), fps: float = 30.0, font_size: int = 26, bar: int = 40) -> dict:
    """Write ``out`` by playing the ``Cut`` list in sequence (re-encoded with the clip encoder settings). Returns the frame counts and
    durations of the pieces. A cut of ``dur`` clip seconds at ``speed`` gives ``round(dur / speed * fps)`` frames, plus ``round(hold * fps)``."""
    from PIL import ImageFont
    import matplotlib

    font = ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"), font_size)
    pieces = []
    with ClipWriter(out, fps=fps) as w:
        for c in edit:
            info = probe(c.clip)
            end = info["duration"] if c.end is None else min(c.end, info["duration"])
            dur = max(end - c.start, 0.0)
            n_want = int(round(dur / c.speed * fps))
            n = 0
            last = None
            for fr in _decode(c.clip, c.start, dur, c.speed, size, fps):
                if n >= n_want:
                    break
                last = _caption(fr, c.caption, font, bar) if c.caption else fr
                w.write(last)
                n += 1
            while n < n_want and last is not None:       # decoder gave fewer frames than asked: repeat the last one
                w.write(last)
                n += 1
            for _ in range(int(round(c.hold * fps))):
                if last is not None:
                    w.write(last)
                    n += 1
            pieces.append({"clip": str(c.clip), "frames": n, "seconds": n / fps})
    return {"out": str(out), "frames": sum(p["frames"] for p in pieces), "seconds": sum(p["seconds"] for p in pieces), "pieces": pieces}
