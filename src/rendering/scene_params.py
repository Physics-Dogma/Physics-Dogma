"""Backend-independent pieces of the scene renderer: material flags, the per-view parameter vector
layout and :class:`Material`.

Both rendering backends (:mod:`src.rendering.gl_backend`, OpenGL shaders, and
:mod:`src.rendering.raster`, Taichi kernels) read the same parameter vector ``P`` (float32) built by
:meth:`src.rendering.scene_renderer.PandaSceneRenderer._params`, so they draw the same scene with the
same camera, lights, shadow frame, sky and floor.
"""

from dataclasses import dataclass

FLAG_TEXTURE, FLAG_CHECKER, FLAG_FLAT, FLAG_CMAP, FLAG_STIPPLE = 1, 2, 4, 8, 16
FLAG_STIPPLE_ROWS = 32  # Taichi: with FLAG_STIPPLE, cover the even rows instead of the even checker squares

# layout of the per-view parameter vector ``P`` (float32)
P_R, P_T, P_FX, P_FY, P_CX, P_CY, P_NEAR, P_CAM = 0, 9, 12, 13, 14, 15, 16, 17
P_KEYD, P_KEYC, P_FILLD, P_FILLC, P_HEADC, P_AMB, P_KEYS = 20, 23, 26, 29, 32, 35, 38
P_L, P_LO, P_SRES, P_SBIAS, P_SOFF, P_SON = 39, 48, 51, 52, 53, 54
P_SKYT, P_SKYB, P_CHK, P_CHK1, P_CHK2, P_HEADS, P_SPCF = 55, 58, 61, 62, 65, 68, 69
P_SIZE = 72


@dataclass
class Material:
    flags: int = 0
    specular: float = 0.3
    shininess: float = 32.0
    label: int = 0
