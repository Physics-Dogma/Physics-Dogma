"""Window image on the GPU: the renderer's frame and the status panel, ready for a Taichi GGUI canvas.

The scene renderer leaves its frame in a GPU buffer ((H, W, 3) uint8, row 0 at the top). One kernel
flips it into the (W, H) field a ``ti.ui.Canvas`` shows (row 0 at the bottom) and composites the
status panel layers over it with the same integer rounding as PIL (so the window shows exactly the
image :meth:`~src.rendering.status_panel.StatusPanel.draw` returns). The panel layers are uploaded
only when they change.

    win = WindowImage(1280, 720)
    win.set_panel(PANEL.layers((720, 1280), rows, scale=0.8))
    canvas.set_image(win.update(rend.render(1280, 720, view, to_numpy=False)))
"""

import numpy as np
import taichi as ti

from .status_panel import PanelLayers

U8x3 = ti.types.ndarray(dtype=ti.u8, ndim=3)


@ti.func
def _over(d, s):
    """RGBA ``s`` over opaque RGB ``d`` (integers): round((s a + d (255 - a)) / 255) = PIL's alpha_composite."""
    a = ti.cast(s[3], ti.i32)
    out = ti.math.ivec3(0)
    for c in ti.static(range(3)):
        out[c] = (ti.cast(s[c], ti.i32) * a + d[c] * (255 - a) + 127) // 255
    return out


@ti.kernel
def k_present(src: U8x3, card: U8x3, over: U8x3, x0: ti.i32, y0: ti.i32, on: ti.i32, dst: ti.template()):
    H = src.shape[0]
    h, w = card.shape[0], card.shape[1]
    for i, j in dst:
        y = H - 1 - j
        c = ti.math.ivec3(ti.cast(src[y, i, 0], ti.i32), ti.cast(src[y, i, 1], ti.i32), ti.cast(src[y, i, 2], ti.i32))
        if on != 0 and x0 <= i < x0 + w and y0 <= y < y0 + h:
            yy, xx = y - y0, i - x0
            c = _over(c, ti.math.ivec4(card[yy, xx, 0], card[yy, xx, 1], card[yy, xx, 2], card[yy, xx, 3]))
            c = _over(c, ti.math.ivec4(over[yy, xx, 0], over[yy, xx, 1], over[yy, xx, 2], over[yy, xx, 3]))
        dst[i, j] = ti.Vector([ti.cast(c[0], ti.u8), ti.cast(c[1], ti.u8), ti.cast(c[2], ti.u8)])


class WindowImage:
    """(W, H) uint8 RGB field for ``ti.ui.Canvas.set_image``: the rendered frame plus the panel."""

    def __init__(self, width: int, height: int) -> None:
        self.W, self.H = int(width), int(height)
        self.field = ti.Vector.field(3, ti.u8, shape=(self.W, self.H))
        self._card = self._over = None
        self._card_key = self._over_key = None
        self._box = (0, 0, 0, 0)
        self._empty = ti.ndarray(ti.u8, (1, 1, 4))

    def set_panel(self, layers: "PanelLayers | None") -> None:
        """Panel layers to composite (``None``: no panel); uploads a layer only when its key changed."""
        if layers is None:
            self._box = (0, 0, 0, 0)
            return
        x0, y0, x1, y1 = layers.box
        h, w = y1 - y0, x1 - x0
        if layers.card_key != self._card_key or self._card is None or self._card.shape[:2] != (h, w):
            self._card = self._upload(self._card, layers.card)
            self._card_key = layers.card_key
        if layers.over_key != self._over_key or self._over is None or self._over.shape[:2] != (h, w):
            self._over = self._upload(self._over, layers.over)
            self._over_key = layers.over_key
        self._box = layers.box

    @staticmethod
    def _upload(buf, a: np.ndarray):
        a = np.ascontiguousarray(a, np.uint8)
        if buf is None or tuple(buf.shape) != a.shape:
            buf = ti.ndarray(ti.u8, a.shape)
        buf.from_numpy(a)
        return buf

    def update(self, frame):
        """Flip the (H, W, 3) uint8 GPU frame into the field and composite the panel; returns the field."""
        if tuple(frame.shape) != (self.H, self.W, 3):
            raise ValueError(f"frame shape {tuple(frame.shape)} does not match the window {(self.H, self.W, 3)}")
        x0, y0, x1, y1 = self._box
        on = int(x1 > x0 and y1 > y0 and self._card is not None)
        card = self._card if on else self._empty
        over = self._over if on else self._empty
        k_present(frame, card, over, x0, y0, on, self.field)
        return self.field

    def to_numpy(self) -> np.ndarray:
        """The window image as (H, W, 3) uint8, row 0 at the top (for checks)."""
        return np.ascontiguousarray(np.flipud(self.field.to_numpy().transpose(1, 0, 2)))
