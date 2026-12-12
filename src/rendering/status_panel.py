"""Status panel (HUD) drawn onto rendered frames, in the spirit of a simulator viewer's info overlay.

A rounded, dark translucent card in a corner of an RGB uint8 image: a header line, then
label / value rows (labels light grey sans, values white monospace). A row value is one or
more cells; cells of different rows line up by column, so "vision | truth" pairs form a small
table. A cell can be a coloured pill (the current action); a row can carry a colour bar or a progress
bar. Sizes are given for a 1080 px tall
frame and scale with ``scale`` (default: image height / 1080).

    panel = StatusPanel()
    img = panel.draw(img, [Row("Time", [Cell("3.21 s")]), Row("Action", [Cell("Squeeze", badge=PHASE_RGB["Squeeze"])])])

:func:`rows_text` gives the same rows as two newline-separated columns (plain-text overlays, logs).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

BG_RGBA = (18, 20, 24, 184)        # card fill (alpha 0.72)
BORDER_RGBA = (255, 255, 255, 34)  # thin, subtle edge
SHADOW_ALPHA = 70
HEADER_RGB = (236, 239, 244)
LABEL_RGB = (160, 167, 178)
VALUE_RGB = (245, 247, 250)
DIM_RGB = (128, 135, 146)          # units, notes, column titles
RULE_RGBA = (255, 255, 255, 28)
EST_RGB = (255, 92, 92)            # vision estimate (the plots' #D50000, lifted for a dark background)
TRUTH_RGB = VALUE_RGB              # ground truth (black in the plots; white here)

# Action pill colours (fill); text on the pill is white
PHASE_RGB = {
    "Idle": (96, 106, 120),
    "Approach": (47, 125, 225),
    "Squeeze": (232, 128, 32),
    "Lift": (34, 166, 110),
    "Hold": (130, 96, 230),
    "Drop": (214, 60, 60),
    "Release": (200, 150, 40),
    "Preparing": (64, 138, 156),
}
PROGRESS_RGB = (47, 125, 225)      # filled part of a progress bar

_FONTS = {
    "header": ("DejaVuSans-Bold.ttf", 21),
    "label": ("DejaVuSans.ttf", 21),
    "value": ("DejaVuSansMono.ttf", 22),
    "value_bold": ("DejaVuSansMono-Bold.ttf", 22),
    "badge": ("DejaVuSans-Bold.ttf", 17),
    "small": ("DejaVuSans.ttf", 15),
}


@dataclass
class Cell:
    """One value cell: ``text`` in ``rgb``; ``badge`` = pill fill colour (text drawn white on it);
    ``font`` one of the keys of ``_FONTS``."""

    text: str
    rgb: tuple[int, int, int] = VALUE_RGB
    badge: tuple[int, int, int] | None = None
    font: str = "value"


@dataclass
class Row:
    """``label`` on the left, ``cells`` in the value column; ``note`` = small grey line(s) under the
    value (``\n`` separated); ``rule`` = thin separator above the row."""

    label: str
    cells: list[Cell] = field(default_factory=list)
    note: str | None = None
    rule: bool = False
    colorbar: str | None = None  # colour-map name: a horizontal colour bar in the value column, with the
    #                               first / last cell drawn under its left / right end (e.g. "0", "1.2 mm")
    progress: float | None = None  # fraction in [0, 1]: a progress bar in the value column, cells as a colour bar

    @property
    def bar(self) -> bool:
        return self.colorbar is not None or self.progress is not None


@lru_cache(maxsize=64)
def _font(kind: str, scale: float):
    from PIL import ImageFont

    name, size = _FONTS[kind]
    try:
        return ImageFont.truetype(name, max(8, int(round(size * scale))))
    except OSError:
        return ImageFont.load_default()


def _round_rect(size: tuple[int, int], radius: float, fill, outline=None, width: float = 0.0, ss: int = 4):
    """Anti-aliased rounded rectangle as an RGBA image (drawn ``ss`` × larger, then downsampled)."""
    from PIL import Image, ImageDraw

    w, h = size
    big = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
    d = ImageDraw.Draw(big)
    d.rounded_rectangle((0, 0, w * ss - 1, h * ss - 1), radius=radius * ss, fill=fill,
                        outline=outline, width=int(round(width * ss)) if outline is not None else 0)
    # premultiplied resize, so the transparent outside does not darken the anti-aliased edge
    return big.convert("RGBa").resize((w, h), Image.LANCZOS).convert("RGBA")


def alpha_over(dst: np.ndarray, src: np.ndarray) -> np.ndarray:
    """``src`` (RGBA uint8) over the opaque RGB uint8 ``dst``, bit for bit what
    ``PIL.Image.alpha_composite`` gives for an opaque destination (same integer rounding)."""
    # PIL: ((t >> 8) + t) >> 8 >> 7 with t = 128 x + 16384, which equals round(x / 255) for every
    # x = s a + d (255 - a) <= 65025 (checked exhaustively), so uint16 arithmetic suffices
    a = src[..., 3:4].astype(np.uint16)
    x = src[..., :3] * a + dst[..., :3] * (255 - a)
    x += 127
    x //= 255
    return x.astype(np.uint8)


@dataclass
class PanelLayers:
    """The panel as two RGBA uint8 layers over the image box ``box`` = (x0, y0, x1, y1): ``card``
    (soft shadow, fill, border) and ``over`` (text, rules, pills), composited in that order with
    :func:`alpha_over`. ``card_key`` / ``over_key`` change exactly when the layer content changes."""

    box: tuple[int, int, int, int]
    card: np.ndarray
    over: np.ndarray
    card_key: tuple
    over_key: tuple


class StatusPanel:
    """Dark translucent card with a header and aligned label / value rows (see module docstring).

    The card (shadow, fill, border) and the static text (title, labels, rules, column titles, legend)
    are drawn once per layout and cached; a new set of rows only redraws the value cells and notes,
    in a small layer covering the panel. Compositing is restricted to the panel box."""

    def __init__(self, title: str = "Compliant-finger simulator", *, subtitle: str | None = None) -> None:
        self.title = title
        self.subtitle = subtitle
        self._card: tuple | None = None    # (key, RGBA array)
        self._static: tuple | None = None  # (key, RGBA array)
        self._over: tuple | None = None    # (key, RGBA array)

    # ------------------------------------------------------------ layout
    def _layout(self, size: tuple[int, int], rows: list[Row], scale: float | None, origin,
                legend, column_titles) -> dict:
        """Geometry and draw operations of the panel on an image of ``size`` = (H, W). Every
        operation is in image coordinates and tagged static (layout) or dynamic (values)."""
        from PIL import Image, ImageDraw

        H_img, W_img = size
        s = float(H_img / 1080.0 if scale is None else scale)
        pad, gap_col, gap_cell = 20 * s, 22 * s, 18 * s
        row_h, note_h, rule_gap = 34 * s, 20 * s, 8 * s
        f = {k: _font(k, s) for k in _FONTS}
        probe = ImageDraw.Draw(Image.new("RGB", (8, 8)))
        tw = lambda text, kind: probe.textlength(text, font=f[kind])  # noqa: E731
        badge_px, badge_py = 11 * s, 4 * s

        def cell_w(c: Cell) -> float:
            return tw(c.text, "badge") + 2 * badge_px if c.badge is not None else tw(c.text, c.font)

        bar_w, bar_h, tick_h = 220 * s, 14 * s, 22 * s  # colour-bar rows

        # column layout: labels, then cell columns aligned over all multi-cell rows
        label_w = max(tw(r.label, "label") for r in rows)
        ncol = max((len(r.cells) for r in rows), default=0)
        col_w = [0.0] * ncol
        for r in rows:
            if len(r.cells) > 1 and not r.bar:
                for k, c in enumerate(r.cells):
                    col_w[k] = max(col_w[k], cell_w(c))
        if column_titles:
            for k, (text, _) in enumerate(column_titles[:ncol]):
                col_w[k] = max(col_w[k], tw(text, "small"))
        x_val = pad + label_w + gap_col
        col_x = [x_val + sum(col_w[:k]) + gap_cell * k for k in range(ncol)]
        content_w = x_val
        for r in rows:
            if r.bar:
                content_w = max(content_w, x_val + max([bar_w] + [cell_w(c) for c in r.cells]))
            elif len(r.cells) > 1:
                content_w = max(content_w, col_x[len(r.cells) - 1] + cell_w(r.cells[-1]))
            elif r.cells:
                content_w = max(content_w, x_val + cell_w(r.cells[0]))
            if r.note:
                content_w = max(content_w, x_val + max(tw(n, "small") for n in r.note.split("\n")))
        content_w = max(content_w, pad + tw(self.title, "header"))
        if self.subtitle:
            content_w = max(content_w, pad + tw(self.subtitle, "small"))
        if legend:
            content_w = max(content_w, pad + sum(tw(t, "small") + 22 * s for t, _ in legend))
        W_p = int(np.ceil(content_w + pad))

        # vertical layout
        title_h = 30 * s + (22 * s if self.subtitle else 0.0)
        y = pad + title_h + 10 * s  # below header + rule
        ys, rules, first_multi = [], [], None
        for r in rows:
            if r.rule:
                rules.append(y + 0.5 * rule_gap)
                y += rule_gap
            if column_titles and first_multi is None and len(r.cells) > 1:
                first_multi = len(ys)
                y += 22 * s
            ys.append(y)
            y += row_h + (note_h * len(r.note.split("\n")) if r.note else 0.0) + (tick_h if r.bar else 0.0)
        legend_y = y + 4 * s
        if legend:
            y += 26 * s
        H_p = int(np.ceil(y + pad - 8 * s))

        ox, oy = (int(round(24 * s)), int(round(24 * s))) if origin is None else origin
        W_c, H_c = min(W_p, W_img - ox), min(H_p, H_img - oy)  # card size (clipped to the image)
        sh_r = int(round(10 * s))
        sh_xy = (max(0, ox - 2 * sh_r), max(0, oy - 2 * sh_r + int(3 * s)))
        sh_wh = (W_c + 4 * sh_r, H_c + 4 * sh_r)

        ops: list[tuple] = []  # (dynamic, op, args...)

        def text(dyn, x, y_mid, t, kind, rgb):  # vertically centred on y_mid (left anchor, middle)
            ops.append((dyn, "text", (ox + x, oy + y_mid), t, kind, tuple(rgb) + (255,), "lm"))

        lw = max(1, int(round(s)))
        text(False, pad, pad + 13 * s, self.title, "header", HEADER_RGB)
        if self.subtitle:
            text(False, pad, pad + 37 * s, self.subtitle, "small", DIM_RGB)
        y_rule = oy + pad + title_h
        ops.append((False, "line", (ox + pad, y_rule, ox + W_c - pad, y_rule), RULE_RGBA, lw))
        for yr in rules:
            ops.append((False, "line", (ox + pad, oy + yr, ox + W_c - pad, oy + yr), RULE_RGBA, lw))
        for k, (r, y0) in enumerate(zip(rows, ys)):
            if k == first_multi and column_titles:
                for j, (t, rgb) in enumerate(column_titles[:ncol]):
                    text(False, col_x[j], y0 - 8 * s, t, "small", rgb)
            ym = y0 + 0.5 * row_h
            text(False, pad, ym, r.label, "label", LABEL_RGB)
            if r.bar:
                bx, by = int(round(ox + x_val)), int(round(oy + ym - 0.5 * bar_h))
                if r.colorbar is not None:
                    ops.append((False, "cbar", (bx, by), (int(round(bar_w)), int(round(bar_h))), r.colorbar))
                else:
                    ops.append((True, "pbar", (bx, by), (int(round(bar_w)), int(round(bar_h))),
                                round(min(max(float(r.progress), 0.0), 1.0), 3)))
                yt = ym + 0.5 * bar_h + 0.5 * tick_h + 2 * s
                if r.cells:
                    c = r.cells[0]
                    text(True, x_val, yt, c.text, "small", c.rgb)
                if len(r.cells) > 1:
                    c = r.cells[-1]
                    ops.append((True, "text", (ox + x_val + bar_w, oy + yt), c.text, "small", tuple(c.rgb) + (255,), "rm"))
                continue
            for j, c in enumerate(r.cells):
                x = col_x[j] if len(r.cells) > 1 else x_val
                if c.badge is not None:
                    bw = int(round(cell_w(c)))
                    bh = int(round(f["badge"].size + 2 * badge_py + 4 * s))
                    ops.append((True, "pill", (int(round(ox + x)), int(round(oy + ym - 0.5 * bh))), (bw, bh),
                                tuple(c.badge) + (255,)))
                    ops.append((True, "text", (ox + x + 0.5 * bw, oy + ym), c.text, "badge", (255, 255, 255, 255), "mm"))
                else:
                    text(True, x, ym, c.text, c.font, c.rgb)
            if r.note:
                for k_n, n in enumerate(r.note.split("\n")):
                    text(True, x_val, y0 + row_h + (k_n + 0.5) * note_h - 6 * s, n, "small", DIM_RGB)
        if legend:
            x = pad
            for t, rgb in legend:
                cy = oy + legend_y + 10 * s
                rr = 5 * s
                ops.append((False, "ellipse", (ox + x, cy - rr, ox + x + 2 * rr, cy + rr), tuple(rgb) + (255,)))
                text(False, x + 2 * rr + 6 * s, legend_y + 10 * s, t, "small", DIM_RGB)
                x += 2 * rr + 6 * s + tw(t, "small") + 22 * s

        # panel box: card and shadow; text that overflows a clipped card is kept up to the full width
        x0, y0 = min(ox, sh_xy[0]), min(oy, sh_xy[1])
        x1 = min(W_img, max(ox + W_p, sh_xy[0] + sh_wh[0]))
        y1 = min(H_img, max(oy + H_p, sh_xy[1] + sh_wh[1]))
        return dict(s=s, size=(H_img, W_img), ox=ox, oy=oy, card=(W_c, H_c), radius=14 * s, sh_r=sh_r,
                    sh_xy=sh_xy, sh_wh=sh_wh, ops=ops, box=(max(0, x0), max(0, y0), max(x1, 0), max(y1, 0)))

    # ------------------------------------------------------------ painting
    @staticmethod
    def _paint(over, ops, s: float) -> None:
        """Draw ``ops`` (in order) on the RGBA image ``over``."""
        from PIL import ImageDraw

        d = ImageDraw.Draw(over)
        for op in ops:
            kind = op[1]
            if kind == "text":
                _, _, xy, t, font, fill, anchor = op
                d.text(xy, t, font=_font(font, s), fill=fill, anchor=anchor)
            elif kind == "line":
                d.line(op[2], fill=op[3], width=op[4])
            elif kind == "pill":
                _, _, xy, (bw, bh), fill = op
                over.alpha_composite(_round_rect((bw, bh), 0.5 * bh, fill), xy)
            elif kind == "ellipse":
                d.ellipse(op[2], fill=op[3])
            elif kind == "cbar":  # horizontal colour bar, 0 at the left, with a thin outline
                from PIL import Image

                from ..visualization.colormap import colormap

                _, _, (bx, by), (bw, bh), name = op
                rgb = colormap(np.linspace(0.0, 1.0, max(bw, 1)), name, 0.0, 1.0)
                strip = np.repeat((255.0 * np.clip(rgb, 0, 1)).astype(np.uint8)[None], max(bh, 1), axis=0)
                a = np.concatenate([strip, np.full(strip.shape[:2] + (1,), 255, np.uint8)], axis=2)
                over.alpha_composite(Image.fromarray(a, "RGBA"), (bx, by))
                d.rectangle((bx, by, bx + bw - 1, by + bh - 1), outline=(200, 200, 200, 255), width=max(1, int(round(s))))
            elif kind == "pbar":  # progress bar: dim track, the done fraction filled from the left, thin outline
                _, _, (bx, by), (bw, bh), frac = op
                d.rectangle((bx, by, bx + bw - 1, by + bh - 1), fill=(255, 255, 255, 30))
                if frac > 0:
                    d.rectangle((bx, by, bx + max(int(round(frac * bw)), 1) - 1, by + bh - 1), fill=PROGRESS_RGB + (255,))
                d.rectangle((bx, by, bx + bw - 1, by + bh - 1), outline=(200, 200, 200, 255), width=max(1, int(round(s))))

    @staticmethod
    def _card_image(L: dict, canvas: tuple[int, int]):
        """Soft shadow, then the card (fill + 1 px border), on a transparent ``canvas`` = (W, H)."""
        from PIL import Image, ImageFilter

        s, (W_c, H_c), sh_r, radius = L["s"], L["card"], L["sh_r"], L["radius"]
        shadow = Image.new("RGBA", L["sh_wh"], (0, 0, 0, 0))
        mask = _round_rect((W_c, H_c), radius, (0, 0, 0, SHADOW_ALPHA))
        shadow.alpha_composite(mask, (2 * sh_r, 2 * sh_r))
        shadow = shadow.filter(ImageFilter.GaussianBlur(sh_r))
        layer = Image.new("RGBA", canvas, (0, 0, 0, 0))
        layer.alpha_composite(shadow, L["sh_xy"])
        layer.alpha_composite(_round_rect((W_c, H_c), radius, BG_RGBA, BORDER_RGBA, max(1.0, 1.2 * s)), (L["ox"], L["oy"]))
        return layer

    def layers(self, size: tuple[int, int], rows: list[Row], *, scale: float | None = None,
               origin: tuple[int, int] | None = None, legend: list[tuple[str, tuple[int, int, int]]] | None = None,
               column_titles: list[tuple[str, tuple[int, int, int]]] | None = None) -> PanelLayers:
        """The panel for an image of ``size`` = (H, W) as cached layers (arguments as :meth:`draw`).

        Layers are drawn on a canvas anchored at the image origin and spanning the panel box, so every
        coordinate is the same as on the full image (identical anti-aliasing and rounding)."""
        from PIL import Image

        L = self._layout(size, rows, scale, origin, legend, column_titles)
        x0, y0, x1, y1 = L["box"]
        canvas = (max(x1, 1), max(y1, 1))
        card_key = (canvas, L["s"], L["ox"], L["oy"], L["card"], L["sh_xy"], L["sh_wh"])
        if self._card is None or self._card[0] != card_key:
            card = np.asarray(self._card_image(L, canvas))[y0:y1, x0:x1]
            self._card = (card_key, np.ascontiguousarray(card))
        static_ops = tuple(op for op in L["ops"] if not op[0])
        dyn_ops = tuple(op for op in L["ops"] if op[0])
        static_key = (canvas, L["s"], static_ops)
        if self._static is None or self._static[0] != static_key:
            im = Image.new("RGBA", canvas, (0, 0, 0, 0))
            self._paint(im, static_ops, L["s"])
            self._static = (static_key, im)
        over_key = (static_key, dyn_ops)
        if self._over is None or self._over[0] != over_key:
            im = self._static[1].copy()
            self._paint(im, dyn_ops, L["s"])
            self._over = (over_key, np.ascontiguousarray(np.asarray(im)[y0:y1, x0:x1]))
        return PanelLayers((x0, y0, x1, y1), self._card[1], self._over[1], card_key, over_key)

    @staticmethod
    def composite(img: np.ndarray, layers: PanelLayers) -> np.ndarray:
        """``img`` (RGB uint8) with the panel layers composited; returns a new image."""
        out = np.array(np.asarray(img, np.uint8)[..., :3])
        x0, y0, x1, y1 = layers.box
        if x1 > x0 and y1 > y0:
            out[y0:y1, x0:x1] = alpha_over(alpha_over(out[y0:y1, x0:x1], layers.card), layers.over)
        return out

    def draw(self, img: np.ndarray, rows: list[Row], *, scale: float | None = None,
             origin: tuple[int, int] | None = None, legend: list[tuple[str, tuple[int, int, int]]] | None = None,
             column_titles: list[tuple[str, tuple[int, int, int]]] | None = None) -> np.ndarray:
        """Panel at ``origin`` (default: top-left, margin 24 × scale); returns a new image.

        ``column_titles``: small titles over the cell columns of the first multi-cell row
        (e.g. vision | truth). ``legend``: extra small coloured items on the last line.
        """
        lay = self.layers(img.shape[:2], rows, scale=scale, origin=origin, legend=legend, column_titles=column_titles)
        return self.composite(img, lay)

    def draw_reference(self, img: np.ndarray, rows: list[Row], *, scale: float | None = None,
                       origin: tuple[int, int] | None = None, legend=None, column_titles=None) -> np.ndarray:
        """Uncached reference of :meth:`draw` (every element drawn in order on full-frame layers,
        composited by PIL); for tests."""
        from PIL import Image

        L = self._layout(img.shape[:2], rows, scale, origin, legend, column_titles)
        base = Image.fromarray(np.asarray(img, np.uint8)[..., :3]).convert("RGBA")
        base = Image.alpha_composite(base, self._card_image(L, base.size))
        over = Image.new("RGBA", base.size, (0, 0, 0, 0))
        self._paint(over, L["ops"], L["s"])
        return np.asarray(Image.alpha_composite(base, over).convert("RGB"))


def rows_text(rows: list[Row]) -> tuple[str, str]:
    """Labels and values as two newline-separated columns (plain-text overlay)."""
    labels, values = [], []
    for r in rows:
        labels.append(r.label)
        values.append("   ".join(c.text for c in r.cells))
        for n in (r.note.split("\n") if r.note else []):
            labels.append("")
            values.append(n)
    return "\n".join(labels), "\n".join(values)
