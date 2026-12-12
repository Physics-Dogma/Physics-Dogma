"""2 × 2 grasp video: overview | close-up over deformation + contact | force (ground truth vs feedback).

The run is simulated first (frames + time series stored), then rendered, so the
plot axes are fixed for the whole video and the curves grow with time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

GT_COLOR = "#000000"
EST_COLOR = "#D50000"  # the feedback's measured / estimated values red; ground truth black
REF_COLOR = "0.55"
# Font sizes [pt] for the 960 × 540 px plot panels (read at video size, so large)
FS_TITLE, FS_LABEL, FS_TICK, FS_LEGEND, LW = 24, 20, 18, 18, 3.2


@dataclass
class GridTrace:
    """Per-video-frame time series (deflection in mm, force in N)."""

    t: list[float] = field(default_factory=list)
    phase: list[str] = field(default_factory=list)
    defl_true: list[float] = field(default_factory=list)
    defl_est: list[float] = field(default_factory=list)
    lam_true: list[float] = field(default_factory=list)
    lam_meas: list[float] = field(default_factory=list)
    contact_true: list[float] = field(default_factory=list)  # [mm] from the finger root, along it
    contact_est: list[float] = field(default_factory=list)   # NaN until a contact is located
    log_index: list[int] = field(default_factory=list)  # row of ``sim.log`` for this frame
    sense_hz: list[float] = field(default_factory=list)  # sensing rate so far (full-pipeline calls), NaN before the first
    force_target: float = 0.0
    hold_force: float = 0.0

    def arrays(self) -> dict[str, np.ndarray]:
        return {k: np.asarray(getattr(self, k), float)
                for k in ("t", "defl_true", "defl_est", "lam_true", "lam_meas", "contact_true", "contact_est")}


class TipProbe:
    """Fingertip deflection [mm] of the left finger: ground truth vs the feedback's displacement estimate.

    Probe = the fingertip node (x ≥ 0.95 L, among ``feedback.observable_nodes()``) that moves most under a
    unit contact load, read along its own direction of motion (signed, so estimate noise is not
    rectified). Ground truth is the contact part of the deformation (known self-weight sag removed);
    the estimate is ``feedback.displacement_estimate()`` (NaN while it returns None).
    """

    def __init__(self, sim, displacement=None) -> None:
        """``displacement``: a :class:`~src.grasp.panda_view.SuperposedDisplacement` replacing
        ``sim.mech.displacement`` and ``gravity_displacement`` (live window: no sparse solve)."""
        self.displacement = displacement
        mech = sim.mech
        u1, _ = mech.model.normal_contact_response(mech.contact_local)
        mag = np.linalg.norm(u1, axis=1)
        obs = sim.feedback.observable_nodes()
        if obs is not None:
            # only nodes the estimate can show (e.g. a reduced basis that is zero on condensed nodes;
            # on thin-walled fingers the largest motion can be on one of those)
            mag = np.where(np.asarray(obs, bool), mag, 0.0)
        # fingertip region (the panel says "tip bend"; a thin back wall can bulge more mid-span)
        tip = mech.model.mesh.nodes[:, 0] >= 0.95 * float(mech.model.geometry.length)
        self.node = int(np.argmax(np.where(tip, mag, 0.0)))
        self.per_newton = float(np.linalg.norm(u1[self.node]))  # [m/N]
        self.dir = u1[self.node] / self.per_newton

    def __call__(self, sim) -> tuple[float, float]:
        mech = sim.mech
        R = np.asarray(sim.T_ee, float)[:3, :3]
        if self.displacement is None:
            u = mech.displacement(float(sim.grasp.state.lam_true), R) - mech.gravity_displacement(R)
        else:
            u = self.displacement(float(sim.grasp.state.lam_true), R) - self.displacement.gravity(R)
        d_true = 1e3 * float(u[self.node] @ self.dir)
        u_hat = sim.feedback.displacement_estimate()
        if u_hat is None:
            return d_true, float("nan")
        return d_true, 1e3 * float(np.asarray(u_hat, float).reshape(-1, 3)[self.node] @ self.dir)


def record(trace: GridTrace, sim, probe: TipProbe) -> None:
    st = sim.grasp.state
    d_true, d_est = probe(sim)
    trace.t.append(float(sim.t))
    trace.phase.append(str(sim.phase))
    trace.defl_true.append(d_true)
    trace.defl_est.append(d_est)
    trace.lam_true.append(float(st.lam_true))
    trace.lam_meas.append(float(st.lam_meas))
    trace.contact_true.append(1e3 * float(sim.mech.contact_local[0]))
    # only a contact the feedback located itself (a known-contact feedback has none)
    c = sim.feedback.located_contact()
    trace.contact_est.append(np.nan if c is None else 1e3 * float(np.asarray(c, float)[0]))
    trace.log_index.append(len(sim.log["t"]) - 1)
    hz = getattr(sim, "grasp", sim).sensing_rate_hz()
    trace.sense_hz.append(np.nan if hz is None else float(hz))
    trace.force_target = float(sim.grasp.force_target)
    trace.hold_force = float(sim.mech.hold_force)


def _limits(*ys: np.ndarray, pad: float = 0.08) -> tuple[float, float]:
    v = np.concatenate([np.asarray(y, float)[np.isfinite(y)] for y in ys] + [np.zeros(1)])
    lo, hi = float(v.min()), float(v.max())
    span = max(hi - lo, 1e-6)
    return lo - pad * span, hi + pad * span


class PlotPanels:
    """Matplotlib panels with axes fixed from the full trace."""

    def __init__(self, trace: GridTrace, size: tuple[int, int], *, t_max: float,
                 force_est: np.ndarray, est_label: str, finger_length: float, font_scale: float = 1.0) -> None:
        import matplotlib

        matplotlib.use("Agg")
        self.a = trace.arrays()
        self.trace = trace
        self.size = size
        self.t_max = float(t_max)
        self.force_est = np.asarray(force_est, float)
        self.est_label = est_label
        self.defl_lim = _limits(self.a["defl_true"], self.a["defl_est"])
        self.finger_len_mm = 1e3 * float(finger_length)
        k = float(font_scale)
        self.fs_title, self.fs_label, self.fs_tick, self.fs_legend = (round(k * v) for v in (FS_TITLE, FS_LABEL, FS_TICK, FS_LEGEND))
        self.force_lim = _limits(self.a["lam_true"], self.force_est,
                                 np.array([trace.force_target, trace.hold_force]))

    def _figure(self, rows: int = 1):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from matplotlib.ticker import MaxNLocator

        w, h = self.size
        fig = Figure(figsize=(w / 100.0, h / 100.0), dpi=100)
        fig.patch.set_facecolor("white")
        canvas = FigureCanvasAgg(fig)
        axes = [fig.add_subplot(rows, 1, i + 1) for i in range(rows)]
        for ax in axes:
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_linewidth(1.5)
            ax.spines["bottom"].set_linewidth(1.5)
            ax.tick_params(labelsize=self.fs_tick, width=1.5, length=6)
            ax.set_xlim(0.0, self.t_max)
            ax.xaxis.set_major_locator(MaxNLocator(4))  # 0, 5, 10, 15 s: room for large tick labels
            ax.axhline(0.0, color="0.85", lw=1.2, zorder=0)
        axes[-1].set_xlabel("Time (s)", fontsize=self.fs_label)
        for ax in axes[:-1]:
            ax.tick_params(labelbottom=False)
        return (fig, canvas, axes[0]) if rows == 1 else (fig, canvas, axes)

    @staticmethod
    def _to_rgb(fig, canvas) -> np.ndarray:
        fig.tight_layout(pad=0.6, h_pad=0.4)
        canvas.draw()
        img = np.asarray(canvas.buffer_rgba())[:, :, :3].copy()
        fig.clear()
        return img

    def deformation(self, i: int) -> np.ndarray:
        """Fingertip deflection (top) and contact position along the finger (bottom)."""
        fig, canvas, (ax, axc) = self._figure(rows=2)
        t = self.a["t"][:i + 1]
        ax.plot(t, self.a["defl_true"][:i + 1], color=GT_COLOR, lw=LW, label="ground truth")
        ax.plot(t, self.a["defl_est"][:i + 1], color=EST_COLOR, lw=LW, ls="--", label="estimate")
        ax.set_ylim(*self.defl_lim)
        ax.set_ylabel("Tip bend (mm)", fontsize=self.fs_label)
        ax.set_title("Deformation and contact", fontsize=self.fs_title)
        ax.legend(loc="upper left", fontsize=self.fs_legend, frameon=False, handlelength=1.6)  # empty before contact
        axc.plot(t, self.a["contact_true"][:i + 1], color=GT_COLOR, lw=LW)
        axc.plot(t, self.a["contact_est"][:i + 1], color=EST_COLOR, lw=LW, ls="--")
        axc.set_ylim(0.3 * self.finger_len_mm, 1.05 * self.finger_len_mm)  # candidates start at 0.3 L
        two = self.fs_label > FS_LABEL  # large fonts: two-line labels so the stacked axes' labels do not collide
        axc.set_ylabel("Contact\npos. (mm)" if two else "Contact pos. (mm)", fontsize=self.fs_label - 2)
        ax.set_ylabel("Tip bend\n(mm)" if two else "Tip bend (mm)", fontsize=self.fs_label - 2)
        from matplotlib.ticker import MaxNLocator
        for a in (ax, axc):
            a.yaxis.set_major_locator(MaxNLocator(4))
        fig.align_ylabels([ax, axc])
        return self._to_rgb(fig, canvas)

    def force(self, i: int) -> np.ndarray:
        fig, canvas, ax = self._figure()
        t = self.a["t"][:i + 1]
        for y, ls, name in ((self.trace.force_target, "--", "target"),
                            (self.trace.hold_force, ":", "needed to hold")):
            ax.axhline(y, color=REF_COLOR, ls=ls, lw=1.8)
            ax.text(self.t_max, y, name, ha="right", va="bottom", color=REF_COLOR, fontsize=self.fs_legend - 2)
        ax.plot(t, self.a["lam_true"][:i + 1], color=GT_COLOR, lw=LW, label="ground truth")
        ax.plot(t, self.force_est[:i + 1], color=EST_COLOR, lw=LW, ls="--", label=self.est_label)
        ax.set_ylim(*self.force_lim)
        ax.set_ylabel("Contact force (N)", fontsize=self.fs_label)
        ax.set_title("Force", fontsize=self.fs_title)
        ax.legend(loc="lower right", fontsize=self.fs_legend, frameon=False, handlelength=1.6)
        return self._to_rgb(fig, canvas)


class SidebarPlots:
    """Story-video sidebar: tip bend, contact position and force stacked on one time axis, drawn at
    the final pixel size with large fonts (one legend for all three)."""

    def __init__(self, panels: "PlotPanels", size: tuple[int, int], *, fs_tick: int = 26, fs_label: int = 28,
                 fs_note: int = 21, lw: float = 3.6, est_label: str = "measured") -> None:
        self.p, self.size, self.est_label = panels, size, est_label
        self.fs_tick, self.fs_label, self.fs_note, self.lw = fs_tick, fs_label, fs_note, lw

    def __call__(self, i: int) -> np.ndarray:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from matplotlib.lines import Line2D
        from matplotlib.ticker import MaxNLocator, MultipleLocator

        p, a = self.p, self.p.a
        w, h = self.size
        fig = Figure(figsize=(w / 100.0, h / 100.0), dpi=100)
        fig.patch.set_facecolor("white")
        canvas = FigureCanvasAgg(fig)
        axes = fig.subplots(3, 1, sharex=True, gridspec_kw={"height_ratios": [1, 0.8, 1.25]})
        t = a["t"][:i + 1]
        series = ((a["defl_true"], a["defl_est"], p.defl_lim, "Tip bend\n(mm)"),
                  (a["contact_true"], a["contact_est"], (0.3 * p.finger_len_mm, 1.05 * p.finger_len_mm), "Contact\n(mm)"),
                  (a["lam_true"], p.force_est, p.force_lim, "Force\n(N)"))
        for ax, (yt, ye, lim, lab) in zip(axes, series):
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_linewidth(1.8)
            ax.tick_params(labelsize=self.fs_tick, width=1.8, length=7)
            ax.axhline(0.0, color="0.85", lw=1.4, zorder=0)
            ax.plot(t, yt[:i + 1], color=GT_COLOR, lw=self.lw)
            ax.plot(t, ye[:i + 1], color=EST_COLOR, lw=self.lw, ls="--")
            ax.set_ylim(*lim)
            ax.set_ylabel(lab, fontsize=self.fs_label)
            ax.yaxis.set_major_locator(MaxNLocator(3))
        ax = axes[2]
        for y, ls, name in ((p.trace.force_target, "--", "target"), (p.trace.hold_force, ":", "needed to hold")):
            ax.axhline(y, color=REF_COLOR, ls=ls, lw=2.0)
            ax.text(0.02 * p.t_max, y, name, ha="left", va="bottom", color=REF_COLOR, fontsize=self.fs_note)
        ax.set_xlim(0.0, p.t_max)
        ax.xaxis.set_major_locator(MultipleLocator(5.0))
        ax.set_xlabel("Time (s)", fontsize=self.fs_label)
        handles = [Line2D([], [], color=GT_COLOR, lw=self.lw), Line2D([], [], color=EST_COLOR, lw=self.lw, ls="--")]
        fig.legend(handles, ["ground truth", self.est_label], loc="upper center", ncol=2, frameon=False,
                   fontsize=self.fs_label, handlelength=1.8, columnspacing=1.2)
        fig.align_ylabels(axes)
        fig.tight_layout(pad=0.5, h_pad=0.6, rect=(0, 0, 1, 0.93))
        canvas.draw()
        img = np.asarray(canvas.buffer_rgba())[:, :, :3].copy()
        fig.clear()
        return img


def colorbar_image(cmap_name: str, vmax_mm: float, *, size: tuple[int, int] = (150, 330), fontsize: int = FS_TICK - 2) -> np.ndarray:
    """Vertical colour bar for the |u| colour map of the close-up (same colours as the renderer:
    ``src.visualization.colormap``, 0 → ``vmax_mm``, saturated above, hence the top arrow)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colorbar import ColorbarBase
    from matplotlib.colors import ListedColormap, Normalize
    from matplotlib.figure import Figure

    from ..visualization.colormap import colormap

    cmap = ListedColormap(colormap(np.linspace(0.0, 1.0, 256), cmap_name, 0.0, 1.0))
    cmap.set_over(cmap(1.0))
    w, h = size
    fig = Figure(figsize=(w / 100.0, h / 100.0), dpi=100)
    fig.patch.set_facecolor("white")
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes([0.12, 0.06, 0.22, 0.80])
    cb = ColorbarBase(ax, cmap=cmap, norm=Normalize(0.0, float(vmax_mm)), extend="max", extendfrac=0.06)
    cb.ax.tick_params(labelsize=fontsize, width=1.2, length=5)
    cb.outline.set_linewidth(1.2)
    fig.text(0.5, 0.93, "|u| (mm)", ha="center", va="bottom", fontsize=fontsize)
    canvas.draw()
    return np.asarray(canvas.buffer_rgba())[:, :, :3].copy()


def paste_right(img: np.ndarray, patch: np.ndarray, *, margin: int = 14, top: int = 70) -> np.ndarray:
    """``patch`` onto the right edge of ``img`` (below the panel title)."""
    out = np.asarray(img, np.uint8).copy()
    h, w = patch.shape[:2]
    x0 = out.shape[1] - margin - w
    out[top:top + h, x0:x0 + w] = patch
    return out


def label(img: np.ndarray, text: str, *, size: int = 26) -> np.ndarray:
    """Panel title in the top-left corner (dark text on a light box)."""
    from PIL import Image, ImageDraw, ImageFont

    im = Image.fromarray(np.asarray(img, np.uint8))
    d = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        font = ImageFont.load_default()
    x0, y0, x1, y1 = d.textbbox((14, 10), text, font=font)
    d.rectangle((x0 - 8, y0 - 6, x1 + 8, y1 + 6), fill=(255, 255, 255))
    d.text((14, 10), text, fill=(0, 0, 0), font=font)
    return np.asarray(im)


def grid(tl: np.ndarray, tr: np.ndarray, bl: np.ndarray, br: np.ndarray, *, gap: int = 4) -> np.ndarray:
    """2 × 2 mosaic (all panels the same size) with white gutters."""
    h, w = tl.shape[:2]
    out = np.full((2 * h + gap, 2 * w + gap, 3), 255, np.uint8)
    for img, (r, c) in ((tl, (0, 0)), (tr, (0, 1)), (bl, (1, 0)), (br, (1, 1))):
        img = np.asarray(img, np.uint8)[..., :3]
        out[r * (h + gap):r * (h + gap) + h, c * (w + gap):c * (w + gap) + w] = img
    return out

