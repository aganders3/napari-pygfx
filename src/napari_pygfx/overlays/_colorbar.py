"""Colorbar (port of napari._vispy.overlays.colorbar and napari._vispy.visuals.colorbar)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pygfx as gfx

from napari.utils.colormaps.colormap_utils import _coerce_contrast_limits
from napari_pygfx.overlays._base import (
    PT_TO_PX,
    PygfxCanvasOverlay,
    _line,
    _overlay_material,
    _rgba,
    _set_line,
    _text,
    _text_size,
)
from napari_pygfx.utils import gfx_mesh_color

_TEXTURE_SIZE = 250  # gradient rows, as in vispy
_TICK_LABEL_MARGIN = 4
_MINOR_PER_MAJOR = 4


def _ticks(clim: tuple[float, float], length_px: float) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Major/minor tick values and labels, chosen like vispy's Axis."""
    lo, hi = sorted(float(c) for c in clim)
    try:
        # pure numpy; picks the same "nice" ticks vispy's colorbar shows
        from vispy.visuals.axis import _get_ticks_talbot

        major = np.asarray(_get_ticks_talbot(lo, hi, length_px / 96, 2), float)
    except Exception:  # noqa: BLE001
        from napari.utils._units import compute_nice_ticks

        major = compute_nice_ticks(lo, hi, target_ticks=3)[0]
    if len(major) < 2:
        return major, np.empty(0), ['%g' % v for v in major]
    step = major[1] - major[0]
    minor_step = step / (_MINOR_PER_MAJOR + 1)
    minor = np.concatenate([
        np.linspace(m + minor_step, m + step - minor_step, _MINOR_PER_MAJOR)
        for m in major[0] + step * np.arange(-1, len(major))
    ])
    eps = (hi - lo) * 1e-4
    keep_major = (major >= lo - eps) & (major <= hi + eps)
    minor = minor[(minor >= lo - eps) & (minor <= hi + eps)]
    major = major[keep_major]
    return major, minor, ['%g' % v for v in major]


class _IntensitySource:
    def __init__(self, layer: Any) -> None:
        self.layer = layer

    contrast_limits = property(lambda self: self.layer.contrast_limits)
    dtype = property(lambda self: self.layer.dtype)
    gamma = property(lambda self: self.layer.gamma)
    colormap = property(lambda self: self.layer.colormap)


class _ColorManagerSource:
    def __init__(self, color_manager: Any) -> None:
        self.color_manager = color_manager

    contrast_limits = property(lambda self: self.color_manager.contrast_limits)
    dtype = property(lambda self: np.float32)
    gamma = property(lambda self: 1.0)
    # categorical colormaps are not supported (as in vispy)
    colormap = property(lambda self: self.color_manager.continuous_colormap)


class PygfxColorBarOverlay(PygfxCanvasOverlay):
    _base_box = True

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.x_size, self.y_size = 50.0, 250.0
        self.content = gfx.Group()
        self.gradient = gfx.Mesh(
            gfx.Geometry(positions=np.zeros((3, 3), np.float32), indices=np.zeros((1, 3), np.int32),
                         colors=np.zeros((3, 4), np.float32)),
            _overlay_material(gfx.MeshBasicMaterial(color_mode='vertex', side='both')),
        )
        self.outline = _line('white', 1)
        self.major = _line('white', 2, segments=True)
        self.minor = _line('white', 2, segments=True)
        self.labels = gfx.Group()
        self.content.add(self.gradient, self.outline, self.major, self.minor, self.labels)
        self.node.add(self.content)

        if self.overlay.colormanager_attribute is not None:
            color_manager = getattr(self.layer, self.overlay.colormanager_attribute)
            self.source: Any = _ColorManagerSource(color_manager)
            self._on(color_manager.events.contrast_limits, self._on_data_change)
            self._on(color_manager.events.continuous_colormap, self._on_data_change)
        else:
            self.source = _IntensitySource(self.layer)
            for name in ('colormap', 'contrast_limits', 'gamma'):
                self._on(getattr(self.layer.events, name), self._on_data_change)
        ev = self.overlay.events
        for signal in (ev.size, ev.tick_length, ev.font_size, ev.box, ev.box_color, ev.color,
                       self.viewer.canvas.events.background_color):
            self._on(signal, self._on_data_change)
        self.reset()

    def _clim(self) -> tuple[float, float] | None:
        clim = self.source.contrast_limits
        if clim is None:
            return None
        return tuple(_coerce_contrast_limits(clim).contrast_limits)

    def _should_be_visible(self) -> bool:
        # categorical color managers have no contrast limits: nothing to show
        return super()._should_be_visible() and self._clim() is not None

    def _gradient_colors(self, clim: tuple[float, float]) -> np.ndarray:
        values = np.linspace(clim[1], clim[0], _TEXTURE_SIZE)  # top row is the max
        dtype = np.dtype(self.source.dtype)
        if np.issubdtype(dtype, np.integer) or np.issubdtype(dtype, np.bool_):
            values = values.round()
        span = clim[1] - clim[0]
        norm = np.clip((values - clim[0]) / span if span else np.zeros_like(values), 0, 1)
        norm = norm ** float(self.source.gamma)
        return np.asarray(self.source.colormap.map(norm), np.float32)

    def _set_gradient(self, clim: tuple[float, float], width: float, height: float, top: float) -> None:
        # one flat quad per row, like vispy's nearest-sampled image
        n = _TEXTURE_SIZE
        edges = top + np.linspace(0, height, n + 1)
        y0, y1 = edges[:-1], edges[1:]
        positions = np.zeros((n, 4, 3), np.float32)
        positions[:, :, 0] = [0, width, width, 0]
        positions[:, 0, 1] = positions[:, 1, 1] = y0
        positions[:, 2, 1] = positions[:, 3, 1] = y1
        base = 4 * np.arange(n)[:, None]
        faces = np.concatenate([base + [0, 1, 2], base + [0, 2, 3]]).astype(np.int32)
        colors = np.repeat(gfx_mesh_color(self._gradient_colors(clim)), 4, axis=0)
        self.gradient.geometry = gfx.Geometry(
            positions=positions.reshape(-1, 3), indices=faces, colors=colors
        )

    def _on_data_change(self, event: Any = None) -> None:
        self._on_visible_change()
        clim = self._clim()
        if clim is None:
            return
        color = self.overlay.color if self.overlay.color is not None else self._get_fgcolor()
        rgba = tuple(_rgba(color))
        font_px = self._font_size() * PT_TO_PX
        width, height = (float(s) for s in self.overlay.size)
        tick_length = float(self.overlay.tick_length)

        major, minor, labels = _ticks(clim, height)
        texts = list(self.labels.children)
        for text in texts[len(labels):]:
            self.labels.remove(text)
        for _ in range(len(texts), len(labels)):
            text = _text(anchor='middle-left')
            text.local.scale_y = -1  # upright under the y-down camera
            self.labels.add(text)
        line_height = font_px * 1.2
        top = line_height / 2  # room for the top label to not spill out
        lo, hi = sorted(clim)

        def y_of(values: np.ndarray) -> np.ndarray:
            frac = (np.asarray(values, float) - lo) / (hi - lo) if hi > lo else np.zeros(len(values))
            return top + height * (1 - frac)

        text_width = 0.0
        for text, label, y in zip(self.labels.children, labels, y_of(major), strict=True):
            text.set_text(label)
            text.font_size = font_px
            text.material.color = rgba
            text.local.position = (width + tick_length + _TICK_LABEL_MARGIN, float(y), 0)
            text_width = max(text_width, _text_size(text)[0])

        self._set_gradient(clim, width, height, top)
        _set_line(self.outline, np.array([[0, top], [0, top + height], [width, top + height],
                                          [width, top], [0, top]], float))
        for line, values, length in ((self.major, major, tick_length), (self.minor, minor, tick_length / 2)):
            ys = y_of(values)
            segs = np.zeros((2 * len(ys), 2))
            segs[0::2, 0], segs[1::2, 0] = width, width + length
            segs[0::2, 1] = segs[1::2, 1] = ys
            _set_line(line, segs)
        for line in (self.outline, self.major, self.minor):
            line.material.color = rgba

        self.x_size = width + tick_length + text_width + _TICK_LABEL_MARGIN
        self.y_size = height + line_height
        self._on_opacity_change()
        self._on_position_change()

    def _on_font_size_change(self) -> None:
        self._on_data_change()

    def reset(self) -> None:
        super().reset()
        self._on_data_change()


__all__ = ['PygfxColorBarOverlay']
