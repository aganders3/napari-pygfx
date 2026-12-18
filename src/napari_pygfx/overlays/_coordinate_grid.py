"""Coordinate grid (port of napari._vispy.overlays.coordinate_grid and
napari._vispy.visuals.coordinate_grid).

vispy's GridLines draws, in a fragment shader, 1-px lines at multiples of
powers of ten that fade in and out with the zoom. Here the same lines and
fading are built as line segments, clipped to the visible part of the plane
and rebuilt when the camera changes.
"""

from __future__ import annotations

from math import floor, log10
from typing import Any

import numpy as np
import pygfx as gfx

from napari.components.dims import RangeTuple
from napari.settings import get_settings
from napari.utils._units import compute_nice_ticks
from napari.utils.colormaps.standardize_color import transform_color
from napari_pygfx.overlays._base import (
    PT_TO_PX,
    PygfxBaseOverlay,
    _line,
    _overlay_material,
    _set_line,
    _text,
)
from napari_pygfx.utils import gfx_color

_MAX_ALPHA = 0.6  # vispy GridLines


def _level_alphas(px: float) -> tuple[float, list[float]]:
    """Base spacing and alpha of the lines at 10x, 100x and 1000x of it.

    ``px`` is the world size of a screen pixel. Same formula as vispy's
    GridLines shader (with its default scale of 1).
    """
    sx = 10.0 ** (floor(log10(px)) + 1)
    alphas = []
    for factor in (0.01, 0.1, 1.0):
        raw = min(factor * sx / px, _MAX_ALPHA)
        alphas.append(max((log10(raw) + 2) / 3, 0.0) if raw > 0 else 0.0)
    return sx, alphas


def _multiples(step: float, lo: float, hi: float) -> np.ndarray:
    return np.arange(np.ceil(lo / step), np.floor(hi / step) + 1) * step


class _Plane:
    """Grid lines of one plane, one line object per fading level."""

    def __init__(self, parent: gfx.Group) -> None:
        self.levels = [_line('white', 1, segments=True) for _ in range(3)]
        for line in self.levels:
            # behind data in 3D (the planes sit at the far bounds), but not
            # behind 2D layers on the same plane
            line.material = _overlay_material(line.material, depth_test=True)
            line.material.depth_compare = '<='
        parent.add(*self.levels)

    def hide(self) -> None:
        for line in self.levels:
            line.visible = False

    def set_lines(
        self,
        to_world: Any,
        u_range: tuple[float, float],
        v_range: tuple[float, float],
        window: tuple[tuple[float, float], tuple[float, float]],
        px: float,
        color: np.ndarray,
        opacity: float,
    ) -> None:
        (u0, u1), (v0, v1) = u_range, v_range
        if u0 > u1 or v0 > v1:
            self.hide()
            return
        (wu0, wu1), (wv0, wv1) = window
        sx, alphas = _level_alphas(px)
        for level, (line, alpha) in enumerate(zip(self.levels, alphas, strict=True)):
            step = sx * 10 ** (level + 1)
            us = _multiples(step, max(u0, wu0), min(u1, wu1))
            vs = _multiples(step, max(v0, wv0), min(v1, wv1))
            if level < 2:  # each line is drawn only at its coarsest level
                coarser = step * 10
                us = us[~np.isclose(np.round(us / coarser) * coarser, us)]
                vs = vs[~np.isclose(np.round(vs / coarser) * coarser, vs)]
            if alpha <= 0 or (len(us) + len(vs)) == 0:
                line.visible = False
                continue
            uv = np.concatenate([
                np.column_stack([np.repeat(us, 2), np.tile([v0, v1], len(us))]),
                np.column_stack([np.tile([u0, u1], len(vs)), np.repeat(vs, 2)]),
            ])
            _set_line(line, to_world(uv))
            rgba = np.array(color, float)
            rgba[3] *= alpha
            line.material.color = tuple(gfx_color(rgba))
            line.material.opacity = opacity
            line.visible = True


class PygfxCoordinateGridOverlay(PygfxBaseOverlay):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.planes = [_Plane(self.node) for _ in range(3)]
        self.tick_labels: list[gfx.MultiText] = []
        self.axis_labels: list[gfx.Text] = []
        for _ in range(3):
            ticks = gfx.MultiText(
                font_size=12, screen_space=True, anchor='middle-center',
                material=_overlay_material(gfx.TextMaterial(color='#fff', aa=True)),
            )
            label = _text(anchor='middle-center', screen_space=True)
            self.node.add(ticks, label)
            self.tick_labels.append(ticks)
            self.axis_labels.append(label)

        ev = self.overlay.events
        for signal in (ev.color, ev.axis_labels, ev.tick_labels, ev.font_size, ev.n_ticks,
                       self.viewer.dims.events.order, self.viewer.dims.events.range,
                       self.viewer.dims.events.ndisplay, self.viewer.dims.events.axis_labels,
                       self.viewer.events.theme, get_settings().appearance.events.theme,
                       self.viewer.canvas.events.background_color):
            self._on(signal, self._rebuild)
        cam = self.viewer.scene.camera.events
        for signal in (cam.angles, cam.orientation, cam.zoom, cam.center, cam.perspective,
                       self.viewer.canvas.events.size):
            self._on(signal, self._rebuild)
        self.reset()

    # napari dims are zyx; everything here is xyz
    def _ranges(self) -> list[RangeTuple]:
        return [self.viewer.dims.range[i] for i in self.viewer.dims.displayed[::-1]]

    def _axis_label_texts(self) -> list[str]:
        displayed = self.viewer.dims.displayed[::-1]
        labels = [self.viewer.dims.axis_labels[i] for i in displayed]
        units = self.viewer.layers.units
        if units is not None:
            # see https://pint.readthedocs.io/en/stable/user/formatting.html
            return [f'{lab} ({units[i]:~#P})' for lab, i in zip(labels, displayed, strict=True)]
        return labels

    def _on_unit_change(self) -> None:
        # called by the canvas when layer units change
        self._rebuild()

    def _on_font_size_change(self) -> None:
        self._rebuild()

    def _color(self) -> np.ndarray:
        color = self.overlay.color if self.overlay.color is not None else self._get_fgcolor()
        return np.array(transform_color(color)[0], float)

    def _view_is_flipped(self, ndisplay: int) -> tuple[bool, bool, bool]:
        if ndisplay == 3:
            view_direction = np.sign(self.viewer.scene.camera.view_direction)
            return tuple(bool(v) for v in (view_direction >= 0)[::-1])
        return (False, False, False)

    def _visible_window(self, ranges: list[RangeTuple]) -> list[tuple[float, float]]:
        """Per-axis world interval that can be on screen (generously)."""
        zoom = max(float(self.viewer.scene.camera.zoom), 1e-12)
        h, w = self.viewer.canvas.size
        reach = 2 * float(np.hypot(h, w)) / zoom
        center = np.asarray(self.viewer.scene.camera.center, float)[-len(ranges):][::-1]
        window = [(c - reach, c + reach) for c in center]
        if self.viewer.dims.ndisplay == 3 and self.viewer.scene.camera.perspective > 0:
            # under perspective, far parts of the planes show more
            window = [(r.start, r.stop) for r in ranges]
        return window + [(0.0, 0.0)] * (3 - len(window))

    def _rebuild(self, event: Any = None) -> None:
        if not self.node.visible:
            return
        ranges = self._ranges()
        ndisplay = len(ranges)
        if ndisplay == 2:
            ranges = [*ranges, RangeTuple(0, 0, 1)]
        flipped = self._view_is_flipped(ndisplay)
        far = [ranges[a][int(flipped[a])] for a in range(3)]
        color = self._color()
        opacity = float(self.overlay.opacity)
        zoom = max(float(self.viewer.scene.camera.zoom), 1e-12)
        px = 1.0 / zoom
        window = self._visible_window(ranges[:ndisplay])

        for axis, plane in enumerate(self.planes):
            nxt, prev = (axis + 1) % 3, (axis - 1) % 3
            # plane `axis` spans world axes (axis, next) at world[prev] = far[prev]
            if ndisplay == 2 and axis > 0:
                plane.hide()
                continue

            def to_world(uv: np.ndarray, axis: int = axis, nxt: int = nxt, prev: int = prev) -> np.ndarray:
                out = np.empty((len(uv), 3))
                out[:, axis], out[:, nxt], out[:, prev] = uv[:, 0], uv[:, 1], far[prev]
                return out

            plane.set_lines(
                to_world,
                (ranges[axis].start, ranges[axis].stop),
                (ranges[nxt].start, ranges[nxt].stop),
                (window[axis], window[nxt]),
                px, color, opacity,
            )
        self._set_labels(ranges, ndisplay, flipped, color, opacity, zoom)
        self.canvas.update()

    def _label_position(
        self, axis: int, along: float, ranges: list[RangeTuple], flipped: tuple[bool, ...], offset: float
    ) -> np.ndarray:
        """Same placement as vispy's CoordinateGrid (after plotly's)."""
        nxt, prev = (axis + 1) % 3, (axis - 1) % 3
        if flipped[nxt] ^ flipped[prev]:
            v, w = ranges[nxt].start - offset, ranges[prev].start - offset
        elif axis == 0:
            # special case so all labels are outside, on the same side
            v, w = ranges[nxt].start - offset, ranges[prev].stop + offset
        else:
            v, w = ranges[nxt].stop + offset, ranges[prev].start - offset
        pos = np.empty(3)
        pos[axis], pos[nxt], pos[prev] = along, v, w
        return pos

    def _set_labels(
        self, ranges: list[RangeTuple], ndisplay: int, flipped: tuple[bool, ...],
        color: np.ndarray, opacity: float, zoom: float,
    ) -> None:
        font_size = self._font_size()
        tick_offset = font_size * 2 / zoom  # vispy's magic numbers
        rgba = tuple(gfx_color(color))
        names = self._axis_label_texts()
        for axis in range(3):
            ticks, label = self.tick_labels[axis], self.axis_labels[axis]
            if axis >= ndisplay:
                ticks.visible = label.visible = False
                continue
            values, decimals = compute_nice_ticks(
                ranges[axis].start, ranges[axis].stop, target_ticks=self.overlay.n_ticks
            )
            ticks.visible = bool(self.overlay.tick_labels) and len(values) > 0
            if ticks.visible:
                ticks.set_text_block_count(len(values))
                for i, val in enumerate(values):
                    block = ticks.get_text_block(i)
                    block.set_text(np.format_float_positional(val, decimals, trim='-'))
                    block.set_position(*self._label_position(axis, val, ranges, flipped, tick_offset))
                ticks.font_size = font_size * PT_TO_PX
                ticks.material.color = rgba
                ticks.material.opacity = opacity
            label.visible = bool(self.overlay.axis_labels)
            if label.visible:
                label.set_text(names[axis] or ' ')
                mid = (ranges[axis].start + ranges[axis].stop) / 2
                label.local.position = tuple(self._label_position(axis, mid, ranges, flipped, tick_offset * 3))
                label.font_size = font_size * 1.5 * PT_TO_PX
                label.material.color = rgba
                label.material.opacity = opacity

    def _on_opacity_change(self, event: Any = None) -> None:
        self._rebuild()

    def _on_visible_change(self, event: Any = None) -> None:
        super()._on_visible_change()
        self._rebuild()

    def reset(self) -> None:
        super().reset()
        self._rebuild()


__all__ = ['PygfxCoordinateGridOverlay']
