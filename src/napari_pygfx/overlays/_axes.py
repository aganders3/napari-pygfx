"""Scene and canvas axes (port of napari._vispy.overlays.{scene,canvas}_axes
and napari._vispy.visuals.axes)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pygfx as gfx

from napari.utils.colormaps.standardize_color import transform_color
from napari.utils.theme import get_theme
from napari_pygfx.camera import camera_frame_xyz
from napari_pygfx.overlays._base import (
    PT_TO_PX,
    PygfxBaseOverlay,
    PygfxCanvasOverlay,
    _line,
    _overlay_material,
    _rgba,
    _set_line,
    _text,
)

# CMYRGB for 6 axes, in x, y, z, ... order (napari._vispy.visuals.axes)
AXES_COLORS = [
    [0, 1, 1, 1],
    [1, 0, 1, 1],
    [1, 1, 0, 1],
    [1, 0, 0, 1],
    [0, 1, 0, 1],
    [0, 0, 1, 1],
]
_ARROW_SEGMENTS = 32


def _dashed_line(num_dashes: int, axis: int) -> np.ndarray:
    ends = np.linspace(0, 1, num_dashes * 2)
    line = np.zeros((2 * num_dashes, 3))
    line[:, axis] = ends
    return line


def _axis_line(axis: int, dashed: bool) -> np.ndarray:
    """Segment pairs for one axis; dashing as in vispy (x solid, y 4, z 8)."""
    if dashed and axis > 0:
        return _dashed_line(4 * axis, axis)
    line = np.zeros((2, 3))
    line[1, axis] = 1
    return line


def _arrow_head(axis: int) -> tuple[np.ndarray, np.ndarray]:
    """Cone from a 0.1-radius ring at 0.9 to the tip at 1.02 along ``axis``."""
    t = np.linspace(0, 2 * np.pi, _ARROW_SEGMENTS, endpoint=False)
    others = [i for i in range(3) if i != axis]
    vertices = np.zeros((_ARROW_SEGMENTS + 1, 3), np.float32)
    vertices[0, axis] = 1.02
    vertices[1:, axis] = 0.9
    vertices[1:, others[0]] = 0.1 * np.cos(t)
    vertices[1:, others[1]] = 0.1 * np.sin(t)
    k = np.arange(1, _ARROW_SEGMENTS + 1)
    faces = np.column_stack([np.zeros_like(k), k, k % _ARROW_SEGMENTS + 1]).astype(np.int32)
    return vertices, faces


class AxesVisual:
    """Unit axes along world x, y (and z), with arrowheads and labels.

    Labels are screen-space (constant pixel size), like vispy's text.
    """

    def __init__(self) -> None:
        self.node = gfx.Group(name='axes')
        self.lines: list[gfx.Line] = []
        self.arrows: list[gfx.Mesh] = []
        self.texts: list[gfx.Text] = []
        for axis in range(3):
            line = _line('white', 3, segments=True)
            vertices, faces = _arrow_head(axis)
            arrow = gfx.Mesh(
                gfx.Geometry(positions=vertices, indices=faces),
                _overlay_material(gfx.MeshBasicMaterial(color='white', side='both')),
            )
            text = _text(anchor='middle-center', screen_space=True)
            self.node.add(line, arrow, text)
            self.lines.append(line)
            self.arrows.append(arrow)
            self.texts.append(text)

    def set_data(
        self,
        reversed_axes: list[int],
        colored: bool,
        bg_color: Any,
        dashed: bool,
        arrows: bool,
        text_offset: float = 0.3,
    ) -> None:
        ndisplay = len(reversed_axes)
        if colored:
            colors = [AXES_COLORS[ra % len(AXES_COLORS)] for ra in reversed_axes]
        else:
            # as_hex avoids a warning for theme colors with values above 1
            bg = transform_color(bg_color.as_hex() if hasattr(bg_color, 'as_hex') else bg_color)[0]
            color = np.subtract(1, bg)
            color[-1] = bg[-1]
            colors = [color] * ndisplay
        for axis in range(3):
            shown = axis < ndisplay
            self.lines[axis].visible = shown
            self.arrows[axis].visible = shown and arrows
            self.texts[axis].visible = shown and self.texts[axis].visible
            if not shown:
                continue
            rgba = tuple(_rgba(colors[axis]))
            _set_line(self.lines[axis], _axis_line(axis, dashed))
            self.lines[axis].material.color = rgba
            self.arrows[axis].material.color = rgba
            self.texts[axis].material.color = rgba
            self.texts[axis].local.position = tuple(np.eye(3)[axis] * (1 + text_offset))
        self._ndisplay = ndisplay

    def set_labels(self, labels: list[str], visible: bool) -> None:
        for axis, text in enumerate(self.texts):
            shown = axis < len(labels)
            text.set_text(labels[axis] if shown and labels[axis] else ' ')
            text.visible = shown and visible

    def set_font_size(self, font_size_pt: float) -> None:
        for text in self.texts:
            text.font_size = float(font_size_pt) * PT_TO_PX


def _axes_data(viewer: Any) -> tuple[list[int], list[str]]:
    """Reversed axis indices (for coloring) and labels, in xyz order."""
    axes = viewer.dims.displayed[::-1]
    reversed_axes = [viewer.dims.ndim - 1 - a for a in axes]
    labels = [viewer.dims.axis_labels[a] for a in axes]
    return reversed_axes, labels


# ---------------------------------------------------------------------------
class PygfxSceneAxesOverlay(PygfxBaseOverlay):
    """Axes at the world origin, a constant size on screen."""

    _target_length = 80  # canvas pixels

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.axes = AxesVisual()
        self.node.add(self.axes.node)
        ev = self.overlay.events
        for signal in (ev.colored, ev.dashed, ev.arrows, ev.labels, self.viewer.events.theme,
                       self.viewer.dims.events.order, self.viewer.dims.events.range,
                       self.viewer.dims.events.ndisplay, self.viewer.dims.events.axis_labels):
            self._on(signal, self._on_data_change)
        self._on(ev.font_size, self._on_font_size_change)
        self._on(self.viewer.scene.camera.events.zoom, self._on_zoom_change)
        self.reset()

    def _on_data_change(self, event: Any = None) -> None:
        reversed_axes, labels = _axes_data(self.viewer)
        self.axes.set_labels(labels, self.overlay.labels)
        self.axes.set_data(
            reversed_axes=reversed_axes,
            colored=self.overlay.colored,
            bg_color=get_theme(self.viewer.theme).canvas,
            dashed=self.overlay.dashed,
            arrows=self.overlay.arrows,
        )
        self._on_opacity_change()

    def _on_font_size_change(self, event: Any = None) -> None:
        self.axes.set_font_size(self._font_size())
        self.canvas.update()

    def _on_zoom_change(self, event: Any = None) -> None:
        scale = self._target_length / max(float(self.viewer.scene.camera.zoom), 1e-12)
        self.node.local.scale = (scale, scale, scale)
        self.canvas.update()

    def reset(self) -> None:
        super().reset()
        self._on_data_change()
        self._on_zoom_change()


class PygfxCanvasAxesOverlay(PygfxCanvasOverlay):
    """Axes showing the camera orientation, in a small 3D view at a canvas corner.

    vispy nests a ViewBox with its own camera; here the axes live in their
    own scene, rendered with their own camera into the overlay's tiled
    rectangle after the screen-space overlays (so above the box).
    """

    has_viewport = True
    _base_box = True

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.axes = AxesVisual()
        self._scene = gfx.Scene()
        self._scene.add(self.axes.node)
        self._camera = gfx.PerspectiveCamera(fov=0, width=1, height=1, maintain_aspect=True)
        ev = self.overlay.events
        for signal in (ev.colored, ev.dashed, ev.arrows, ev.labels, self.viewer.events.theme,
                       self.viewer.dims.events.order, self.viewer.dims.events.ndisplay,
                       self.viewer.dims.events.axis_labels):
            self._on(signal, self._on_data_change)
        self._on(ev.size, self._on_size_change)
        self._on(ev.font_size, self._on_font_size_change)
        cam = self.viewer.scene.camera.events
        for signal in (cam.angles, cam.orientation, cam.orientation2d):
            self._on(signal, self._on_angles_change)
        self.reset()

    def _on_size_change(self, event: Any = None) -> None:
        # vispy uses 100 px in 2D and 170 px in 3D (room for the rotated
        # labels), both at 50 px per axis unit; this keeps that ratio and
        # scales it with ``overlay.size`` (default 100).
        size = float(self.overlay.size) * (1.7 if self.viewer.dims.ndisplay == 3 else 1.0)
        changed = (size, size) != (self.x_size, self.y_size)
        self.x_size = self.y_size = size
        if changed:
            self._on_position_change()

    def _on_data_change(self, event: Any = None) -> None:
        reversed_axes, labels = _axes_data(self.viewer)
        self.axes.set_labels(labels, self.overlay.labels)
        self.axes.set_data(
            reversed_axes=reversed_axes,
            colored=self.overlay.colored,
            bg_color=get_theme(self.viewer.theme).canvas,
            dashed=self.overlay.dashed,
            arrows=self.overlay.arrows,
            # the default spacing looks too tight in the 3D viewport
            text_offset=0.45 if len(reversed_axes) == 3 else 0.3,
        )
        self._on_opacity_change()
        self._on_angles_change()

    def _on_opacity_change(self, event: Any = None) -> None:
        super()._on_opacity_change()
        for obj in self.axes.node.iter():
            if getattr(obj, 'material', None) is not None:
                obj.material.opacity = float(self.overlay.opacity)

    def _on_font_size_change(self, event: Any = None) -> None:
        self.axes.set_font_size(self._font_size())
        self.canvas.update()

    def _on_angles_change(self, event: Any = None) -> None:
        self._on_size_change()
        ndisplay = self.viewer.dims.ndisplay
        frame = camera_frame_xyz(self.viewer.scene.camera, ndisplay)
        if ndisplay == 2:
            # origin towards the top-left so x (right) and y (down) fit
            center, extent = np.array([0.65, 0.65, 0.0]), 2.0
        else:
            center, extent = np.zeros(3), 3.4
        cam = self._camera
        cam.width = cam.height = extent
        m = np.eye(4)
        m[:3, 0] = frame['right']
        m[:3, 1] = frame['up']
        m[:3, 2] = frame['back']
        m[:3, 3] = center + frame['back'] * 10
        cam.local.matrix = m
        cam.depth_range = (1.0, 20.0)
        self.canvas.update()

    def draw_viewport(self, renderer: gfx.WgpuRenderer) -> None:
        if not self._should_be_visible() or self.x_size <= 0:
            return
        x, y = self.canvas_position
        renderer.render(self._scene, self._camera, rect=(x, y, self.x_size, self.y_size), flush=False)

    def reset(self) -> None:
        super().reset()
        self._on_data_change()
        self._on_font_size_change()


__all__ = ['AXES_COLORS', 'AxesVisual', 'PygfxCanvasAxesOverlay', 'PygfxSceneAxesOverlay']
