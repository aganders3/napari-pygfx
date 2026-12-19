"""Labels editing overlays: polygon and brush stroke (port of
napari._vispy.overlays.labels_{polygon,brush_stroke}).

These overlays also implement the tools' mouse interaction, which is pure
model logic on the vispy classes (it only touches the napari layer and
overlay models). Rather than copy it, the pygfx classes borrow those
methods, so behaviour stays identical; only the drawing is ported. (A
future napari seam could move this logic onto the models.)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pygfx as gfx

from napari._vispy.overlays.labels_brush_stroke import VispyLabelsBrushStrokeOverlay as _VispyBrush
from napari._vispy.overlays.labels_polygon import VispyLabelsPolygonOverlay as _VispyPolygon
from napari.settings import get_settings
from napari_pygfx.overlays._base import PygfxBaseOverlay, _line, _overlay_material, _set_line
from napari_pygfx.utils import gfx_color


def _to_tile(layer: Any, points: np.ndarray) -> np.ndarray:
    """Data -> texture coordinates, when the labels are downsampled for display."""
    tile2data = layer._transforms['tile2data']
    if hasattr(tile2data, 'scale') and not np.allclose(tile2data.scale, 1.0):
        return np.asarray(tile2data.inverse(points), float)
    return points


def _triangulate(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from napari.layers.shapes._shapes_utils import (
        is_collinear,
        triangulate_face,
        triangulate_face_vispy,
    )

    if len(xy) < 3 or is_collinear(xy):
        return np.zeros((0, 2)), np.zeros((0, 3), np.int32)
    try:
        vertices, triangles = triangulate_face(xy, triangulate_face_vispy)
    except Exception:  # noqa: BLE001 - e.g. self-intersecting while drawing
        k = np.arange(1, len(xy) - 1)
        vertices, triangles = xy, np.column_stack([np.zeros_like(k), k, k + 1])
    return np.asarray(vertices, float), np.asarray(triangles, np.int32)


class PygfxLabelsPolygonOverlay(PygfxBaseOverlay):
    """Polygon being drawn with the Labels polygon tool (2D)."""

    _NODE_SIZE = 8.0

    # mouse interaction, shared with vispy
    _on_completion_radius_settings_change = _VispyPolygon._on_completion_radius_settings_change
    _on_mouse_move = _VispyPolygon._on_mouse_move
    _on_mouse_press = _VispyPolygon._on_mouse_press
    _on_mouse_double_click = _VispyPolygon._on_mouse_double_click
    _get_mouse_coordinates = _VispyPolygon._get_mouse_coordinates
    _dims_displayed = _VispyPolygon._dims_displayed
    _num_points = _VispyPolygon._num_points

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.fill = gfx.Mesh(
            gfx.Geometry(positions=np.zeros((3, 3), np.float32), indices=np.zeros((1, 3), np.int32)),
            _overlay_material(gfx.MeshBasicMaterial(color=(1, 1, 1, 0), side='both')),
        )
        self.border = _line('white', 1)
        self.nodes = gfx.Points(
            gfx.Geometry(positions=np.zeros((1, 3), np.float32)),
            _overlay_material(gfx.PointsMarkerMaterial(
                marker='circle', size=self._NODE_SIZE, size_space='screen', color='white',
                edge_color='black', edge_width=1.0, edge_mode='inner',
            )),
        )
        self.fill.render_order, self.border.render_order, self.nodes.render_order = 0, 1, 2
        self.node.add(self.fill, self.border, self.nodes)
        self._first_point_pos = np.zeros(2)

        self._on(self.overlay.events.points, self._on_points_change)
        self._on(self.overlay.events.enabled, self._on_enabled_change)
        for name in ('selected_label', 'colormap', 'opacity'):
            self._on(getattr(self.layer.events, name), self._update_color)
        if self._interactive:
            self.layer.mouse_move_callbacks.append(self._on_mouse_move)
            self.layer.mouse_drag_callbacks.append(self._on_mouse_press)
            self.layer.mouse_double_click_callbacks.append(self._on_mouse_double_click)
            self._on_completion_radius_settings_change()
            self._on(get_settings().experimental.events.completion_radius,
                     self._on_completion_radius_settings_change)
        self.reset()
        self._update_color()

    def _on_enabled_change(self, event: Any = None) -> None:
        if self.overlay.enabled:
            self._on_points_change()

    def _on_points_change(self, event: Any = None) -> None:
        n = len(self.overlay.points)
        if n:
            points = _to_tile(self.layer, np.array(self.overlay.points, float))
            xy = points[:, list(self._dims_displayed)[::-1]]
        else:
            xy = np.empty((0, 2))
        if n > 2:
            vertices, triangles = _triangulate(xy)
            self.fill.visible = len(triangles) > 0
            if self.fill.visible:
                self.fill.geometry = gfx.Geometry(
                    positions=np.column_stack([vertices, np.zeros(len(vertices))]).astype(np.float32),
                    indices=triangles,
                )
            _set_line(self.border, np.vstack([xy, xy[:1]]))
            self.border.visible = True
        else:
            self.fill.visible = False
            self.border.visible = n == 2
            if n == 2:
                _set_line(self.border, xy)
        self.nodes.visible = n > 0
        if n:
            self.nodes.geometry = gfx.Geometry(
                positions=np.column_stack([xy, np.zeros(n)]).astype(np.float32)
            )
        self.canvas.update()

    def _set_color(self, color: Any) -> None:
        self.fill.material.color = tuple(gfx_color(color))
        self.border.material.color = tuple(gfx_color(tuple(color[:3]) + (1,)))  # always opaque
        self.canvas.update()

    def _update_color(self, event: Any = None) -> None:
        layer = self.layer
        if layer._selected_label == layer.colormap.background_value:
            self._set_color((1, 0, 0, 0))
        else:
            self._set_color(layer._selected_color.tolist()[:3] + [layer.opacity])

    def _on_opacity_change(self, event: Any = None) -> None:
        super()._on_opacity_change()
        self.fill.material.opacity = float(self.overlay.opacity)

    def reset(self) -> None:
        super().reset()
        self._on_points_change()

    def close(self) -> None:
        if self._interactive:
            for callbacks, callback in (
                (self.layer.mouse_move_callbacks, self._on_mouse_move),
                (self.layer.mouse_drag_callbacks, self._on_mouse_press),
                (self.layer.mouse_double_click_callbacks, self._on_mouse_double_click),
            ):
                if callback in callbacks:
                    callbacks.remove(callback)
        super().close()


class PygfxLabelsBrushStrokeOverlay(PygfxBaseOverlay):
    """Encircle-and-fill brush stroke: a red circle around the stroke's start."""

    # mouse interaction, shared with vispy
    _on_enabled_change = _VispyBrush._on_enabled_change
    _on_mouse_press = _VispyBrush._on_mouse_press
    _start_stroke = _VispyBrush._start_stroke
    _on_mouse_move = _VispyBrush._on_mouse_move
    _paint_to = _VispyBrush._paint_to
    _is_at_start = _VispyBrush._is_at_start
    _complete = _VispyBrush._complete
    _reset_stroke_state = _VispyBrush._reset_stroke_state
    _dims_displayed = _VispyBrush._dims_displayed

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.circle = _line((1, 0, 0, 1), 1)
        self.node.add(self.circle)
        self._stroke_points: list = []
        self._last_coord = None
        self._has_left = False
        for name in ('active', 'center', 'radius'):
            self._on(getattr(self.overlay.events, name), self._on_geometry_change)
        if self._interactive:
            self._on(self.overlay.events.enabled, self._on_enabled_change)
            self.layer.mouse_move_callbacks.append(self._on_mouse_move)
            self.layer.mouse_drag_callbacks.append(self._on_mouse_press)
        self.reset()

    def _on_geometry_change(self, event: Any = None) -> None:
        if not self.overlay.active:
            self.circle.visible = False
            self.canvas.update()
            return
        dd = list(self._dims_displayed)
        center = np.array(self.overlay.center, dtype=float)
        radius = np.full(2, float(self.overlay.radius))  # (x, y)
        tile2data = self.layer._transforms['tile2data']
        if hasattr(tile2data, 'scale') and not np.allclose(tile2data.scale, 1.0):
            center = np.asarray(tile2data.inverse(center), dtype=float)
            scale = np.abs(np.asarray(tile2data.scale))[dd]
            radius = radius / scale[::-1]
        cx, cy = center[dd][::-1]
        t = np.linspace(0, 2 * np.pi, 97)
        _set_line(self.circle, np.column_stack([cx + radius[0] * np.cos(t), cy + radius[1] * np.sin(t)]))
        self.circle.visible = True
        self.canvas.update()

    def reset(self) -> None:
        super().reset()
        self._on_geometry_change()

    def close(self) -> None:
        if self._interactive:
            for callbacks, callback in (
                (self.layer.mouse_move_callbacks, self._on_mouse_move),
                (self.layer.mouse_drag_callbacks, self._on_mouse_press),
            ):
                if callback in callbacks:
                    callbacks.remove(callback)
        super().close()


__all__ = ['PygfxLabelsBrushStrokeOverlay', 'PygfxLabelsPolygonOverlay']
