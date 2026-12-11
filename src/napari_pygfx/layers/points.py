"""Points layer adapter (port of napari._vispy.layers.points)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pygfx as gfx

from napari.settings import get_settings
from napari_pygfx.layers._text import LayerText
from napari_pygfx.layers.base import PygfxBaseLayer
from napari_pygfx.shaders import NapariPointsMaterial
from napari_pygfx.utils import OVERLAY_RENDER_QUEUE, blending_config, gfx_color

# napari symbol -> pygfx marker. pygfx has no hbar/vbar/arrow/clobber/
# tailed_arrow/star; those map to the closest built-in shape.
SYMBOLS = {
    'disc': 'circle', 'o': 'circle',
    'ring': 'ring',
    'square': 'square', 's': 'square',
    'diamond': 'diamond', 'd': 'diamond',
    'cross': 'plus', '+': 'plus',
    'x': 'cross',
    'triangle_up': 'triangle_up', '^': 'triangle_up',
    'triangle_down': 'triangle_down', 'v': 'triangle_down',
    'star': 'asterisk6', '*': 'asterisk6',
    'arrow': 'triangle_right', '->': 'triangle_right',
    'tailed_arrow': 'triangle_right', '>': 'triangle_right',
    'clobber': 'club',
    'hbar': 'tick_left', '-': 'tick_left',
    'vbar': 'tick', '|': 'tick',
}


def marker_ints(symbols: Any) -> np.ndarray:
    return np.array(
        [int(gfx.MarkerInt[SYMBOLS.get(str(s), 'circle')]) for s in symbols], np.int32
    )


def _xyz(data: np.ndarray) -> np.ndarray:
    pos = np.asarray(data, np.float32)[:, ::-1]
    if pos.shape[1] < 3:
        pos = np.column_stack([pos, np.zeros((len(pos), 3 - pos.shape[1]), np.float32)])
    return np.ascontiguousarray(pos)


def _make_points(aa: bool = True) -> gfx.Points:
    mat = NapariPointsMaterial(
        marker_mode='vertex', size_mode='vertex', size_space='world',
        color_mode='vertex', edge_color_mode='vertex', aa=aa,
    )
    geo = gfx.Geometry(
        positions=np.zeros((1, 3), np.float32), sizes=np.zeros(1, np.float32),
        colors=np.zeros((1, 4), np.float32), edge_colors=np.zeros((1, 4), np.float32),
        edge_widths=np.zeros(1, np.float32), markers=np.zeros(1, np.int32),
    )
    return gfx.Points(geo, mat)


def _set_points(obj: gfx.Points, pos: np.ndarray, sizes: Any, face: Any, edge: Any, edge_widths: Any, symbols: Any) -> None:
    n = len(pos)
    obj.geometry = gfx.Geometry(
        positions=_xyz(pos),
        sizes=np.ascontiguousarray(np.broadcast_to(np.asarray(sizes, np.float32), (n,))),
        colors=np.ascontiguousarray(np.broadcast_to(gfx_color(face), (n, 4))),
        edge_colors=np.ascontiguousarray(np.broadcast_to(gfx_color(edge), (n, 4))),
        edge_widths=np.ascontiguousarray(np.broadcast_to(np.asarray(edge_widths, np.float32), (n,))),
        markers=marker_ints(symbols if len(symbols) == n else list(symbols) * n),
    )


class PygfxPointsLayer(PygfxBaseLayer):
    def __init__(self, layer: Any, **kwargs: Any) -> None:
        super().__init__(layer, **kwargs)
        self.markers = _make_points()
        self.selection = _make_points()
        self.highlight_lines = gfx.Line(
            gfx.Geometry(positions=np.full((2, 3), np.nan, np.float32)),
            gfx.LineSegmentMaterial(thickness=1, color='white', aa=True),
        )
        self.text = LayerText()
        self.node.add(self.markers, self.selection, self.highlight_lines, self.text.node)

        ev = self.layer.events
        for name in ('symbol', 'border_width', 'border_width_is_relative', 'border_color', 'face_color'):
            getattr(ev, name).connect(self._on_data_change)
        for coll in (self.layer._border.events, self.layer._face.events):
            coll.colors.connect(self._on_data_change)
            coll.color_properties.connect(self._on_data_change)
        ev.highlight.connect(self._on_highlight_change)
        self.layer.text.events.connect(self._on_text_change)
        ev.shading.connect(self._on_shading_change)
        ev.antialiasing.connect(self._on_antialiasing_change)
        ev.canvas_size_limits.connect(self._on_canvas_size_limits_change)
        self._on_data_change()

    def _on_data_change(self) -> None:
        layer = self.layer
        if len(layer._view_indices) == 0:
            self.markers.visible = False
        else:
            self.markers.visible = True
            scale = abs(layer.scale[-1])
            size = np.asarray(layer._view_size, np.float32) * scale
            width = np.asarray(layer._view_border_width, np.float32)
            if layer.border_width_is_relative:
                edge = width * size
            else:
                edge = np.minimum(width * scale, size)
            _set_points(
                self.markers, layer._view_data, size, layer._view_face_color,
                layer._view_border_color, edge, [str(s) for s in layer._view_symbol],
            )
        self.reset()

    def _on_highlight_change(self) -> None:
        layer = self.layer
        hl = get_settings().appearance.highlight
        color = tuple(hl.highlight_color)
        scale = abs(layer.scale[-1])
        if len(layer._highlight_index) > 0:
            idx = layer._view_indices[layer._highlight_index]
            data = layer.data[np.ix_(idx, layer._slice_input.displayed)]
            size = np.asarray(layer._view_size_with_border[layer._highlight_index], np.float32) * scale
            edge = np.minimum(hl.highlight_thickness * layer.scale_factor, size) * 2
            _set_points(
                self.selection, np.atleast_2d(data), size, (0, 0, 0, 0), color, edge,
                [str(s) for s in layer.symbol[idx]],
            )
            self.selection.visible = True
        else:
            self.selection.visible = False

        box = layer._highlight_box
        if box is None or 0 in box.shape:
            self.highlight_lines.visible = False
        else:
            pos = np.asarray(box, float)
            if pos.shape[1] == 2:
                pos = np.pad(pos, ((0, 0), (1, 0)))
            segs = np.repeat(pos, 2, axis=0)[1:-1]
            self.highlight_lines.geometry = gfx.Geometry(positions=_xyz(segs))
            self.highlight_lines.material.color = tuple(gfx_color(color))
            self.highlight_lines.material.thickness = float(hl.highlight_thickness)
            self.highlight_lines.visible = True
        self.update()

    def _on_text_change(self, event: Any = None) -> None:
        if event is not None and event.type == 'values':
            return
        self.text.update(self.layer, self._default_font_size, self.order)
        self.update()

    def _on_font_size_change(self) -> None:
        self._on_text_change()

    def _on_blending_change(self, event: Any = None) -> None:
        super()._on_blending_change()
        # selection widgets draw on top without depth (vispy: translucent_no_depth)
        for obj in (self.selection, self.highlight_lines):
            config, _ = blending_config('translucent_no_depth', False)
            obj.material.alpha_config = config
            obj.material.depth_test = False
            obj.material.render_queue = OVERLAY_RENDER_QUEUE

    def visual_objects(self) -> list[gfx.WorldObject]:
        return [self.markers]

    def _on_antialiasing_change(self) -> None:
        aa = float(self.layer.antialiasing) > 0
        self.markers.material.aa = aa
        self.selection.material.aa = aa
        self.update()

    def _on_shading_change(self) -> None:
        # TODO: spherical shading needs a lit-sphere fragment variant.
        self.update()

    def _on_canvas_size_limits_change(self) -> None:
        lo, hi = (0, 0) if len(self.layer.data) == 0 else self.layer.canvas_size_limits
        thick = get_settings().appearance.highlight.highlight_thickness
        self.markers.material.set_size_limits(lo, hi)
        self.selection.material.set_size_limits(lo + thick, hi + thick)
        self.update()

    def _apply_order(self) -> None:
        super()._apply_order()
        self.selection.render_order = self.order + 0.25
        self.highlight_lines.render_order = self.order + 0.25

    def reset(self) -> None:
        super().reset()
        self._on_text_change()
        self._on_highlight_change()
        self._on_antialiasing_change()
        self._on_canvas_size_limits_change()

    def close(self) -> None:
        self.layer.text.events.disconnect(self._on_text_change)
        super().close()
