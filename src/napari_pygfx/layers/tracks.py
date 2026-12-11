"""Tracks layer adapter (port of napari._vispy.layers.tracks).

Time fading runs in WGSL (``NapariTracksMaterial``): each vertex's time is
carried in the colour alpha channel and turned into an alpha per fragment.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pygfx as gfx

from napari_pygfx.layers.base import PygfxBaseLayer
from napari_pygfx.shaders import NapariTracksMaterial
from napari_pygfx.utils import gfx_color


def polyline_with_breaks(pos: np.ndarray, connex: np.ndarray | None, extra: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """vispy-style (pos, bool connect) -> pygfx polyline with NaN breaks.

    ``extra`` is a per-vertex (N, k) array carried along (here: colours).
    """
    pos = np.asarray(pos, np.float32)
    extra = np.asarray(extra, np.float32)
    if connex is None:
        connex = np.ones(len(pos), bool)
    connex = np.asarray(connex, bool)
    breaks = np.flatnonzero(~connex[:-1]) + 1  # start a new strip after each unconnected vertex
    out_pos = np.insert(pos, breaks, np.nan, axis=0)
    out_extra = np.insert(extra, breaks, 0.0, axis=0)
    return np.ascontiguousarray(out_pos), np.ascontiguousarray(out_extra)


class PygfxTracksLayer(PygfxBaseLayer):
    def __init__(self, layer: Any, **kwargs: Any) -> None:
        super().__init__(layer, **kwargs)
        self.tracks = gfx.Line(gfx.Geometry(positions=np.full((2, 3), np.nan, np.float32), colors=np.zeros((2, 4), np.float32)),
                               NapariTracksMaterial(thickness=2, thickness_space='screen', aa=True))
        self.graph = gfx.Line(gfx.Geometry(positions=np.full((2, 3), np.nan, np.float32), colors=np.zeros((2, 4), np.float32)),
                              NapariTracksMaterial(thickness=2, thickness_space='screen', aa=True))
        self.labels = gfx.MultiText(font_size=12, screen_space=True, anchor='middle-left',
                                    material=gfx.TextMaterial(color='white', aa=True))
        self.node.add(self.tracks, self.graph, self.labels)
        ev = self.layer.events
        for name in ('tail_width', 'tail_length', 'head_length', 'display_id', 'display_tail',
                     'display_graph', 'color_by', 'colormap'):
            getattr(ev, name).connect(self._on_appearance_change)
        ev.hide_completed_tracks.connect(self._on_tracks_change)
        ev.rebuild_tracks.connect(self._on_tracks_change)
        ev.rebuild_graph.connect(self._on_graph_change)
        self.reset()
        self._on_data_change()

    def visual_objects(self) -> list[gfx.WorldObject]:
        return [self.tracks, self.graph]

    def _time_uniforms(self) -> None:
        current = self.layer.current_time
        current = float(current) if current is not None else 0.0
        for obj in (self.tracks, self.graph):
            obj.material.set_time(current, self.layer.tail_length, self.layer.head_length, self.layer.use_fade)

    def _on_data_change(self) -> None:
        self._time_uniforms()
        if self.labels.visible:
            self._update_labels()
        if self.layer.hide_completed_tracks:
            self._on_tracks_change()
        self._on_matrix_change()
        self.update()

    def _update_labels(self) -> None:
        text, pos = self.layer.track_labels
        if not text:
            self.labels.set_text_block_count(0)
            return
        pos = np.asarray(pos, float)
        self.labels.set_text_block_count(len(text))
        for i, (t, p) in enumerate(zip(text, pos, strict=False)):
            block = self.labels.get_text_block(i)
            block.set_text(str(t))
            block.set_position(*p[:3])

    def _on_appearance_change(self) -> None:
        self._time_uniforms()
        self.tracks.visible = bool(self.layer.display_tail)
        self.labels.visible = bool(self.layer.display_id)
        self.graph.visible = bool(self.layer.display_graph)
        for obj in (self.tracks, self.graph):
            obj.material.thickness = float(self.layer.tail_width)
        self._on_tracks_change()
        if self.labels.visible:
            self._update_labels()

    def _set_line(self, obj: gfx.Line, pos: Any, connex: Any, colors: np.ndarray, times: Any) -> None:
        if pos is None or len(pos) == 0:
            obj.visible = False
            return
        rgba = gfx_color(colors).copy()
        rgba[:, 3] = np.asarray(times, np.float32)  # alpha channel carries time
        p, c = polyline_with_breaks(pos, connex, rgba)
        obj.geometry = gfx.Geometry(positions=p, colors=c)

    def _on_tracks_change(self) -> None:
        self._time_uniforms()
        layer = self.layer
        colors = layer.track_colors
        if colors is None or layer._view_data is None:
            return
        self._set_line(self.tracks, layer._view_data, layer.track_connex, np.asarray(colors), layer.track_times)
        self.tracks.visible = bool(layer.display_tail)
        self._on_matrix_change()

    def _on_graph_change(self) -> None:
        layer = self.layer
        if layer._view_graph is None:
            self.graph.visible = False
            self.update()
            return
        n = len(layer._view_graph)
        self._set_line(self.graph, layer._view_graph, layer.graph_connex, np.ones((n, 4), np.float32), layer.graph_times)
        self.graph.visible = bool(layer.display_graph)
        self._on_matrix_change()

    def reset(self) -> None:
        super().reset()
        self._on_appearance_change()
        self._on_tracks_change()
        self._on_graph_change()
