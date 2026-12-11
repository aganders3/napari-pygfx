"""Shapes layer adapter (port of napari._vispy.layers.shapes).

napari triangulates shapes on the CPU, so this is a per-face coloured mesh
plus highlight meshes, vertex handles and a selection box.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pygfx as gfx

from napari.settings import get_settings
from napari_pygfx.layers._text import LayerText
from napari_pygfx.layers.base import PygfxBaseLayer
from napari_pygfx.shaders import NapariPointsMaterial
from napari_pygfx.utils import gfx_mesh_color, OVERLAY_RENDER_QUEUE, blending_config, gfx_color


def _xyz(v: np.ndarray, ndisplay: int) -> np.ndarray:
    v = np.asarray(v, np.float32)[:, ::-1]
    if v.shape[1] < 3:
        v = np.column_stack([v, np.zeros((len(v), 3 - v.shape[1]), np.float32)])
    return np.ascontiguousarray(v)


def _mesh(color_mode: str) -> gfx.Mesh:
    geo = gfx.Geometry(positions=np.zeros((3, 3), np.float32), indices=np.array([[0, 1, 2]], np.int32))
    if color_mode == 'face':
        geo.colors = gfx.Buffer(np.zeros((1, 4), np.float32))
    return gfx.Mesh(geo, gfx.MeshBasicMaterial(color_mode=color_mode, side='both'))


class PygfxShapesLayer(PygfxBaseLayer):
    def __init__(self, layer: Any, **kwargs: Any) -> None:
        super().__init__(layer, **kwargs)
        self.faces = _mesh('face')
        self.highlights = _mesh('uniform')
        self.vertices = gfx.Points(
            gfx.Geometry(positions=np.zeros((1, 3), np.float32), colors=np.zeros((1, 4), np.float32)),
            NapariPointsMaterial(marker='square', size_space='screen', color_mode='vertex', edge_mode='inner', aa=True),
        )
        self.box = gfx.Line(
            gfx.Geometry(positions=np.full((2, 3), np.nan, np.float32)),
            gfx.LineMaterial(thickness=1, color='white', aa=True),
        )
        self.text = LayerText()
        self.node.add(self.faces, self.highlights, self.vertices, self.box, self.text.node)
        for name in ('edge_width', 'edge_color', 'face_color'):
            getattr(self.layer.events, name).connect(self._on_data_change)
        self.layer.events.highlight.connect(self._on_highlight_change)
        self.layer.text.events.connect(self._on_text_change)
        self.reset()
        self._on_data_change()

    def visual_objects(self) -> list[gfx.WorldObject]:
        return [self.faces]

    def _on_data_change(self) -> None:
        mesh = self.layer._data_view._mesh
        faces, colors, verts = mesh.displayed_triangles, mesh.displayed_triangles_colors, mesh.vertices
        nd = self.layer._slice_input.ndisplay
        has_faces = verts is not None and len(verts) > 0 and len(faces) > 0
        if has_faces:
            self.faces.geometry = gfx.Geometry(
                positions=_xyz(verts, nd),
                indices=np.ascontiguousarray(faces, dtype=np.int32),
                colors=np.ascontiguousarray(gfx_mesh_color(colors)),
            )
        self.faces.visible = bool(has_faces)
        self._on_matrix_change()
        self._on_text_change()
        self.update()

    def _on_highlight_change(self) -> None:
        layer = self.layer
        hl = get_settings().appearance.highlight
        layer._highlight_width = hl.highlight_thickness
        layer._highlight_color = hl.highlight_color
        nd = layer._slice_input.ndisplay
        verts, faces = layer._outline_shapes()
        has_outline = verts is not None and len(verts) > 0 and faces is not None and len(faces) > 0
        if has_outline:
            self.highlights.geometry = gfx.Geometry(
                positions=_xyz(verts, nd), indices=np.ascontiguousarray(faces, dtype=np.int32)
            )
            self.highlights.material.color = tuple(gfx_color(layer._highlight_color))
        self.highlights.visible = bool(has_outline)

        verts, face_color, edge_color, pos, _ = layer._compute_vertices_and_box()
        width = float(hl.highlight_thickness)
        if verts is not None and len(verts) > 0:
            n = len(verts)
            self.vertices.geometry = gfx.Geometry(
                positions=_xyz(verts, nd),
                colors=np.ascontiguousarray(np.broadcast_to(gfx_color(face_color), (n, 4))),
            )
            self.vertices.material.size = float(layer._vertex_size)
            self.vertices.material.edge_width = width
            self.vertices.material.edge_color = tuple(gfx_color(edge_color))
            self.vertices.visible = True
        else:
            self.vertices.visible = False
        if pos is not None and len(pos) > 0:
            self.box.geometry = gfx.Geometry(positions=_xyz(pos, nd))
            self.box.material.color = tuple(gfx_color(edge_color))
            self.box.material.thickness = width
            self.box.visible = True
        else:
            self.box.visible = False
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
        for obj in (self.highlights, self.vertices, self.box):
            config, _ = blending_config('translucent_no_depth', False)
            obj.material.alpha_config = config
            obj.material.depth_test = False
            obj.material.render_queue = OVERLAY_RENDER_QUEUE

    def _apply_order(self) -> None:
        super()._apply_order()
        for obj in (self.highlights, self.vertices, self.box):
            obj.render_order = self.order + 0.25

    def reset(self) -> None:
        super().reset()
        self._on_highlight_change()

    def close(self) -> None:
        self.layer.text.events.disconnect(self._on_text_change)
        super().close()
