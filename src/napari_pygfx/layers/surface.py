"""Surface layer adapter (port of napari._vispy.layers.surface)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pygfx as gfx

from napari_pygfx.layers.base import PygfxBaseLayer
from napari_pygfx.utils import TEXTURE_COLORSPACE, gfx_color, gfx_mesh_color


def _face_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def _vertex_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])  # area-weighted
    vn = np.zeros_like(v)
    for k in range(3):
        np.add.at(vn, f[:, k], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)



# No specular highlight. vispy's ShadingFilter adds 0.25 * (N.H)**100, but
# with napari's light direction it never shows up in napari (checked at
# several camera angles), so for parity pygfx draws none either.
_SPECULAR = gfx.Color(0, 0, 0)

class PygfxSurfaceLayer(PygfxBaseLayer):
    """Colours are computed per vertex on the CPU (colormap, contrast
    limits, gamma), then interpolated; vispy interpolates *values* and maps
    per fragment, so steep colormaps across large triangles differ slightly."""

    def __init__(self, layer: Any, **kwargs: Any) -> None:
        super().__init__(layer, **kwargs)
        self._v: np.ndarray | None = None
        self._f: np.ndarray | None = None
        self.mesh = gfx.Mesh(
            gfx.Geometry(positions=np.zeros((3, 3), np.float32), indices=np.array([[0, 1, 2]], np.int32)),
            gfx.MeshBasicMaterial(side='both'),
        )
        self.wireframe = gfx.Mesh(self.mesh.geometry, gfx.MeshBasicMaterial(wireframe=True, side='both'))
        self.face_normals = gfx.Line(gfx.Geometry(positions=np.full((2, 3), np.nan, np.float32)), gfx.LineSegmentMaterial())
        self.vertex_normals = gfx.Line(gfx.Geometry(positions=np.full((2, 3), np.nan, np.float32)), gfx.LineSegmentMaterial())
        self.node.add(self.mesh, self.wireframe, self.face_normals, self.vertex_normals)
        ev = self.layer.events
        for name in ('colormap', 'contrast_limits', 'gamma'):
            getattr(ev, name).connect(self._on_colors_change)
        ev.shading.connect(self._on_shading_change)
        ev.texture.connect(self._on_colors_change)
        ev.texcoords.connect(self._on_colors_change)
        self.layer.wireframe.events.connect(self._on_wireframe_change)
        self.layer.normals.face.events.connect(self._on_normals_change)
        self.layer.normals.vertex.events.connect(self._on_normals_change)
        self.reset()
        self._on_data_change()

    def visual_objects(self) -> list[gfx.WorldObject]:
        return [self.mesh]

    def _on_data_change(self) -> None:
        layer = self.layer
        if len(layer._view_vertices) and len(layer._view_faces):
            v = np.asarray(layer._view_vertices[:, ::-1], np.float32)
            if v.shape[1] == 2:
                v = np.column_stack([v, np.zeros(len(v), np.float32)])
            self._v = np.ascontiguousarray(v)
            self._f = np.ascontiguousarray(layer._view_faces[:, ::-1], dtype=np.int32)
            self.mesh.visible = True
        else:
            self._v = self._f = None
            self.mesh.visible = False
        self._rebuild_geometry()
        self._on_shading_change()
        self._on_matrix_change()

    def _vertex_colors(self) -> np.ndarray:
        layer = self.layer
        if layer._view_vertex_colors is not None:
            return gfx_mesh_color(layer._view_vertex_colors)
        values = np.asarray(layer._view_vertex_values, float)
        lo, hi = layer.contrast_limits
        t = np.clip((values - lo) / ((hi - lo) or 1.0), 0, 1) ** layer.gamma
        return gfx_mesh_color(layer.colormap.map(t))

    def _rebuild_geometry(self) -> None:
        if self._v is None:
            self.update()
            return
        attrs: dict[str, Any] = {
            'positions': self._v, 'indices': self._f,
            'normals': np.ascontiguousarray(_vertex_normals(self._v, self._f), dtype=np.float32),
        }
        layer = self.layer
        has_tex = (
            layer.texture is not None
            and layer.texcoords is not None
            and layer._slicing_state._view_texcoords is not None
        )
        if has_tex:
            attrs['texcoords'] = np.ascontiguousarray(layer._view_texcoords, dtype=np.float32)
            tex = gfx.Texture(np.ascontiguousarray(np.flipud(layer.texture)), dim=2, colorspace=TEXTURE_COLORSPACE)
            self.mesh.material.map = gfx.TextureMap(tex)
            self.mesh.material.color_mode = 'vertex_map'
        else:
            attrs['colors'] = np.ascontiguousarray(self._vertex_colors(), dtype=np.float32)
            self.mesh.material.map = None
            self.mesh.material.color_mode = 'vertex'
        geo = gfx.Geometry(**attrs)
        self.mesh.geometry = geo
        self.wireframe.geometry = geo
        self._on_normals_change()
        self.update()

    def _on_colors_change(self, event: Any = None) -> None:
        self._rebuild_geometry()

    def _on_shading_change(self) -> None:
        shading = 'none' if self.layer._slice_input.ndisplay == 2 else str(self.layer.shading)
        old = self.mesh.material
        if shading == 'none':
            mat = gfx.MeshBasicMaterial(side='both')
        else:
            mat = gfx.MeshPhongMaterial(
                side='both',
                flat_shading=shading == 'flat',
                specular=_SPECULAR,
            )
        mat.color_mode = old.color_mode
        mat.map = old.map
        self.mesh.material = mat
        self._refresh_material_state()
        self.update()

    def _on_wireframe_change(self, event: Any = None) -> None:
        wf = self.layer.wireframe
        self.wireframe.visible = bool(wf.visible) and self._v is not None
        self.wireframe.material.wireframe_thickness = float(wf.width)
        self.wireframe.material.color = tuple(gfx_color(np.asarray(wf.color, float).ravel()[:4]))
        self.update()

    def _on_normals_change(self, event: Any = None) -> None:
        for obj, model, kind in (
            (self.face_normals, self.layer.normals.face, 'face'),
            (self.vertex_normals, self.layer.normals.vertex, 'vertex'),
        ):
            obj.visible = bool(model.visible) and self._v is not None
            if not obj.visible:
                continue
            if kind == 'face':
                origin = self._v[self._f].mean(axis=1)
                n = _face_normals(self._v, self._f)
            else:
                origin, n = self._v, _vertex_normals(self._v, self._f)
            segs = np.empty((2 * len(origin), 3), np.float32)
            segs[0::2] = origin
            segs[1::2] = origin + n * float(model.length)
            obj.geometry = gfx.Geometry(positions=segs)
            obj.material.thickness = float(model.width)
            obj.material.color = tuple(gfx_color(np.asarray(model.color, float).ravel()[:4]))
        self.update()

    def reset(self) -> None:
        super().reset()
        self._on_wireframe_change()
        self._on_normals_change()
