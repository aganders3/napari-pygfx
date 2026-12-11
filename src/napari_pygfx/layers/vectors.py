"""Vectors layer adapter (port of napari._vispy.layers.vectors)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pygfx as gfx

from napari_pygfx.layers.base import PygfxBaseLayer
from napari_pygfx.utils import gfx_mesh_color, gfx_color


def _generate_vector_meshes(*args: Any) -> tuple[np.ndarray, np.ndarray]:
    # Pure numpy; lives in napari._vispy today but has no vispy dependency.
    # (Candidate to move to napari.layers.vectors when merging.)
    from napari._vispy.layers.vectors import generate_vector_meshes

    return generate_vector_meshes(*args)


class PygfxVectorsLayer(PygfxBaseLayer):
    def __init__(self, layer: Any, **kwargs: Any) -> None:
        super().__init__(layer, **kwargs)
        self.mesh = gfx.Mesh(
            gfx.Geometry(positions=np.zeros((3, 3), np.float32), indices=np.array([[0, 1, 2]], np.int32)),
            gfx.MeshBasicMaterial(color_mode='face', side='both'),
        )
        self.node.add(self.mesh)
        self.layer.events.edge_color.connect(self._on_data_change)
        self.reset()
        self._on_data_change()

    def _on_data_change(self) -> None:
        layer = self.layer
        vertices, faces = _generate_vector_meshes(
            layer._view_data, layer.edge_width, layer.length, layer.vector_style
        )
        face_color = np.asarray(layer._view_face_color)
        if len(vertices) == 0 or len(faces) == 0:
            self.mesh.visible = False
        else:
            v = np.asarray(vertices, np.float32)[:, ::-1]
            if v.shape[1] < 3:
                v = np.column_stack([v, np.zeros((len(v), 3 - v.shape[1]), np.float32)])
            # napari already expands colours to one per triangle
            colors = gfx_mesh_color(np.atleast_2d(face_color))
            self.mesh.geometry = gfx.Geometry(
                positions=np.ascontiguousarray(v),
                indices=np.ascontiguousarray(faces, dtype=np.int32),
                colors=np.ascontiguousarray(colors),
            )
            self.mesh.visible = True
        self._on_matrix_change()
        self.update()
