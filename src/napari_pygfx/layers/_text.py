"""Text labels for Points/Shapes (port of napari._vispy.utils.text)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pygfx as gfx

from napari_pygfx.utils import LAYER_RENDER_QUEUE, apply_blending, gfx_color

PT_TO_PX = 4 / 3

_ANCHOR_Y = {'top': 'top', 'bottom': 'bottom', 'center': 'middle'}
_ANCHOR_X = {'left': 'left', 'right': 'right', 'center': 'center'}


class LayerText:
    """Multi-block text, one ``gfx.MultiText`` per distinct colour.

    pygfx shares colour per text object, napari allows per-label colours;
    grouping by colour keeps the common (uniform colour) case to one object.
    """

    def __init__(self) -> None:
        self.node = gfx.Group(name='text')
        self._objects: list[gfx.MultiText] = []

    def update(self, layer: Any, default_font_size: float, order: int) -> None:
        for obj in self._objects:
            self.node.remove(obj)
        self._objects.clear()
        if not layer.text.visible or len(layer._view_text) == 0:
            return
        values = np.asarray(layer._view_text).astype(str)
        colors = np.atleast_2d(np.asarray(layer._view_text_color, np.float32))
        if len(colors) == 1:
            colors = np.repeat(colors, len(values), axis=0)
        coords, anchor_x, anchor_y = layer._view_text_coords
        pos = np.flip(np.asarray(coords, float), axis=1)
        if pos.shape[1] < 3:
            pos = np.column_stack([pos, np.zeros((len(pos), 3 - pos.shape[1]))])
        tm = layer.text
        size = tm.size or default_font_size
        scaling = bool(tm.scaling)
        anchor = f"{_ANCHOR_Y.get(str(anchor_y), 'middle')}-{_ANCHOR_X.get(str(anchor_x), 'center')}"
        uniq, inverse = np.unique(np.round(colors, 4), axis=0, return_inverse=True)
        for ci, color in enumerate(uniq):
            idx = np.flatnonzero(inverse.ravel() == ci)
            mt = gfx.MultiText(
                font_size=(size / abs(layer.scale[-1])) if scaling else size * PT_TO_PX,
                screen_space=not scaling,
                anchor=anchor,
                material=gfx.TextMaterial(color=tuple(gfx_color(color)), aa=True),
            )
            mt.set_text_block_count(len(idx))
            for bi, i in enumerate(idx):
                block = mt.get_text_block(bi)
                block.set_text(values[i])
                block.set_position(*pos[i])
            if tm.rotation:
                mt.local.euler_z = np.radians(-tm.rotation)
            apply_blending(mt.material, tm.blending, False)
            mt.material.render_queue = LAYER_RENDER_QUEUE
            mt.render_order = order + 0.5
            self.node.add(mt)
            self._objects.append(mt)
