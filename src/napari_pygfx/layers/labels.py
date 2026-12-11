"""Labels layer adapter (port of napari._vispy.layers.labels).

Label indices are uploaded to *integer* textures and coloured with an exact
lookup table, so there is no float-precision ceiling and no need for
vispy's float-encoded texture coordinates.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pygfx as gfx

from napari.utils.colormaps.colormap import CyclicLabelColormap
from napari_pygfx.layers.scalar_field import PygfxScalarFieldBaseLayer
from napari_pygfx.shaders import NapariLabelsImageMaterial, NapariVolumeMaterial

_INT_FORMATS = {
    np.dtype(np.uint8): 'r8uint',
    np.dtype(np.uint16): 'r16uint',
    np.dtype(np.uint32): 'r32uint',
}


def labels_texture_array(view: np.ndarray) -> np.ndarray:
    """napari's view array (uint8/uint16 indices, or float32 for many colours)
    -> unsigned integer array for an integer texture."""
    view = np.asarray(view)
    if view.dtype in _INT_FORMATS:
        return np.ascontiguousarray(view)
    return np.ascontiguousarray(view, dtype=np.uint32)


class PygfxLabelsLayer(PygfxScalarFieldBaseLayer):
    def __init__(self, layer: Any, **kwargs: Any) -> None:
        self._colormap_dtypes: tuple[np.dtype, np.dtype] | None = None
        super().__init__(layer, **kwargs)
        self.layer.events.labels_update.connect(self._on_partial_labels_update)
        self.layer.events.selected_label.connect(self._on_colormap_change)
        self.layer.events.show_selected_label.connect(self._on_colormap_change)
        self.layer.events.iso_gradient_mode.connect(self._on_iso_gradient_mode_change)
        self.layer.events.data.connect(self._on_colormap_change)

    def _make_material(self, ndisplay: int) -> gfx.Material:
        if ndisplay == 3:
            return NapariVolumeMaterial(render_mode=self._volume_mode(), interpolation='nearest')
        return NapariLabelsImageMaterial()

    def _texture_data(self, data: np.ndarray) -> tuple[np.ndarray, dict]:
        arr = labels_texture_array(data)
        return arr, {'format': _INT_FORMATS[arr.dtype], 'colorspace': 'physical'}

    def _after_data_change(self) -> None:
        dtypes = (self.layer._slice.image.raw.dtype, self.layer._slice.image.view.dtype)
        if dtypes != self._colormap_dtypes:
            self._on_colormap_change()

    def _volume_mode(self) -> str:
        rendering = str(self.layer.rendering)
        return 'translucent_categorical' if rendering == 'translucent' else rendering

    def _on_rendering_change(self) -> None:
        mat = self.material
        if isinstance(mat, NapariVolumeMaterial):
            mat.render_mode = self._volume_mode()
            self.update()

    def _on_iso_gradient_mode_change(self) -> None:
        mat = self.material
        if isinstance(mat, NapariVolumeMaterial):
            mat.iso_gradient_mode = str(self.layer.iso_gradient_mode)
            self.update()

    # -- colours -----------------------------------------------------------
    def _on_colormap_change(self, event: Any = None) -> None:
        if (
            event is not None
            and getattr(event, 'type', None) == 'selected_label'
            and not self.layer.show_selected_label
        ):
            return
        mat = self.material
        if mat is None:
            return
        colormap = self.layer.colormap
        auto_mode = isinstance(colormap, CyclicLabelColormap)
        view_dtype = self.layer._slice.image.view.dtype
        raw_dtype = self.layer._slice.image.raw.dtype

        if auto_mode or raw_dtype.itemsize <= 2:
            if raw_dtype.itemsize > 2:
                # background is remapped in the view dtype (see vispy adapter)
                colormap = CyclicLabelColormap(**colormap.model_dump())
                colormap.background_value = colormap._background_as_minimum_dtype(raw_dtype)
                lut = colormap._get_mapping_from_cache(view_dtype)
            else:
                lut = colormap._get_mapping_from_cache(raw_dtype)
            if lut is None:
                raise ValueError(f'Cannot build a LUT for {raw_dtype=} and {view_dtype=}')
            selection = (
                int(colormap._selection_as_minimum_dtype(raw_dtype))
                if colormap.use_selection
                else None
            )
            mat.set_lut(np.asarray(lut, np.float32).reshape(-1, 4), selection=selection)
        else:
            # direct colormap, >16-bit data: indices are dense ids into a dict
            color_dict = colormap._values_mapping_to_minimum_values_set()[1]
            n = max(color_dict) + 1 if color_dict else 1
            lut = np.zeros((n, 4), np.float32)
            for key, value in color_dict.items():
                lut[key] = value
            mat.set_lut(lut, selection=None)
        self._colormap_dtypes = (raw_dtype, view_dtype)
        self.update()

    def _on_partial_labels_update(self, event: Any) -> None:
        if not self.layer.loaded or self._texture is None:
            return
        tex = self._texture
        ndims = len(event.offset)
        if tex.data.shape[:ndims] != self.layer._slice.image.raw.shape[:ndims]:
            self.layer.refresh()
            return
        region = labels_texture_array(event.data).astype(tex.data.dtype, copy=False)
        offset = tuple(int(o) for o in event.offset)
        sl = tuple(slice(o, o + s) for o, s in zip(offset, region.shape, strict=False))
        tex.data[sl] = region
        # pygfx ranges are (x, y, z)
        rev_off = offset[::-1] + (0,) * (3 - len(offset))
        rev_size = region.shape[::-1] + (1,) * (3 - len(offset))
        tex.update_range(rev_off, rev_size)
        self.update()

    def reset(self, event: Any = None) -> None:
        if self._visual is None:
            return
        super().reset()
        self._on_colormap_change()
        self._on_iso_gradient_mode_change()
