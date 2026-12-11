"""Shared adapter for Image and Labels (napari ScalarFieldBase layers).

2D slices render as ``gfx.Image`` (tiled when larger than the device's
texture limit), 3D as ``gfx.Volume``. Rendering modes, colormaps, label
lookups, the plane depiction and texture normalisation are handled by the
custom materials in :mod:`napari_pygfx.shaders`.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pygfx as gfx

from napari_pygfx.layers.base import PygfxBaseLayer
from napari_pygfx.shaders import NapariImageMaterial, NapariVolumeMaterial
from napari_pygfx.utils import TEXTURE_COLORSPACE, texture_ready


def device_has_float32_filtering() -> bool:
    try:
        device = gfx.renderers.wgpu.get_shared().device
    except Exception:  # noqa: BLE001
        return True
    return 'float32-filterable' in device.features


class TextureNormalization:
    """Maps raw values to texture values: ``tex = (raw - offset) * scale``.

    Identity unless the device can't filter float32 textures (some browser
    WebGPU implementations, software rasterisers): then float data is
    normalised by the contrast-limits range and stored as float16 -- the same
    CPU normalisation vispy always does for float textures.
    """

    def __init__(self) -> None:
        self.offset = 0.0
        self.scale = 1.0

    def prepare(self, data: np.ndarray, value_range: tuple[float, float] | None) -> np.ndarray:
        data = texture_ready(data)
        self.offset, self.scale = 0.0, 1.0
        if data.dtype == np.float32 and not device_has_float32_filtering():
            lo, hi = value_range if value_range is not None else (float(np.nanmin(data)), float(np.nanmax(data)))
            span = (hi - lo) or 1.0
            self.offset, self.scale = lo, 1.0 / span
            data = ((data - lo) * self.scale).astype(np.float16)
        return np.ascontiguousarray(data)

    def __call__(self, raw: float) -> float:
        return (float(raw) - self.offset) * self.scale


class TiledImage(gfx.Group):
    """2D image split into tiles that each fit in a texture."""

    def __init__(self, material: gfx.Material, tile_size: int) -> None:
        super().__init__()
        self.material_shared = material
        self.tile_size = tile_size

    def set_data(self, data: np.ndarray, texture_kwargs: dict) -> None:
        self.clear()
        ts = self.tile_size
        for y0 in range(0, data.shape[0], ts):
            for x0 in range(0, data.shape[1], ts):
                tile = np.ascontiguousarray(data[y0 : y0 + ts, x0 : x0 + ts])
                img = gfx.Image(
                    gfx.Geometry(grid=gfx.Texture(tile, dim=2, **texture_kwargs)),
                    self.material_shared,
                )
                img.local.position = (x0, y0, 0)
                self.add(img)


class PygfxScalarFieldBaseLayer(PygfxBaseLayer):
    """Common machinery; subclasses provide materials and colour handling."""

    def __init__(self, layer: Any, **kwargs: Any) -> None:
        super().__init__(layer, **kwargs)
        self._array_like = True
        self._visual: gfx.WorldObject | None = None
        self._texture: gfx.Texture | None = None
        self._ndisplay: int | None = None
        self.norm = TextureNormalization()

        self.layer.events.rendering.connect(self._on_rendering_change)
        self.layer.events.depiction.connect(self._on_depiction_change)
        self.layer.events.colormap.connect(self._on_colormap_change)
        self.layer.plane.events.position.connect(self._on_plane_change)
        self.layer.plane.events.thickness.connect(self._on_plane_change)
        self.layer.plane.events.normal.connect(self._on_plane_change)
        self.layer.events.custom_interpolation_kernel_2d.connect(self._on_interpolation_change)

        self._on_data_change()
        self.reset()

    # -- subclass hooks --------------------------------------------------
    def _make_material(self, ndisplay: int) -> gfx.Material:
        raise NotImplementedError

    def _texture_data(self, data: np.ndarray) -> tuple[np.ndarray, dict]:
        """Convert slice data to (texture array, Texture kwargs)."""
        data = self.norm.prepare(data, self._value_range())
        return data, {'colorspace': TEXTURE_COLORSPACE}

    def _value_range(self) -> tuple[float, float] | None:
        return None

    def _on_colormap_change(self, event: Any = None) -> None:
        raise NotImplementedError

    # -- visual management -------------------------------------------------
    @property
    def material(self) -> gfx.Material | None:
        if self._visual is None:
            return None
        if isinstance(self._visual, TiledImage):
            return self._visual.material_shared
        return self._visual.material

    def _remove_visual(self) -> None:
        if self._visual is not None:
            self.node.remove(self._visual)
        self._visual = None
        self._texture = None

    def _on_data_change(self) -> None:
        data = np.asarray(self.layer._data_view)
        ndisplay = self.layer._slice_input.ndisplay
        if ndisplay > data.ndim - (1 if getattr(self.layer, 'rgb', False) else 0):
            data = data.reshape((1,) * (ndisplay - self.layer.ndim) + data.shape)
        tex_data, tex_kwargs = self._texture_data(data)

        if ndisplay == 3:
            tex_data = self.downsample_texture(tex_data, self.MAX_TEXTURE_SIZE_3D)
        rebuild = (
            self._visual is None
            or ndisplay != self._ndisplay
            or self._texture is None
            or self._texture.data is None
            or self._texture.data.shape != tex_data.shape
            or self._texture.data.dtype != tex_data.dtype
            or isinstance(self._visual, TiledImage)
        )
        if rebuild:
            self._build_visual(tex_data, tex_kwargs, ndisplay)
        else:
            self._texture.data[...] = tex_data
            self._texture.update_full()
        self._visual.visible = not self.layer._slice.empty
        self._ndisplay = ndisplay
        self._after_data_change()
        self._on_matrix_change()

    def _build_visual(self, data: np.ndarray, tex_kwargs: dict, ndisplay: int) -> None:
        self._remove_visual()
        material = self._make_material(ndisplay)
        if ndisplay == 3:
            self._texture = gfx.Texture(data, dim=3, **tex_kwargs)
            self._visual = gfx.Volume(gfx.Geometry(grid=self._texture), material)
        elif max(data.shape[:2]) > self.MAX_TEXTURE_SIZE_2D:
            if self.layer.multiscale:
                raise ValueError(
                    f'Shape of individual tiles in multiscale {data.shape} cannot '
                    f'exceed max texture size {self.MAX_TEXTURE_SIZE_2D}.'
                )
            self._visual = TiledImage(material, self.MAX_TEXTURE_SIZE_2D)
            self._visual.set_data(data, tex_kwargs)
            self._texture = None
        else:
            self._texture = gfx.Texture(data, dim=2, **tex_kwargs)
            self._visual = gfx.Image(gfx.Geometry(grid=self._texture), material)
        self.node.add(self._visual)
        self._on_colormap_change()
        self.reset()
        self._refresh_material_state()

    def _after_data_change(self) -> None:
        """Hook for state that depends on the data (e.g. texture normalisation)."""

    def downsample_texture(self, data: np.ndarray, max_size: int) -> np.ndarray:
        if np.any(np.greater(data.shape[:3], max_size)):
            if self.layer.multiscale:
                raise ValueError(
                    f'Shape of individual tiles in multiscale {data.shape} cannot '
                    f'exceed max texture size {max_size}.'
                )
            warnings.warn(
                f'data shape {data.shape} exceeds max texture size {max_size}'
                ' in at least one axis and will be downsampled.',
                stacklevel=2,
            )
            downsample = np.ceil(np.divide(data.shape[:3], max_size)).astype(int)
            scale = np.ones(self.layer.ndim)
            for i, d in enumerate(self.layer._slice_input.displayed):
                scale[d] = downsample[i]
            self.layer._transforms['tile2data'].scale = scale
            data = data[tuple(slice(None, None, ds) for ds in downsample)]
        return data

    # -- shared property handlers -------------------------------------------
    def _on_interpolation_change(self) -> None:
        pass

    def _on_rendering_change(self) -> None:
        pass

    def _on_depiction_change(self) -> None:
        self._on_plane_change()

    def _on_plane_change(self) -> None:
        mat = self.material
        if not isinstance(mat, NapariVolumeMaterial):
            return
        plane = self.layer.plane
        enabled = str(self.layer.depiction) == 'plane'
        mat._set_u('plane_enabled', 1.0 if enabled else 0.0)
        mat._set_u('plane_position', tuple(np.asarray(plane.position, float)[-3:][::-1]))
        normal = np.asarray(plane.normal, float)[-3:][::-1]
        mat._set_u('plane_normal', tuple(normal / (np.linalg.norm(normal) or 1.0)))
        mat._set_u('plane_thickness', float(plane.thickness))
        self.update()

    def reset(self, event: Any = None) -> None:
        if self._visual is None:
            return
        super().reset()
        self._on_rendering_change()
        self._on_depiction_change()
        self._on_interpolation_change()


# napari interpolation names -> pygfx ('nearest' | 'linear' | 'cubic')
_INTERP = {
    'nearest': 'nearest',
    'linear': 'linear',
    'cubic': 'cubic',
    'mitchell': 'cubic',
    'catrom': 'cubic',
    'spline16': 'cubic',
    'spline36': 'cubic',
}


def gfx_interpolation(name: str) -> str:
    """Closest pygfx filter for a napari interpolation mode.

    pygfx implements nearest/linear/cubic; vispy's other kernels (bessel,
    gaussian, lanczos, ..., custom) fall back to the closest available.
    """
    name = str(name)
    if name in _INTERP:
        return _INTERP[name]
    if name in {'lanczos', 'bessel', 'blackman', 'hamming', 'hanning', 'kaiser', 'hermite'}:
        return 'cubic'
    return 'linear'


__all__ = [
    'NapariImageMaterial',
    'PygfxScalarFieldBaseLayer',
    'TextureNormalization',
    'TiledImage',
    'gfx_interpolation',
]
