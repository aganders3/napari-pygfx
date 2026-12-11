"""Image layer adapter (port of napari._vispy.layers.image)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pygfx as gfx

from napari.layers.base._base_constants import Blending
from napari_pygfx.layers.scalar_field import PygfxScalarFieldBaseLayer, gfx_interpolation
from napari_pygfx.shaders import NapariImageMaterial, NapariVolumeMaterial
from napari_pygfx.utils import napari_colormap_lut


class PygfxImageLayer(PygfxScalarFieldBaseLayer):
    def __init__(self, layer: Any, **kwargs: Any) -> None:
        super().__init__(layer, **kwargs)
        self.layer.events.interpolation2d.connect(self._on_interpolation_change)
        self.layer.events.interpolation3d.connect(self._on_interpolation_change)
        self.layer.events.contrast_limits.connect(self._on_contrast_limits_change)
        self.layer.events.contrast_limits_range.connect(self._on_contrast_limits_range_change)
        self.layer.events.gamma.connect(self._on_gamma_change)
        self.layer.events.iso_threshold.connect(self._on_iso_threshold_change)
        self.layer.events.attenuation.connect(self._on_attenuation_change)

    def _make_material(self, ndisplay: int) -> gfx.Material:
        if ndisplay == 3:
            return NapariVolumeMaterial(render_mode=str(self.layer.rendering))
        return NapariImageMaterial()

    def _value_range(self) -> tuple[float, float] | None:
        rng = self.layer.contrast_limits_range
        return (float(rng[0]), float(rng[1])) if rng is not None else None

    def _on_contrast_limits_range_change(self) -> None:
        # texture normalisation (fallback path only) depends on the range
        if self.norm.scale != 1.0 or self.norm.offset != 0.0:
            self._on_data_change()

    def _after_data_change(self) -> None:
        self._on_contrast_limits_change()

    # -- properties ------------------------------------------------------
    def _on_interpolation_change(self) -> None:
        mat = self.material
        if mat is None:
            return
        name = (
            self.layer.interpolation2d
            if self.layer._slice_input.ndisplay == 2
            else self.layer.interpolation3d
        )
        mat.interpolation = gfx_interpolation(name)
        self.update()

    def _on_rendering_change(self) -> None:
        mat = self.material
        if isinstance(mat, NapariVolumeMaterial):
            mat.render_mode = str(self.layer.rendering)
            self._update_mip_minip_cutoff()
            self._on_attenuation_change()
            self._on_iso_threshold_change()
            self.update()

    def _on_colormap_change(self, event: Any = None) -> None:
        mat = self.material
        if mat is None:
            return
        colors, interpolation = napari_colormap_lut(self.layer.colormap)
        mat.set_colormap(colors, interpolation)
        self.update()

    def _on_contrast_limits_change(self) -> None:
        mat = self.material
        if mat is None:
            return
        lo, hi = self.layer.contrast_limits
        lo, hi = self.norm(lo), self.norm(hi)
        if hi == lo:
            hi = lo + np.finfo(np.float32).eps * max(1.0, abs(lo))
        mat.clim = (lo, hi)
        if isinstance(mat, NapariVolumeMaterial):
            rng = self._value_range() or (lo, hi)
            mat._set_u('range_min', self.norm(rng[0]))
            mat._set_u('range_max', self.norm(rng[1]))
        self._update_mip_minip_cutoff()
        self._on_iso_threshold_change()
        self.update()

    def _update_mip_minip_cutoff(self) -> None:
        mat = self.material
        if not isinstance(mat, NapariVolumeMaterial):
            return
        lo, hi = mat.clim
        if self.layer.blending in {Blending.TRANSLUCENT, Blending.TRANSLUCENT_NO_DEPTH}:
            # discard rays that never exceed the contrast limits, so the
            # volume doesn't paint an opaque box over earlier layers
            mat._set_u('mip_cutoff', lo)
            mat._set_u('minip_cutoff', hi)
        else:
            mat._set_u('mip_cutoff', -3.4e38)
            mat._set_u('minip_cutoff', 3.4e38)

    def _on_blending_change(self, event: Any = None) -> None:
        super()._on_blending_change()
        self._update_mip_minip_cutoff()

    def _on_gamma_change(self) -> None:
        mat = self.material
        if mat is not None:
            mat.gamma = float(self.layer.gamma)
            self.update()

    def _on_iso_threshold_change(self) -> None:
        mat = self.material
        if isinstance(mat, NapariVolumeMaterial):
            mat._set_u('threshold', self.norm(self.layer.iso_threshold))
            self.update()

    def _on_attenuation_change(self) -> None:
        mat = self.material
        if isinstance(mat, NapariVolumeMaterial):
            mat._set_u('attenuation', float(self.layer.attenuation))
            self.update()

    def reset(self, event: Any = None) -> None:
        if self._visual is None:
            return
        super().reset()
        self._on_colormap_change()
        self._on_contrast_limits_change()
        self._on_gamma_change()
