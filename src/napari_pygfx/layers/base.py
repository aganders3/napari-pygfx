"""Base adapter: napari layer model -> pygfx scene subtree.

Mirrors ``napari._vispy.layers.base.VispyBaseLayer`` method-for-method so
the canvas can treat both backends alike and so the two files can be
diffed when porting fixes.

Coordinate conventions: napari displays axes in (z, y, x) order, pygfx uses
(x, y, z). ``self.node`` is a ``gfx.Group`` that carries the layer's
data->world affine (with the axis reversal). Visual objects live below it.
Children that must *not* inherit the pixel-centre/tile offsets (layer
overlays such as bounding boxes) go under ``self.child_node``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Generic, TypeVar

import numpy as np
import pint
import pygfx as gfx

from napari.layers import Layer
from napari.utils.events import disconnect_events
from napari_pygfx.utils import apply_blending, iter_world_objects

if TYPE_CHECKING:
    from napari.utils.events import Event

_L = TypeVar('_L', bound=Layer)

# WebGPU guaranteed limits (actual device limits can be higher).
MAX_TEXTURE_SIZE_2D = 8192
MAX_TEXTURE_SIZE_3D = 2048


class PygfxBaseLayer(ABC, Generic[_L]):
    layer: _L

    def __init__(self, layer: _L, font_info: Any = None) -> None:
        self.events = None
        self.layer = layer
        self.font_info = font_info
        self._default_font_size = 9
        self._array_like = False
        self.first_visible = False
        self._order = 0
        self._world_units = layer.units
        self._world_to_layer_units_scale: tuple[float, ...] = (1,) * layer.ndim
        self.MAX_TEXTURE_SIZE_2D = MAX_TEXTURE_SIZE_2D
        self.MAX_TEXTURE_SIZE_3D = MAX_TEXTURE_SIZE_3D
        self._canvas: Any = None  # set by the canvas; used to request redraws

        # Transform group and the child group for overlays.
        self.node = gfx.Group(name=f'napari:{layer.name}')
        self.child_node = gfx.Group(name='layer-overlays')
        self.node.add(self.child_node)

        self.layer.events.refresh.connect(self._on_refresh_change)
        self.layer.events.set_data.connect(self._on_data_change)
        self.layer.events.visible.connect(self._on_visible_change)
        self.layer.events.opacity.connect(self._on_opacity_change)
        self.layer.events.blending.connect(self._on_blending_change)
        for name in ('scale', 'translate', 'rotate', 'shear', 'affine'):
            getattr(self.layer.events, name).connect(self._on_matrix_change)
        self.layer.events.units.connect(self._recalculate_units_scale)
        self.layer.experimental_clipping_planes.events.connect(
            self._on_experimental_clipping_planes_change
        )

    # -- helpers ---------------------------------------------------------
    def update(self) -> None:
        if self._canvas is not None:
            self._canvas.update()

    def visual_objects(self) -> list[gfx.WorldObject]:
        """World objects (with materials) owned by this layer, excluding overlays."""
        objs = []
        for child in self.node.children:
            if child is self.child_node:
                continue
            objs.extend(iter_world_objects(child))
        return objs

    def materials(self) -> list[gfx.Material]:
        return [o.material for o in self.visual_objects()]

    # -- units -----------------------------------------------------------
    @property
    def world_units(self) -> tuple[pint.Unit, ...]:
        return self._world_units

    @world_units.setter
    def world_units(self, value: tuple[pint.Unit, ...] | None) -> None:
        if value is None:
            self._world_units = self.layer.units
            self._world_to_layer_units_scale = (1,) * self.layer.ndim
        else:
            self._world_units = value[-self.layer.ndim :]
            self._recalculate_units_scale()
        self._on_matrix_change()

    def _recalculate_units_scale(self) -> None:
        reg = pint.get_application_registry()
        self._world_to_layer_units_scale = tuple(
            reg.get_base_units(y)[0] / reg.get_base_units(x)[0]
            for x, y in zip(self._world_units, self.layer.units, strict=False)
        )

    # -- order / visibility / blending ----------------------------------------
    @property
    def order(self) -> int:
        return self._order

    @order.setter
    def order(self, order: int) -> None:
        self._order = order
        self._apply_order()
        self._on_blending_change()

    def _apply_order(self) -> None:
        for obj in self.visual_objects():
            obj.render_order = self._order

    @abstractmethod
    def _on_data_change(self) -> None:
        raise NotImplementedError

    def _on_refresh_change(self) -> None:
        self.update()

    def _on_visible_change(self) -> None:
        self.node.visible = self.layer.visible
        self.update()

    def _on_opacity_change(self) -> None:
        for m in self.materials():
            m.opacity = self.layer.opacity
        self.update()

    def _on_blending_change(self, event: Event | None = None) -> None:
        for m in self.materials():
            apply_blending(m, self.layer.blending, self.first_visible)
        self.update()

    def _refresh_material_state(self) -> None:
        """Re-apply order/opacity/blending after visuals were (re)created."""
        self._apply_order()
        self._on_opacity_change()
        self._on_blending_change()
        self._on_experimental_clipping_planes_change()

    # -- transforms ------------------------------------------------------
    def _on_matrix_change(self) -> None:
        dims_displayed = self.layer._slice_input.displayed
        if len(self._world_to_layer_units_scale) != self.layer.ndim:
            self._world_units = self.layer.units
            self._world_to_layer_units_scale = (1,) * self.layer.ndim

        transform = self.layer._transforms.simplified.set_slice(dims_displayed)
        units_scale = np.array(
            [self._world_to_layer_units_scale[x] for x in dims_displayed][::-1]
        )
        # numpy (zyx) -> pygfx (xyz): reverse axes. Column-vector convention.
        translate = transform.translate[::-1] * units_scale
        linear = transform.linear_matrix[::-1, ::-1] * units_scale[:, None]

        nd = len(translate)
        if (
            self._array_like
            and self.layer._slice_input.ndisplay == 3
            and self.layer.multiscale
            and hasattr(self.layer, 'downsample_factors')
        ):
            layer_scale = np.asarray(self.layer.scale)[dims_displayed][::-1]
            level = getattr(self.layer, 'data_level', 0)
            factors = self.layer.downsample_factors[level][dims_displayed][::-1]
            translate = translate + (factors - 1) / 2 * layer_scale

        affine = np.eye(4)
        affine[:nd, :nd] = linear
        affine[:nd, 3] = translate

        child_offset = np.zeros(nd)
        if self._array_like and self.layer._slice_input.ndisplay == 3 and self.layer.multiscale:
            cp0 = self.layer.corner_pixels[0][dims_displayed][::-1]
            if np.any(cp0 != 0):
                child_offset = -cp0.astype(float)

        if self._array_like and self.layer._slice_input.ndisplay == 2 and self.layer.multiscale:
            # Unlike vispy, pygfx images already have pixel centres on integer
            # coordinates (napari's convention), so there is no half-pixel
            # shift; only the multiscale tile offset must be undone for children.
            child_offset = -self.layer.corner_pixels[0][dims_displayed][::-1].astype(float)

        self.node.local.matrix = affine
        child = np.eye(4)
        child[: len(child_offset), 3] = child_offset
        self.child_node.local.matrix = child
        self.update()

    def _on_experimental_clipping_planes_change(self) -> None:
        """Clipping planes in data coords -> pygfx world-space planes."""
        planes = self.layer.experimental_clipping_planes.as_array()
        ndisplay = self.layer._slice_input.ndisplay
        gfx_planes: list[tuple[float, float, float, float]] = []
        if ndisplay == 3 and len(planes):
            m = self.node.world.matrix
            dims = list(self.layer._slice_input.displayed)
            for pos, normal in planes:
                p = np.asarray(pos)[-3:][::-1]
                n = np.asarray(normal)[-3:][::-1]
                if len(dims) < 3:
                    continue
                pw = (m @ np.append(p, 1))[:3]
                nw = np.linalg.inv(m[:3, :3]).T @ n
                nw /= np.linalg.norm(nw)
                # pygfx keeps the side where dot(n, x) + d > 0
                gfx_planes.append((*nw, -float(nw @ pw)))
        for mat in self.materials():
            mat.clipping_planes = gfx_planes
            mat.clipping_mode = 'ALL'
        self.update()

    def _on_view_direction_change(self, view_direction: np.ndarray, up_direction: np.ndarray) -> None:
        pass

    def _on_font_size_change(self) -> None:
        pass

    def set_default_font_size(self, font_size: float) -> None:
        self._default_font_size = font_size
        self._on_font_size_change()

    def reset(self) -> None:
        self._on_visible_change()
        self._on_opacity_change()
        self._on_blending_change()
        self._on_matrix_change()
        self._on_experimental_clipping_planes_change()

    def _on_poll(self, event: Any = None) -> None:
        pass

    def close(self) -> None:
        disconnect_events(self.layer.events, self)
        if self.node.parent is not None:
            self.node.parent.remove(self.node)
