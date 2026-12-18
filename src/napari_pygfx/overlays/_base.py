"""Overlay base classes and shared drawing helpers (port of napari._vispy.overlays.base)."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pygfx as gfx

from napari.components import overlays as O
from napari.utils.color import _contrasting_color, _readable_color
from napari.utils.colormaps.standardize_color import transform_color
from napari_pygfx.utils import (
    OVERLAY_RENDER_QUEUE,
    blending_config,
    gfx_color,
    iter_world_objects,
)

logger = logging.getLogger(__name__)

PT_TO_PX = 4 / 3  # napari font sizes are points; vispy renders at 96 dpi


def _rgba(color: Any) -> np.ndarray:
    return gfx_color(transform_color(color)[0])


def _overlay_material(material: gfx.Material, depth_test: bool = False) -> gfx.Material:
    config, _ = blending_config('translucent', False)
    material.alpha_config = config
    material.depth_test = depth_test
    material.depth_write = False
    material.render_queue = OVERLAY_RENDER_QUEUE
    return material


def _line(color: Any = 'white', width: float = 1.0, segments: bool = False) -> gfx.Line:
    mat_cls = gfx.LineSegmentMaterial if segments else gfx.LineMaterial
    mat = _overlay_material(mat_cls(thickness=width, color=tuple(_rgba(color)), aa=True))
    geo = gfx.Geometry(positions=np.zeros((2, 3), np.float32))
    return gfx.Line(geo, mat)


def _set_line(line: gfx.Line, pos: np.ndarray) -> None:
    pos = np.asarray(pos, np.float32)
    if len(pos) == 0:
        pos = np.full((2, 3), np.nan, np.float32)
    if pos.shape[1] == 2:
        pos = np.column_stack([pos, np.zeros(len(pos), np.float32)])
    line.geometry = gfx.Geometry(positions=np.ascontiguousarray(pos))


def _text(anchor: str = 'top-left', screen_space: bool = False, bold: bool = False) -> gfx.Text:
    return gfx.Text(
        text=' ', font_size=12, screen_space=screen_space, anchor=anchor,
        material=_overlay_material(
            gfx.TextMaterial(color='#fff', aa=True, weight_offset=300 if bold else 0)
        ),
    )


def _text_size(text: gfx.Text) -> tuple[float, float]:
    """(width, height) of a non-screen-space text object, in its local units."""
    text._update_object()
    aabb = np.asarray(text._aabb)
    if aabb.size == 0 or not np.all(np.isfinite(aabb)):
        return 0.0, 0.0
    return float(aabb[1, 0] - aabb[0, 0]), float(aabb[1, 1] - aabb[0, 1])


class _TextBox:
    """Pixel-space text block with its measured size (for tiling)."""

    def __init__(self, bold: bool = False) -> None:
        self.text = _text(bold=bold)
        self.text.local.scale_y = -1  # glyphs upright under the y-down camera
        self.node = gfx.Group()
        self.node.add(self.text)

    def set(self, text: str | None = None, color: Any = None, font_size_pt: float | None = None) -> None:
        if text is not None:
            self.text.set_text(text if text else ' ')
        if color is not None:
            self.text.material.color = tuple(_rgba(color))
        if font_size_pt is not None:
            self.text.font_size = float(font_size_pt) * PT_TO_PX

    def size(self) -> tuple[float, float]:
        return _text_size(self.text)


# ---------------------------------------------------------------------------
class PygfxBaseOverlay:
    is_canvas = False

    def __init__(
        self, *, overlay: Any, viewer: Any, canvas: Any, font_info: Any = None, layer: Any = None
    ) -> None:
        self.overlay = overlay
        self.viewer = viewer
        self.canvas = canvas
        self.layer = layer
        self.view = None
        self._font_info = font_info
        self._default_font_size = 9
        self.node = gfx.Group(name=type(overlay).__name__)
        self._connections: list[tuple[Any, Any]] = []
        self._on(overlay.events.visible, self._on_visible_change)
        self._on(overlay.events.opacity, self._on_opacity_change)
        if layer is not None:
            self._on(layer.events.visible, self._on_visible_change)

    def _on(self, signal: Any, callback: Any, **kwargs: Any) -> None:
        """Connect and remember, so close() can disconnect exactly these."""
        signal.connect(callback, **kwargs)
        self._connections.append((signal, callback))

    @property
    def _interactive(self) -> bool:
        """False on view-only (follower) canvases: the main canvas's overlay
        already handles mouse input, and handling it twice would double it."""
        return not getattr(self.canvas, '_follower', False)

    # parenting / lifecycle
    def set_parent(self, parent: gfx.WorldObject) -> None:
        if self.node.parent is parent:
            return
        if self.node.parent is not None:
            self.node.parent.remove(self.node)
        parent.add(self.node)
        self.reset()

    def close(self) -> None:
        for signal, callback in self._connections:
            try:
                signal.disconnect(callback)
            except Exception:  # noqa: BLE001
                pass
        self._connections.clear()
        if self.node.parent is not None:
            self.node.parent.remove(self.node)
        self.canvas.update()

    # state
    def _should_be_visible(self) -> bool:
        vis = bool(self.overlay.visible)
        if self.layer is not None:
            vis = vis and bool(self.layer.visible)
        return vis

    def _on_visible_change(self, event: Any = None) -> None:
        self.node.visible = self._should_be_visible()
        self.canvas.update()

    def _on_opacity_change(self, event: Any = None) -> None:
        for obj in iter_world_objects(self.node):
            obj.material.opacity = float(self.overlay.opacity)
        self.canvas.update()

    def _get_bgcolor(self) -> Any:
        return self.viewer.canvas.background_color

    def _get_fgcolor(self) -> Any:
        bg = self._get_bgcolor()
        return _readable_color(_contrasting_color(bg), bg)

    def _font_size(self) -> float:
        size = getattr(self.overlay, 'font_size', None)
        return float(size if size is not None else self._default_font_size)

    def _on_font_size_change(self) -> None:
        pass

    def set_default_font_size(self, font_size: float) -> None:
        self._default_font_size = font_size
        self._on_font_size_change()

    def update_size(self) -> None:
        pass

    def reset(self) -> None:
        self._on_visible_change()
        self._on_opacity_change()
        self._on_font_size_change()


class PygfxCanvasOverlay(PygfxBaseOverlay):
    """Overlay in canvas pixel space (y down), tiled by the canvas.

    Subclasses that set ``_base_box = True`` get vispy's background box
    (``overlay.box``/``box_color``) sized from ``x_size``/``y_size``.
    Subclasses that set ``has_viewport = True`` draw their own scene with
    their own camera in ``draw_viewport`` (called after the screen scene).
    """

    is_canvas = True
    has_viewport = False
    _base_box = False

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.x_size = 0.0
        self.y_size = 0.0
        self.canvas_position = (0.0, 0.0)
        self._on(self.overlay.events.position, self._on_position_change)
        if self._base_box:
            self.box = gfx.Mesh(
                gfx.plane_geometry(1, 1),
                _overlay_material(gfx.MeshBasicMaterial(color=(0, 0, 0, 0.5))),
            )
            self.node.add(self.box)
            for signal in (
                self.overlay.events.box,
                self.overlay.events.box_color,
                self.viewer.canvas.events.background_color,
                self.viewer.canvas.overlay_tiling.events.padding,
            ):
                self._on(signal, self._on_box_change)

    def set_canvas_position(self, x: float, y: float) -> None:
        self.canvas_position = (x, y)
        self.node.local.position = (x, y, 0)

    def _on_position_change(self, event: Any = None) -> None:
        self._on_box_change()
        self.canvas._defer_canvas_overlay_position_update()

    def _get_bgcolor(self) -> Any:
        if not getattr(self.overlay, 'box', False) or getattr(self.overlay, 'box_color', None) is None:
            return super()._get_bgcolor()
        return self.overlay.box_color

    def _on_visible_change(self, event: Any = None) -> None:
        super()._on_visible_change()
        self._on_box_change()

    def _on_box_change(self, event: Any = None) -> None:
        if not self._base_box:
            return
        self.box.visible = bool(self.overlay.box)
        if not self.box.visible:
            return
        pad_x, pad_y = np.asarray(self.viewer.canvas.overlay_tiling.padding, float) * 0.8
        self.box.local.scale = (max(self.x_size + pad_x, 1), max(self.y_size + pad_y, 1), 1)
        # behind the content (the screen camera looks down -z)
        self.box.local.position = (self.x_size / 2, self.y_size / 2, 0.5)
        if self.overlay.box_color is None:
            color = np.array(transform_color(self.viewer.canvas.background_color)[0])
            color[-1] *= 0.8
        else:
            color = transform_color(self.overlay.box_color)[0]
        self.box.material.color = tuple(gfx_color(color))
        self.canvas.update()

    def draw_viewport(self, renderer: gfx.WgpuRenderer) -> None:
        pass


class NullOverlay(PygfxBaseOverlay):
    """Placeholder for overlays without a pygfx implementation yet."""

    _warned: set[str] = set()

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        name = type(self.overlay).__name__
        if name not in self._warned:
            self._warned.add(name)
            logger.warning('napari-pygfx: %s is not implemented yet; it will not be drawn.', name)
        if isinstance(self.overlay, O.CanvasOverlay):
            self.is_canvas = True
            self.has_viewport = False
            self.x_size = self.y_size = 0.0

    def set_canvas_position(self, x: float, y: float) -> None:
        pass
