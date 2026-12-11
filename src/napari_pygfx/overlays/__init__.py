"""Overlay backends (port of napari._vispy.overlays).

Canvas overlays live in a pixel-space scene (y down, 1 unit = 1 logical px);
scene overlays live in world space (viewer overlays) or under the layer's
``child_node`` (layer overlays, in data coordinates).

Ported: text family (text, layer name, current slice, dims displayed),
scale bar, brush circle, zoom box, selection/transform boxes, bounding box,
labels polygon, crosshair. Not yet ported (render nothing, warn once):
scene axes, canvas axes, colorbar, coordinate grid, labels brush stroke.
"""

from __future__ import annotations

import bisect
import logging
from decimal import Decimal
from math import floor, log
from typing import Any

import numpy as np
import pint
import pygfx as gfx

from napari.components import overlays as O
from napari.components._viewer_constants import CanvasPosition
from napari.layers.base._base_constants import InteractionBoxHandle
from napari.layers.utils.interaction_box import generate_interaction_box_vertices
from napari.utils._units import PREFERRED_VALUES
from napari.utils.color import _contrasting_color, _readable_color
from napari.utils.colormaps.standardize_color import transform_color
from napari.utils.notifications import show_warning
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
    if pos.shape[1] == 2:
        pos = np.column_stack([pos, np.zeros(len(pos), np.float32)])
    if len(pos) == 0:
        pos = np.full((2, 3), np.nan, np.float32)
    line.geometry = gfx.Geometry(positions=np.ascontiguousarray(pos))


class _TextBox:
    """Pixel-space text block with its measured size (for tiling)."""

    def __init__(self) -> None:
        self.text = gfx.Text(
            text=' ', font_size=12, screen_space=False, anchor='top-left',
            material=_overlay_material(gfx.TextMaterial(color='#fff', aa=True)),
        )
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
        self.text._update_object()
        aabb = np.asarray(self.text._aabb)
        if aabb.size == 0 or not np.all(np.isfinite(aabb)):
            return 0.0, 0.0
        return float(aabb[1, 0] - aabb[0, 0]), float(aabb[1, 1] - aabb[0, 1])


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
    is_canvas = True

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.x_size = 0.0
        self.y_size = 0.0
        self._on(self.overlay.events.position, self._on_position_change)
    def set_canvas_position(self, x: float, y: float) -> None:
        self.node.local.position = (x, y, 0)

    def _on_position_change(self, event: Any = None) -> None:
        self.canvas._defer_canvas_overlay_position_update()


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
            self.x_size = self.y_size = 0.0

    def set_canvas_position(self, x: float, y: float) -> None:
        pass


# ---------------------------------------------------------------------------
# Text overlays
# ---------------------------------------------------------------------------
class _TextOverlayBase(PygfxCanvasOverlay):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.box = gfx.Mesh(
            gfx.plane_geometry(1, 1),
            _overlay_material(gfx.MeshBasicMaterial(color=(0, 0, 0, 0.5))),
        )
        self.box.visible = False
        self.textbox = _TextBox()
        self.node.add(self.box, self.textbox.node)
        for name in ('color', 'box', 'box_color', 'font_size'):
            if hasattr(self.overlay.events, name):
                self._on(getattr(self.overlay.events, name), self._on_style_change)
        self._on(self.viewer.canvas.events.background_color, self._on_style_change)
        self._connect_events()
        self.reset()

    def _connect_events(self) -> None:
        pass

    def _text(self) -> str:
        return getattr(self.overlay, 'text', '')

    def _color(self) -> Any:
        color = getattr(self.overlay, 'color', None)
        return color if color is not None else self._get_fgcolor()

    def _on_text_change(self, event: Any = None) -> None:
        self.textbox.set(text=self._text())
        self.update_size()
        self._on_position_change()

    def _on_style_change(self, event: Any = None) -> None:
        size = getattr(self.overlay, 'font_size', None) or self._default_font_size
        self.textbox.set(color=self._color(), font_size_pt=size)
        pad = 4.0
        show_box = bool(getattr(self.overlay, 'box', False))
        self.box.visible = show_box
        if show_box:
            self.box.material.color = tuple(_rgba(getattr(self.overlay, 'box_color', (0, 0, 0, 0.6))))
        self.textbox.node.local.position = (pad if show_box else 0, pad if show_box else 0, 0)
        self.update_size()
        self._on_position_change()

    def update_size(self) -> None:
        w, h = self.textbox.size()
        pad = 8.0 if getattr(self.overlay, 'box', False) else 0.0
        self.x_size, self.y_size = w + pad, h + pad
        self.box.local.scale = (max(self.x_size, 1), max(self.y_size, 1), 1)
        self.box.local.position = (self.x_size / 2, self.y_size / 2, 0.5)

    def _on_font_size_change(self) -> None:
        self._on_style_change()

    def _on_visible_change(self, event: Any = None) -> None:
        self._on_text_change()
        super()._on_visible_change()

    def reset(self) -> None:
        super().reset()
        self._on_text_change()
        self._on_style_change()


class PygfxTextOverlay(_TextOverlayBase):
    def _connect_events(self) -> None:
        self._on(self.overlay.events.text, self._on_text_change)
class PygfxLayerNameOverlay(_TextOverlayBase):
    def _connect_events(self) -> None:
        self._on(self.layer.events.name, self._on_text_change)
        if hasattr(self.layer.events, 'colormap'):
            self._on(self.layer.events.colormap, self._on_style_change)
    def _text(self) -> str:
        return self.layer.name

    def _color(self) -> Any:
        if getattr(self.overlay, 'color', None) is None and hasattr(self.layer, 'colormap'):
            try:
                from napari.utils.color import _representative_color

                color = _representative_color(self.layer.colormap, 1.0)
                if np.ptp(color[:3]) > 0.01:
                    return _readable_color(color, self._get_bgcolor())
            except Exception:  # noqa: BLE001
                pass
        return super()._color()


class PygfxCurrentSliceOverlay(_TextOverlayBase):
    def _connect_events(self) -> None:
        self._on(self.viewer.dims.events, self._on_text_change)
    def _text(self) -> str:
        dims = self.viewer.dims
        return '\n'.join(f'{dims.axis_labels[d]} = {dims.point[d]:.5g}' for d in dims.not_displayed)


class PygfxDimsDisplayedOverlay(_TextOverlayBase):
    def _connect_events(self) -> None:
        for name in ('order', 'ndisplay', 'axis_labels'):
            self._on(getattr(self.viewer.dims.events, name), self._on_text_change)
    def _text(self) -> str:
        dims = self.viewer.dims
        return ' '.join(dims.axis_labels[d] for d in dims.displayed)


# ---------------------------------------------------------------------------
class PygfxScaleBarOverlay(PygfxCanvasOverlay):
    """Scale bar; length logic identical to VispyScaleBarOverlay."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._canvas_length = 150.0
        self._tick = 11.0
        self._thickness = 3
        self._unit = pint.Quantity('1 pixel')
        self.box = gfx.Mesh(gfx.plane_geometry(1, 1), _overlay_material(gfx.MeshBasicMaterial(color=(0, 0, 0, 0.6))))
        self.bar = _line(width=3, segments=True)
        self.textbox = _TextBox()
        self.node.add(self.box, self.bar, self.textbox.node)
        ev = self.overlay.events
        for name in ('color', 'colored', 'box', 'box_color', 'font_size', 'ticks', 'visible'):
            self._on(getattr(ev, name), self._on_rendering_change)
        self._on(ev.length, self._on_size_or_zoom_change)
        self._on(ev.gridded, self._on_size_or_zoom_change)
        self._on(self.viewer.scene.camera.events.zoom, self._on_size_or_zoom_change)
        self._on(self.viewer.dims.events.order, self._on_unit_change)
        self._on(self.viewer.dims.events.ndisplay, self._on_unit_change)
        self._on(self.viewer.canvas.events.background_color, self._on_rendering_change)
        self._on(self.viewer.canvas.events.size, self._on_size_or_zoom_change)
        self._on(self.viewer.canvas.grid.events, self._on_size_or_zoom_change)
        self.reset()

    def _on_unit_change(self, event: Any = None) -> None:
        if self.viewer.layers.units is not None:
            units = np.array(self.viewer.layers.units)[list(self.viewer.dims.displayed)]
            if any(u.dimensionality != units[0].dimensionality for u in units[1:]):
                show_warning('Displayed dimensions have mismatched dimensionality; using the last axis unit.')
            unit = units[-1]
        else:
            unit = pint.get_application_registry()('dimensionless')
        self._unit = unit * 1
        self._on_size_or_zoom_change()

    def _calculate_best_length(self, desired_length: float) -> tuple[float, Any]:
        current = self._unit * desired_length
        new = current.to_compact()
        factor = current / new
        mag1000 = floor(log(new.magnitude, 1000))
        scaled = new.magnitude * 1000 ** (-mag1000)
        index = max(bisect.bisect_left(PREFERRED_VALUES, scaled) - 1, 0)
        value: float = PREFERRED_VALUES[index]
        if new.dimensionless:
            value = float(Decimal(value) * Decimal(1000) ** mag1000)
        length = ((value * factor) / (1 * self._unit).magnitude).magnitude
        return length, value * new.units

    def _on_size_or_zoom_change(self, event: Any = None) -> None:
        scale = 1 / self.viewer.scene.camera.zoom
        if self.overlay.gridded:
            vh, vw = self.viewer.canvas.viewbox_size(self.viewer.layers)
        else:
            vh, vw = self.viewer.canvas.size
        target = scale * max(vw / 4, 75)
        if self.overlay.length is not None:
            self._canvas_length = self.overlay.length / scale
            quantity = self.overlay.length * self._unit.units
        else:
            rounded, quantity = self._calculate_best_length(target)
            self._canvas_length = rounded / scale
        self._thickness = max((vw + vh) // 700, 3)
        self._thickness += (self._thickness + 1) % 2
        self._tick = max(self._thickness * 3, 11.0)
        self.textbox.set(text=f'{quantity:g~#P}')
        self._on_rendering_change()

    def _on_rendering_change(self, event: Any = None) -> None:
        if not self.overlay.visible:
            return
        color = self.overlay.color if self.overlay.colored else self._get_fgcolor()
        font_pt = self.overlay.font_size or self._default_font_size
        self.textbox.set(color=color, font_size_pt=font_pt)
        tw, th = self.textbox.size()
        L, tick = self._canvas_length, (self._tick if self.overlay.ticks else 0)
        pad = 4.0
        width = max(L, tw) + 2 * pad
        x0 = (width - L) / 2
        y_bar = pad + max(tick / 2, self._thickness / 2)
        segs = [[x0, y_bar], [x0 + L, y_bar]]
        if tick:
            segs += [[x0, y_bar - tick / 2], [x0, y_bar + tick / 2],
                     [x0 + L, y_bar - tick / 2], [x0 + L, y_bar + tick / 2]]
        _set_line(self.bar, np.array(segs))
        self.bar.material.thickness = float(self._thickness)
        self.bar.material.color = tuple(_rgba(color))
        self.textbox.node.local.position = ((width - tw) / 2, y_bar + max(tick / 2, self._thickness) + 2, 0)
        height = y_bar + max(tick / 2, self._thickness) + 2 + th + pad
        self.box.visible = bool(self.overlay.box)
        self.box.material.color = tuple(_rgba(self.overlay.box_color))
        self.box.local.scale = (width, height, 1)
        self.box.local.position = (width / 2, height / 2, 0.5)
        changed = (width, height) != (self.x_size, self.y_size)
        self.x_size, self.y_size = width, height
        if changed:
            self._on_position_change()
        self.canvas.update()

    def _on_visible_change(self, event: Any = None) -> None:
        self._on_size_or_zoom_change()
        super()._on_visible_change()

    def _on_font_size_change(self) -> None:
        self._on_rendering_change()

    def reset(self) -> None:
        super().reset()
        self._on_unit_change()


# ---------------------------------------------------------------------------
def _circle(radius: float, n: int = 64) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi, n + 1)
    return np.column_stack([radius * np.cos(t), radius * np.sin(t)])


class PygfxBrushCircleOverlay(PygfxCanvasOverlay):
    """Brush outline that follows the cursor (labels painting)."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.white = _line('white', 1)
        self.black = _line('black', 1)
        self.node.add(self.black, self.white)
        self._on(self.overlay.events.size, self._on_size_change)
        self._on(self.viewer.events.mouse_over_canvas, self._on_visible_change)
        self._on(self.canvas.events.mouse_move, self._on_mouse_move, position='last')
        self.reset()

    def _on_size_change(self, event: Any = None) -> None:
        r = self.overlay.size / 2
        _set_line(self.white, _circle(r))
        _set_line(self.black, _circle(r + 1))
        self.canvas.update()

    def _on_mouse_move(self, event: Any) -> None:
        if self.overlay.visible:
            self.overlay.position = list(np.asarray(event.pos, float))

    def _on_position_change(self, event: Any = None) -> None:
        if not self.overlay.position_is_frozen:
            x, y = self.overlay.position
            self.node.local.position = (x, y, 0)
            self.canvas.update()

    def _should_be_visible(self) -> bool:
        if not self.overlay.visible:
            return False
        return bool(self.viewer.mouse_over_canvas or self.overlay.position_is_frozen)

    def set_canvas_position(self, x: float, y: float) -> None:
        pass  # free-floating, not tiled

    def reset(self) -> None:
        super().reset()
        self._on_size_change()


def _box_lines(top_left: Any, bot_right: Any) -> np.ndarray:
    (y0, x0), (y1, x1) = top_left, bot_right
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]], float)


class PygfxZoomOverlay(PygfxCanvasOverlay):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.line = _line('white', 2)
        self.node.add(self.line)
        self.reset()

    def _on_position_change(self, event: Any = None) -> None:
        from napari.settings import get_settings

        hl = get_settings().appearance.highlight
        top_left, bot_right = self.overlay.position
        _set_line(self.line, _box_lines(top_left, bot_right))
        self.line.material.thickness = float(hl.highlight_thickness)
        self.line.material.color = tuple(_rgba(hl.highlight_color))
        self.canvas.update()

    def set_canvas_position(self, x: float, y: float) -> None:
        pass

    def reset(self) -> None:
        super().reset()
        self._on_position_change()


# ---------------------------------------------------------------------------
# Scene overlays
# ---------------------------------------------------------------------------
_MARKERS = ['square'] * 4 + ['diamond'] * 4 + ['circle']


class InteractionBoxVisual:
    """Box + handles (port of napari._vispy.visuals.interaction_box)."""

    _edges = np.array([[0, 1], [1, 3], [3, 2], [2, 0], [4, 8]])

    def __init__(self) -> None:
        self.node = gfx.Group()
        self.line = _line((0, 0, 1, 1), 2, segments=True)
        def markers(edge: float) -> gfx.Points:
            return gfx.Points(
                gfx.Geometry(positions=np.zeros((1, 3), np.float32), markers=np.zeros(1, np.int32)),
                _overlay_material(
                    gfx.PointsMarkerMaterial(
                        marker_mode='vertex', size=10, size_space='screen', color='white',
                        edge_color=(0, 0, 1, 1), edge_width=edge, edge_mode='inner',
                    )
                ),
            )

        # pygfx edge widths are per-material, so the selected handle(s) get
        # their own Points object with an edge.
        self.markers = markers(0.0)
        self.selected = markers(2.0)
        self.node.add(self.line, self.markers, self.selected)
        self.edge_color = (0.0, 0.0, 1.0, 1.0)
        self.width = 2.0

    def set_data(self, top_left: Any, bot_right: Any, handles: bool = True, selected: Any = None, rotation: bool = True) -> None:
        verts = generate_interaction_box_vertices(top_left, bot_right, handles=handles, rotation=rotation)
        edges = self._edges if handles else self._edges[:4]
        edges = edges if rotation else edges[:4]
        segs = verts[edges.ravel()]
        _set_line(self.line, segs)
        self.line.material.color = tuple(gfx_color(self.edge_color))
        self.line.material.thickness = self.width
        if handles:
            n = len(verts)
            pos = np.column_stack([verts, np.zeros(n)]).astype(np.float32)
            names = (_MARKERS if rotation else _MARKERS[:8])[:n]
            ints = np.array([int(gfx.MarkerInt[m]) for m in names], np.int32)
            self.markers.geometry = gfx.Geometry(positions=pos, markers=ints)
            self.markers.visible = True
            sel = np.zeros(n, bool)
            if selected is not None:
                sel[selected] = True
            self.selected.visible = bool(sel.any())
            if sel.any():
                self.selected.geometry = gfx.Geometry(positions=pos[sel], markers=ints[sel])
                self.selected.material.edge_color = tuple(gfx_color(self.edge_color))
                self.selected.material.edge_width = self.width
        else:
            self.markers.visible = False
            self.selected.visible = False


class _BoxOverlay(PygfxBaseOverlay):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.box = InteractionBoxVisual()
        self.node.add(self.box.node)
        self._on(self.layer.events.set_data, self._on_visible_change)
    def _on_bounds_change(self, event: Any = None) -> None:
        pass

    def _on_visible_change(self, event: Any = None) -> None:
        if self.layer._slice_input.ndisplay == 2:
            super()._on_visible_change()
            self._on_bounds_change()
        else:
            self.node.visible = False
            self.canvas.update()

    def reset(self) -> None:
        super().reset()
        self._on_bounds_change()


class PygfxSelectionBoxOverlay(_BoxOverlay):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        for name in ('bounds', 'handles', 'selected_handle'):
            self._on(getattr(self.overlay.events, name), self._on_bounds_change)
        self.reset()

    def _on_bounds_change(self, event: Any = None) -> None:
        if self.layer._slice_input.ndisplay == 2:
            top_left, bot_right = self.overlay.bounds
            self.box.set_data(top_left, bot_right, handles=self.overlay.handles, selected=self.overlay.selected_handle)
            self.canvas.update()


class PygfxTransformBoxOverlay(_BoxOverlay):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        for name in ('scale', 'translate', 'rotate', 'shear', 'affine'):
            self._on(getattr(self.layer.events, name), self._on_bounds_change)
        self._on(self.overlay.events.selected_handle, self._on_bounds_change)
        self.reset()

    def _on_bounds_change(self, event: Any = None) -> None:
        if self.layer._slice_input.ndisplay == 2:
            bounds = self.layer._display_bounding_box_augmented_data_level(self.layer._slice_input.displayed)
            top_left, bot_right = (tuple(p) for p in bounds.T)
            sel = self.overlay.selected_handle
            selected = slice(None) if sel == InteractionBoxHandle.INSIDE else sel
            self.box.set_data(top_left, bot_right, handles=True, selected=selected)
            self.canvas.update()


class PygfxBoundingBoxOverlay(PygfxBaseOverlay):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.lines = _line('red', 1, segments=True)
        self.points = gfx.Points(
            gfx.Geometry(positions=np.zeros((1, 3), np.float32)),
            _overlay_material(gfx.PointsMarkerMaterial(size=5, color='blue', size_space='screen', edge_width=0)),
        )
        self.node.add(self.lines, self.points)
        self._on(self.layer.events.set_data, self._on_bounds_change)
        ev = self.overlay.events
        for name in ('lines', 'line_thickness', 'line_color', 'points', 'point_size', 'point_color'):
            self._on(getattr(ev, name), self._on_bounds_change)
        self.reset()

    def _on_bounds_change(self, event: Any = None) -> None:
        displayed = list(self.layer._slice_input.displayed)
        if self.layer.multiscale:
            bounds = self.layer._display_bounding_box_at_level(displayed, 0) + np.array([[0.0, 1.0]])
            scale = np.asarray(self.layer._transforms[0].scale)[displayed]
            bounds = bounds / scale[:, np.newaxis] - 0.5
        else:
            bounds = self.layer._display_bounding_box_augmented_data_level(displayed)
        if len(bounds) == 2:
            bounds = np.pad(bounds, ((1, 0), (0, 0)))
        (z0, z1), (y0, y1), (x0, x1) = bounds
        corners = np.array([[x, y, z] for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)], np.float32)
        edges = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
        _set_line(self.lines, corners[np.array(edges).ravel()])
        o = self.overlay
        self.lines.visible = bool(o.lines)
        self.lines.material.thickness = float(o.line_thickness)
        self.lines.material.color = tuple(_rgba(o.line_color))
        self.points.geometry = gfx.Geometry(positions=corners)
        self.points.visible = bool(o.points)
        self.points.material.size = float(o.point_size)
        self.points.material.color = tuple(_rgba(o.point_color))
        self.canvas.update()


class PygfxLabelsPolygonOverlay(PygfxBaseOverlay):
    """Polygon being drawn in the Labels polygon tool (2D)."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.line = _line('white', 2)
        self.node.add(self.line)
        self._on(self.overlay.events.points, self._on_points_change)
        self._on(self.overlay.events.enabled, self._on_points_change)
        self._on(self.layer.events.selected_label, self._on_color_change)
        self._on(self.layer.events.colormap, self._on_color_change)
        self.reset()

    def _on_color_change(self, event: Any = None) -> None:
        color = self.layer.colormap.map(np.array([self.layer.selected_label]))[0]
        self.line.material.color = tuple(gfx_color(color))
        self.canvas.update()

    def _on_points_change(self, event: Any = None) -> None:
        pts = np.asarray(self.overlay.points, float)
        if len(pts) and self.overlay.enabled:
            dims = list(self.layer._slice_input.displayed)[-2:]
            xy = pts[:, dims][:, ::-1] if pts.shape[1] > 2 else pts[:, ::-1]
            _set_line(self.line, np.vstack([xy, xy[:1]]))
            self.line.visible = True
        else:
            self.line.visible = False
        self.canvas.update()

    def reset(self) -> None:
        super().reset()
        self._on_color_change()
        self._on_points_change()


class PygfxCrosshairOverlay(PygfxBaseOverlay):
    """Crosshair through the current dims point (scene overlay)."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.lines = _line('red', 1, segments=True)
        self.node.add(self.lines)
        self._on(self.viewer.dims.events.point, self._on_change)
        self._on(self.viewer.dims.events.ndisplay, self._on_change)
        if hasattr(self.overlay.events, 'color'):
            self._on(self.overlay.events.color, self._on_change)
        self.reset()

    def _on_change(self, event: Any = None) -> None:
        dims = self.viewer.dims
        displayed = list(dims.displayed)
        extent = self.viewer.layers.extent.world
        point = np.asarray(dims.point)[displayed][::-1]
        lo = np.asarray(extent[0])[displayed][::-1]
        hi = np.asarray(extent[1])[displayed][::-1]
        segs = []
        for axis in range(len(point)):
            a, b = point.copy(), point.copy()
            a[axis], b[axis] = lo[axis], hi[axis]
            segs += [a, b]
        segs = np.array(segs, float)
        if segs.shape[1] == 2:
            segs = np.column_stack([segs, np.zeros(len(segs))])
        _set_line(self.lines, segs)
        color = getattr(self.overlay, 'color', 'red')
        self.lines.material.color = tuple(_rgba(color))
        self.canvas.update()

    def reset(self) -> None:
        super().reset()
        self._on_change()


# ---------------------------------------------------------------------------
_REGISTRY: dict[type, type[PygfxBaseOverlay]] = {
    O.TextOverlay: PygfxTextOverlay,
    O.ScaleBarOverlay: PygfxScaleBarOverlay,
    O.BrushCircleOverlay: PygfxBrushCircleOverlay,
    O.ZoomOverlay: PygfxZoomOverlay,
    O.SelectionBoxOverlay: PygfxSelectionBoxOverlay,
    O.TransformBoxOverlay: PygfxTransformBoxOverlay,
    O.BoundingBoxOverlay: PygfxBoundingBoxOverlay,
    O.LabelsPolygonOverlay: PygfxLabelsPolygonOverlay,
}
for _name, _cls in [
    ('LayerNameOverlay', PygfxLayerNameOverlay),
    ('CurrentSliceOverlay', PygfxCurrentSliceOverlay),
    ('DimsDisplayedOverlay', PygfxDimsDisplayedOverlay),
    ('CrosshairOverlay', PygfxCrosshairOverlay),
]:
    if hasattr(O, _name):
        _REGISTRY[getattr(O, _name)] = _cls


def create_pygfx_overlay(*, overlay: Any, **kwargs: Any) -> PygfxBaseOverlay:
    for cls in type(overlay).__mro__:
        if cls in _REGISTRY:
            return _REGISTRY[cls](overlay=overlay, **kwargs)
    return NullOverlay(overlay=overlay, **kwargs)


__all__ = ['CanvasPosition', 'PygfxBaseOverlay', 'PygfxCanvasOverlay', 'create_pygfx_overlay']
