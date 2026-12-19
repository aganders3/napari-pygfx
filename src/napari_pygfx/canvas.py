"""PygfxCanvas: drop-in replacement for ``napari._vispy.canvas.VispyCanvas``.

Implements the attributes and methods ``QtViewer`` / ``_QtMainWindow`` use,
including the private seams they reach into today
(``_scene_canvas._backend._keyEvent`` and ``_scene_canvas.events``), so
no napari Qt code needs patching for input handling.

Rendering: one ``gfx.Scene`` per grid viewbox (or one, without a grid),
rendered into sub-rectangles of a single rendercanvas Qt widget, then a
screen-space scene for canvas overlays.
"""

from __future__ import annotations

import os
import warnings
from functools import partial
from typing import TYPE_CHECKING, Any, ClassVar
from weakref import WeakSet

import numpy as np
import pygfx as gfx
from qtpy import QtCore
from qtpy.QtGui import QImage

from napari.components._viewer_constants import CanvasPosition
from napari.components.overlays import CanvasOverlay
from napari.settings import get_settings
from napari.utils._proxies import ReadOnlyWrapper
from napari.utils.events import disconnect_events
from napari.utils.interactions import (
    mouse_double_click_callbacks,
    mouse_move_callbacks,
    mouse_press_callbacks,
    mouse_release_callbacks,
    mouse_wheel_callbacks,
)
from napari.utils.notifications import show_warning
from napari_pygfx.camera import PygfxCamera
from napari_pygfx.events import MouseEvent, QtEventTranslator
from napari_pygfx.overlays import PygfxCanvasOverlay, create_pygfx_overlay
from napari_pygfx.utils import configure_output, snapshot_rgba

if TYPE_CHECKING:
    from napari.components import ViewerModel
    from napari.layers import Layer
    from napari_pygfx.layers.base import PygfxBaseLayer
    from napari_pygfx.overlays import PygfxBaseOverlay


def _make_widget_class() -> type:
    """Build the Qt widget class lazily (rendercanvas.qt needs Qt imported)."""
    from rendercanvas.qt import QRenderWidget

    class NapariRenderWidget(QRenderWidget):
        """rendercanvas Qt widget delivering input synchronously to napari."""

        resized = QtCore.Signal()

        def __init__(self, translator: QtEventTranslator, *args: Any, **kwargs: Any) -> None:
            size = kwargs.get('size', (800, 600))
            super().__init__(*args, **kwargs)
            self._size_hint = QtCore.QSize(int(size[0]), int(size[1]))
            self._translator = translator
            self.setMouseTracking(True)
            self.setFocusPolicy(QtCore.Qt.FocusPolicy.WheelFocus)

        def sizeHint(self) -> Any:  # noqa: N802
            return self._size_hint

        # Input bypasses rendercanvas' (deferred, coalescing) event queue.
        def mousePressEvent(self, ev: Any) -> None:  # noqa: N802
            event = self._translator.mouse_press(ev)
            if not event.handled:
                ev.ignore()

        def mouseMoveEvent(self, ev: Any) -> None:  # noqa: N802
            event = self._translator.mouse_move(ev)
            if event is None or not event.handled:
                ev.ignore()

        def mouseReleaseEvent(self, ev: Any) -> None:  # noqa: N802
            event = self._translator.mouse_release(ev)
            if not event.handled:
                ev.ignore()

        def mouseDoubleClickEvent(self, ev: Any) -> None:  # noqa: N802
            event = self._translator.mouse_double_click(ev)
            if not event.handled:
                ev.ignore()

        def wheelEvent(self, ev: Any) -> None:  # noqa: N802
            event = self._translator.mouse_wheel(ev)
            if not event.handled:
                ev.ignore()

        def keyPressEvent(self, ev: Any) -> None:  # noqa: N802
            self._translator._keyEvent(self._translator.events.key_press, ev)

        def keyReleaseEvent(self, ev: Any) -> None:  # noqa: N802
            self._translator._keyEvent(self._translator.events.key_release, ev)

        def resizeEvent(self, ev: Any) -> None:  # noqa: N802
            super().resizeEvent(ev)
            self.resized.emit()

    return NapariRenderWidget


class _SceneCanvasShim:
    """What napari reaches for via ``canvas._scene_canvas``."""

    def __init__(self, translator: QtEventTranslator, native: Any) -> None:
        self._backend = translator  # provides _keyEvent(emitter, qevent)
        self.events = translator.events
        self.native = native

    @property
    def size(self) -> tuple[int, int]:
        return self.native.width(), self.native.height()


class PygfxCanvas:
    """pygfx implementation of napari's canvas backend."""

    _instances: ClassVar[WeakSet[PygfxCanvas]] = WeakSet()

    def __init__(
        self,
        viewer: ViewerModel,
        key_map_handler: Any,
        font_manager: Any = None,
        font_family: str = 'Open Sans',
        *args: Any,
        parent: Any = None,
        size: tuple[int, int] = (600, 800),
        follower: bool = False,
        **kwargs: Any,
    ) -> None:
        """``follower=True`` makes a second, view-only canvas on a viewer that
        already has a main canvas (see :func:`napari_pygfx.add_pygfx_view`):
        it builds its own layer visuals, matches ``viewer.canvas.size``
        without writing it, leaves slicing and multiscale levels to the
        main canvas, and ignores the mouse.
        """
        from napari_pygfx._install import _relax_device_features

        _relax_device_features()  # before the renderer creates the device
        self._follower = follower
        self._pause_scene_graph = False
        self._closing = False
        self._last_draw_error: Exception | None = None
        self.max_texture_sizes = None
        self.viewer = viewer
        self._key_map_handler = key_map_handler
        self._font_info = _FontInfo(font_family, font_manager)

        # -- widget, renderer ------------------------------------------------
        self._translator = QtEventTranslator()
        widget_cls = _make_widget_class()
        present = os.environ.get('NAPARI_PYGFX_PRESENT_METHOD')  # e.g. 'bitmap'
        widget_kwargs = {'update_mode': 'ondemand', 'present_method': present} if present else {'update_mode': 'ondemand'}
        h, w = self.viewer.canvas.size if follower else size
        self._native = widget_cls(self._translator, parent, size=(w, h), **widget_kwargs)
        self._scene_canvas = _SceneCanvasShim(self._translator, self._native)
        self.renderer = gfx.WgpuRenderer(self._native)
        configure_output(self.renderer)
        self._native.request_draw(self._draw)

        # -- scenes / cameras ---------------------------------------------------
        self.scene = gfx.Scene()  # single-view world scene
        self.view = _View(self.scene)
        self.camera = PygfxCamera(self.viewer.scene.camera, self.viewer.dims)
        self.grid_views: list[_View] = []
        self.grid_cameras: list[PygfxCamera] = []  # parity with VispyCanvas; one camera serves all
        self._screen_scene = gfx.Scene()  # canvas overlays, pixel space
        self._screen_camera = gfx.OrthographicCamera(1, 1, maintain_aspect=False)
        self._bgcolor = np.array([0, 0, 0, 1], np.float32)

        self.layer_to_visual: dict[Layer, PygfxBaseLayer] = {}
        self._viewer_overlay_to_visual: dict[Any, list[PygfxBaseOverlay]] = {}
        self._layer_overlay_to_visual: dict[Any, dict[Any, PygfxBaseOverlay]] = {}
        self._overlay_callbacks: dict[Any, Any] = {}
        self._last_viewbox_size = np.array((0, 0))
        self._needs_overlay_position_update = False
        self._needs_world_units_update = False
        self._instances.add(self)

        # -- event wiring (same order/semantics as VispyCanvas) ---------------
        ev = self._translator.events
        ev.key_press.connect(self._key_map_handler.on_key_press)
        ev.key_release.connect(self._key_map_handler.on_key_release)
        if not follower:
            ev.mouse_double_click.connect(self._on_mouse_double_click)
            ev.mouse_move.connect(self._on_mouse_move)
            ev.mouse_press.connect(self._on_mouse_press)
            ev.mouse_release.connect(self._on_mouse_release)
            ev.mouse_wheel.connect(self._on_mouse_wheel)
        self._native.resized.connect(self._on_widget_resize)

        cam = self.viewer.scene.camera
        for name in ('center', 'zoom', 'angles', 'perspective', 'orientation'):
            getattr(cam.events, name).connect(self.update)
        cam.events.zoom.connect(self._on_cursor)
        cam.events.view_direction.connect(self._on_view_direction_change)
        self.viewer.cursor.events.style.connect(self._on_cursor)
        self.viewer.cursor.events.size.connect(self._on_cursor)
        self.viewer.events.theme.connect(self._on_bgcolor_change)
        self.viewer.canvas.events.background_color_override.connect(self._on_bgcolor_change)
        self.viewer.dims.events.ndisplay.connect(self._on_ndisplay_change, position='last')
        self.viewer.dims.events.point.connect(self.update)
        self.viewer.canvas.overlays._zoom_box.events.zoom_area.connect(self._on_boxzoom)
        self.viewer.layers.events.reordered.connect(self._update_scenegraph)
        self.viewer.layers.events.removed.connect(self._remove_layer)
        self.viewer.layers.events.begin_batch.connect(self._pause_scene_graph_update)
        self.viewer.layers.events.end_batch.connect(self._resume_scene_graph_update)
        self.viewer.layers.events.units.connect(self._deferred_world_units_update)
        for name in ('stride', 'shape', 'enabled', 'spacing'):
            getattr(self.viewer.canvas.grid.events, name).connect(self._update_scenegraph)
        for coll in (self.viewer.scene.overlays, self.viewer.canvas.overlays):
            coll.events.added.connect(self._update_viewer_overlays)
            coll.events.removed.connect(self._update_viewer_overlays)
            coll.events.changed.connect(self._update_viewer_overlays)
        self.viewer.canvas.overlay_tiling.events.connect(self._defer_canvas_overlay_position_update)
        self.viewer.canvas.events._overlay_positions_changed.connect(
            self._defer_canvas_overlay_position_update
        )
        self.viewer.canvas.events.size.connect(self._on_model_size_change)
        get_settings().appearance.events.font_size.connect(self._update_font_sizes)

        if follower:
            # QtViewer builds the main canvas's visuals; a follower builds its own.
            self._native.setFixedSize(w, h)
            self.viewer.layers.events.inserted.connect(self._on_layer_inserted)
            for layer in self.viewer.layers:
                self.add_visual_for_layer(layer)
        self._native.destroyed.connect(self._disconnect_events)

        self._on_bgcolor_change()
        self._update_viewer_overlays()

    # ------------------------------------------------------------------ Qt
    @property
    def native(self) -> Any:
        return self._native

    @property
    def events(self) -> Any:
        return self._translator.events

    @property
    def destroyed(self) -> Any:
        return self._native.destroyed

    @property
    def screen_changed(self) -> Any:
        return lambda *_: self.update()

    @property
    def size(self) -> tuple[int, int]:
        """(height, width) in logical pixels, like VispyCanvas."""
        return self._native.height(), self._native.width()

    @size.setter
    def size(self, size: tuple[int, int]) -> None:
        h, w = (int(s) for s in size)
        self._native.resize(w, h)

    @property
    def cursor(self) -> Any:
        return self._native.cursor()

    @cursor.setter
    def cursor(self, q_cursor: Any) -> None:
        self._native.setCursor(q_cursor)

    @property
    def bgcolor(self) -> np.ndarray:
        return self._bgcolor

    @bgcolor.setter
    def bgcolor(self, value: Any) -> None:
        from napari.utils.colormaps.standardize_color import transform_color

        self._bgcolor = transform_color(value)[0]
        self.update()

    def _on_bgcolor_change(self, event: Any = None) -> None:
        self.bgcolor = self.viewer.canvas.background_color

    def _set_theme_change(self, theme: str) -> None:  # API parity
        self._on_bgcolor_change()

    def update(self, *args: Any) -> None:
        if not self._closing:
            self._native.request_draw()

    def delete(self) -> None:
        self._native.deleteLater()

    def close(self) -> None:
        self._closing = True
        self._native.close()

    def font_info(self) -> Any:
        return self._font_info

    def add_visual_for_layer(self, layer: Layer) -> PygfxBaseLayer:
        """Build the pygfx visual for a napari layer and add it (napari's canvas API)."""
        from napari_pygfx.layers import create_pygfx_layer

        pygfx_layer = create_pygfx_layer(layer, font_info=self._font_info)
        self.add_layer_visual_mapping(layer, pygfx_layer)
        return pygfx_layer

    def dispatch_key_press(self, event: Any) -> None:
        """Forward a Qt key press from a surrounding widget (napari's canvas API)."""
        self._translator._keyEvent(self._translator.events.key_press, event)

    def dispatch_key_release(self, event: Any) -> None:
        """Forward a Qt key release from a surrounding widget (napari's canvas API)."""
        self._translator._keyEvent(self._translator.events.key_release, event)

    # ---------------------------------------------------------------- drawing
    @property
    def _current_viewbox_size(self) -> tuple[float, float]:
        """(width, height) of one viewbox in logical pixels."""
        h, w = self.viewer.canvas.viewbox_size(self.viewer.layers)
        return float(w), float(h)

    def _viewbox_rects(self) -> list[tuple[_View, tuple[float, float, float, float]]]:
        if not (self.viewer.canvas.grid.enabled and self.grid_views):
            h, w = self.size
            return [(self.view, (0.0, 0.0, float(w), float(h)))]
        vw, vh = self._current_viewbox_size
        spacing = self.viewer.canvas.grid._compute_canvas_spacing(self.size, self.viewer.layers)
        rects = []
        for view in self.grid_views:
            row, col = view.grid_coords
            rects.append((view, (col * (vw + spacing), row * (vh + spacing), vw, vh)))
        return rects

    def _draw(self) -> None:
        try:
            self._draw_impl()
        except Exception as e:
            self._last_draw_error = e  # surfaced by screenshot(); rendercanvas only logs
            raise

    def _draw_impl(self) -> None:
        if self._closing or 0 in self._native.get_physical_size():
            return
        self.on_draw()
        vw, vh = self._current_viewbox_size
        self.camera.viewbox_size = np.array([max(vw, 1), max(vh, 1)])
        self.camera.scene_diameter = self._scene_diameter()
        self.camera.update()
        bg = tuple(float(c) for c in self._bgcolor)
        h, w = self.size
        from napari_pygfx.utils import gfx_color

        self.renderer.set_clear_value(color=tuple(float(c) for c in gfx_color(bg)))
        self._update_headlights()
        for view, rect in self._viewbox_rects():
            if view.layer_count:
                self.renderer.render(view.scene, self.camera.gfx_camera, rect=rect, flush=False)
        # canvas overlays in pixel coordinates (y down)
        sc = self._screen_camera
        sc.width, sc.height = float(w), float(h)
        m = np.eye(4)
        m[:3, 1] = (0, -1, 0)
        m[:3, 2] = (0, 0, -1)
        m[:3, 3] = (w / 2, h / 2, -1000)
        sc.local.matrix = m
        sc.depth_range = (1, 2000)
        self.renderer.render(self._screen_scene, sc, flush=False)
        # overlays with their own scene/camera (canvas axes), drawn on top
        for ov in self._viewport_overlays():
            ov.draw_viewport(self.renderer)
        self.renderer.flush()

    def _update_headlights(self) -> None:
        from napari_pygfx.camera import camera_frame_xyz

        frame = camera_frame_xyz(self.viewer.scene.camera, self.viewer.dims.ndisplay)
        view_dir, up = -frame['back'], frame['up']
        # napari: light_dir = up - view + cross(up, view) (behind, above, beside the viewer)
        light = up - view_dir + np.cross(up, view_dir)
        light /= np.linalg.norm(light) or 1.0
        for view in [self.view, *self.grid_views]:
            view.headlight.local.position = tuple(light)

    def _scene_diameter(self) -> float:
        extent = self.viewer.layers.extent.world
        displayed = list(self.viewer.dims.displayed)
        if extent is None or not len(self.viewer.layers):
            return 1.0
        span = np.asarray(extent[1])[displayed] - np.asarray(extent[0])[displayed]
        span = span[np.isfinite(span)]
        return float(np.linalg.norm(span)) if span.size else 1.0

    @property
    def _viewbox_corners_in_world(self) -> np.ndarray:
        top_left = self.viewer.canvas_to_world((0, 0), (0, 0))
        bottom_right = self.viewer.canvas_to_world(
            self.viewer.canvas.viewbox_size(self.viewer.layers), (0, 0)
        )
        return np.array([top_left, bottom_right])

    def on_draw(self, event: Any = None) -> None:
        """Same responsibilities as VispyCanvas.on_draw (minus camera sync,
        which is unnecessary: the model is the camera)."""
        size = np.array(self._current_viewbox_size)
        if not np.allclose(self._last_viewbox_size, size):
            self._last_viewbox_size = size
            self._needs_overlay_position_update = True
        if self._needs_overlay_position_update:
            self._update_overlay_canvas_positions()
        if self._needs_world_units_update:
            self._update_world_units()
            self._needs_world_units_update = False
        self.viewer.dims._play_ready = True
        if self._follower or self.viewer._slicing_deferred:
            # a follower renders what the main canvas asked to be loaded
            return
        corners = self._viewbox_corners_in_world
        for layer in self.viewer.layers:
            displayed_sorted = sorted(layer._slice_input.displayed)
            nd = len(displayed_sorted)
            if nd > self.viewer.dims.ndisplay:
                displayed_axes = displayed_sorted
            else:
                displayed_axes = list(self.viewer.dims.displayed[-nd:])
            layer._update_draw(
                scale_factor=1 / self.viewer.scene.camera.zoom,
                corner_pixels_displayed=corners[:, displayed_axes],
                shape_threshold=self._current_viewbox_size[::-1],
            )

    def screenshot(self) -> QImage:
        """QImage of the canvas (physical resolution), rendered synchronously."""
        QtCore.QCoreApplication.processEvents()  # apply pending resizes
        self._last_draw_error = None
        self._native.force_draw()
        if self._last_draw_error is not None:
            raise RuntimeError('napari-pygfx: drawing failed') from self._last_draw_error
        arr = snapshot_rgba(self.renderer, tuple(self._native.get_physical_size()))
        h, w = arr.shape[:2]
        img = QImage(arr.data, w, h, 4 * w, QImage.Format.Format_RGBA8888)
        return img.copy()

    def enable_dims_play(self, *args: Any) -> None:
        self.viewer.dims._play_ready = True

    # ------------------------------------------------------------- resizing
    def _on_widget_resize(self) -> None:
        if not self._follower:
            with self.viewer.canvas.events.size.blocker(self._on_widget_resize):
                self.viewer.canvas.size = self.size
        self._needs_overlay_position_update = True
        self.update()

    def _on_model_size_change(self) -> None:
        if self._follower:
            h, w = (int(s) for s in self.viewer.canvas.size)
            self._native.setFixedSize(w, h)
        elif tuple(self.viewer.canvas.size) != tuple(self.size):
            self.size = self.viewer.canvas.size

    def _on_ndisplay_change(self) -> None:
        self._on_view_direction_change()
        self.update()

    # -------------------------------------------------------------- mouse
    def _get_viewbox_at(self, position: Any) -> tuple[Any, tuple[int, int]] | tuple[None, None]:
        if not self.viewer.canvas.grid.enabled:
            return self.view, (0, 0)
        x, y = position
        for view, (rx, ry, rw, rh) in self._viewbox_rects():
            if view.layer_count and rx <= x < rx + rw and ry <= y < ry + rh:
                return view, view.grid_coords
        return None, None

    def _calculate_view_direction(self, event_pos: Any) -> np.ndarray | None:
        dims = self.viewer.dims
        if dims.ndisplay == 2:
            return None
        cam = self.viewer.scene.camera
        if dims.ndim == 2:
            return cam.calculate_nd_view_direction(dims.ndim, dims.displayed)
        d = np.asarray(cam.view_direction, float)
        if cam.perspective > 0:
            # perspective: ray from the eye through the clicked pixel
            vw, vh = self._current_viewbox_size
            _, grid = self._get_viewbox_at(event_pos)
            grid = grid or (0, 0)
            click = np.asarray(self.viewer.canvas_to_world(tuple(event_pos[::-1]), grid))
            click = click[list(dims.displayed)]
            dist = (min(vw, vh) / cam.zoom / 2) / np.tan(np.radians(cam.perspective) / 2)
            eye = np.asarray(cam.center, float) - d * dist
            d = click - eye
        d = d / np.linalg.norm(d)
        nd = np.zeros(dims.ndim)
        nd[list(dims.displayed)] = d
        return nd

    def _process_mouse_event(self, mouse_callbacks: Any, event: MouseEvent) -> None:
        if event.pos is None:
            return
        anchor = event.press_event.pos if event.press_event is not None else event.pos
        view, grid_coords = self._get_viewbox_at(anchor)
        self.viewer.cursor.viewbox = grid_coords
        if view is None:
            event.handled = True
            return
        canvas_position = tuple(event.pos[::-1])

        # lost-release recovery, as in VispyCanvas
        if (
            event.type == 'mouse_press'
            and event.last_event is not None
            and event.last_event.type != 'mouse_release'
            and event.buttons == event.last_event.buttons
            and event.last_event.type == 'mouse_press'
        ):
            self._translator.press_event = None

        cam = self.viewer.scene.camera
        event.view_direction = self._calculate_view_direction(event.pos)
        event.up_direction = cam.calculate_nd_up_direction(self.viewer.dims.ndim, self.viewer.dims.displayed)
        event.camera_zoom = cam.zoom
        event.position = self.viewer.canvas_to_world(canvas_position, grid_coords)
        event.dims_displayed = list(self.viewer.dims.displayed)
        event.dims_point = list(self.viewer.dims.point)
        event.viewbox = grid_coords

        self.viewer.cursor._view_direction = event.view_direction
        self.viewer.cursor.position = tuple(event.position)

        read_only = ReadOnlyWrapper(event, exceptions=('handled',))
        mouse_callbacks(self.viewer, read_only)
        layer = self.viewer.layers.selection.active
        if layer is not None:
            mouse_callbacks(layer, read_only)

        # napari bindings first; camera only if nobody handled it
        if not event.handled:
            if event.type == 'mouse_wheel' and len(event.modifiers) > 0:
                return
            if self.camera.handle_mouse(event):
                event.handled = True

    def _on_mouse_double_click(self, event: MouseEvent) -> None:
        self._process_mouse_event(mouse_double_click_callbacks, event)

    def _on_mouse_move(self, event: MouseEvent) -> None:
        self._process_mouse_event(mouse_move_callbacks, event)

    def _on_mouse_press(self, event: MouseEvent) -> None:
        self._process_mouse_event(mouse_press_callbacks, event)

    def _on_mouse_release(self, event: MouseEvent) -> None:
        self._process_mouse_event(mouse_release_callbacks, event)

    def _on_mouse_wheel(self, event: MouseEvent) -> None:
        self._process_mouse_event(mouse_wheel_callbacks, event)

    def _on_boxzoom(self, zoom_area: Any) -> None:
        box = np.abs(np.diff(self.viewer.canvas.overlays._zoom_box.position, axis=0))
        center = tuple(np.mean(zoom_area, axis=0))
        ratio = np.min(np.array(self._current_viewbox_size) / box)
        cam = self.viewer.scene.camera
        cam.zoom = cam.zoom * np.min(ratio)
        cam.center = center

    def _on_cursor(self, event: Any = None) -> None:
        from napari._vispy.utils.cursor import QtCursorVisual  # pure Qt helper

        cursor = self.viewer.cursor.style
        brush = self.viewer.canvas.overlays._brush_circle
        brush.visible = False
        if cursor in {'square', 'circle', 'circle_frozen'}:
            size = self.viewer.cursor.size
            if self.viewer.cursor.scaled:
                size *= self.viewer.scene.camera.zoom
            size = int(size)
            if (size < 8 or size > (min(*self.size) - 4)) and cursor != 'circle_frozen':
                self.cursor = QtCursorVisual['cross'].value
            elif cursor.startswith('circle'):
                brush.size = size
                if cursor == 'circle_frozen':
                    self.cursor = QtCursorVisual['standard'].value
                    brush.position_is_frozen = True
                else:
                    self.cursor = QtCursorVisual.blank()
                    brush.position_is_frozen = False
                brush.visible = True
            else:
                self.cursor = QtCursorVisual.square(size)
        elif cursor == 'crosshair':
            self.cursor = QtCursorVisual.crosshair()
        else:
            self.cursor = QtCursorVisual[cursor].value

    # -------------------------------------------------------------- layers
    def add_layer_visual_mapping(self, napari_layer: Layer, pygfx_layer: PygfxBaseLayer) -> None:
        pygfx_layer._canvas = self
        self.layer_to_visual[napari_layer] = pygfx_layer
        self._layer_overlay_to_visual[napari_layer] = {}
        napari_layer.events.visible.connect(self._update_scenegraph)
        callback = partial(self._update_layer_overlays, napari_layer)
        napari_layer.events.visible.connect(callback)
        napari_layer._overlays.events.added.connect(callback)
        napari_layer._overlays.events.removed.connect(callback)
        napari_layer._overlays.events.changed.connect(callback)
        napari_layer.events.units.connect(self._deferred_world_units_update)
        self._overlay_callbacks[napari_layer] = callback
        self._deferred_world_units_update()
        pygfx_layer._on_matrix_change()
        self._on_view_direction_change()
        self._update_font_sizes()
        self._update_scenegraph()

    def _on_layer_inserted(self, event: Any) -> None:
        layer = event.value
        self.add_visual_for_layer(layer)

    def _on_view_direction_change(self, event: Any = None) -> None:
        if self.viewer.dims.ndisplay == 2:
            view, up = np.array((0, 0, -1)), np.array((0, -1, 0))
        else:
            view = np.array(self.viewer.scene.camera.view_direction[::-1])
            up = np.array(self.viewer.scene.camera.up_direction[::-1])
        for layer in self.layer_to_visual.values():
            layer._on_view_direction_change(view, up)
        self.update()

    def _deferred_world_units_update(self, event: Any = None) -> None:
        self._needs_world_units_update = True
        self.update()

    def _update_world_units(self) -> None:
        units = self.viewer.layers.extent.units
        if units is None and len(self.viewer.layers) > 0:
            show_warning('Inconsistent units across layers; units will not be used for rendering.')
        for layer in self.layer_to_visual.values():
            layer.world_units = units
        for overlays in self._viewer_overlay_to_visual.values():
            for ov in overlays:
                if hasattr(ov, '_on_unit_change'):
                    ov._on_unit_change()

    def _remove_layer(self, event: Any) -> None:
        self._disconnect_layer(event.value)
        self._deferred_world_units_update()
        if not self._pause_scene_graph:
            self._update_scenegraph()

    def _disconnect_layer(self, layer: Any) -> None:
        callback = self._overlay_callbacks.pop(layer)
        disconnect_events(layer.events, self)
        disconnect_events(layer.events, callback)
        disconnect_events(layer._overlays.events, callback)
        for overlay in layer._overlays.values():
            overlay.events.visible.disconnect(callback)
        layer.events.units.disconnect(self._deferred_world_units_update)
        pygfx_layer = self.layer_to_visual.pop(layer)
        disconnect_events(self.viewer.scene.camera.events, pygfx_layer)
        pygfx_layer.close()
        for overlay, ov in self._layer_overlay_to_visual.pop(layer, {}).items():
            if isinstance(overlay, CanvasOverlay):
                self._disconnect_canvas_overlay_events(overlay)
            ov.close()

    def _pause_scene_graph_update(self, event: Any = None) -> None:
        self._pause_scene_graph = True

    def _resume_scene_graph_update(self, event: Any = None) -> None:
        self._pause_scene_graph = False
        self._update_scenegraph()

    def _update_scenegraph(self, event: Any = None) -> None:
        if self._pause_scene_graph or any(
            layer not in self.layer_to_visual for layer in self.viewer.layers
        ):
            return
        if self.viewer.canvas.grid.enabled:
            self._init_or_update_grid()
            self._setup_layer_views_in_grid()
        else:
            self._setup_single_view()
        self._reorder_layers()
        self._update_viewer_overlays()
        for layer in self.viewer.layers:
            self._update_layer_overlays(layer)
        self.update()

    def _setup_single_view(self) -> None:
        self.view.clear_layers()
        for layer in self.viewer.layers:
            self.view.add_layer(self.layer_to_visual[layer])

    def _init_or_update_grid(self) -> None:
        coords = [rc for rc, _ in self.viewer.canvas.grid.iter_viewboxes(self.viewer.layers)]
        if [v.grid_coords for v in self.grid_views] == coords:
            return
        for v in self.grid_views:
            v.clear_layers()
        self.grid_views = [_View(gfx.Scene(), rc) for rc in coords]

    def _setup_layer_views_in_grid(self) -> None:
        self.view.clear_layers()
        for v in self.grid_views:
            v.clear_layers()
        by_coords = {v.grid_coords: v for v in self.grid_views}
        for rc, layer_indices in self.viewer.canvas.grid.iter_viewboxes(self.viewer.layers):
            for idx in layer_indices:
                by_coords[rc].add_layer(self.layer_to_visual[self.viewer.layers[idx]])

    def _reorder_layers(self) -> None:
        if self.viewer.canvas.grid.enabled:
            for _, idxs in self.viewer.canvas.grid.iter_viewboxes(self.viewer.layers):
                if idxs:
                    self._reorder_layers_in_the_same_view([self.viewer.layers[i] for i in idxs])
        else:
            self._reorder_layers_in_the_same_view(self.viewer.layers)

    def _reorder_layers_in_the_same_view(self, layers: Any) -> None:
        first_visible_found = False
        for i, layer in enumerate(layers):
            pl = self.layer_to_visual[layer]
            if layer.visible and not first_visible_found:
                pl.first_visible = True
                first_visible_found = True
            else:
                pl.first_visible = False
            pl.order = i  # also re-applies blending
        self._defer_canvas_overlay_position_update()
        self.update()

    # ------------------------------------------------------------- overlays
    def _defer_canvas_overlay_position_update(self, event: Any = None) -> None:
        self._needs_overlay_position_update = True
        self.update()

    def _connect_canvas_overlay_events(self, overlay: Any) -> None:
        overlay.events.position.connect(self._update_overlay_canvas_positions, unique=True)
        overlay.events.visible.connect(self._update_overlay_canvas_positions, unique=True)
        overlay.events.gridded.connect(self._update_viewer_overlays, unique=True)

    def _disconnect_canvas_overlay_events(self, overlay: Any) -> None:
        overlay.events.position.disconnect(self._update_overlay_canvas_positions)
        overlay.events.visible.disconnect(self._update_overlay_canvas_positions)
        overlay.events.gridded.disconnect(self._update_viewer_overlays)

    def _overlay_parent(self, overlay: Any, view: _View | None, layer: Any = None) -> gfx.WorldObject:
        if isinstance(overlay, CanvasOverlay):
            return self._screen_scene
        if layer is not None:
            return self.layer_to_visual[layer].child_node
        return (view or self.view).overlay_root

    def _create_or_update_overlay(self, overlay: Any, existing: Any, parent: Any, view: _View | None, **kwargs: Any) -> Any:
        if existing is None:
            existing = create_pygfx_overlay(
                overlay=overlay, viewer=self.viewer, canvas=self, font_info=self._font_info, **kwargs
            )
            existing.set_default_font_size(get_settings().appearance.font_size)
        existing.set_parent(parent)
        existing.view = view
        return existing

    def _update_viewer_overlays(self, event: Any = None) -> None:
        all_overlays = set(self.viewer.scene.overlays.values()) | set(self.viewer.canvas.overlays.values())
        for overlay in set(self._viewer_overlay_to_visual) - all_overlays:
            if isinstance(overlay, CanvasOverlay):
                self._disconnect_canvas_overlay_events(overlay)
            for ov in self._viewer_overlay_to_visual.pop(overlay):
                ov.close()
        for overlay in all_overlays:
            if not overlay.visible:
                overlay.events.visible.connect(self._update_viewer_overlays, unique=True)
                continue
            overlay.events.visible.disconnect(self._update_viewer_overlays)
            canvas_overlay = isinstance(overlay, CanvasOverlay)
            if canvas_overlay:
                self._connect_canvas_overlay_events(overlay)
            visuals = self._viewer_overlay_to_visual.setdefault(overlay, [])
            gridded = (
                self.viewer.canvas.grid.enabled
                and (not canvas_overlay or overlay.gridded)
                and len(self.viewer.layers)
            )
            views = [v for v in self.grid_views if v.layer_count] if gridded else [self.view]
            views = views or [self.view]
            while len(visuals) > len(views):
                visuals.pop().close()
            for i, view in enumerate(views):
                existing = visuals[i] if i < len(visuals) else None
                parent = self._overlay_parent(overlay, view)
                ov = self._create_or_update_overlay(overlay, existing, parent, view if gridded else None)
                if existing is None:
                    visuals.append(ov)
        self._update_overlay_canvas_positions()

    def _update_layer_overlays(self, layer: Any, event: Any = None) -> None:
        overlay_to_visual = self._layer_overlay_to_visual.setdefault(layer, {})
        should_remove = (
            self.viewer.canvas.grid.enabled and abs(self.viewer.canvas.grid.stride) == 1 and not layer.visible
        )
        if layer not in self.viewer.layers or should_remove:
            to_remove = set(layer._overlays.values())
        else:
            to_remove = set(overlay_to_visual) - set(layer._overlays.values())
        for overlay in to_remove:
            if isinstance(overlay, CanvasOverlay):
                self._disconnect_canvas_overlay_events(overlay)
            if ov := overlay_to_visual.pop(overlay, None):
                ov.close()
        if layer not in self.viewer.layers or should_remove:
            return
        callback = self._overlay_callbacks[layer]
        for overlay in layer._overlays.values():
            if not overlay.visible:
                overlay.events.visible.connect(callback, unique=True)
                continue
            overlay.events.visible.disconnect(callback)
            existing = overlay_to_visual.get(overlay)
            view = None
            if isinstance(overlay, CanvasOverlay):
                self._connect_canvas_overlay_events(overlay)
                if self.viewer.canvas.grid.enabled:
                    rc = self.viewer.canvas.grid.position(self.viewer.layers.index(layer), layers=self.viewer.layers)
                    view = next((v for v in self.grid_views if v.grid_coords == tuple(rc)), None)
            parent = self._overlay_parent(overlay, view, layer=None if isinstance(overlay, CanvasOverlay) else layer)
            overlay_to_visual[overlay] = self._create_or_update_overlay(overlay, existing, parent, view, layer=layer)
        self._update_overlay_canvas_positions()

    def _ordered_canvas_overlays(self) -> list[tuple[Any, PygfxCanvasOverlay, Any]]:
        """Visible, tileable canvas overlays in tiling order (see VispyCanvas)."""
        tiling = self.viewer.canvas.overlay_tiling
        out: list[tuple[Any, Any, Any]] = []

        def tileable(o: Any) -> bool:
            return isinstance(o, CanvasOverlay) and o.visible and o.position in list(CanvasPosition)

        def gridded(o: Any) -> bool:
            return bool(o.gridded and self.viewer.canvas.grid.enabled and len(self.viewer.layers))

        for overlay, visuals in self._viewer_overlay_to_visual.items():
            if visuals and tileable(overlay) and not gridded(overlay):
                out.append((overlay, visuals[0], None))
        for idx, (rc, layer_indices) in enumerate(self.viewer.canvas.grid.iter_viewboxes(self.viewer.layers)):
            if not layer_indices:
                break
            view = rc if (self.viewer.canvas.grid.enabled and len(self.viewer.layers)) else None
            for overlay, visuals in self._viewer_overlay_to_visual.items():
                if visuals and tileable(overlay) and gridded(overlay) and idx < len(visuals):
                    out.append((overlay, visuals[idx], view))
            direct, reverse = [], []
            for li in layer_indices:
                layer = self.viewer.layers[li]
                for overlay, ov in self._layer_overlay_to_visual.get(layer, {}).items():
                    if not (isinstance(overlay, CanvasOverlay) and layer.visible and tileable(overlay)):
                        continue
                    pos = str(overlay.position)
                    mode = getattr(tiling, pos)
                    if ('_left' in pos and mode == 'horizontal') or ('top_' in pos and mode == 'vertical'):
                        reverse.append((overlay, ov, view))
                    else:
                        direct.append((overlay, ov, view))
            out.extend(reversed(reverse))
            out.extend(direct)
        return out

    def _viewport_overlays(self) -> list[PygfxCanvasOverlay]:
        visuals = [ov for ovs in self._viewer_overlay_to_visual.values() for ov in ovs]
        visuals += [ov for d in self._layer_overlay_to_visual.values() for ov in d.values()]
        return [ov for ov in visuals if getattr(ov, 'has_viewport', False)]

    def _update_overlay_canvas_positions(self, event: Any = None) -> None:
        tiling = self.viewer.canvas.overlay_tiling
        x_pad, y_pad = tiling.padding
        x_tot: dict[Any, dict] = {}
        y_tot: dict[Any, dict] = {}
        rects = {v.grid_coords: r for v, r in self._viewbox_rects()}
        for overlay, ov, view in self._ordered_canvas_overlays():
            ov.update_size()
            xs = x_tot.setdefault(view, dict.fromkeys(CanvasPosition, x_pad))
            ys = y_tot.setdefault(view, dict.fromkeys(CanvasPosition, y_pad))
            x_off, y_off = xs[overlay.position], ys[overlay.position]
            if getattr(tiling, str(overlay.position)) == 'horizontal':
                xs[overlay.position] += ov.x_size + x_pad
            else:
                ys[overlay.position] += ov.y_size + y_pad
            if view is None:
                (y_max, x_max), x0, y0 = self.size, 0.0, 0.0
            else:
                x0, y0, x_max, y_max = rects.get(view, (0, 0, *self._current_viewbox_size))
            pos = str(overlay.position)
            x = y = 0.0
            if 'top' in pos:
                y = y_off
            elif 'middle' in pos:
                y = y_max / 2 - ov.y_size / 2
            elif 'bottom' in pos:
                y = y_max - ov.y_size - y_off
            if 'left' in pos:
                x = x_off
            elif 'right' in pos:
                x = x_max - ov.x_size - x_off
            elif 'center' in pos:
                x = x_max / 2 - ov.x_size / 2
            ov.set_canvas_position(x0 + x, y0 + y)
        self._needs_overlay_position_update = False
        self.update()

    def _update_font_sizes(self, event: Any = None, *, font_size: int | None = None) -> None:
        if font_size is None:
            font_size = get_settings().appearance.font_size
        for visuals in self._viewer_overlay_to_visual.values():
            for ov in visuals:
                ov.set_default_font_size(font_size)
        for layer in self.layer_to_visual.values():
            layer.set_default_font_size(font_size)
        for d in self._layer_overlay_to_visual.values():
            for ov in d.values():
                ov.set_default_font_size(font_size)

    def _disconnect_events(self) -> None:
        """Drop every model connection; runs when the widget is destroyed."""
        viewer = self.viewer
        self._closing = True
        for layer in list(self.layer_to_visual):
            self._disconnect_layer(layer)
        for overlay, visuals in self._viewer_overlay_to_visual.items():
            overlay.events.visible.disconnect(self._update_viewer_overlays)
            if isinstance(overlay, CanvasOverlay):
                self._disconnect_canvas_overlay_events(overlay)
            for ov in visuals:
                ov.close()
        self._viewer_overlay_to_visual.clear()
        for group in (
            viewer.events,
            viewer.scene.camera.events,
            viewer.dims.events,
            viewer.layers.events,
            viewer.cursor.events,
            viewer.canvas.events,
            viewer.canvas.grid.events,
            viewer.scene.overlays.events,
            viewer.canvas.overlays.events,
            get_settings().appearance.events,
        ):
            disconnect_events(group, self)
        viewer.canvas.overlay_tiling.events.disconnect(self._defer_canvas_overlay_position_update)
        viewer.canvas.overlays._zoom_box.events.zoom_area.disconnect(self._on_boxzoom)


class _View:
    """A viewbox: world scene plus its grid coordinates."""

    def __init__(self, scene: gfx.Scene, grid_coords: tuple[int, int] = (0, 0)) -> None:
        self.scene = scene
        self.grid_coords = tuple(grid_coords)
        self.layers_root = gfx.Group(name='layers')
        self.overlay_root = gfx.Group(name='scene-overlays')
        # Headlight for shaded surfaces (vispy's ShadingFilter equivalent).
        # Match vispy's ShadingFilter (napari's defaults): base * (0.25 +
        # 0.7 * N.L). pygfx divides diffuse light by pi (three.js
        # convention), so the intensities are scaled by pi.
        self.ambient = gfx.AmbientLight(intensity=0.25 * np.pi)
        self.headlight = gfx.DirectionalLight(intensity=0.7 * np.pi)
        scene.add(self.layers_root, self.overlay_root, self.ambient, self.headlight)
        self.layer_count = 0

    def add_layer(self, pl: Any) -> None:
        if pl.node.parent is not None:
            pl.node.parent.remove(pl.node)
        self.layers_root.add(pl.node)
        self.layer_count += 1

    def clear_layers(self) -> None:
        for child in list(self.layers_root.children):
            self.layers_root.remove(child)
        self.layer_count = 0


class _FontInfo:
    def __init__(self, face: str, font_manager: Any) -> None:
        self.face = face
        self.font_manager = font_manager


__all__ = ['PygfxCanvas']

