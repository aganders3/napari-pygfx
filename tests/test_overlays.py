"""Overlay backends: coverage, colors, drawing, and the labels tools' input."""

import numpy as np
import pytest
from qtpy.QtCore import QPoint, Qt

from napari.utils.color import _readable_color
from napari.utils.colormaps.colormap_utils import _representative_color
from napari_pygfx.overlays import NullOverlay, PygfxBaseOverlay
from napari_pygfx.overlays._colorbar import _ticks
from napari_pygfx.utils import gfx_color


def _shot(viewer):
    return viewer.window._qt_viewer.screenshot(flash=False)


def _canvas(viewer):
    return viewer.window._qt_viewer.canvas


def _visuals(canvas):
    out = [ov for ovs in canvas._viewer_overlay_to_visual.values() for ov in ovs]
    out += [ov for d in canvas._layer_overlay_to_visual.values() for ov in d.values()]
    return out


def _enable_everything(v):
    v.add_image(np.random.default_rng(0).random((8, 20, 30)).astype(np.float32), colormap='magenta')
    labels = v.add_labels(np.zeros((8, 20, 30), np.uint8))
    for layer in v.layers:
        layer.name_overlay.visible = True
        layer.bounding_box.visible = True
    v.layers[0].colorbar.visible = True
    v.scale_bar.visible = True
    v.text_overlay.visible = True
    v.text_overlay.text = 'hi'
    v.canvas.overlays['axes'].visible = True
    for name in ('axes', 'crosshair', 'coordinate_grid'):
        v.scene.overlays[name].visible = True
    for name in ('current_slice', 'dims_displayed'):
        v.canvas.overlays[name].visible = True
    return labels


def test_every_overlay_has_a_backend(pygfx_viewer):
    labels = _enable_everything(pygfx_viewer)
    labels.mode = 'polygon'
    visuals = _visuals(_canvas(pygfx_viewer))
    assert visuals
    missing = sorted(type(ov.overlay).__name__ for ov in visuals if isinstance(ov, NullOverlay))
    assert missing == []
    for ndisplay in (2, 3):
        pygfx_viewer.dims.ndisplay = ndisplay
        assert _shot(pygfx_viewer)[..., :3].max() > 0


def test_layer_name_uses_colormap_color(pygfx_viewer):
    v = pygfx_viewer
    green = v.add_image(np.zeros((4, 4)), colormap='green', name='green')
    gray = v.add_image(np.zeros((4, 4)), colormap='gray', name='gray')
    green.name_overlay.visible = gray.name_overlay.visible = True
    canvas = _canvas(v)
    color = lambda layer: np.asarray(  # noqa: E731
        canvas._layer_overlay_to_visual[layer][layer.name_overlay].textbox.text.material.color
    )
    bg = v.canvas.background_color
    expected = _readable_color(_representative_color(green.colormap, 1.0), bg)
    np.testing.assert_allclose(color(green), gfx_color(expected), atol=1e-3)
    assert np.ptp(color(gray)[:3]) < 1e-3  # gray colormap: plain foreground color
    green.colormap = 'cyan'
    expected = _readable_color(_representative_color(green.colormap, 1.0), bg)
    np.testing.assert_allclose(color(green), gfx_color(expected), atol=1e-3)


def test_colorbar_and_canvas_axes_draw(pygfx_viewer):
    v = pygfx_viewer
    layer = v.add_image(np.linspace(0, 1, 100).reshape(10, 10), colormap='viridis')
    v.canvas.background_color_override = 'black'
    base = _shot(v)[..., :3].astype(int)
    layer.colorbar.visible = True
    v.canvas.overlays['axes'].visible = True
    img = _shot(v)[..., :3].astype(int)
    h, w = img.shape[:2]
    diff = np.abs(img - base).sum(-1) > 30
    assert diff[: h // 3, -w // 4 :].any(), 'colorbar (top right) did not draw'
    assert diff[-h // 3 :, : w // 4].any(), 'canvas axes (bottom left) did not draw'


@pytest.mark.parametrize(
    ('clim', 'expected'),
    [((0, 1), ['0', '0.5', '1']), ((0, 15), ['0', '5', '10', '15'])],
)
def test_colorbar_ticks_like_vispy(clim, expected):
    major, minor, labels = _ticks(clim, 150)
    assert labels == expected
    assert len(minor) > 0


def _click(canvas, qtbot, x, y, button=Qt.MouseButton.LeftButton):
    qtbot.mouseClick(canvas.native, button, pos=QPoint(int(x), int(y)))


def test_labels_polygon_tool_takes_input(pygfx_viewer, qtbot):
    v = pygfx_viewer
    labels = v.add_labels(np.zeros((40, 40), np.uint8))
    labels.mode = 'polygon'
    canvas = _canvas(v)
    h, w = canvas.size
    overlay = labels._overlays['polygon']
    for dx, dy in ((-30, -30), (30, -30), (30, 30)):
        _click(canvas, qtbot, w / 2 + dx, h / 2 + dy)
    # each click adds a vertex (plus the trailing vertex following the cursor)
    assert len(overlay.points) == 4
    visual = canvas._layer_overlay_to_visual[labels][overlay]
    assert visual.fill.visible and visual.nodes.visible


def test_overlay_input_handled_once_with_side_by_side_view(pygfx_viewer, qtbot):
    from napari_pygfx import add_pygfx_view

    v = pygfx_viewer
    labels = v.add_labels(np.zeros((40, 40), np.uint8))
    labels.mode = 'polygon'
    view = add_pygfx_view(v)
    try:
        owners = [
            getattr(cb, '__self__', None)
            for cb in labels.mouse_drag_callbacks
            if isinstance(getattr(cb, '__self__', None), PygfxBaseOverlay)
        ]
        # polygon + brush stroke overlays of the main canvas only
        assert len(owners) == len(set(map(type, owners))) == 2
        assert all(ov.canvas is _canvas(v) for ov in owners)
    finally:
        view.native.parentWidget().close()


def test_canvas_overlay_boxes_default_to_translucent_background(pygfx_viewer):
    # box is on by default; with no box_color, vispy uses the canvas
    # background at 80% alpha (visible over data, not over the background)
    v = pygfx_viewer
    layer = v.add_image(np.ones((4, 4)))
    layer.name_overlay.visible = True
    v.scale_bar.visible = True
    canvas = _canvas(v)
    bg = np.array(v.canvas.background_color, float)
    bg[-1] *= 0.8
    for overlay, ov in (
        (layer.name_overlay, canvas._layer_overlay_to_visual[layer][layer.name_overlay]),
        (v.scale_bar, canvas._viewer_overlay_to_visual[v.scale_bar][0]),
    ):
        assert overlay.box and overlay.box_color is None
        assert ov.box.visible
        np.testing.assert_allclose(ov.box.material.color, gfx_color(bg), atol=1e-3)
        overlay.box = False
        assert not ov.box.visible
