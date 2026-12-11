"""Every layer type and volume mode draws through napari's own screenshot path."""

import numpy as np
import pytest

from napari_pygfx.canvas import PygfxCanvas


def test_backend_installed(pygfx_viewer):
    assert isinstance(pygfx_viewer.window._qt_viewer.canvas, PygfxCanvas)


def _shot(viewer):
    return viewer.window._qt_viewer.screenshot(flash=False)


@pytest.mark.parametrize('ndisplay', [2, 3])
def test_all_layer_types_draw(pygfx_viewer, ndisplay):
    v = pygfx_viewer
    rng = np.random.default_rng(0)
    v.add_image(rng.random((10, 20, 30)).astype(np.float32))
    v.add_labels((rng.random((10, 20, 30)) * 4).astype(np.uint8))
    v.add_points(rng.uniform(0, 20, (10, 3)), size=2)
    v.add_shapes(np.array([[5, 2, 2], [5, 2, 8], [5, 8, 8], [5, 8, 2]]), shape_type='polygon')
    vec = np.zeros((5, 2, 3)); vec[:, 0] = rng.uniform(0, 10, (5, 3)); vec[:, 1] = 1
    v.add_vectors(vec)
    v.add_surface((rng.uniform(0, 10, (4, 3)), np.array([[0, 1, 2], [1, 2, 3]]), np.arange(4.0)))
    v.add_tracks(np.column_stack([np.zeros(5), np.arange(5), rng.uniform(0, 10, (5, 3))]))
    v.dims.ndisplay = ndisplay
    img = _shot(v)
    assert img[..., :3].max() > 0


@pytest.mark.parametrize('mode', ['mip', 'minip', 'attenuated_mip', 'average', 'translucent', 'additive', 'iso'])
def test_image_volume_modes(pygfx_viewer, mode):
    z, y, x = np.mgrid[:16, :16, :16]
    layer = pygfx_viewer.add_image(np.exp(-((x - 8) ** 2 + (y - 8) ** 2 + (z - 8) ** 2) / 20).astype(np.float32))
    layer.rendering = mode
    pygfx_viewer.dims.ndisplay = 3
    assert _shot(pygfx_viewer)[..., :3].max() > 0


@pytest.mark.parametrize('rendering', ['translucent', 'iso_categorical'])
@pytest.mark.parametrize('gradient', ['fast', 'smooth'])
def test_label_volume_modes(pygfx_viewer, rendering, gradient):
    lab = np.zeros((16, 16, 16), np.uint8)
    lab[4:12, 4:12, 4:12] = 3
    layer = pygfx_viewer.add_labels(lab)
    layer.rendering = rendering
    layer.iso_gradient_mode = gradient
    pygfx_viewer.dims.ndisplay = 3
    assert _shot(pygfx_viewer)[..., :3].max() > 0


def test_label_colors_are_exact(pygfx_viewer):
    lab = np.zeros((20, 20), np.uint16)
    lab[:, 10:] = 40000  # > 2**15: exercises the 16-bit LUT path
    layer = pygfx_viewer.add_labels(lab, opacity=1.0, blending='opaque')
    expected = (np.asarray(layer.colormap.map(np.array([40000])))[0, :3] * 255).round()
    img = _shot(pygfx_viewer)
    h, w = img.shape[:2]
    np.testing.assert_allclose(img[h // 2, int(w * 0.75), :3], expected, atol=2)


def test_selected_label_only(pygfx_viewer):
    lab = np.zeros((20, 20), np.uint8)
    lab[:, :10] = 1
    lab[:, 10:] = 2
    layer = pygfx_viewer.add_labels(lab, opacity=1.0, blending='opaque')
    layer.selected_label = 2
    layer.show_selected_label = True
    img = _shot(pygfx_viewer)
    h, w = img.shape[:2]
    assert img[h // 2, int(w * 0.3), :3].max() == 0  # label 1 hidden
    assert img[h // 2, int(w * 0.7), :3].max() > 0


def test_partial_labels_update(pygfx_viewer):
    lab = np.zeros((20, 20), np.uint8)
    layer = pygfx_viewer.add_labels(lab, opacity=1.0, blending='opaque')
    _shot(pygfx_viewer)
    layer.paint((10, 10), 5, refresh=True)
    img = _shot(pygfx_viewer)
    h, w = img.shape[:2]
    assert img[h // 2, w // 2, :3].max() > 0


def test_mouse_pan_updates_model_camera(pygfx_viewer, qtbot):
    from qtpy.QtCore import QPoint, Qt

    v = pygfx_viewer
    v.add_image(np.zeros((50, 50), np.float32))
    native = v.window._qt_viewer.canvas.native
    before = np.array(v.camera.center)
    qtbot.mousePress(native, Qt.MouseButton.LeftButton, pos=QPoint(50, 50))
    native._translator._last_move_time = 0
    qtbot.mouseMove(native, QPoint(80, 50))
    native._translator.MOVE_THROTTLE_S = 0
    qtbot.mouseMove(native, QPoint(90, 50))
    qtbot.mouseRelease(native, Qt.MouseButton.LeftButton, pos=QPoint(90, 50))
    assert not np.allclose(before, v.camera.center)
