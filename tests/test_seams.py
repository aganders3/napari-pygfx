"""napari's backend seams (rendering_backend setting) and the side-by-side view."""

import os

import numpy as np
import pytest
from napari.settings import get_settings
from napari.settings._experimental import ExperimentalSettings

needs_setting = pytest.mark.skipif(
    'rendering_backend' not in ExperimentalSettings.model_fields,
    reason='napari without the experimental.rendering_backend setting',
)


@needs_setting
def test_rendering_backend_setting_selects_pygfx(qtbot, monkeypatch):
    import napari

    from napari_pygfx import PygfxCanvas

    monkeypatch.setattr(get_settings().experimental, 'rendering_backend', 'pygfx')
    viewer = napari.Viewer(show=False)
    try:
        layer = viewer.add_image(np.zeros((4, 4)))
        canvas = viewer.window._qt_viewer.canvas
        assert isinstance(canvas, PygfxCanvas)
        assert type(canvas.layer_to_visual[layer]).__module__.startswith('napari_pygfx')
    finally:
        viewer.close()


needs_gl = pytest.mark.skipif(
    os.environ.get('QT_QPA_PLATFORM') == 'offscreen',
    reason="the vispy canvas needs OpenGL; Qt's offscreen platform has none. "
    'Run with QT_QPA_PLATFORM=cocoa (macOS) or xcb (Linux, e.g. under Xvfb).',
)


@pytest.fixture
def vispy_viewer(qtbot):
    import napari

    viewer = napari.Viewer(show=True)
    yield viewer
    viewer.close()


@needs_gl
def test_side_by_side_view_follows_model(vispy_viewer, qtbot):
    from napari._vispy.canvas import VispyCanvas

    from napari_pygfx import add_pygfx_view

    viewer = vispy_viewer
    first = viewer.add_image(np.random.random((8, 8)))
    size = tuple(viewer.canvas.size)

    view = add_pygfx_view(viewer)

    assert isinstance(viewer.window._qt_viewer.canvas, VispyCanvas)
    assert set(view.layer_to_visual) == {first}  # existing layers mirrored
    second = viewer.add_points(np.zeros((1, 2)))
    assert set(view.layer_to_visual) == {first, second}
    viewer.layers.remove(first)
    assert set(view.layer_to_visual) == {second}

    # follows the main canvas size, never sets it
    assert tuple(view.size) == size
    assert tuple(viewer.canvas.size) == size
    viewer.canvas.size = (200, 300)
    assert tuple(view.size) == (200, 300)

    assert view.screenshot().width() > 0


@needs_gl
def test_side_by_side_view_disconnects_on_close(vispy_viewer, qtbot):
    from napari_pygfx import add_pygfx_view

    viewer = vispy_viewer
    layer = viewer.add_image(np.random.random((8, 8)))
    view = add_pygfx_view(viewer)
    window = view.native.parentWidget()
    with qtbot.waitSignal(view.native.destroyed):
        window.close()

    assert view.layer_to_visual == {}
    callbacks = {getattr(cb, '__self__', None) for cb in viewer.layers.events.inserted.callbacks}
    assert view not in callbacks
    viewer.add_points(np.zeros((1, 2)))  # no error from the closed view
    assert layer in viewer.window._qt_viewer.canvas.layer_to_visual


@needs_gl
def test_side_by_side_view_closes_with_viewer(qtbot):
    import napari

    from napari_pygfx import add_pygfx_view

    viewer = napari.Viewer(show=True)
    view = add_pygfx_view(viewer)
    assert view.native.window().isWindow()
    assert view.native.window() is not viewer.window._qt_window
    with qtbot.waitSignal(view.native.destroyed):
        viewer.close()
