import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('NAPARI_PYGFX_PRESENT_METHOD', 'bitmap')

import pygfx as gfx
import pytest

# Software adapters (llvmpipe, some browsers) lack float32 filtering; the
# backend handles that, but pygfx must not *require* it at device creation.
try:
    import wgpu

    adapter = wgpu.gpu.request_adapter_sync()
    if 'float32-filterable' not in adapter.features:
        gfx.renderers.wgpu.enable_wgpu_features('!float32-filterable')
except Exception:  # noqa: BLE001
    pass


@pytest.fixture
def pygfx_viewer(qtbot):
    import napari
    import napari_pygfx

    napari_pygfx.install()
    viewer = napari.Viewer(show=True)
    yield viewer
    viewer.close()
    napari_pygfx.uninstall()
