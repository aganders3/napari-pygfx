"""Swap napari's vispy backend for this one, without modifying napari.

Only needed for napari versions without the ``experimental.rendering_backend``
setting; with it, choose ``pygfx`` there.

napari's Qt code has three hard references to the vispy backend:

1. ``QtViewer.__init__(canvas_class=VispyCanvas)`` -- a default argument;
2. ``napari._qt.qt_viewer.create_vispy_layer`` -- a module global;
3. ``canvas._scene_canvas._backend._keyEvent(...)`` in ``QtViewer`` and
   ``_QtMainWindow`` -- satisfied by ``PygfxCanvas._scene_canvas`` without
   patching.

(1) and (2) are patched here. When this moves into napari, both become a
``get_settings().experimental.rendering_backend`` lookup.
"""

from __future__ import annotations

import functools
from typing import Any

_installed = False


def install() -> None:
    """Make every new napari viewer use the pygfx backend."""
    global _installed
    if _installed:
        return
    _relax_device_features()  # before anything can create the pygfx device

    import napari._qt.qt_viewer as qt_viewer_mod

    from napari_pygfx.canvas import PygfxCanvas
    from napari_pygfx.layers import create_pygfx_layer

    qt_viewer_mod.create_vispy_layer = create_pygfx_layer
    original_init = qt_viewer_mod.QtViewer.__init__

    @functools.wraps(original_init)
    def __init__(self: Any, *args: Any, canvas_class: Any = None, **kwargs: Any) -> None:
        original_init(self, *args, canvas_class=canvas_class or PygfxCanvas, **kwargs)

    qt_viewer_mod.QtViewer.__init__ = __init__
    qt_viewer_mod.QtViewer._napari_pygfx_original_init = original_init
    _installed = True


@functools.cache
def _relax_device_features() -> None:
    """Don't let pygfx *require* float32 texture filtering.

    pygfx requests it at device creation, so devices without it (software
    rasterisers, VMs, remote desktops, some browsers) fail to start at all.
    The backend has a float16 fallback for that case (see
    ``layers.scalar_field.TextureNormalization``), so ask only for what the
    adapter offers. Must run before pygfx creates its device; runs once.
    """
    try:
        import pygfx as gfx
        import wgpu

        adapter = wgpu.gpu.request_adapter_sync(power_preference='high-performance')
        if 'float32-filterable' not in adapter.features:
            gfx.renderers.wgpu.enable_wgpu_features('!float32-filterable')
    except Exception:  # noqa: BLE001 - never block install on a probe
        pass


def uninstall() -> None:
    """Restore the vispy backend for viewers created afterwards."""
    global _installed
    if not _installed:
        return
    import napari._qt.qt_viewer as qt_viewer_mod
    from napari._vispy import create_vispy_layer

    qt_viewer_mod.create_vispy_layer = create_vispy_layer
    qt_viewer_mod.QtViewer.__init__ = qt_viewer_mod.QtViewer._napari_pygfx_original_init
    _installed = False
