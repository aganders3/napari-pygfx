"""Swap napari's vispy backend for this one, without modifying napari.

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
