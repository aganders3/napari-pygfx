"""A second, view-only pygfx canvas next to a viewer's main canvas.

The pygfx canvas follows the viewer model (layers, dims, camera, overlays)
but never writes to it: it takes its size from ``viewer.canvas.size``,
leaves slicing and multiscale levels to the main canvas, and ignores the
mouse. Key presses go to the viewer's key bindings, as in the main canvas.

It lives in its own fixed-size window, not a dock: docked, a fixed
width that tracks the main canvas would feed back into the main canvas's
width.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import napari

    from napari_pygfx.canvas import PygfxCanvas


def add_pygfx_view(viewer: napari.Viewer) -> PygfxCanvas:
    """Show the viewer's scene rendered by pygfx in a window beside it."""
    from qtpy.QtCore import Qt
    from qtpy.QtWidgets import QLayout, QVBoxLayout, QWidget

    from napari_pygfx.canvas import PygfxCanvas

    qt_window = viewer.window._qt_window
    qt_viewer = viewer.window._qt_viewer

    # a normal window (a Tool window hides when the app is inactive on macOS);
    # parented, so it closes with the viewer
    container = QWidget(qt_window, Qt.WindowType.Window)
    container.setWindowTitle(f'{qt_window.windowTitle()} (pygfx)')
    container.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    layout = QVBoxLayout(container)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSizeConstraint(QLayout.SizeConstraint.SetFixedSize)

    canvas = PygfxCanvas(
        viewer,
        key_map_handler=qt_viewer._key_map_handler,
        font_manager=qt_viewer._font_manager,
        font_family=qt_viewer._overlay_font,
        parent=container,
        follower=True,
    )
    layout.addWidget(canvas.native)
    container._pygfx_canvas = canvas  # the canvas lives as long as the window

    frame = qt_window.frameGeometry()
    container.move(frame.right() + 8, frame.top())
    container.show()
    return canvas
