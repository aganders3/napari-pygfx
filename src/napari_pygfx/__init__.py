"""napari-pygfx: a pygfx (WebGPU) rendering backend for napari.

With a napari that has the ``experimental.rendering_backend`` setting, pick
``pygfx`` in Preferences > Experimental, or set
``NAPARI_EXPERIMENTAL_RENDERING_BACKEND=pygfx``. napari then imports
:class:`PygfxCanvas` from here.

With older napari, patch it in before creating viewers::

    import napari_pygfx
    napari_pygfx.install()
    viewer = napari.Viewer()

To compare with vispy, show a view-only pygfx canvas beside a viewer::

    napari_pygfx.add_pygfx_view(viewer)
"""

from typing import Any

from napari_pygfx._install import install, uninstall

__version__ = '0.1.0.dev0'
__all__ = ['PygfxCanvas', 'add_pygfx_view', 'install', 'uninstall']


def __getattr__(name: str) -> Any:
    # imported lazily: they pull in pygfx and Qt
    if name == 'PygfxCanvas':
        from napari_pygfx.canvas import PygfxCanvas

        return PygfxCanvas
    if name == 'add_pygfx_view':
        from napari_pygfx.side_by_side import add_pygfx_view

        return add_pygfx_view
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
