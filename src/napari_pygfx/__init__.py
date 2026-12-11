"""napari-pygfx: a pygfx (WebGPU) rendering backend for napari.

Usage::

    import napari_pygfx
    napari_pygfx.install()   # before creating viewers
    viewer = napari.Viewer()

or set ``NAPARI_PYGFX=1`` and call :func:`napari_pygfx.install` from a
startup script.
"""

from napari_pygfx._install import install, uninstall

__version__ = '0.1.0.dev0'
__all__ = ['install', 'uninstall']
