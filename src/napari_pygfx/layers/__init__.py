"""Layer adapters: napari layer models -> pygfx scene subtrees."""

from __future__ import annotations

from typing import Any

from napari.layers import Image, Labels, Layer, Points, Shapes, Surface, Tracks, Vectors


_ADAPTERS = {
    Image: ('image', 'PygfxImageLayer'),
    Labels: ('labels', 'PygfxLabelsLayer'),
    Points: ('points', 'PygfxPointsLayer'),
    Shapes: ('shapes', 'PygfxShapesLayer'),
    Surface: ('surface', 'PygfxSurfaceLayer'),
    Vectors: ('vectors', 'PygfxVectorsLayer'),
    Tracks: ('tracks', 'PygfxTracksLayer'),
}


def _adapter(layer_cls: type[Layer]) -> Any:
    import importlib

    module, name = _ADAPTERS[layer_cls]
    return getattr(importlib.import_module(f'napari_pygfx.layers.{module}'), name)


def create_pygfx_layer(layer: Layer, *args: Any, **kwargs: Any) -> Any:
    """Same contract as ``napari._vispy.create_vispy_layer``."""
    for cls in type(layer).__mro__:
        if cls in _ADAPTERS:
            return _adapter(cls)(layer, *args, **kwargs)
    raise TypeError(f'Could not find pygfx layer for layer of type {type(layer)}')
