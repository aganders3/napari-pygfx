"""Shared helpers: colour handling, blending, textures, object traversal."""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Any

import numpy as np
import pygfx as gfx

# ---------------------------------------------------------------------------
# Colour parity
# ---------------------------------------------------------------------------
# pygfx converts sRGB colours to linear light, blends there, and re-encodes.
# vispy (and so every napari figure ever made) blends the sRGB values
# directly. For multichannel additive/translucent blending the two give
# visibly different results. In parity mode (default) we feed pygfx values
# that decode back to napari's sRGB numbers and cancel the output encoding,
# so blending happens on the same numbers vispy uses.
#
# Set NAPARI_PYGFX_LINEAR_BLENDING=1 to use pygfx's physically-correct
# (linear) blending instead.
COLOR_PARITY = os.environ.get('NAPARI_PYGFX_LINEAR_BLENDING', '0') != '1'

# The colour space pygfx should assume for textures we upload (colormaps,
# LUTs). In parity mode they're declared "physical" so no decode happens.
TEXTURE_COLORSPACE = 'physical' if COLOR_PARITY else 'srgb'


def _physical_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def gfx_color(rgba: Any) -> np.ndarray:
    """napari RGBA (N, 4) or (4,) float -> value for a pygfx colour slot.

    pygfx applies ``srgb2physical`` to uniform and vertex colours, so in
    parity mode we pre-apply the inverse.
    """
    arr = np.asarray(rgba, dtype=np.float32).copy()
    if arr.shape[-1] == 3:
        arr = np.concatenate([arr, np.ones(arr.shape[:-1] + (1,), np.float32)], -1)
    if COLOR_PARITY:
        arr[..., :3] = _physical_to_srgb(arr[..., :3])
    return arr


def gfx_mesh_color(rgba: Any) -> np.ndarray:
    """napari RGBA -> value for a pygfx *mesh* vertex/face colour buffer.

    Unlike uniform, point and line colours, pygfx assumes mesh vertex/face
    colours are already linear (no decode in mesh.wgsl). In parity mode we
    want napari's numbers blended as-is, so they pass through untouched; in
    linear mode they are decoded on the CPU.
    """
    arr = np.asarray(rgba, dtype=np.float32).copy()
    if arr.shape[-1] == 3:
        arr = np.concatenate([arr, np.ones(arr.shape[:-1] + (1,), np.float32)], -1)
    if not COLOR_PARITY:
        c = np.clip(arr[..., :3], 0, 1)
        arr[..., :3] = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return arr


def configure_output(renderer: gfx.WgpuRenderer) -> None:
    """Cancel pygfx's final linear->sRGB encoding in parity mode."""
    if COLOR_PARITY:
        # pygfx encodes either in the texture format (exact sRGB curve) or
        # with a 1/2.2 power in the output pass. 2.2 cancels the latter
        # exactly and the former to within ~1/255 over [0, 1].
        renderer.gamma_correction = 2.2


def snapshot_rgba(renderer: gfx.WgpuRenderer, physical_size: tuple[int, int] | None = None) -> np.ndarray:
    """Last rendered frame as uint8 RGBA, matching what is on screen.

    pygfx's snapshot is the internal buffer: supersampled (usually 2x) and,
    for uint8 precision, sRGB-encoded, i.e. before the output pass. We
    box-filter it down to the physical canvas size and, in parity mode,
    decode it to the values that reach the screen.
    """
    arr = np.asarray(renderer.snapshot())
    if physical_size is not None:
        w, h = physical_size
        H, W = arr.shape[:2]
        if (H, W) != (h, w) and H % h == 0 and W % w == 0:
            fy, fx = H // h, W // w
            arr = arr.reshape(h, fy, w, fx, -1).astype(np.float32).mean(axis=(1, 3))
            arr = (arr + 0.5).astype(np.uint8)
    if arr.dtype != np.uint8:
        arr = np.clip(arr.astype(np.float32), 0, 1)
        if not COLOR_PARITY:
            arr[..., :3] = _physical_to_srgb(arr[..., :3])
        return np.ascontiguousarray((arr * 255 + 0.5).astype(np.uint8))
    if COLOR_PARITY:
        lut = np.arange(256, dtype=np.float32) / 255
        lut = np.where(lut <= 0.04045, lut / 12.92, ((lut + 0.055) / 1.055) ** 2.4)
        lut8 = (lut * 255 + 0.5).astype(np.uint8)
        arr = arr.copy()
        arr[..., :3] = lut8[arr[..., :3]]
    return np.ascontiguousarray(arr)


# ---------------------------------------------------------------------------
# Blending: napari Blending enum -> pygfx alpha config / depth state
# ---------------------------------------------------------------------------
def _blended(cs: str, cd: str, op: str = 'add') -> dict:
    return {
        'method': 'blended',
        'color_op': op,
        'color_src': cs,
        'color_dst': cd,
        'alpha_op': op,
        'alpha_src': 'one',
        'alpha_dst': 'one',
    }


# (alpha_config, depth_test) mirroring napari._vispy.utils.gl.BLENDING_MODES
BLENDING_MODES: dict[str, tuple[dict, bool]] = {
    'opaque': ({'method': 'opaque'}, True),
    'translucent': (_blended('src-alpha', 'one-minus-src-alpha'), True),
    'translucent_no_depth': (_blended('src-alpha', 'one-minus-src-alpha'), False),
    'additive': (_blended('src-alpha', 'dst-alpha'), False),
    'minimum': (_blended('one', 'one', 'min'), False),
    'multiplicative': (_blended('dst', 'zero'), False),
}


def blending_config(blending: str, first_visible: bool) -> tuple[dict, bool]:
    config, depth_test = BLENDING_MODES[str(blending)]
    if first_visible:
        # Bottom-most visible layer: avoid pathological blending with the
        # canvas background (same rules as VispyBaseLayer._on_blending_change).
        if str(blending) == 'minimum':
            config = _blended('one', 'zero')
        elif str(blending) == 'additive':
            config = _blended('src-alpha', 'zero')
        else:
            config = _blended('src-alpha', 'one-minus-src-alpha')
    return dict(config), depth_test


# Everything napari draws is ordered by layer order, never by pygfx's
# opaque/transparent queues, so all layer materials share one queue.
LAYER_RENDER_QUEUE = 3000
OVERLAY_RENDER_QUEUE = 4000


def apply_blending(material: gfx.Material, blending: str, first_visible: bool) -> None:
    config, depth_test = blending_config(blending, first_visible)
    material.alpha_config = config
    material.depth_test = depth_test
    material.depth_write = depth_test
    material.depth_compare = '<='  # same-plane 2D layers must still draw
    material.render_queue = LAYER_RENDER_QUEUE


def iter_world_objects(node: gfx.WorldObject) -> Iterator[gfx.WorldObject]:
    """All world objects under ``node`` (inclusive) that have a material."""
    for obj in node.iter():
        if getattr(obj, 'material', None) is not None:
            yield obj


# ---------------------------------------------------------------------------
# Textures
# ---------------------------------------------------------------------------
_TEXTURE_DTYPES = {
    np.dtype(np.uint8): np.uint8,
    np.dtype(np.uint16): np.uint16,
    np.dtype(np.int8): np.int8,
    np.dtype(np.int16): np.int16,
    np.dtype(np.float32): np.float32,
}


def texture_ready(data: np.ndarray) -> np.ndarray:
    """Coerce slice data to a dtype pygfx can upload as-is.

    Unlike OpenGL ES (vispy), WebGPU has native 8/16-bit integer and
    32-bit float textures; only 64-bit and 32-bit integer data needs
    converting.
    """
    data = np.asarray(data)
    if data.dtype in _TEXTURE_DTYPES:
        return np.ascontiguousarray(data)
    if data.dtype == bool:
        return np.ascontiguousarray(data, dtype=np.uint8)
    return np.ascontiguousarray(data, dtype=np.float32)


def make_texture(data: np.ndarray, dim: int, **kwargs: Any) -> gfx.Texture:
    return gfx.Texture(texture_ready(data), dim=dim, **kwargs)


def colormap_texture(colors: np.ndarray, interpolation: str = 'linear') -> gfx.TextureMap:
    """1D colormap texture from an (N, 4) float array of napari colours."""
    # rgba16float is filterable on every WebGPU device (rgba32float is not).
    colors = np.ascontiguousarray(colors, dtype=np.float16)
    tex = gfx.Texture(colors, dim=1, colorspace=TEXTURE_COLORSPACE)
    filt = 'nearest' if interpolation == 'zero' else 'linear'
    return gfx.TextureMap(tex, filter=filt, wrap='clamp')


def napari_colormap_lut(colormap: Any, n: int = 256) -> tuple[np.ndarray, str]:
    """Sample a napari Colormap into an (n, 4) LUT."""
    interpolation = str(getattr(colormap, 'interpolation', 'linear'))
    if interpolation == 'zero':
        # Step colormaps: sample the bins exactly.
        n = max(n, 4 * len(colormap.colors))
    return np.asarray(colormap.map(np.linspace(0, 1, n)), dtype=np.float32), interpolation
