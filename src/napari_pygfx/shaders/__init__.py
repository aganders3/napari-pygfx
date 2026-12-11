"""Custom pygfx materials + WGSL shaders for napari rendering features.

Ports of the GLSL napari injects into vispy:

* volume modes: mip / minip with blending cut-offs, attenuated_mip, average,
  translucent, additive, iso (vispy shading), and the label modes
  iso_categorical (fast & smooth gradients) and translucent_categorical;
* the "plane" depiction (render a slab of the volume);
* label colormaps in 2D and 3D, via an exact integer lookup table
  (``textureLoad`` on an integer texture, rather than vispy's float-encoded
  texture coordinates, so there is no precision ceiling at 2**23).

The shaders build on pygfx's own ``volume_ray.wgsl`` / ``image.wgsl`` and
only add functions, so they inherit pygfx's ray setup, clipping planes,
picking and camera handling.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pygfx as gfx
import wgpu
from pygfx.renderers.wgpu import (
    Binding,
    GfxSampler,
    GfxTextureView,
    load_wgsl,
    register_wgpu_render_function,
    register_wgsl_loader,
)
from pygfx.renderers.wgpu.shaders.imageshader import ImageShader
from pygfx.renderers.wgpu.shaders.volumeshader import BaseVolumeShader, VolumeRayShader

NAPARI_VOLUME_MODES = (
    'mip',
    'minip',
    'attenuated_mip',
    'average',
    'translucent',
    'additive',
    'iso',
    'iso_categorical',
    'translucent_categorical',
)
_CATEGORICAL = ('iso_categorical', 'translucent_categorical')

# ---------------------------------------------------------------------------
# WGSL
# ---------------------------------------------------------------------------
LABEL_LUT_WGSL = """
// Exact integer label -> RGBA lookup. The LUT is a 2D rgba32float texture
// with index i at (i % lut_width, i / lut_width).
fn napari_label_color(v: f32) -> vec4<f32> {
    if (v < 0.0) { return vec4<f32>(0.0); }
    let idx = u32(v + 0.5);
    if (u_material.use_selection > 0.5 && f32(idx) != u_material.selection) {
        return vec4<f32>(0.0);
    }
    if (f32(idx) >= u_material.lut_size) { return vec4<f32>(0.0); }
    let w = u32(u_material.lut_width);
    return textureLoad(t_lut, vec2<i32>(i32(idx % w), i32(idx / w)), 0);
}
"""

# Colormaps are 2D (N x 1) rgba16float textures sampled at texel centres, so
# t=0 / t=1 hit the first / last colour exactly. (We avoid 1D textures:
# they are emulated, and broken, on some WebGPU backends.)
CMAP_WGSL = """
fn napari_cmap(t: f32) -> vec4<f32> {
    let n = f32(textureDimensions(t_cmap).x);
    let u = (saturate(t) * (n - 1.0) + 0.5) / n;
    return textureSampleLevel(t_cmap, s_cmap, vec2<f32>(u, 0.5), 0.0);
}

fn napari_clim_gamma(raw: f32) -> f32 {
    let t = (raw - u_material.maprange[0]) / (u_material.maprange[1] - u_material.maprange[0]);
    return saturate(pow(saturate(t), u_material.gamma));
}
"""

IMAGE_SAMPLE_WGSL = """
$$ if img_nchannels == 1
""" + CMAP_WGSL + """
$$ endif
fn sampled_value_to_color(value_rgba: vec4<f32>) -> vec4<f32> {
    $$ if img_nchannels == 1
        return napari_cmap(napari_clim_gamma(value_rgba.r {{ climcorrection }}));
    $$ else
        // RGB(A): contrast limits + gamma per channel, as vispy does
        let v = value_rgba {{ climcorrection }};
        let t = saturate((v.rgb - vec3<f32>(u_material.maprange[0])) / (u_material.maprange[1] - u_material.maprange[0]));
        let rgb = pow(t, vec3<f32>(u_material.gamma));
        $$ if img_nchannels == 4
        return vec4<f32>(rgb, value_rgba.a);
        $$ else
        return vec4<f32>(rgb, 1.0);
        $$ endif
    $$ endif
}
"""

LABELS_IMAGE_SAMPLE_WGSL = (
    LABEL_LUT_WGSL
    + """
fn sampled_value_to_color(value_rgba: vec4<f32>) -> vec4<f32> {
    return napari_label_color(value_rgba.r);
}
"""
)

VOLUME_HELPERS_WGSL = """
// ---- napari helpers ------------------------------------------------------
fn napari_raw(value: vec4<f32>) -> f32 {
    return value.r {{ climcorrection }};
}

fn napari_to_physical(rgb: vec3<f32>) -> vec3<f32> {
    $$ if cmap_colorspace == 'srgb'
        return srgb2physical(rgb);
    $$ else
        return rgb;
    $$ endif
}

$$ if use_cmap
""" + CMAP_WGSL + """
fn napari_color(raw: f32) -> vec4<f32> {
    return napari_cmap(napari_clim_gamma(raw));
}
$$ endif

$$ if use_lut
""" + LABEL_LUT_WGSL + """
$$ endif

// "plane" depiction: only sample inside a slab of the volume.
fn napari_in_plane(coord: vec3<f32>, sizef: vec3<f32>) -> bool {
    if (u_material.plane_enabled < 0.5) { return true; }
    let p = coord * sizef - vec3<f32>(0.5);
    let d = dot(p - u_material.plane_position.xyz, u_material.plane_normal.xyz);
    return abs(d) <= 0.5 * u_material.plane_thickness;
}

fn napari_output(color: vec4<f32>, coord: vec3<f32>, sizef: vec3<f32>) -> RenderOutput {
    let data_pos = coord * sizef - vec3<f32>(0.5);
    let world_pos = u_wobject.world_transform * vec4<f32>(data_pos, 1.0);
    let ndc_pos = u_stdinfo.projection_transform * u_stdinfo.cam_transform * world_pos;
    var out: RenderOutput;
    out.color = vec4<f32>(napari_to_physical(color.rgb), color.a * u_material.opacity);
    out.coord = coord;
    out.depth = ndc_pos.z / ndc_pos.w;
    return out;
}

$$ if mode in ['iso_categorical', 'translucent_categorical']
fn napari_label_val(coord: vec3<f32>, sizef: vec3<f32>) -> f32 {
    // outside the volume counts as background (vispy: u_clamp_at_border=false)
    if (any(coord < vec3<f32>(0.0)) || any(coord > vec3<f32>(1.0))) { return 0.0; }
    return napari_raw(sample_vol(coord, sizef));
}

fn napari_bg_pair(a: f32, b: f32) -> f32 {
    return select(0.0, 1.0, abs(a) < 1e-8 && abs(b) < 1e-8);
}

fn napari_label_gradient(loc: vec3<f32>, dstep: vec3<f32>, cur: f32, sizef: vec3<f32>) -> vec3<f32> {
    $$ if iso_gradient == 'smooth'
        // 3D Sobel-Feldman kernel (vispy SMOOTH_GRADIENT_DEFINITION)
        var g = vec3<f32>(0.0);
        var nxt = vec3<f32>(0.0);
        var prv = vec3<f32>(0.0);
        for (var i = -1; i <= 1; i++) {
            for (var j = -1; j <= 1; j++) {
                for (var k = -1; k <= 1; k++) {
                    let fi = f32(i); let fj = f32(j); let fk = f32(k);
                    let val = napari_label_val(loc + vec3<f32>(fi, fj, fk) * dstep, sizef);
                    let wx = 1.0 + select(0.0, 1.0, j == 0 || k == 0) + 2.0 * select(0.0, 1.0, j == 0 && k == 0);
                    let wy = 1.0 + select(0.0, 1.0, i == 0 || k == 0) + 2.0 * select(0.0, 1.0, i == 0 && k == 0);
                    let wz = 1.0 + select(0.0, 1.0, i == 0 || j == 0) + 2.0 * select(0.0, 1.0, i == 0 && j == 0);
                    g += val * vec3<f32>(-fi * wx, -fj * wy, -fk * wz);
                    if (j == 0 && k == 0) { if (i == 1) { nxt.x = val; } if (i == -1) { prv.x = val; } }
                    if (i == 0 && k == 0) { if (j == 1) { nxt.y = val; } if (j == -1) { prv.y = val; } }
                    if (i == 0 && j == 0) { if (k == 1) { nxt.z = val; } if (k == -1) { prv.z = val; } }
                }
            }
        }
        g.x += (nxt.x - cur) * 2.0 * napari_bg_pair(prv.x, nxt.x);
        g.y += (nxt.y - cur) * 2.0 * napari_bg_pair(prv.y, nxt.y);
        g.z += (nxt.z - cur) * 2.0 * napari_bg_pair(prv.z, nxt.z);
        return g;
    $$ else
        // central differences (vispy FAST_GRADIENT_DEFINITION)
        var g = vec3<f32>(0.0);
        for (var a = 0; a < 3; a++) {
            var ax = vec3<f32>(0.0);
            ax[a] = dstep[a];
            let prv = napari_label_val(loc - ax, sizef);
            let nxt = napari_label_val(loc + ax, sizef);
            g[a] = nxt - prv + (nxt - cur) * 2.0 * napari_bg_pair(prv, nxt);
        }
        return g;
    $$ endif
}
$$ endif
"""

VOLUME_MODES_WGSL = """
$$ elif mode in ['mip', 'minip', 'attenuated_mip', 'average', 'translucent', 'additive', 'iso', 'iso_categorical', 'translucent_categorical']
    fn raycast(sizef: vec3<f32>, nsteps: i32, start_coord: vec3<f32>, step_coord: vec3<f32>) -> RenderOutput {
        let nstepsf = f32(nsteps);
        let cmin = u_material.maprange[0];
        let cmax = u_material.maprange[1];
        // napari's "view ray" in voxel units (same convention as vispy's view_ray)
        let view_vox = normalize(step_coord * sizef);
        let step_len = length(step_coord * sizef);

    $$ if mode in ['mip', 'minip']
        $$ if mode == 'mip'
        var best = u_material.mip_cutoff;
        $$ else
        var best = u_material.minip_cutoff;
        $$ endif
        var besti = -1.0;
        for (var i = 0.0; i < nstepsf; i += 1.0) {
            let c = start_coord + i * step_coord;
            if (!napari_in_plane(c, sizef)) { continue; }
            let v = napari_raw(sample_vol(c, sizef));
            $$ if mode == 'mip'
            if (v > best) { best = v; besti = i; if (best >= cmax) { break; } }
            $$ else
            if (v < best) { best = v; besti = i; if (best <= cmin) { break; } }
            $$ endif
        }
        if (besti < 0.0) { discard; }
        // refine around the coarse hit (vispy: 10 sub-steps of 0.1)
        var best_coord = start_coord + besti * step_coord;
        var best_raw = napari_raw(sample_vol(best_coord, sizef));
        let rstart = start_coord + step_coord * (besti - 0.5);
        for (var k = 0; k < 10; k++) {
            let c = rstart + f32(k) * 0.1 * step_coord;
            let v = napari_raw(sample_vol(c, sizef));
            $$ if mode == 'mip'
            if (v > best && napari_in_plane(c, sizef)) { best = v; best_raw = v; best_coord = c; }
            $$ else
            if (v < best && napari_in_plane(c, sizef)) { best = v; best_raw = v; best_coord = c; }
            $$ endif
        }
        return napari_output(napari_color(best_raw), best_coord, sizef);

    $$ elif mode == 'attenuated_mip'
        var maxval = u_material.mip_cutoff;
        var sumval = 0.0;
        var found = false;
        var max_raw = 0.0;
        var max_coord = start_coord;
        for (var i = 0.0; i < nstepsf; i += 1.0) {
            let c = start_coord + i * step_coord;
            if (!napari_in_plane(c, sizef)) { continue; }
            let v = napari_raw(sample_vol(c, sizef));
            // accumulate in contrast-limit units so attenuation is data-independent
            sumval += step_len * clamp((v - cmin) / (cmax - cmin), 0.0, 1.0);
            let scale = exp(-u_material.attenuation * (sumval - 1.0));
            if (maxval > scale * cmax) {
                break;
            } else if (v * scale > maxval) {
                maxval = v * scale;
                max_raw = v * scale;
                max_coord = c;
                found = true;
            }
        }
        if (!found) { discard; }
        return napari_output(napari_color(max_raw), max_coord, sizef);

    $$ elif mode == 'average'
        var n = 0.0;
        var mean = 0.0;
        for (var i = 0.0; i < nstepsf; i += 1.0) {
            let c = start_coord + i * step_coord;
            if (!napari_in_plane(c, sizef)) { continue; }
            n += 1.0;
            mean += (napari_raw(sample_vol(c, sizef)) - mean) / n;
        }
        if (n < 1.0) { discard; }
        return napari_output(napari_color(mean), start_coord, sizef);

    $$ elif mode in ['translucent', 'additive']
        var acc = vec4<f32>(0.0);
        var any_sample = false;
        for (var i = 0.0; i < nstepsf; i += 1.0) {
            let c = start_coord + i * step_coord;
            if (!napari_in_plane(c, sizef)) { continue; }
            any_sample = true;
            let col = napari_color(napari_raw(sample_vol(c, sizef)));
            $$ if mode == 'translucent'
            let a1 = acc.a;
            let a2 = col.a * (1.0 - a1);
            let alpha = max(a1 + a2, 0.001);
            acc = acc * (a1 / alpha) + col * (a2 / alpha);
            acc.a = alpha;
            if (alpha > 0.99) { break; }
            $$ else
            acc = vec4<f32>(1.0) - (vec4<f32>(1.0) - acc) * (vec4<f32>(1.0) - col);
            $$ endif
        }
        if (!any_sample) { discard; }
        return napari_output(acc, start_coord, sizef);

    $$ elif mode == 'iso'
        // vispy ISO: coarse search, 10-step refinement, then shading applied
        // to the (range-normalised) value before the colormap.
        let thr = u_material.threshold;
        let rmin = u_material.range_min;
        let rspan = max(u_material.range_max - u_material.range_min, 1e-12);
        let dstep = vec3<f32>(1.5) / sizef;
        for (var i = 0.0; i < nstepsf; i += 1.0) {
            let c = start_coord + i * step_coord;
            if (!napari_in_plane(c, sizef)) { continue; }
            let v = napari_raw(sample_vol(c, sizef));
            if (v > thr - 0.2 * rspan) {
                var iloc = c - step_coord;
                for (var k = 0; k < 10; k++) {
                    let s = napari_raw(sample_vol(iloc, sizef));
                    if (s > thr) {
                        var better = (s - rmin) / rspan;
                        var nrm = vec3<f32>(0.0);
                        for (var a = 0; a < 3; a++) {
                            var ax = vec3<f32>(0.0);
                            ax[a] = dstep[a];
                            let v1 = (napari_raw(sample_vol(iloc - ax, sizef)) - rmin) / rspan;
                            let v2 = (napari_raw(sample_vol(iloc + ax, sizef)) - rmin) / rspan;
                            nrm[a] = v1 - v2;
                            better = max(max(v1, v2), better);
                        }
                        var N = normalize(nrm);
                        let V = view_vox;
                        N = select(-N, N, dot(N, V) > 0.0);
                        let lambert = clamp(dot(N, V), 0.0, 1.0);
                        let spec = pow(max(dot(V, N), 0.0), 40.0);
                        let shaded = better * (0.2 + lambert) + spec;
                        let col = napari_color(rmin + shaded * rspan);
                        return napari_output(col, iloc, sizef);
                    }
                    iloc += step_coord * 0.1;
                }
            }
        }
        discard;

    $$ elif mode in ['iso_categorical', 'translucent_categorical']
        let dstep = vec3<f32>(1.5) / sizef;
        for (var i = 0.0; i < nstepsf; i += 1.0) {
            let c = start_coord + i * step_coord;
            if (!napari_in_plane(c, sizef)) { continue; }
            let v = napari_raw(sample_vol(c, sizef));
            if (abs(v) > 1e-8) {
                var iloc = c - step_coord;
                for (var k = 0; k < 10; k++) {
                    let lv = napari_raw(sample_vol(iloc, sizef));
                    var col = napari_label_color(lv);
                    if (col.a > 0.0) {
                        $$ if mode == 'iso_categorical'
                        var N = normalize(napari_label_gradient(iloc, dstep, lv, sizef));
                        let V = view_vox;
                        N = select(-N, N, dot(N, V) > 0.0);
                        let lambert = clamp(dot(N, V), 0.0, 1.0);
                        col = vec4<f32>(col.rgb * (0.2 + lambert), col.a);
                        $$ endif
                        return napari_output(col, iloc, sizef);
                    }
                    iloc += step_coord * 0.1;
                }
            }
        }
        discard;
    $$ endif
        var out: RenderOutput;
        return out;
    }
"""

_MODES_MARKER = '// ---- The different supported render modes ----'
_FALLBACK_MARKER = '$$ else\n    fn raycast('


def _napari_volume_code() -> str:
    code = load_wgsl('volume_ray.wgsl')
    if _MODES_MARKER not in code or _FALLBACK_MARKER not in code:
        raise RuntimeError(
            'napari-pygfx: unexpected pygfx volume_ray.wgsl layout; '
            'the volume shader needs updating for this pygfx version.'
        )
    # Our modes take precedence over pygfx's mip/minip/iso of the same name:
    # rename pygfx's branches so they never match, and drop its iso lighting
    # preamble (it references material fields we don't have).
    for old, new in [
        ("$$ if mode in ['iso']", "$$ if mode in ['__pygfx_iso__']"),
        ("$$ if mode == 'mip'", "$$ if mode == '__pygfx_mip__'"),
        ("$$ elif mode == 'minip'", "$$ elif mode == '__pygfx_minip__'"),
        ("$$ elif mode == 'iso'", "$$ elif mode == '__pygfx_iso__'"),
    ]:
        if old not in code:
            raise RuntimeError(f'napari-pygfx: pygfx volume shader changed ({old!r})')
        code = code.replace(old, new, 1)
    # pygfx flips near/far when det(cam_transform) < 0, assuming a reflected
    # camera means reversed depth. napari mirrors an axis but keeps depth, so
    # the ray must always run near -> far.
    cam_sign_line = 'let cam_sign = sign(determinant(u_stdinfo.cam_transform));'
    if cam_sign_line not in code:
        raise RuntimeError('napari-pygfx: pygfx volume shader changed (cam_sign)')
    code = code.replace(cam_sign_line, 'let cam_sign = 1.0;')
    code = code.replace(_MODES_MARKER, VOLUME_HELPERS_WGSL + '\n' + _MODES_MARKER, 1)
    return code.replace(_FALLBACK_MARKER, VOLUME_MODES_WGSL + '\n' + _FALLBACK_MARKER, 1)


register_wgsl_loader(
    'napari',
    {
        'labels_image_sample.wgsl': LABELS_IMAGE_SAMPLE_WGSL,
        'image_sample.wgsl': IMAGE_SAMPLE_WGSL,
        'image_common.wgsl': load_wgsl('image_common.wgsl').replace(
            "'pygfx.image_sample.wgsl'", "'napari.image_sample.wgsl'"
        ),
        'labels_image_common.wgsl': load_wgsl('image_common.wgsl').replace(
            "'pygfx.image_sample.wgsl'", "'napari.labels_image_sample.wgsl'"
        ),
    },
)


# ---------------------------------------------------------------------------
# Materials
# ---------------------------------------------------------------------------
from napari_pygfx.utils import TEXTURE_COLORSPACE  # noqa: E402


class _UniformMixin:
    uniform_buffer: Any

    def _set_u(self, name: str, value: Any) -> None:
        if np.ndim(value):
            v = np.zeros(4, np.float32)
            v[: len(value)] = value
            value = v
        self.uniform_buffer.data[name] = value
        self.uniform_buffer.update_full()


_LUT_UNIFORMS = {
    'use_selection': 'f4',
    'selection': 'f4',
    'lut_width': 'f4',
    'lut_size': 'f4',
}


def build_lut_texture(colors: np.ndarray, max_width: int = 4096) -> gfx.Texture:
    """(N, 4) float colours -> 2D rgba32float LUT texture (index -> RGBA)."""
    colors = np.asarray(colors, dtype=np.float32).reshape(-1, 4)
    n = len(colors)
    width = max(1, min(n, max_width))
    height = max(1, int(np.ceil(n / width)))
    lut = np.zeros((height * width, 4), np.float32)
    lut[:n] = colors
    return gfx.Texture(lut.reshape(height, width, 4), dim=2, colorspace='physical')


def build_cmap_texture(colors: np.ndarray) -> gfx.Texture:
    """(N, 4) float colours -> (N x 1) rgba16float texture (always filterable)."""
    colors = np.asarray(colors, dtype=np.float16).reshape(1, -1, 4)
    return gfx.Texture(np.ascontiguousarray(colors), dim=2, colorspace=TEXTURE_COLORSPACE)


class _NapariMaterialMixin(_UniformMixin):
    _store: Any

    def _init_napari(self) -> None:
        self._store.lut = None
        self._store.cmap = None
        self._store.cmap_filter = 'linear'
        for name in _LUT_UNIFORMS:
            self._set_u(name, 0.0)
        self._set_u('lut_width', 1.0)

    # colormap (intensity data)
    def set_colormap(self, colors: np.ndarray, interpolation: str = 'linear') -> None:
        self._store.cmap = build_cmap_texture(colors)
        self._store.cmap_filter = 'nearest' if str(interpolation) == 'zero' else 'linear'

    @property
    def cmap(self) -> gfx.Texture | None:
        return self._store.cmap

    @property
    def cmap_filter(self) -> str:
        return self._store.cmap_filter

    # label lookup table
    def set_lut(self, colors: np.ndarray, *, selection: int | None = None) -> None:
        colors = np.asarray(colors, np.float32).reshape(-1, 4)
        tex = build_lut_texture(colors)
        self._store.lut = tex
        self._set_u('lut_width', float(tex.size[0]))
        self._set_u('lut_size', float(len(colors)))
        self.set_selection(selection)

    def set_selection(self, selection: int | None) -> None:
        self._set_u('use_selection', 0.0 if selection is None else 1.0)
        self._set_u('selection', float(selection or 0))

    @property
    def lut(self) -> gfx.Texture | None:
        return self._store.lut


class NapariVolumeMaterial(_NapariMaterialMixin, gfx.VolumeRayMaterial):
    """Volume material implementing napari's rendering modes."""

    uniform_type = dict(
        gfx.VolumeRayMaterial.uniform_type,
        threshold='f4',
        attenuation='f4',
        mip_cutoff='f4',
        minip_cutoff='f4',
        range_min='f4',
        range_max='f4',
        plane_position='4xf4',
        plane_normal='4xf4',
        plane_thickness='f4',
        plane_enabled='f4',
        **_LUT_UNIFORMS,
    )

    def __init__(self, render_mode: str = 'mip', **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._init_napari()
        self.render_mode = render_mode
        self.iso_gradient_mode = 'fast'
        for name, val in [
            ('threshold', 0.5), ('attenuation', 0.05),
            ('mip_cutoff', -3.4e38), ('minip_cutoff', 3.4e38),
            ('range_min', 0.0), ('range_max', 1.0),
            ('plane_thickness', 1.0), ('plane_enabled', 0.0),
        ]:
            self._set_u(name, val)
        self._set_u('plane_normal', (0.0, 0.0, 1.0))

    @property
    def render_mode(self) -> str:  # type: ignore[override]
        return self._store.render_mode

    @render_mode.setter
    def render_mode(self, value: str) -> None:
        if value not in NAPARI_VOLUME_MODES:
            raise ValueError(f'Unsupported napari volume mode: {value!r}')
        self._store.render_mode = value

    @property
    def iso_gradient_mode(self) -> str:
        return self._store.iso_gradient_mode

    @iso_gradient_mode.setter
    def iso_gradient_mode(self, value: str) -> None:
        self._store.iso_gradient_mode = str(value)


class NapariImageMaterial(_NapariMaterialMixin, gfx.ImageBasicMaterial):
    """2D intensity / RGB images with napari colormap semantics."""

    uniform_type = dict(gfx.ImageBasicMaterial.uniform_type, **_LUT_UNIFORMS)

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._init_napari()


class NapariLabelsImageMaterial(NapariImageMaterial):
    """2D labels: integer texture + exact LUT lookup."""

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault('interpolation', 'nearest')
        super().__init__(**kwargs)


# ---------------------------------------------------------------------------
# Shaders
# ---------------------------------------------------------------------------
def _cmap_bindings(material: Any, start: int) -> dict:
    return {
        start: Binding('t_cmap', 'texture/float', GfxTextureView(material.cmap), 'FRAGMENT'),
        start + 1: Binding(
            's_cmap', 'sampler/filtering', GfxSampler(material.cmap_filter, 'clamp'), 'FRAGMENT'
        ),
    }


def _lut_bindings(material: Any, start: int) -> dict:
    return {
        start: Binding('t_lut', 'texture/unfilterable-float', GfxTextureView(material.lut), 'FRAGMENT')
    }


@register_wgpu_render_function(gfx.Volume, NapariVolumeMaterial)
class NapariVolumeShader(VolumeRayShader):
    def get_bindings(self, wobject: Any, shared: Any, scene: Any) -> dict:
        material = wobject.material
        mode = material.render_mode
        categorical = mode in _CATEGORICAL
        self['mode'] = mode
        self['iso_gradient'] = material.iso_gradient_mode
        self['use_lut'] = categorical
        self['use_cmap'] = not categorical
        self['cmap_colorspace'] = TEXTURE_COLORSPACE
        if categorical and material.lut is None:
            raise RuntimeError('categorical volume modes need a label LUT')
        if not categorical and material.cmap is None:
            raise RuntimeError('napari volume modes need a colormap')
        groups = BaseVolumeShader.get_bindings(self, wobject, shared, scene)
        start = len(groups[0])
        extra = _lut_bindings(material, start) if categorical else _cmap_bindings(material, start)
        self.define_bindings(0, extra)
        groups[0].update(extra)
        return groups

    def get_pipeline_info(self, wobject: Any, shared: Any) -> dict:
        info = super().get_pipeline_info(wobject, shared)
        # napari's default 3D view is mirrored relative to pygfx's xyz frame,
        # which flips triangle winding. Don't rely on face culling to pick the
        # ray's exit face: front-face fragments take < 1 step and discard.
        info['cull_mode'] = wgpu.CullMode.none
        return info

    def get_code(self) -> str:
        return _napari_volume_code()


@register_wgpu_render_function(gfx.Image, NapariImageMaterial)
class NapariImageShader(ImageShader):
    _common = 'napari.image_common.wgsl'

    def __init__(self, wobject: Any) -> None:
        super().__init__(wobject)
        self['use_colormap'] = False
        self['colorspace'] = TEXTURE_COLORSPACE

    def _extra_bindings(self, material: Any, start: int) -> dict:
        if self['img_nchannels'] != 1:
            return {}
        if material.cmap is None:
            raise RuntimeError('single-channel napari image needs a colormap')
        return _cmap_bindings(material, start)

    def get_bindings(self, wobject: Any, shared: Any, scene: Any) -> dict:
        groups = super().get_bindings(wobject, shared, scene)
        extra = self._extra_bindings(wobject.material, len(groups[0]))
        if extra:
            self.define_bindings(0, extra)
            groups[0].update(extra)
        return groups

    def get_code(self) -> str:
        return load_wgsl('image.wgsl').replace("'pygfx.image_common.wgsl'", f"'{self._common}'")


@register_wgpu_render_function(gfx.Image, NapariLabelsImageMaterial)
class NapariLabelsImageShader(NapariImageShader):
    _common = 'napari.labels_image_common.wgsl'

    def __init__(self, wobject: Any) -> None:
        super().__init__(wobject)
        self['interpolation'] = 'nearest'  # never interpolate label indices

    def _extra_bindings(self, material: Any, start: int) -> dict:
        if material.lut is None:
            raise RuntimeError('labels image needs a LUT')
        return _lut_bindings(material, start)


# ---------------------------------------------------------------------------
# Points: per-vertex border widths and canvas size limits
# ---------------------------------------------------------------------------
from pygfx.renderers.wgpu.shaders.pointsshader import PointsShader  # noqa: E402


class NapariPointsMaterial(_UniformMixin, gfx.PointsMarkerMaterial):
    """Markers with napari semantics.

    * per-point border width (pygfx only has a per-material edge width),
      given in the same space as the size;
    * ``canvas_size_limits``: the on-screen diameter is clamped to
      [size_min, size_max] logical pixels, scaling the border with it.
    """

    uniform_type = dict(gfx.PointsMarkerMaterial.uniform_type, size_min='f4', size_max='f4')

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault('edge_mode', 'centered')
        super().__init__(**kwargs)
        self.set_size_limits(0.0, 1e6)

    def set_size_limits(self, lo: float, hi: float) -> None:
        self._set_u('size_min', float(lo))
        self._set_u('size_max', float(hi))


_EDGE_LINE = 'let edge_width = u_material.edge_width / size_ratio;  // expressed in logical screen pixels'
_SIZE_AA = 'let size:f32 = size_ref / size_ratio;  // Logical pixels'
_SIZE_NOAA = 'let size:f32 = max(min_size_for_pixel, size_ref / size_ratio);  // non-aa don\'t get smaller.'


@register_wgpu_render_function(gfx.Points, NapariPointsMaterial)
class NapariPointsShader(PointsShader):
    def __init__(self, wobject: Any) -> None:
        super().__init__(wobject)
        self['vertex_edge_width'] = getattr(wobject.geometry, 'edge_widths', None) is not None

    def get_bindings(self, wobject: Any, shared: Any, scene: Any) -> dict:
        groups = super().get_bindings(wobject, shared, scene)
        if self['vertex_edge_width']:
            idx = len(groups[0])
            extra = {idx: Binding('s_edge_widths', 'buffer/read_only_storage', wobject.geometry.edge_widths, 'VERTEX')}
            self.define_bindings(0, extra)
            groups[0].update(extra)
        return groups

    def get_code(self) -> str:
        code = super().get_code()
        for marker in (_EDGE_LINE, _SIZE_AA, _SIZE_NOAA):
            if marker not in code:
                raise RuntimeError('napari-pygfx: pygfx points shader changed; update NapariPointsShader')
        code = code.replace(
            _EDGE_LINE,
            """$$ if vertex_edge_width
        var edge_width = load_s_edge_widths(node_index) / size_ratio;
        $$ else
        var edge_width = u_material.edge_width / size_ratio;
        $$ endif""",
        )
        clamp = """
    let napari_unclamped = size_ref / size_ratio;
    let napari_clamped = clamp(napari_unclamped, u_material.size_min, u_material.size_max);
    edge_width = edge_width * napari_clamped / max(napari_unclamped, 1e-9);"""
        code = code.replace(_SIZE_AA, clamp + '\n        let size:f32 = napari_clamped;')
        code = code.replace(_SIZE_NOAA, clamp + '\n        let size:f32 = max(min_size_for_pixel, napari_clamped);')
        # edge_width may now be unused in some branches; keep WGSL happy
        return code.replace('let edge_width = 0.0;', 'var edge_width = 0.0;')


# ---------------------------------------------------------------------------
# Tracks: per-fragment time fading (port of napari._vispy.filters.tracks)
# ---------------------------------------------------------------------------
from pygfx.renderers.wgpu.shaders.lineshader import LineShader  # noqa: E402


class NapariTracksMaterial(_UniformMixin, gfx.LineMaterial):
    """Line material that fades tracks by time.

    The vertex colour's alpha channel carries each vertex's *time*; the
    fragment shader turns the interpolated time into an alpha using
    ``current_time``, ``tail_length``, ``head_length`` and ``use_fade``,
    exactly as vispy's TracksFilter does (but per fragment, so the cut at
    the current time is sharp without vispy's ``alpha = -1000`` trick).
    """

    uniform_type = dict(
        gfx.LineMaterial.uniform_type,
        current_time='f4',
        tail_length='f4',
        head_length='f4',
        use_fade='f4',
    )

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault('color_mode', 'vertex')
        super().__init__(**kwargs)
        self.set_time(0.0, 30.0, 0.0, True)

    def set_time(self, current: float, tail: float, head: float, use_fade: bool) -> None:
        self._set_u('current_time', float(current))
        self._set_u('tail_length', float(tail))
        self._set_u('head_length', float(head))
        self._set_u('use_fade', 1.0 if use_fade else 0.0)


_LINE_COLOR_MARKER = '    var physical_color = srgb2physical(color.rgb);'
_TRACK_ALPHA_WGSL = """
fn napari_track_alpha(t: f32) -> f32 {
    let cur = u_material.current_time;
    let head = u_material.head_length;
    if (u_material.use_fade < 0.5) {
        return select(1.0, -1.0, t > cur + head);
    }
    if (t > cur + head) { return -1.0; }
    let fade = (head + cur - t) / max(u_material.tail_length + head, 1e-6);
    return clamp(1.0 - fade, 0.0, 1.0);
}
"""


@register_wgpu_render_function(gfx.Line, NapariTracksMaterial)
class NapariTracksShader(LineShader):
    def get_code(self) -> str:
        code = super().get_code()
        if _LINE_COLOR_MARKER not in code or '@fragment' not in code:
            raise RuntimeError('napari-pygfx: pygfx line shader changed; update NapariTracksShader')
        code = code.replace(
            _LINE_COLOR_MARKER,
            """    color.a = napari_track_alpha(color.a);
    if (color.a <= 0.0) { discard; }
""" + _LINE_COLOR_MARKER,
        )
        return code.replace('@fragment', _TRACK_ALPHA_WGSL + '\n@fragment', 1)
