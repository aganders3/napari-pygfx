# napari-pygfx

An experimental [pygfx](https://github.com/pygfx/pygfx) (WebGPU) rendering
backend for napari, packaged separately so it can be proven out before
merging into napari.

With a napari that has the `experimental.rendering_backend` setting (the
seam branches below), choose `pygfx` in Preferences > Experimental, or:

```
NAPARI_EXPERIMENTAL_RENDERING_BACKEND=pygfx napari
```

To compare with vispy, show a view-only pygfx canvas beside a viewer:

```python
import napari_pygfx
napari_pygfx.add_pygfx_view(viewer)
```

With an older napari, patch it in:

```python
import napari, napari_pygfx
napari_pygfx.install()          # every viewer created afterwards uses pygfx
viewer = napari.Viewer()
napari_pygfx.uninstall()        # back to vispy for new viewers
```

Try it without cloning anything (needs [uv](https://docs.astral.sh/uv/)):

```
uv run https://raw.githubusercontent.com/aganders3/napari-pygfx/overlays-compat/run_everything.py                 # pygfx
uv run https://raw.githubusercontent.com/aganders3/napari-pygfx/overlays-compat/run_everything.py --vispy         # vispy
uv run https://raw.githubusercontent.com/aganders3/napari-pygfx/overlays-compat/run_everything.py --side-by-side  # both
```

This runs napari's `examples/everything.py` (all layer types, 4D, multiscale)
against napari from the `rendering-backend-setting` branch of
aganders3/napari, the stack of backend seams below.

The side-by-side view follows the viewer model but never writes to it: it
matches the main canvas's size, leaves slicing and multiscale levels to the
main canvas, and ignores the mouse (keys still reach napari's key bindings).
It's a separate fixed-size window, not a dock: docked, a width that tracks
the main canvas would feed back into the main canvas's width.

## Design

**Where the backend plugs in.** It sits at napari's backend boundary
(`napari/_vispy`), not at vispy's API. napari subclasses vispy visuals and
injects GLSL through vispy's shader-template system (`Function`,
`FunctionChain`, `$hooks`). A vispy-API shim would have needed a
GLSL→WGSL translator. Instead each `Vispy*Layer` adapter has a
`Pygfx*Layer` twin with the same methods and the same layer-model event
wiring, so fixes can be ported by diffing the two files.

**Events go straight from Qt to napari.** rendercanvas' own event queue
delivers events on the next draw and merges consecutive moves and wheels.
napari's generator-based mouse callbacks need every press, move and release
in order, at the moment it happens, and the `handled` hand-off between layer
bindings and camera interaction depends on that. `events.py` rebuilds
vispy's state machine (`press_event`, `last_event`, `is_dragging`, 100 Hz
move throttling, the drag button carried on moves). Modifiers and keys are
`str` subclasses, because napari's keybinding code compares them with
vispy `Key` objects.

**The camera model is the only source of truth.** The vispy backend lets
vispy's PanZoom/Arcball cameras own interaction and copies their state back
into `viewer.camera` on every draw. Here the pygfx camera matrix is *derived*
from the model with the same math as `ViewerModel.canvas_to_world`. That is
tested to 1e-6 px across all 8 axis orientations, in 2D and 3D, including
left-handed ones. Gestures edit the model directly, with vispy's speed
constants and arcball convention.

napari's default 3D view is *mirrored* relative to pygfx's xyz frame (the
camera basis has determinant −1). pygfx's volume raycaster assumes a mirrored
camera means reversed depth and relies on front-face culling, which flips
under a mirror; either would make rays run far→near. The napari volume shader
disables both (`cull_mode=none`, `cam_sign=1`). MIP hides this bug because
it's symmetric along the ray, so `test_volume_depth_order_matches_napari_picking`
checks first-hit order against `layer.get_value`.

**Colour parity.** pygfx blends in linear light, while vispy and every
existing napari figure blend sRGB values directly. By default the backend
feeds pygfx values that decode back to napari's numbers and cancels the
output encoding, so additive multichannel images look the same as in vispy.
`NAPARI_PYGFX_LINEAR_BLENDING=1` switches to pygfx's physically correct
blending.

## WGSL ports (`shaders/`)

| napari feature | Implementation |
|---|---|
| Volume `mip`/`minip` with translucent-blending cut-offs, `attenuated_mip`, `average`, `translucent`, `additive`, `iso` (vispy shading) | Extra branches on pygfx's `volume_ray.wgsl` raycaster |
| Labels `iso_categorical` (fast and smooth/Sobel gradients), `translucent_categorical` | Same raycaster, label LUT |
| `plane` depiction (slab) | Raycaster skips samples outside the slab |
| Label colormaps, 2D and 3D, `show_selected_label` | Integer texture (`r8uint`/`r16uint`/`r32uint`) plus an exact `textureLoad` LUT. No float-encoded coordinates, so no 2²³ ceiling |
| Colormaps, contrast limits, gamma | 2D (N×1) colormap texture, napari semantics |
| Points: per-point border width, `canvas_size_limits` | Patched pygfx points shader |
| Tracks fading (TracksFilter) | Patched line shader. Time is carried in the colour alpha and faded per fragment, so the cut is sharp without vispy's `alpha = -1000` trick |
| Experimental clipping planes | pygfx material clipping planes |

The shader patches match specific pygfx 0.18 source lines. Each patch
checks that its anchor text exists and raises a clear error if pygfx
changes, which is why `pygfx` is pinned to `<0.19`.

## Parity with vispy

`tools/compare_vispy.py` renders ten matched scenes through napari's own
screenshot path with each backend (needs a display or Xvfb), and
`tools/montage.py` diffs them. Results on a software rasteriser (llvmpipe),
as max-channel absolute difference in 0–255 grey levels:

| Scene | mean | p99 | px > 32 |
|---|---|---|---|
| images_2d (additive, two channels) | 0.40 | 6 | 0.00% |
| mip_3d | 0.23 | 1 | 0.00% |
| attenuated_mip_3d | 0.27 | 2 | 0.00% |
| iso_3d | 0.10 | 1 | 0.02% |
| labels_2d | 0.12 | 0 | 0.13% |
| tracks_2d | 0.06 | 1 | 0.02% |
| shapes_vectors_2d | 1.29 | 39 | 1.38% |
| points_2d | 2.44 | 59 | 2.11% |
| labels 3D (iso/translucent) | 0.28 | 3 | 0.16% |

See `docs/vispy_vs_pygfx.png` (columns: vispy | pygfx | difference).

## Status and known gaps

Working: canvas, events, keybindings, model-driven 2D/3D camera
(pan/zoom/arcball/fov), grid mode, screenshots; Image (2D, tiled, 3D, RGB),
Labels (2D/3D, painting via partial updates), Points, Shapes, Vectors,
Surface (shading, wireframe, normals, textures), Tracks (tails, graph, ids);
overlays: all of napari's (text, layer name, current slice, dims displayed,
scale bar, colorbar, scene and canvas axes, coordinate grid, crosshair, brush
circle, zoom box, selection/transform boxes, bounding box, labels polygon and
brush stroke, with the labels tools' mouse input).

Gaps, roughly in priority order:

1. **Points:** spherical shading is missing. pygfx has no
   hbar/vbar/arrow/tailed_arrow/clobber/star markers, so they map to the
   nearest shape. Edge anti-aliasing differs slightly.
2. **Coordinate grid lines** use one spacing per plane, set by the zoom.
   vispy's shader works it out per pixel, so oblique 3D planes there show
   finer (often aliased) lines.
3. **2D interpolation kernels:** pygfx has nearest/linear/cubic, so vispy's
   other kernels (lanczos, gaussian, …) and `custom` kernels fall back.
4. **Surface colours are mapped per vertex** on the CPU. vispy maps per
   fragment, which differs slightly on steep colormaps across large
   triangles.
5. **Colormap `low_color`/`high_color`/`nan_color`** aren't applied.
6. **Fonts:** pygfx uses its own font stack rather than napari's Qt fonts.
7. **Screen-space text** (points/shapes labels with `scaling=False`) is
   untested here, because pygfx's screen-space text doesn't render on the
   OpenGL-emulated software adapter used in CI. World-scaled text is tested.
   The axes and coordinate grid labels are screen-space text too.
8. **Multiscale 3D sub-volume tiles and async `_on_poll`** are untested.

Fallback for devices without float32 filtering (some browsers, software
rasterisers): float images are normalised by the contrast-limits range and
uploaded as float16. This is the same normalisation vispy does on the CPU.

## Seams to clean up when merging into napari

In progress as a stack on aganders3/napari (base first):

1. `canvas-camera-depth`: move the 3D camera depth update
   (`canvas.camera._3D_camera.depth_value`) from `QtViewer` into
   `VispyCanvas`.
2. `canvas-key-dispatch`: `canvas.dispatch_key_press/release(qevent)` in place
   of `canvas._scene_canvas._backend._keyEvent(...)`.
3. `canvas-layer-factory`: `QtViewer` calls `canvas.add_visual_for_layer(layer)`
   in place of the module-level `create_vispy_layer` and never handles the
   visual itself.
4. `rendering-backend-setting`: `experimental.rendering_backend`
   (`vispy`/`pygfx`) picks the canvas class; `pygfx` imports
   `napari_pygfx.PygfxCanvas`.

With all four, `install()` isn't needed. It (and `_SceneCanvasShim`) stay for
napari versions without them.

Still to do:

* Backend-agnostic code that lives under `napari/_vispy` and pulls in
  vispy: `generate_vector_meshes`, `utils/cursor.py`, the scale-bar length
  logic, and `Tracks._pad_display_data`'s "xyz for vispy" reordering.
* Other vispy uses outside `_vispy`: `vispy.color`, `vispy.util.keys`,
  `vispy.geometry.Triangulation`, `qt_histogram` (its own `SceneCanvas`).

## Tests

```
pytest tests        # camera math, event contract, every layer
                    # type and volume mode, exact label colours, selection,
                    # partial label painting, mouse pan editing the model,
                    # volume depth order vs napari's picking, backend setting
QT_QPA_PLATFORM=cocoa pytest tests/test_seams.py   # side-by-side view: needs
                    # vispy's OpenGL, which Qt's offscreen platform lacks
                    # (xcb under Xvfb on Linux)
```
