"""Render identical scenes with vispy and pygfx backends; save side-by-sides + diffs."""
import os; OUT = os.environ.get('OUT', 'compare_out'); os.makedirs(OUT, exist_ok=True)
import sys, os, json

import numpy as np, pygfx as gfx
gfx.renderers.wgpu.enable_wgpu_features("!float32-filterable")
import napari, napari_pygfx
backend = os.environ['BACKEND']
if backend == 'pygfx':
    napari_pygfx.install()
import imageio.v3 as iio
rng = np.random.default_rng(0)
z, y, x = np.mgrid[:40, :60, :80]
blob = np.exp(-((x-40)**2 + (y-30)**2 + (z-20)**2) / 300).astype(np.float32)
blob2 = np.exp(-((x-55)**2 + (y-35)**2 + (z-18)**2) / 150).astype(np.float32)
lab = np.zeros((40, 60, 80), np.uint8)
lab[10:30, 10:30, 10:30] = 1; lab[15:35, 30:50, 40:70] = 2; lab[5:15, 40:55, 5:20] = 7

def scene_images(v):
    v.add_image(blob, colormap='magenta', blending='additive', name='a')
    v.add_image(blob2, colormap='green', blending='additive', name='b', contrast_limits=(0, 0.8), gamma=0.7)
def scene_labels(v):
    v.add_labels(lab)
def scene_vectors_shapes(v):
    v.add_shapes([np.array([[10, 10], [40, 40]]), np.array([[30, 20], [55, 30], [45, 50]])], shape_type=['rectangle', 'polygon'], face_color=['coral', 'teal'], edge_color='white', edge_width=1.5, opacity=0.7)
    vec = np.zeros((30, 2, 2)); vec[:, 0] = rng.uniform(5, 55, (30, 2)); vec[:, 1] = rng.normal(0, 4, (30, 2))
    v.add_vectors(vec, edge_width=0.6, edge_color='lime', vector_style='arrow')
def scene_points(v):
    v.add_points(rng.uniform(5, 55, (30, 2)), size=rng.uniform(2, 6, 30), face_color=rng.uniform(0, 1, (30, 3)), symbol=['disc', 'square', 'diamond', 'x', 'cross', 'triangle_up'] * 5, border_width=0.1, border_color='white')
def scene_tracks(v):
    t = np.arange(20)
    tr = np.concatenate([np.column_stack([np.full(20, i), t, 30 + 20*np.sin(t/4 + i), 30 + 20*np.cos(t/5 + i)]) for i in range(3)])
    v.add_tracks(tr, tail_length=8); v.dims.set_point(0, 12)

SCENES = {
    'images_2d': (scene_images, 2, {}),
    'labels_2d': (scene_labels, 2, {}),
    'shapes_vectors_2d': (scene_vectors_shapes, 2, {}),
    'points_2d': (scene_points, 2, {}),
    'tracks_2d': (scene_tracks, 2, {}),
    'mip_3d': (scene_images, 3, {}),
    'attenuated_mip_3d': (scene_images, 3, {'rendering': 'attenuated_mip'}),
    'iso_3d': (scene_images, 3, {'rendering': 'iso'}),
    'labels_translucent_3d': (scene_labels, 3, {}),
    'labels_iso_3d': (scene_labels, 3, {'rendering': 'iso_categorical'}),
}
out = {}
for name, (build, nd, props) in SCENES.items():
    v = napari.Viewer(show=True)
    v.window._qt_window.resize(700, 600)
    build(v)
    for layer in v.layers:
        for k, val in props.items():
            if hasattr(layer, k):
                setattr(layer, k, val)
    v.dims.ndisplay = nd
    v.reset_view()
    if nd == 3:
        v.camera.angles = (15, -35, 60)
    shot = v.window._qt_viewer.canvas.screenshot()
    from napari._qt.utils import QImg2array
    arr = QImg2array(shot)[..., :3]
    iio.imwrite(f'{OUT}/{name}_{backend}.png', arr)
    out[name] = arr.shape
    v.close()
print(backend, json.dumps({k: list(s) for k, s in out.items()}))
