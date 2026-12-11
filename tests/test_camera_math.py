import itertools
import numpy as np
import pytest
from napari.components import ViewerModel
from napari_pygfx.camera import PygfxCamera, camera_frame_xyz


def _project(cam, world_xyz, w, h):
    gc = cam.gfx_camera
    gc.set_view_size(w, h)
    gc.update_projection_matrix() if hasattr(gc, 'update_projection_matrix') else None
    p = gc.projection_matrix @ gc.view_matrix @ np.append(world_xyz, 1)
    ndc = p[:3] / p[3]
    return np.array([(ndc[1] * -0.5 + 0.5) * h, (ndc[0] * 0.5 + 0.5) * w])  # (row, col)


ORIENTS = list(itertools.product(['towards', 'away'], ['up', 'down'], ['left', 'right']))


@pytest.mark.parametrize('ndisplay', [2, 3])
@pytest.mark.parametrize('orientation', ORIENTS)
def test_render_matches_canvas_to_world(ndisplay, orientation):
    v = ViewerModel()
    v.add_image(np.zeros((10, 20, 30)))
    v.dims.ndisplay = ndisplay
    w, h = 640, 480
    v.canvas.size = (h, w)
    v.scene.camera.orientation = orientation
    v.scene.camera.zoom = 7.3
    v.scene.camera.center = (2.0, 5.0, 11.0)
    if ndisplay == 3:
        v.scene.camera.angles = (13.0, -27.0, 61.0)
    cam = PygfxCamera(v.camera, v.dims)
    cam.viewbox_size = np.array([w, h], float)
    cam.scene_diameter = 50
    cam.update()
    for canvas_pos in [(0, 0), (100, 400), (h - 1, w - 1), (h / 2, w / 2)]:
        world = v.canvas_to_world(canvas_pos)
        xyz = np.asarray(world)[list(v.dims.displayed)][::-1]
        if ndisplay == 2:
            xyz = np.append(xyz, 0)
        np.testing.assert_allclose(_project(cam, xyz, w, h), canvas_pos, atol=1e-6 * w)
    # the camera must look along the model's view direction in 3D
    if ndisplay == 3:
        f = camera_frame_xyz(v.camera, 3)
        np.testing.assert_allclose(-f['back'], np.asarray(v.scene.camera.view_direction)[::-1], atol=1e-9)
