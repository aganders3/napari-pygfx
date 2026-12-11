"""Model-driven camera for the pygfx backend.

The vispy backend keeps two sources of truth: vispy's PanZoom/Arcball
cameras own interaction, and ``VispyCamera.on_draw`` copies their state
back into ``viewer.camera`` every frame. Here the napari ``Camera`` model
is the only source of truth:

* the pygfx camera matrix is *derived* from the model using the same math
  as ``ViewerModel.canvas_to_world`` (so picking and rendering can't drift);
* mouse interaction edits the model directly, reproducing vispy's gestures
  and speed constants so it feels the same to users.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import pygfx as gfx
from scipy.spatial.transform import Rotation

from napari.utils.camera_orientations import (
    angles_from_view_and_up_directions,
    view_and_up_directions_from_angles,
)

if TYPE_CHECKING:
    from napari.components import Camera, Dims

    from napari_pygfx.events import MouseEvent

# vispy constants, kept so interaction feels identical.
PANZOOM_ZOOM_FACTOR = 0.007  # PanZoomCamera.zoom_factor
ARCBALL_ZOOM_FACTOR = 0.007  # PerspectiveCamera.zoom_factor
WHEEL_3D_BASE = 1.1  # PerspectiveCamera: scale_factor *= 1.1 ** -delta


# ---------------------------------------------------------------------------
# Camera math (single place for model -> view)
# ---------------------------------------------------------------------------
def orientation_flips(camera: Camera) -> tuple[float, float]:
    """(vertical, horizontal) canvas flips, as used by canvas_to_world."""
    vertical, horizontal = camera.orientation2d
    return (
        -1.0 if str(vertical) == 'up' else 1.0,
        -1.0 if str(horizontal) == 'left' else 1.0,
    )


def screen_basis_zyx(camera: Camera, ndisplay: int) -> tuple[np.ndarray, np.ndarray]:
    """World (napari zyx, 3-vector) directions of canvas +row and +col.

    These are exactly the columns ``canvas_to_world`` multiplies the canvas
    offset by, so the rendered view and the model's picking always agree.
    """
    flip_v, flip_h = orientation_flips(camera)
    if ndisplay == 2:
        down = np.array([0.0, flip_v, 0.0])
        right = np.array([0.0, 0.0, flip_h])
    else:
        rot_t = Rotation.from_euler('xyz', camera.angles, degrees=True).as_matrix().T
        down = rot_t[:, 1] * flip_v
        right = rot_t[:, 2] * flip_h
    return down, right


def camera_frame_xyz(camera: Camera, ndisplay: int) -> dict[str, np.ndarray]:
    """Right/up/back unit vectors and center, in pygfx (xyz) order."""
    down, right = screen_basis_zyx(camera, ndisplay)
    right_xyz = right[::-1]
    up_xyz = -down[::-1]
    center = np.zeros(3)
    c = np.asarray(camera.center, dtype=float)[-ndisplay:]
    center[: len(c)] = c[::-1]
    if ndisplay == 3:
        forward_xyz = np.asarray(camera.view_direction, dtype=float)[::-1]
        back_xyz = -forward_xyz / np.linalg.norm(forward_xyz)
    else:
        back_xyz = np.cross(right_xyz, up_xyz)
    return {'right': right_xyz, 'up': up_xyz, 'back': back_xyz, 'center': center}


# ---------------------------------------------------------------------------
# vispy-compatible arcball (pure numpy; same conventions as napari._vispy.camera)
# ---------------------------------------------------------------------------
def _qmul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 + y1 * w2 + z1 * x2 - x1 * z2,
        w1 * z2 + z1 * w2 + x1 * y2 - y1 * x2,
    ])


def _qnorm(q: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(q)
    return q / n if n else np.array([1.0, 0, 0, 0])


def _arcball(xy: np.ndarray, wh: np.ndarray) -> np.ndarray:
    x, y = xy
    w, h = wh
    r = (w + h) / 2.0
    x, y = -(2.0 * x - w) / r, (2.0 * y - h) / r
    h = np.sqrt(x * x + y * y)
    q = (0.0, x / h, y / h, 0.0) if h > 1.0 else (0.0, x, y, np.sqrt(1.0 - h * h))
    return _qnorm(np.array(q))


def _vispy_flips(orientation: Any) -> np.ndarray:
    default = ('right', 'down', 'away')
    xyz = tuple(str(o) for o in orientation)[::-1]
    return np.array([-1.0 if a != b else 1.0 for a, b in zip(xyz, default, strict=True)])


def _quat_to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return Rotation.from_quat([x, z, y, w]).as_matrix().T  # vispy's axis quirk


def _matrix_to_quat(m: np.ndarray) -> np.ndarray:
    qx, qy, qz, qw = Rotation.from_matrix(m.T).as_quat()
    return np.array([qw, qx, qz, qy])


def angles_to_quat(angles: Any, orientation: Any) -> np.ndarray:
    view, up = view_and_up_directions_from_angles(angles, orientation)
    f = _vispy_flips(orientation)
    view_row = f * np.asarray(view)[::-1]
    up_row = f * np.asarray(up)[::-1]
    return _matrix_to_quat(np.stack([np.cross(view_row, up_row), view_row, up_row]))


def quat_to_angles(q: np.ndarray, orientation: Any) -> tuple[float, float, float]:
    m = _quat_to_matrix(q)
    f = _vispy_flips(orientation)
    return angles_from_view_and_up_directions(
        tuple((f * m[1])[::-1]), tuple((f * m[2])[::-1]), orientation
    )


# ---------------------------------------------------------------------------
class PygfxCamera:
    """Owns the pygfx camera for one view and applies napari gestures."""

    def __init__(self, camera: Camera, dims: Dims) -> None:
        self._camera = camera
        self._dims = dims
        self.gfx_camera = gfx.PerspectiveCamera(fov=0, width=1, height=1, maintain_aspect=True)
        self.viewbox_size = np.array([1.0, 1.0])  # (w, h) logical px
        self.scene_diameter = 1.0
        # drag state (vispy's camera._event_value)
        self._drag_start: dict[str, Any] | None = None
        # QtViewer sets ``canvas.camera._3D_camera.depth_value`` when layers
        # are added (a vispy far-plane workaround). Near/far are derived from
        # the scene here, so this is accepted and ignored.
        self._3D_camera = SimpleNamespace(depth_value=1.0)

    # -- model -> pygfx -----------------------------------------------
    def update(self) -> None:
        cam = self._camera
        ndisplay = self._dims.ndisplay
        frame = camera_frame_xyz(cam, ndisplay)
        w, h = np.maximum(self.viewbox_size, 1)
        extent = min(w, h) / max(cam.zoom, 1e-12)  # world units across the short side
        diam = max(self.scene_diameter, extent, 1e-6)

        fov = float(cam.perspective) if ndisplay == 3 else 0.0
        gc = self.gfx_camera
        gc.fov = fov
        gc.width = gc.height = extent  # used for ortho extent
        gc.maintain_aspect = True
        if fov > 0:
            dist = (extent / 2.0) / np.tan(np.radians(fov) / 2.0)
            near = max(dist - 2 * diam, dist * 1e-3)
            far = dist + 2 * diam
        else:
            dist = 2.0 * diam
            near, far = dist - 2 * diam + 1e-6 * diam, dist + 2 * diam
            near = max(near, 1e-6 * diam)
        position = frame['center'] + frame['back'] * dist
        m = np.eye(4)
        m[:3, 0] = frame['right']
        m[:3, 1] = frame['up']
        m[:3, 2] = frame['back']
        m[:3, 3] = position
        gc.local.matrix = m
        gc.depth_range = (float(near), float(far))

    # -- interaction (pygfx-free, edits the model) -------------------------
    def handle_mouse(self, event: MouseEvent) -> bool:
        """Apply camera gestures; returns True if the event was consumed."""
        cam = self._camera
        etype = event.type
        if etype == 'mouse_release':
            self._drag_start = None
            return False
        if etype == 'mouse_wheel':
            if not cam.mouse_zoom or len(event.modifiers) > 0:
                return False
            self._wheel(event)
            return True
        if etype == 'mouse_press':
            self._drag_start = None
            return cam.mouse_pan and event.button in (1, 2)
        if etype != 'mouse_move' or event.press_event is None or not cam.mouse_pan:
            return False
        if 1 in event.buttons and 2 in event.buttons:
            return False
        if self._dims.ndisplay == 2:
            return self._drag_2d(event)
        return self._drag_3d(event)

    def _canvas_delta_to_world(self, d_canvas: np.ndarray) -> np.ndarray:
        """Canvas (x, y) pixel delta -> displayed world delta (zyx or yx)."""
        down, right = screen_basis_zyx(self._camera, self._dims.ndisplay)
        delta = (d_canvas[1] * down + d_canvas[0] * right) / self._camera.zoom
        return delta[-self._dims.ndisplay :]

    def _wheel(self, event: MouseEvent) -> None:
        cam = self._camera
        dy = float(event.delta[1])
        if self._dims.ndisplay == 2:
            # PanZoomCamera: zoom around the cursor
            scale = (1 + PANZOOM_ZOOM_FACTOR) ** (dy * 30)
            self._zoom_about(np.asarray(event.pos, float), scale)
        else:
            cam.zoom = cam.zoom * WHEEL_3D_BASE**dy

    def _zoom_about(self, pos: np.ndarray, scale: float) -> None:
        cam = self._camera
        w, h = self.viewbox_size
        offset = pos - np.array([w / 2, h / 2])
        before = self._canvas_delta_to_world(offset)
        new_zoom = cam.zoom * scale
        after = before * cam.zoom / new_zoom
        center = np.asarray(cam.center, float)
        center[-2:] = center[-2:] + (before - after)
        cam.update({'zoom': new_zoom, 'center': tuple(center)})

    def _drag_2d(self, event: MouseEvent) -> bool:
        if event.modifiers:
            return False
        last = event.last_event if event.last_event is not None else event.press_event
        p1 = np.asarray(last.pos, float)
        p2 = np.asarray(event.pos, float)
        if 1 in event.buttons:
            center = np.asarray(self._camera.center, float)
            center[-2:] -= self._canvas_delta_to_world(p2 - p1)
            self._camera.center = tuple(center)
            return True
        if 2 in event.buttons:
            # vispy zooms per-axis; with a locked aspect the y component wins.
            # Dragging up zooms in, around the press position.
            scale = (1 + PANZOOM_ZOOM_FACTOR) ** (p1[1] - p2[1])
            self._zoom_about(np.asarray(event.press_event.pos, float), scale)
            return True
        return False

    def _drag_3d(self, event: MouseEvent) -> bool:
        cam = self._camera
        mods = event.modifiers
        p1 = np.asarray(event.press_event.pos, float)
        p2 = np.asarray(event.pos, float)
        d = p2 - p1
        shift = 'Shift' in mods
        st = self._drag_start
        if 1 in event.buttons and not mods:
            if st is None or 'quat' not in st:
                st = self._drag_start = {
                    'quat': angles_to_quat(cam.angles, cam.orientation),
                    'last': p1,
                }
            wh = self.viewbox_size
            q = _qmul(_qmul(_arcball(p2, wh), _arcball(st['last'], wh)), st['quat'])
            st['quat'], st['last'] = _qnorm(q), p2
            cam.angles = quat_to_angles(st['quat'], cam.orientation)
            return True
        if 2 in event.buttons and not mods:
            if st is None or 'zoom' not in st:
                st = self._drag_start = {'zoom': cam.zoom}
            cam.zoom = st['zoom'] / (1 + ARCBALL_ZOOM_FACTOR) ** d[1]
            return True
        if 1 in event.buttons and shift:
            if st is None or 'center' not in st:
                st = self._drag_start = {'center': np.asarray(cam.center, float)}
            cam.center = tuple(st['center'] - self._canvas_delta_to_world(d))
            return True
        if 2 in event.buttons and shift:
            if st is None or 'fov' not in st:
                st = self._drag_start = {'fov': cam.perspective}
            cam.perspective = float(min(180.0, max(0.0, st['fov'] - d[1] / 5.0)))
            return True
        return False
