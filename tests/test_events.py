"""The event contract napari relies on, checked without vispy."""

import numpy as np
from qtpy.QtCore import QPointF, Qt
from qtpy.QtGui import QKeyEvent, QMouseEvent, QWheelEvent
from qtpy.QtCore import QEvent, QPoint

from napari.utils.key_bindings import _vispy2appmodel
from napari_pygfx.events import QtEventTranslator


def _mouse(kind, x, y, button=Qt.MouseButton.LeftButton, buttons=None, mods=Qt.KeyboardModifier.NoModifier):
    buttons = button if buttons is None else buttons
    p = QPointF(x, y)
    return QMouseEvent(kind, p, p, p, button, buttons, mods)


def test_drag_state_machine(qapp):
    tr = QtEventTranslator()
    seen = []
    for name in ('mouse_press', 'mouse_move', 'mouse_release'):
        getattr(tr.events, name).connect(seen.append)
    press = tr.mouse_press(_mouse(QEvent.Type.MouseButtonPress, 10, 20))
    assert press.is_dragging and press.press_event is None or press is tr.press_event
    move = tr.mouse_move(_mouse(QEvent.Type.MouseMove, 15, 25, Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton), force=True)
    assert move.is_dragging and move.press_event is press
    assert move.button == 1  # moves carry the drag's button, as in vispy
    assert move.last_event is press
    assert [tuple(e.pos) for e in move.drag_events()] == [(10, 20), (15, 25)]
    rel = tr.mouse_release(_mouse(QEvent.Type.MouseButtonRelease, 15, 25, buttons=Qt.MouseButton.NoButton))
    assert rel.press_event is press and tr.press_event is None
    hover = tr.mouse_move(_mouse(QEvent.Type.MouseMove, 1, 1, Qt.MouseButton.NoButton, Qt.MouseButton.NoButton), force=True)
    assert not hover.is_dragging
    assert [e.type for e in seen] == ['mouse_press', 'mouse_move', 'mouse_release', 'mouse_move']


def test_modifiers_compare_to_strings(qapp):
    tr = QtEventTranslator()
    ev = tr.mouse_press(_mouse(QEvent.Type.MouseButtonPress, 0, 0, mods=Qt.KeyboardModifier.ShiftModifier | Qt.KeyboardModifier.ControlModifier))
    assert 'Shift' in ev.modifiers and 'Control' in ev.modifiers and 'Alt' not in ev.modifiers


def test_wheel_delta_in_notches(qapp):
    tr = QtEventTranslator()
    p = QPointF(5, 5)
    q = QWheelEvent(p, p, QPoint(0, 0), QPoint(0, 240), Qt.MouseButton.NoButton,
                    Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
    ev = tr.mouse_wheel(q)
    np.testing.assert_allclose(ev.delta, (0, 2))


def test_key_events_feed_napari_keybindings(qapp):
    tr = QtEventTranslator()
    got = []
    tr.events.key_press.connect(got.append)
    q = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier, 'a')
    tr._keyEvent(tr.events.key_press, q)  # same call QtViewer makes
    kb = _vispy2appmodel(got[0])
    assert str(kb).lower().replace('meta', 'ctrl') in {'ctrl+a', 'cmd+a'}
