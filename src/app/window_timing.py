"""Windows interactive QoS & precision timer policy (aligned with Hoshi Toolbox Opal)."""
from __future__ import annotations

import ctypes
import sys

from PySide6.QtGui import QGuiApplication, QWindow

_PROCESS_POWER_THROTTLING = 4
_THREAD_POWER_THROTTLING = 3
_EXECUTION_SPEED = 0x1
_IGNORE_TIMER_RESOLUTION = 0x4
_State = ctypes.c_uint32 * 3


def _timer_policy(respect: bool) -> bool:
    if sys.platform != "win32":
        return False
    try:
        kernel = ctypes.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        process = ctypes.c_void_p(kernel.GetCurrentProcess())
        state = _State(1, 0, 0)
        args = (process, _PROCESS_POWER_THROTTLING, ctypes.byref(state), ctypes.sizeof(state))
        if not kernel.GetProcessInformation(*args) or state[0] != 1:
            return False
        if respect:
            if (state[1] | state[2]) & _IGNORE_TIMER_RESOLUTION:
                return False
            state[1] |= _IGNORE_TIMER_RESOLUTION
        else:
            if not state[1] & _IGNORE_TIMER_RESOLUTION or state[2] & _IGNORE_TIMER_RESOLUTION:
                return False
            state[1] &= ~_IGNORE_TIMER_RESOLUTION
        return bool(kernel.SetProcessInformation(*args))
    except (AttributeError, OSError):
        return False


def _ui_latency(visible: bool) -> bool:
    if sys.platform != "win32":
        return False
    try:
        kernel = ctypes.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = kernel.GetCurrentThread.restype = ctypes.c_void_p
        if visible:
            policy = _State(1, 0, 0)
            if not kernel.GetProcessInformation(
                ctypes.c_void_p(kernel.GetCurrentProcess()),
                _PROCESS_POWER_THROTTLING,
                ctypes.byref(policy),
                ctypes.sizeof(policy),
            ):
                return False
            if (policy[1] | policy[2]) & _EXECUTION_SPEED:
                return False
        state = _State(1, 0, 0)
        args = (
            ctypes.c_void_p(kernel.GetCurrentThread()),
            _THREAD_POWER_THROTTLING,
            ctypes.byref(state),
            ctypes.sizeof(state),
        )
        if not kernel.GetThreadInformation(*args):
            return False
        if tuple(state) != (1, 0 if visible else _EXECUTION_SPEED, 0):
            return False
        state[1] = _EXECUTION_SPEED if visible else 0
        return bool(kernel.SetThreadInformation(*args))
    except (AttributeError, OSError):
        return False


class _VisibleWindows:
    def __init__(self) -> None:
        self.keys: set[object] = set()
        self.owns_request = False
        self.owns_latency = False

    def update(self, key: object, visibility: QWindow.Visibility) -> None:
        if visibility in (QWindow.Visibility.Windowed, QWindow.Visibility.Maximized, QWindow.Visibility.FullScreen):
            if not self.keys:
                self.owns_request = _timer_policy(True)
                self.owns_latency = _ui_latency(True)
            self.keys.add(key)
        else:
            self.keys.discard(key)
            if not self.keys:
                self.reset()

    def reset(self) -> None:
        self.keys.clear()
        if self.owns_latency:
            _ui_latency(False)
            self.owns_latency = False
        if self.owns_request:
            _timer_policy(False)
            self.owns_request = False


def track_workspace(window: QWindow) -> None:
    app = QGuiApplication.instance()
    if sys.platform != "win32" or not app or app.platformName() != "windows":
        return
    if getattr(window, "_tianyuan_timing_tracked", False):
        return
    manager = getattr(app, "_tianyuan_visible_windows", None)
    if manager is None:
        manager = app._tianyuan_visible_windows = _VisibleWindows()
        app.aboutToQuit.connect(manager.reset)
    key = object()
    window._tianyuan_timing_tracked = True
    window.visibilityChanged.connect(lambda mode: manager.update(key, mode))
    window.destroyed.connect(lambda: manager.update(key, QWindow.Visibility.Hidden))
