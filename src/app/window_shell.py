"""Native Windows DWM rounded corners, auto-hide taskbar unblocking, and multi-monitor safe window restore.

Ported directly from Hoshi Toolbox Opal 2.5 WindowShell standard:
- Uses Windows COM ITaskbarList2::MarkFullscreenWindow(hwnd, FALSE) + WM_GETMINMAXINFO / WM_ACTIVATE
  native event filter so maximized frameless windows stay 100% flush to screen edges while keeping
  the Windows auto-hide taskbar ("状态栏/任务栏") reliably responsive on mouse hover.
"""
from __future__ import annotations

import ctypes
import sys
import uuid
from pathlib import Path

from PySide6.QtCore import QAbstractNativeEventFilter, QObject, QRect, QSettings, QSize, QTimer, Qt
from PySide6.QtGui import QGuiApplication, QIcon, QWindow

from .window_timing import track_workspace

if sys.platform == "win32":
    from ctypes import wintypes

    class _WIN_POINT(ctypes.Structure):
        _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

    class _WIN_RECT(ctypes.Structure):
        _fields_ = [
            ("left", ctypes.c_long),
            ("top", ctypes.c_long),
            ("right", ctypes.c_long),
            ("bottom", ctypes.c_long),
        ]

    class _WIN_MINMAXINFO(ctypes.Structure):
        _fields_ = [
            ("ptReserved", _WIN_POINT),
            ("ptMaxSize", _WIN_POINT),
            ("ptMaxPosition", _WIN_POINT),
            ("ptMinTrackSize", _WIN_POINT),
            ("ptMaxTrackSize", _WIN_POINT),
        ]

    class _WIN_MONITORINFO(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("rcMonitor", _WIN_RECT),
            ("rcWork", _WIN_RECT),
            ("dwFlags", wintypes.DWORD),
        ]

    class _WIN_MSG(ctypes.Structure):
        _fields_ = [
            ("hwnd", wintypes.HWND),
            ("message", wintypes.UINT),
            ("wParam", ctypes.c_size_t),
            ("lParam", ctypes.c_ssize_t),
            ("time", wintypes.DWORD),
            ("pt", _WIN_POINT),
        ]

    class _WIN_GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", wintypes.DWORD),
            ("Data2", wintypes.WORD),
            ("Data3", wintypes.WORD),
            ("Data4", ctypes.c_ubyte * 8),
        ]


def _win32_make_guid(guid_str: str) -> "_WIN_GUID":
    g = _WIN_GUID()
    ctypes.memmove(ctypes.byref(g), uuid.UUID(guid_str).bytes_le, 16)
    return g


def mark_window_not_exclusive_fullscreen(hwnd: int) -> bool:
    """Tell Windows Explorer (ITaskbarList2::MarkFullscreenWindow(hwnd, FALSE)) to keep
    Shell_TrayWnd topmost so the auto-hide taskbar pops up reliably in BOTH maximized
    and fullscreen states WITHOUT leaving any gap at the bottom of the window.
    """
    if sys.platform != "win32" or not hwnd:
        return False
    try:
        ole32 = ctypes.windll.ole32
        ole32.CoInitializeEx.argtypes = [ctypes.c_void_p, wintypes.DWORD]
        ole32.CoInitializeEx.restype = ctypes.c_long
        ole32.CoCreateInstance.argtypes = [
            ctypes.POINTER(_WIN_GUID),
            ctypes.c_void_p,
            wintypes.DWORD,
            ctypes.POINTER(_WIN_GUID),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        ole32.CoCreateInstance.restype = ctypes.c_long
        ole32.CoInitializeEx(None, 2)  # COINIT_APARTMENTTHREADED
        clsid = _win32_make_guid("{56FDF344-FD6D-11d0-958A-006097C9A090}")  # CLSID_TaskbarList
        iid = _win32_make_guid("{602D4995-B13A-429B-A66E-1935E44F4317}")    # IID_ITaskbarList2
        ppv = ctypes.c_void_p()
        hr = ole32.CoCreateInstance(
            ctypes.byref(clsid), None, 1, ctypes.byref(iid), ctypes.byref(ppv)
        )
        if hr != 0 or not ppv.value:
            return False
        vtable = ctypes.cast(ppv.value, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        hr_init = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p)(vtable[3])
        mark_fs = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, wintypes.HWND, wintypes.BOOL)(vtable[8])
        release = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vtable[2])
        try:
            if hr_init(ppv.value) != 0:
                return False
            return mark_fs(ppv.value, wintypes.HWND(hwnd), wintypes.BOOL(False)) == 0
        finally:
            release(ppv.value)
    except Exception:
        return False


def _win32_maximized_bounds(hwnd: int) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]] | None:
    """Return ((mon_l, mon_t, mon_r, mon_b), (work_l, work_t, work_r, work_b)) for hwnd's monitor."""
    if sys.platform != "win32" or not hwnd:
        return None
    try:
        user32 = ctypes.windll.user32
        user32.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
        user32.MonitorFromWindow.restype = wintypes.HMONITOR
        user32.GetMonitorInfoW.argtypes = [wintypes.HMONITOR, ctypes.POINTER(_WIN_MONITORINFO)]
        user32.GetMonitorInfoW.restype = wintypes.BOOL

        hmon = user32.MonitorFromWindow(wintypes.HWND(hwnd), 2)  # MONITOR_DEFAULTTONEAREST
        if not hmon:
            return None
        mi = _WIN_MONITORINFO()
        mi.cbSize = ctypes.sizeof(_WIN_MONITORINFO)
        if not user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
            return None
        mon = (mi.rcMonitor.left, mi.rcMonitor.top, mi.rcMonitor.right, mi.rcMonitor.bottom)
        wrk = (mi.rcWork.left, mi.rcWork.top, mi.rcWork.right, mi.rcWork.bottom)
        return mon, wrk
    except Exception:
        return None


class _WinAutoHideTaskbarFilter(QAbstractNativeEventFilter):
    """Ensure maximized frameless windows respect rcWork and keep Windows auto-hide taskbar popping up reliably."""

    def __init__(self, shell: "WindowShell") -> None:
        super().__init__()
        self._shell = shell

    def nativeEventFilter(self, event_type, message):
        if sys.platform != "win32":
            return False, 0
        window = self._shell._window
        if window is None:
            return False, 0
        try:
            key = bytes(event_type)
            if key not in (b"windows_generic_MSG", b"windows_dispatcher_MSG"):
                return False, 0
            msg = ctypes.cast(int(message), ctypes.POINTER(_WIN_MSG)).contents
            if msg.message not in (0x0006, 0x0024):
                return False, 0
            target_hwnd = self._shell._hwnd
            if not target_hwnd or int(msg.hwnd or 0) != target_hwnd:
                return False, 0
            # WM_ACTIVATE: re-assert non-exclusive fullscreen so Explorer keeps Shell_TrayWnd topmost
            if msg.message == 0x0006:
                if (msg.wParam & 0xFFFF) != 0 and window.visibility() in (
                    QWindow.Visibility.Maximized,
                    QWindow.Visibility.FullScreen,
                ):
                    self._shell._schedule_taskbar_unblock()
                return False, 0
            # WM_GETMINMAXINFO: bind maximized bounds to rcWork (never swallow non-autohide taskbar!)
            if window.visibility() == QWindow.Visibility.FullScreen:
                return False, 0
            bounds = _win32_maximized_bounds(target_hwnd)
            if bounds is None:
                return False, 0
            (ml, mt, mr, mb), (wl, wt, wr, wb) = bounds
            mmi = ctypes.cast(msg.lParam, ctypes.POINTER(_WIN_MINMAXINFO)).contents
            mmi.ptMaxPosition.x = wl - ml
            mmi.ptMaxPosition.y = wt - mt
            mmi.ptMaxSize.x = max(320, wr - wl)
            mmi.ptMaxSize.y = max(240, wb - wt)
            dpr = max(1.0, float(window.devicePixelRatio() or 1.0))
            mmi.ptMinTrackSize.x = max(mmi.ptMinTrackSize.x, int(round(window.minimumWidth() * dpr)))
            mmi.ptMinTrackSize.y = max(mmi.ptMinTrackSize.y, int(round(window.minimumHeight() * dpr)))
            mmi.ptMaxTrackSize.x = max(mmi.ptMaxTrackSize.x, mr - ml)
            mmi.ptMaxTrackSize.y = max(mmi.ptMaxTrackSize.y, mb - mt)
            return True, 0
        except Exception:
            return False, 0


def default_window_rect(available: QRect, minimum: QSize = QSize(960, 640)) -> QRect:
    avail_w = max(minimum.width(), available.width())
    avail_h = max(minimum.height(), available.height())
    width = max(minimum.width(), min(1320, int(round(avail_w * 0.80))))
    height = max(minimum.height(), min(840, int(round(avail_h * 0.84))))
    width = min(width, available.width())
    height = min(height, available.height())
    rect = QRect(0, 0, width, height)
    rect.moveCenter(available.center())
    return fit_window_rect(rect, available, minimum)


def is_degenerate_normal_rect(rect: QRect, available: QRect) -> bool:
    if available.width() <= 0 or available.height() <= 0:
        return False
    near_full_w = rect.width() >= int(available.width() * 0.94)
    near_full_h = rect.height() >= int(available.height() * 0.94)
    return near_full_w or near_full_h


def fit_window_rect(rect: QRect, available: QRect, minimum: QSize = QSize(960, 640)) -> QRect:
    width = max(minimum.width(), min(rect.width(), available.width()))
    height = max(minimum.height(), min(rect.height(), available.height()))
    width = min(width, available.width())
    height = min(height, available.height())
    left = max(available.left(), min(rect.x(), available.right() - width + 1))
    top = max(available.top(), min(rect.y(), available.bottom() - height + 1))
    return QRect(left, top, width, height)


def _intersection_area(first: QRect, second: QRect) -> int:
    overlap = first.intersected(second)
    return max(0, overlap.width()) * max(0, overlap.height())


def _colorref(value: str) -> int:
    value = value.lstrip("#")
    r, g, b = int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)
    return r | (g << 8) | (b << 16)


class WindowShell(QObject):
    """Manages native DWM styling, auto-hide taskbar unblocking, rounded corners, and persistent geometry."""

    def __init__(self, settings: QSettings, icon_path: Path | None = None, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._settings = settings
        self._icon_path = icon_path
        self._window: QWindow | None = None
        self._hwnd: int = 0
        self._dark = False
        self._restoring = False
        self._native_filter: _WinAutoHideTaskbarFilter | None = None
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(260)
        self._save_timer.timeout.connect(self.flush)
        self._taskbar_timer = QTimer(self)
        self._taskbar_timer.setSingleShot(True)
        self._taskbar_timer.setInterval(65)
        self._taskbar_timer.timeout.connect(self._unblock_taskbar_now)

    def attach(self, window: QWindow, dark: bool = False) -> None:
        track_workspace(window)
        self._window = window
        self._dark = dark
        self._restoring = True
        self._restore_geometry()
        window.xChanged.connect(self.schedule_save)
        window.yChanged.connect(self.schedule_save)
        window.widthChanged.connect(self.schedule_save)
        window.heightChanged.connect(self.schedule_save)
        window.visibilityChanged.connect(self.schedule_save)
        window.visibilityChanged.connect(self._on_visibility_changed)
        if hasattr(window, "activeChanged"):
            window.activeChanged.connect(self._on_active_changed)
        window.screenChanged.connect(self._screen_changed)
        app = QGuiApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self.flush)
            if sys.platform == "win32" and self._native_filter is None:
                self._native_filter = _WinAutoHideTaskbarFilter(self)
                app.installNativeEventFilter(self._native_filter)
                app.aboutToQuit.connect(self._remove_native_filter)
        QTimer.singleShot(0, self._finish_restore)

    def _remove_native_filter(self) -> None:
        if self._native_filter is not None:
            app = QGuiApplication.instance()
            if app is not None:
                try:
                    app.removeNativeEventFilter(self._native_filter)
                except Exception:
                    pass
            self._native_filter = None

    def _schedule_taskbar_unblock(self) -> None:
        if sys.platform == "win32" and self._window is not None:
            self._taskbar_timer.start()

    def _on_active_changed(self) -> None:
        if sys.platform != "win32" or self._window is None:
            return
        if self._window.isActive() and self._window.visibility() in (
            QWindow.Visibility.Maximized,
            QWindow.Visibility.FullScreen,
        ):
            self._schedule_taskbar_unblock()

    def _on_visibility_changed(self, visibility) -> None:
        if sys.platform != "win32" or self._window is None:
            return
        if visibility in (QWindow.Visibility.Maximized, QWindow.Visibility.FullScreen):
            QTimer.singleShot(0, self._unblock_taskbar_now)
            QTimer.singleShot(140, self._unblock_taskbar_now)

    def _unblock_taskbar_now(self) -> None:
        """Keep Windows auto-hide taskbar responsive in maximized & fullscreen with ZERO bottom gap."""
        if sys.platform != "win32" or self._window is None:
            return
        if self._window.visibility() not in (QWindow.Visibility.Maximized, QWindow.Visibility.FullScreen):
            return
        try:
            hwnd = self._hwnd or int(self._window.winId())
            self._hwnd = hwnd
            if hwnd:
                mark_window_not_exclusive_fullscreen(hwnd)
        except Exception:
            pass

    def set_dark_mode(self, dark: bool) -> None:
        self._dark = bool(dark)
        self.apply_native_style()

    def _finish_restore(self) -> None:
        self._restoring = False
        if sys.platform == "win32" and self._window is not None:
            try:
                self._hwnd = int(self._window.winId())
            except Exception:
                pass
        if self._icon_path and self._icon_path.is_file() and self._window is not None:
            icon = QIcon(str(self._icon_path))
            if not icon.isNull():
                self._window.setIcon(icon)
        self.apply_native_style()
        self._unblock_taskbar_now()

    def _screen_changed(self, _screen: object = None) -> None:
        self.apply_native_style()
        self.schedule_save()

    def _target_screen(self, remembered: QRect):
        screens = QGuiApplication.screens()
        stored_name = str(self._settings.value("window/screen", "") or "")
        for sc in screens:
            if stored_name and sc.name() == stored_name:
                return sc
        if screens:
            return max(screens, key=lambda sc: _intersection_area(remembered, sc.availableGeometry()))
        return QGuiApplication.primaryScreen()

    def _restore_geometry(self) -> None:
        if self._window is None:
            return
        default = self._window.geometry()
        has_saved = self._settings.contains("window/width") and self._settings.contains("window/height")
        remembered = QRect(
            int(self._settings.value("window/x", default.x(), type=int)),
            int(self._settings.value("window/y", default.y(), type=int)),
            int(self._settings.value("window/width", default.width(), type=int)),
            int(self._settings.value("window/height", default.height(), type=int)),
        )
        screen = self._target_screen(remembered)
        if screen is not None:
            available = screen.availableGeometry()
            if not has_saved or is_degenerate_normal_rect(remembered, available):
                remembered = default_window_rect(available)
            else:
                remembered = fit_window_rect(remembered, available)
        self._window.setGeometry(remembered)
        if bool(self._settings.value("window/maximized", False, type=bool)):
            QTimer.singleShot(0, self._window.showMaximized)

    def schedule_save(self, *_args: object) -> None:
        if not self._restoring:
            self._save_timer.start()

    def flush(self) -> None:
        window = self._window
        if window is None or self._restoring:
            return
        states = window.windowStates()
        maximized = bool(states & Qt.WindowState.WindowMaximized)
        minimized = bool(states & Qt.WindowState.WindowMinimized)
        fullscreen = bool(states & Qt.WindowState.WindowFullScreen)
        if not fullscreen:
            self._settings.setValue("window/maximized", maximized)
        if not minimized and not maximized and not fullscreen:
            g = window.geometry()
            screen = window.screen() or QGuiApplication.primaryScreen()
            available = screen.availableGeometry() if screen is not None else QRect()
            if g.width() >= 900 and g.height() >= 600 and not is_degenerate_normal_rect(g, available):
                self._settings.setValue("window/x", g.x())
                self._settings.setValue("window/y", g.y())
                self._settings.setValue("window/width", g.width())
                self._settings.setValue("window/height", g.height())
                if screen is not None:
                    self._settings.setValue("window/screen", screen.name())
        self._settings.sync()

    def apply_native_style(self) -> bool:
        if sys.platform != "win32" or self._window is None:
            return False
        try:
            hwnd = int(self._window.winId())
            self._hwnd = hwnd
            dwm = ctypes.windll.dwmapi

            def set_attr(attr: int, val: int, vtype=ctypes.c_int) -> bool:
                nv = vtype(val)
                return dwm.DwmSetWindowAttribute(
                    ctypes.c_void_p(hwnd),
                    ctypes.c_uint(attr),
                    ctypes.byref(nv),
                    ctypes.sizeof(nv),
                ) == 0

            set_attr(20, 1 if self._dark else 0)  # DWMWA_USE_IMMERSIVE_DARK_MODE
            set_attr(33, 2)  # DWMWA_WINDOW_CORNER_PREFERENCE = DWMWCP_ROUND
            border_hex = "#36363f" if self._dark else "#d6dae4"
            set_attr(34, _colorref(border_hex), ctypes.c_uint)
            return True
        except (AttributeError, OSError, ValueError):
            return False
