"""TianYuan · International Renju AI (Opal 2.0 macOS-class desktop entry point)."""
from __future__ import annotations

import hashlib
import os
import sys
import time
from pathlib import Path

_PROCESS_START = time.perf_counter()

# Exact proven Qt 6.9.2 Windows rendering stability flags from Hoshi Toolbox Opal
if sys.platform == "win32":
    os.environ.setdefault("QT_D3D_NO_VBLANK_THREAD", "1")
    os.environ.setdefault("QSG_RENDER_LOOP", "basic")

os.environ.setdefault("QT_QUICK_CONTROLS_STYLE", "Basic")

from PySide6.QtCore import QCoreApplication, QLockFile, QSettings, QStandardPaths, QUrl, Qt
from PySide6.QtGui import QFont, QIcon, QWindow
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtQml import QQmlApplicationEngine
from PySide6.QtWidgets import QApplication

# Ensure local package import works in both dev and frozen PyInstaller builds
_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from app import APP_NAME, APP_VERSION
from app.apple_fonts import install_apple_fonts
from app.controller import TianYuanController
from app.window_shell import WindowShell

_INSTANCE_SERVER = "TianYuanRenju.Opal.SingleInstance.v2"


def app_resource_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
    return _SRC_DIR


def app_data_root() -> Path:
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        if exe_dir.name.lower() in ("app", "app_opal") and exe_dir.parent.exists():
            return exe_dir.parent
        return exe_dir
    return _SRC_DIR.parent


def _notify_running(server_name: str) -> None:
    sock = QLocalSocket()
    sock.connectToServer(server_name)
    if sock.waitForConnected(300):
        sock.write(b"activate")
        sock.flush()
        sock.waitForBytesWritten(300)
        sock.disconnectFromServer()


def _acquire_single_instance(data_dir: Path) -> tuple[QLockFile | None, QLocalServer | None]:
    data_dir.mkdir(parents=True, exist_ok=True)
    ident = hashlib.sha256(str(data_dir.resolve()).casefold().encode()).hexdigest()[:12]
    srv_name = f"{_INSTANCE_SERVER}.{ident}"
    lock = QLockFile(str(data_dir / "tianyuan-opal.lock"))
    if not lock.tryLock(0):
        _notify_running(srv_name)
        return None, None
    QLocalServer.removeServer(srv_name)
    server = QLocalServer()
    if not server.listen(srv_name):
        lock.unlock()
        _notify_running(srv_name)
        return None, None
    return lock, server


def main() -> int:
    QCoreApplication.setOrganizationName("TianYuan Studio")
    QCoreApplication.setApplicationName("TianYuanRenjuOpal")
    QCoreApplication.setApplicationVersion(APP_VERSION)

    app = QApplication(sys.argv)
    app.setApplicationDisplayName(APP_NAME)

    res_root = app_resource_root()
    data_root = app_data_root()
    install_apple_fonts(app, res_root)

    isolated = os.environ.get("TIANYUAN_SETTINGS_DIR")
    if isolated:
        settings_dir = Path(isolated).resolve()
        settings_dir.mkdir(parents=True, exist_ok=True)
    else:
        settings_dir = data_root / "data"
        settings_dir.mkdir(parents=True, exist_ok=True)

    lock, server = _acquire_single_instance(settings_dir)
    if lock is None or server is None:
        return 0

    try:
        settings = QSettings(str(settings_dir / "settings.ini"), QSettings.Format.IniFormat)
        icon_path = res_root / "assets" / "icons" / "tianyuan.ico"
        if icon_path.is_file():
            app.setWindowIcon(QIcon(str(icon_path)))

        controller = TianYuanController(res_root, data_root, settings, parent=app)

        engine = QQmlApplicationEngine()
        qml_warnings: list[str] = []
        engine.warnings.connect(lambda items: qml_warnings.extend(w.toString() for w in items))
        engine.rootContext().setContextProperty("app", controller)

        qml_file = res_root / "qml" / "MainWindow.qml"
        engine.load(QUrl.fromLocalFile(str(qml_file)))

        if not engine.rootObjects():
            sys.stderr.write("Failed to load MainWindow.qml:\n" + "\n".join(qml_warnings) + "\n")
            return 1

        window = engine.rootObjects()[0]
        shell = WindowShell(settings, icon_path=icon_path, parent=app)

        def is_dark_now() -> bool:
            mode = controller.options.get("mode", "auto")
            if mode == "dark":
                return True
            if mode == "light":
                return False
            st = controller.options.get("sceneTheme", "opal")
            if st == "starsea":
                return True
            if st == "sakura":
                return False
            if st == "monochrome":
                from datetime import datetime as _dt
                h = _dt.now().hour
                return h < 6 or h >= 19
            return app.styleHints().colorScheme() == Qt.ColorScheme.Dark

        shell.attach(window, dark=is_dark_now())
        controller.optionsChanged.connect(lambda: shell.set_dark_mode(is_dark_now()))

        def activate_existing() -> None:
            while server.hasPendingConnections():
                conn = server.nextPendingConnection()
                conn.readAll()
                conn.disconnectFromServer()
                conn.deleteLater()
            if window.visibility() == QWindow.Visibility.Minimized:
                window.showNormal()
            elif not window.isVisible():
                window.show()
            window.raise_()
            window.requestActivate()

        server.newConnection.connect(activate_existing)

        return app.exec()
    finally:
        server.close()
        lock.unlock()


if __name__ == "__main__":
    raise SystemExit(main())
