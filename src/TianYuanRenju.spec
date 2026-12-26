# -*- mode: python ; coding: utf-8 -*-
import os
from pathlib import Path

src_root = Path(SPECPATH)
project_root = src_root.parent
extra_deps = os.environ.get("TIANYUAN_BUILD_DEPS", "").strip()
extra_pathex = [str(Path(extra_deps))] if extra_deps and Path(extra_deps).is_dir() else []

optional_models = [
    "alpharenju_v4_pretrained.json",
    "golden_anchor_v4.bin.z",
    "alpharenju_v5_gpu_pretrained.pt",
    "golden_anchor_gpu_v5.npz",
    "pro_classics_300.json",
    "alpharenju_v6_pro_human.pt",
]
model_datas = [
    (str(project_root / "models" / fname), "models")
    for fname in optional_models
    if (project_root / "models" / fname).is_file()
]

a = Analysis(
    [str(src_root / "main.py")],
    pathex=[str(src_root)] + extra_pathex,
    binaries=[
        (str(src_root / "engine" / "renju_engine.dll"), "engine"),
    ],
    datas=[
        (str(src_root / "qml"), "qml"),
        (str(src_root / "assets"), "assets"),
    ] + model_datas,
    hiddenimports=[
        "PySide6.QtCore",
        "PySide6.QtGui",
        "PySide6.QtWidgets",
        "PySide6.QtQml",
        "PySide6.QtQuick",
        "PySide6.QtQuickControls2",
        "PySide6.QtNetwork",
        "PIL",
        "PIL.Image",
        "PIL.ImageDraw",
        "PIL.ImageFont",
        "app",
        "app.apple_fonts",
        "app.constants",
        "app.engine_bridge",
        "app.gpu_net",
        "app.gpu_mcts",
        "app.storage",
        "app.audio_fx",
        "app.window_timing",
        "app.window_shell",
        "app.controller",
    ],
    hookspath=[],
    runtime_hooks=[],
    excludes=[
        "torch", "torchaudio", "torchvision", "numpy", "scipy", "cv2",
        "matplotlib", "pandas", "sklearn", "transformers", "onnxruntime",
        "tkinter", "unittest", "pytest", "IPython", "jupyter",
        "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick",
        "PySide6.Qt3DCore", "PySide6.Qt3DRender", "PySide6.QtCharts", "PySide6.QtDataVisualization",
        "PySide6.QtPdf", "PySide6.QtPdfWidgets", "PySide6.QtDesigner", "PySide6.QtHelp",
        "PySide6.QtBluetooth", "PySide6.QtNfc", "PySide6.QtPositioning", "PySide6.QtLocation",
        "PySide6.QtSensors", "PySide6.QtSerialPort", "PySide6.QtSql",
        "PySide6.QtMultimedia", "PySide6.QtMultimediaWidgets",
    ],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="天元国际连珠AI",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    icon=str(src_root / "assets" / "icons" / "tianyuan.ico"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="app_opal",
)
