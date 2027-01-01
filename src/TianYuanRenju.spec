# -*- mode: python ; coding: utf-8 -*-
import os
import sys
from pathlib import Path

src_root = Path(SPECPATH)
project_root = src_root.parent

# Support multiple semicolon-separated dependency paths (e.g. DirectML ORT first, then PySide6/Pillow)
raw_deps = os.environ.get("TIANYUAN_BUILD_DEPS", "").strip()
extra_pathex = [
    str(Path(p.strip()))
    for p in raw_deps.split(os.pathsep)
    if p.strip() and Path(p.strip()).is_dir()
]
for p in reversed(extra_pathex):
    if p not in sys.path:
        sys.path.insert(0, p)

# Zero-setup All-in-One models: StarDome-v7 Ultra DirectML FP16 (fallback v6) + ApexNNUE-v7 + C++20 fallback + 300 Pro Classics
_has_v7_ren = (project_root / "models" / "alpharenju_v7_renju_ultra.onnx").is_file()
_has_v7_fs = (project_root / "models" / "alpharenju_v7_freestyle_ultra.onnx").is_file()
bundled_models = [
    "alpharenju_v4_pretrained.json",
    "apex_nnue_v7.bin",
    "mobile_opening_book.json",
    "golden_anchor_v4.bin.z",
    "pro_classics_300.json",
    "alpharenju_v7_renju_ultra.onnx" if _has_v7_ren else "alpharenju_v6_gpu.onnx",
    "alpharenju_v6_pro_human.onnx",
    "alpharenju_v7_freestyle_ultra.onnx" if _has_v7_fs else "alpharenju_v6_freestyle.onnx",
]
model_datas = [
    (str(project_root / "models" / fname), "models")
    for fname in bundled_models
    if (project_root / "models" / fname).is_file()
]

# Collect onnxruntime-directml native binaries (DirectML.dll, onnxruntime.dll, providers_shared, pybind11_state)
ort_binaries = []
try:
    import onnxruntime  # type: ignore

    ort_capi = Path(onnxruntime.__file__).resolve().parent / "capi"
    for dll_p in ort_capi.glob("*.dll"):
        ort_binaries.append((str(dll_p), "onnxruntime/capi"))
    for pyd_p in ort_capi.glob("*.pyd"):
        ort_binaries.append((str(pyd_p), "onnxruntime/capi"))
except Exception:
    pass

# Public release mode skips proprietary local fonts (falls back gracefully to native OS CJK UI fonts)
public_release = os.environ.get("TIANYUAN_PUBLIC_RELEASE", "0").strip() == "1"
asset_datas = []
assets_root = src_root / "assets"
for p in assets_root.rglob("*"):
    if not p.is_file():
        continue
    if public_release and p.suffix.lower() in (".ttf", ".otf", ".ttc"):
        continue
    rel_parent = p.parent.relative_to(src_root)
    asset_datas.append((str(p), str(rel_parent)))

a = Analysis(
    [str(src_root / "main.py")],
    pathex=[str(src_root)] + extra_pathex,
    binaries=[
        (str(src_root / "engine" / "renju_engine.dll"), "engine"),
    ] + ort_binaries,
    datas=[
        (str(src_root / "qml"), "qml"),
    ] + asset_datas + model_datas,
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
        "numpy",
        "onnxruntime",
        "onnxruntime.capi._pybind_state",
        "onnxruntime.capi.onnxruntime_inference_collection",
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
        "torch", "torchaudio", "torchvision", "scipy", "cv2",
        "matplotlib", "pandas", "sklearn", "transformers",
        "sympy", "mpmath", "onnx", "onnxscript", "onnx_ir", "onnxconverter_common",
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
