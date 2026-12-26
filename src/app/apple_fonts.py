"""Apple macOS native typography loader (SF Pro Display + PingFang SC).

Registers bundled TrueType weights via QFontDatabase and configures unhinted
geometric rendering so Latin/numerals render cleanly alongside PingFang SC,
matching the Hoshi Toolbox Opal 2.5 Tahoe typography standard with 0ms stall.
"""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Iterable

from PySide6.QtGui import QFont, QFontDatabase

APPLE_PRIMARY_FAMILY = "PingFang SC"
APPLE_CJK_FAMILY = "PingFang SC"
APPLE_LATIN_FAMILY = "SF Pro Display"
FALLBACK_UI_FAMILY = (
    "PingFang SC" if sys.platform == "darwin"
    else ("Microsoft YaHei UI" if sys.platform == "win32" else "Noto Sans CJK SC")
)

_BUNDLED_FONT_FILES = (
    "PingFangSC-Regular.ttf",
    "PingFangSC-Medium.ttf",
    "PingFangSC-Semibold.ttf",
    "SFProDisplay-Regular.ttf",
    "SFProDisplay-Medium.ttf",
    "SFProDisplay-Semibold.ttf",
    "SFProDisplay-Bold.ttf",
)

_installed_family: str | None = None


def _candidate_font_dirs(root: Path | None) -> Iterable[Path]:
    seen: set[Path] = set()
    candidates = []
    if root is not None:
        candidates.append(Path(root) / "assets" / "fonts")
    candidates.append(Path(__file__).resolve().parent.parent / "assets" / "fonts")
    for directory in candidates:
        try:
            resolved = directory.resolve()
        except OSError:
            resolved = directory
        if resolved not in seen and resolved.is_dir():
            seen.add(resolved)
            yield resolved


def install_apple_fonts(app=None, root: Path | None = None) -> str:
    """Register bundled SF Pro Display + PingFang SC fonts once and apply app default font."""
    global _installed_family
    if _installed_family is None:
        loaded_families: set[str] = set()
        for font_dir in _candidate_font_dirs(root):
            for name in _BUNDLED_FONT_FILES:
                fp = font_dir / name
                if not fp.is_file():
                    continue
                fid = QFontDatabase.addApplicationFont(str(fp))
                if fid >= 0:
                    loaded_families.update(QFontDatabase.applicationFontFamilies(fid))
            if loaded_families:
                break

        has_pf = APPLE_CJK_FAMILY in loaded_families
        has_sf = APPLE_LATIN_FAMILY in loaded_families

        # Single primary family avoids Qt 6.9 Windows DirectWrite ~800ms registry scan.
        if has_pf:
            _installed_family = APPLE_CJK_FAMILY
        elif has_sf:
            _installed_family = APPLE_LATIN_FAMILY
        else:
            _installed_family = FALLBACK_UI_FAMILY

    if app is not None:
        font = QFont(_installed_family, 10)
        font.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
        app.setFont(font)

    return _installed_family


def apple_ui_font_family() -> str:
    return _installed_family or FALLBACK_UI_FAMILY
