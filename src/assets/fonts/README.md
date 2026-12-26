# Optional Local Fonts (`src/assets/fonts/`)

To keep this open-source repository 100% license-compliant and lightweight, no proprietary fonts are committed here.

By default, `src/app/apple_fonts.py` automatically falls back to crisp native system typography:
- **macOS**: `PingFang SC`
- **Windows**: `Microsoft YaHei UI`
- **Linux**: `Noto Sans CJK SC`

If you have personally licensed fonts (or open-source alternatives like HarmonyOS Sans / Noto Sans CJK) and place them locally in this directory, the app will register them automatically at startup while `.gitignore` keeps them out of version control.
