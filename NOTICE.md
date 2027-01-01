# Third-Party Licenses & Acknowledgments

TianYuan Renju AI (`天元 · 国际连珠 AI`) is released under the MIT License (see `LICENSE`).
This project builds upon and gratefully acknowledges the following open-source libraries, datasets, and research ideas:

## Runtime & Build Dependencies
- **PySide6 / Qt 6** — Licensed under LGPL v3 / GPL v3. Dynamically linked in binary distributions.
- **ONNX Runtime & DirectML** (bundled zero-setup GPU inference engine for NVIDIA / AMD / Intel DX12 GPUs) — Licensed under MIT License (Microsoft).
- **PyTorch** (optional CUDA training/fallback runtime) — Licensed under BSD-3-Clause.
- **Pillow (PIL)** — Licensed under the Historical Permission Notice and Disclaimer (HPND).
- **NumPy** — Licensed under BSD-3-Clause.

## Research & Training Data Acknowledgments
- **KataGomo / ModelScope 73M Renju & Freestyle Distillation Datasets** (`sigmoid/katago-gomoku-distill-2025.5`, `renju15x` & `fs15x_label28b`): Used as offline distillation supervision for our dual-specialist 12.6M StarDome-v6 GPU and 130K MixNet CPU networks.
- **RIFDB (Renju International Federation Game Database)**: Public tournament records used to curate classic professional games and train the optional `职业九段·拟人名局流` style checkpoint.
- **Algorithmic Inspiration**: Rapfi (MixNet + DOE opening expansion), KataGomo (WDL + moves-left multi-head architecture), and Stockfish Fishtest (pentanomial SPRT evaluation methodology).

## Typography Notice
Commercial or OS-proprietary font files (such as Apple PingFang SC / SF Pro Display) are **intentionally excluded** from this repository and public release packages. On startup, `src/app/apple_fonts.py` gracefully selects native platform system fonts (`PingFang SC` on macOS, `Microsoft YaHei UI` on Windows, `Noto Sans CJK SC` on Linux), or loads user-supplied local fonts placed in `src/assets/fonts/`.
