# Model Weights Directory (`models/`)

## Included Out-of-the-Box (Git-Tracked, ~4.5 MB)
- `alpharenju_v4_pretrained.json`: Built-in **AlphaRenju 4.5 CPU** (130K MixNet-dwconv3x3) dual-rule distilled weights (Renju + Freestyle) + 8-fold canonical opening book. Ready immediately with zero GPU dependencies.
- `pro_classics_300.json`: 300 curated RIFDB World Championship / Meijin / National Renju classics for the in-app Replay Library.
- `golden_anchor_v4.bin.z`: Compact CPU validation anchor set.

## Flagship 12.6M Dual-Rule GPU Models (Bundled in v6.8 All-in-One Release)
- `alpharenju_v6_gpu.onnx`: **AlphaRenju 6.5 Renju Specialist** (12.6M StarDome-v6, Elo 2833, DirectML Pure-FP16, embedded 6,774 Renju opening book).
- `alpharenju_v6_freestyle.onnx`: **AlphaRenju 6.8 Freestyle Specialist** (12.6M Pure-STM Color-Symmetric StarDome-v6, +152 Elo in Freestyle, DirectML Pure-FP16, embedded dual-rule opening book).
- `alpharenju_v6_pro_human.onnx`: **Pro-Human 9-Dan Style** (Elo 2782, DirectML Pure-FP16).
- Mobile variants (`alpharenju_v6_mobile.onnx`, `alpharenju_v6_freestyle_mobile.onnx`, `mobile_opening_book.json`) are bundled directly inside the signed Android ARM64 APK.
