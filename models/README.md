# Model Weights Directory (`models/`)

## Included Out-of-the-Box (Git-Tracked, ~6.3 MB)
- `apex_nnue_v7.bin`: Clean-room MIT **ApexNNUE-v7** dual-rule incremental 4-direction line-pattern NNUE (`88,395` params/rule, `690.6 KB`, **3.56× faster CPU NPS** & stronger than MixNet-v4). Ready immediately with zero GPU dependencies.
- `mobile_opening_book.json`: **24,000** dual-rule canonical DOE opening book entries (`192,000` 8-fold symmetric positions, strictly isolated by Zobrist rule flag, verified down to ply 14 by StarDome-v7 Ultra + C++20 Apex DAG-MCTS).
- `alpharenju_v4_pretrained.json`: Legacy **AlphaRenju 4.5 CPU** (130K MixNet-dwconv3x3) dual-rule distilled fallback weights.
- `pro_classics_300.json`: 300 curated RIFDB World Championship / Meijin / National Renju classics for the in-app Replay Library.
- `golden_anchor_v4.bin.z`: Compact CPU validation anchor set.

## Flagship StarDome-v7 Apex Dual-Rule Neural Models (Desktop 29.13M / Android 13.70M)
- `alpharenju_v7_renju_ultra.onnx`: **AlphaRenju 7.0 Apex Renju Ultra** (`29.13M` StarDome-v7 `14×320` + 4-Dir 9-Cell Diagonal Stem + 2× Board MHSA, DirectML Pure-FP16 `6.93 ms / B=16`, embedded 24,000 DOE book).
- `alpharenju_v7_freestyle_ultra.onnx`: **AlphaRenju 7.0 Apex Freestyle Ultra** (`29.13M` Pure-STM Color-Symmetric `0.0000000` error, DirectML Pure-FP16, embedded 24,000 DOE book).
- `alpharenju_v6_pro_human.onnx`: **Pro-Human 9-Dan Style** (RIFDB S-Rank fine-tuned, DirectML Pure-FP16).
- Android ARM64 flagship models (`13.70M` `StarDome-v7 10×256 + 4-Dir Diagonal Stem + 2× Board MHSA` for Renju & Freestyle + `apex_nnue_v7.bin` + `24,000` DOE book) are bundled directly inside the signed Android ARM64 APK (`v2.0.0`).
