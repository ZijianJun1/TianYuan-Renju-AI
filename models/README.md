# Model Weights Directory (`models/`)

## Included Out-of-the-Box (Git-Tracked, ~2.9 MB)
- `alpharenju_v4_pretrained.json`: Built-in **AlphaRenju 4.5 CPU** (130K MixNet-dwconv3x3) weights + 8-fold canonical opening book. Ready immediately with zero GPU dependencies.
- `pro_classics_300.json`: 300 curated RIFDB World Championship / Meijin / National Renju classics for the in-app Replay Library.
- `golden_anchor_v4.bin.z`: Compact CPU validation anchor set.

## Optional RTX GPU Flagship Models (Download from GitHub Releases)
To unlock **AlphaRenju 6.5 GPU (12.6M StarDome-v6, Elo 2833)** and **职业九段·拟人名局流 (Pro-Human 9-Dan, Elo 2782)**:

1. Download `TianYuan-Renju-v6.5-GPU-Models.zip` from the **GitHub Releases** page.
2. Extract its `.pt` files directly into this `models/` folder:
   - `models/alpharenju_v5_gpu_latest.pt` (~24.5 MB)
   - `models/alpharenju_v5_gpu_pretrained.pt` (~24.5 MB)
   - `models/alpharenju_v6_pro_human.pt` (~24.1 MB)
3. Install CUDA PyTorch into `gpu_runtime/` via:
   ```powershell
   powershell -ExecutionPolicy Bypass -File src\scripts\install_gpu_runtime.ps1
   ```
4. Launch the app — your NVIDIA GPU will be detected and attached asynchronously in the background without blocking startup!
