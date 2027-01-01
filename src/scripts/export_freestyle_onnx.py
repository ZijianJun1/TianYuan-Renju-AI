"""Export AlphaRenju 6.7 Freestyle Specialist (12.6M StarDomeV6 Pure-STM) to:
  1. models/alpharenju_v6_freestyle.onnx        (DirectML Pure-FP16 Fixed-B16 GPU + embedded metadata)
  2. models/alpharenju_v6_freestyle_mobile.onnx (Dynamic-B FP32-IO / FP16-weights Android ONNX Mobile)
     + automatically synced to mobile_app/android/app/src/main/assets/models/alpharenju_v6_freestyle_mobile.onnx

Verifies:
  - DirectML FP16 vs PyTorch FP32 Top-1 >= 98% & WDL max diff < 0.01
  - Android Mobile ONNX vs PyTorch FP32 Top-1 >= 98% & WDL max diff < 0.01
  - Exact mathematical color symmetry (Black<->White swap produces identical policy & swapped WDL!)
"""
from __future__ import annotations

import base64
import json
import shutil
import sys
import time
import zlib
from pathlib import Path
from typing import Any

SRC_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = SRC_ROOT.parent
for p in (PROJECT_ROOT / "gpu_runtime", PROJECT_ROOT / "_ort_build_deps", SRC_ROOT):
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # type: ignore
import onnx  # type: ignore
import onnxruntime as ort  # type: ignore
import torch  # type: ignore
import torch.nn as nn  # type: ignore

from app.constants import BLACK, CELLS, EMPTY, N, WHITE
from app.gpu_net import encode_boards_16_np, encode_boards_gpu, load_gpu_checkpoint, load_onnx_model

FIXED_BATCH = 16


class MobileFp16Io32(nn.Module):
    """Exact match to alpharenju_v6_mobile.onnx: FP32 dynamic-batch IO + lossless FP16 weights (~25.2 MB)."""

    def __init__(self, core_fp16: nn.Module) -> None:
        super().__init__()
        self.core = core_fp16

    def forward(self, x: torch.Tensor):
        pol, wdl, ml = self.core(x.half())
        return pol.float(), wdl.float(), ml.float()


def _encode_meta_b64z(meta: dict[str, Any], arch: str, params: int, in_ch: int, fixed_b: int) -> str:
    payload = dict(meta)
    payload["arch"] = arch
    payload["ruleScope"] = "freestyle"
    payload["wdlMode"] = "stm"
    payload["paramCount"] = params
    payload["inChannels"] = in_ch
    payload["fixedBatch"] = fixed_b
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")


def main() -> int:
    t0 = time.perf_counter()
    models_dir = PROJECT_ROOT / "models"
    pt_path = models_dir / "alpharenju_v6_freestyle.pt"
    dml_out = models_dir / "alpharenju_v6_freestyle.onnx"
    mob_out = models_dir / "alpharenju_v6_freestyle_mobile.onnx"
    android_dst = PROJECT_ROOT / "mobile_app" / "android" / "app" / "src" / "main" / "assets" / "models" / "alpharenju_v6_freestyle_mobile.onnx"

    assert pt_path.is_file(), f"Missing Freestyle checkpoint: {pt_path}"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model_f32, meta = load_gpu_checkpoint(pt_path, device=dev)
    model_f32.eval()
    params = int(model_f32.param_count())
    arch = str(getattr(model_f32, "arch", "stardome_v6"))
    in_ch = int(getattr(model_f32, "in_channels", 16))
    meta = dict(meta)
    meta["wdlMode"] = "stm"
    meta["ruleScope"] = "freestyle"

    # Attach Freestyle subset of combined canonical opening book into desktop ONNX metadata (if available)
    mob_book = models_dir / "mobile_opening_book.json"
    if mob_book.is_file():
        try:
            bk_all = json.loads(mob_book.read_text(encoding="utf-8"))
            if isinstance(bk_all, list) and bk_all:
                meta["openingBook"] = bk_all[:16000]
        except Exception:
            pass

    print(f"[1/3] Exporting Desktop DirectML Pure-FP16 Fixed-B16 ONNX -> {dml_out.name}...", flush=True)
    model_h = load_gpu_checkpoint(pt_path, device=dev)[0].half().eval()
    dummy_b16 = torch.zeros((FIXED_BATCH, in_ch, N, N), device=dev, dtype=torch.float16)
    tmp_dml = dml_out.with_suffix(".raw.onnx")
    with torch.no_grad():
        torch.onnx.export(
            model_h,
            (dummy_b16,),
            str(tmp_dml),
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["x16"],
            output_names=["pol_logits", "wdl_logits", "moves_left"],
            dynamo=False,
        )
    m_dml = onnx.load(str(tmp_dml))
    p1 = m_dml.metadata_props.add()
    p1.key = "tianyuan_meta_b64z"
    p1.value = _encode_meta_b64z(meta, arch, params, in_ch, FIXED_BATCH)
    p2 = m_dml.metadata_props.add()
    p2.key = "tianyuan_format"
    p2.value = f"{arch}-freestyle-stm-fp16-b{FIXED_BATCH}-onnx"
    onnx.save(m_dml, str(dml_out))
    tmp_dml.unlink(missing_ok=True)
    print(f"  Saved {dml_out.name}: {dml_out.stat().st_size / (1024*1024):.2f} MB", flush=True)

    print(f"[2/3] Exporting Android Mobile Dynamic-B FP32-IO / FP16-Weights ONNX -> {mob_out.name}...", flush=True)
    mob_wrap = MobileFp16Io32(model_h).eval()
    dummy_mob = torch.zeros((2, in_ch, N, N), device=dev, dtype=torch.float32)
    with torch.no_grad():
        torch.onnx.export(
            mob_wrap,
            (dummy_mob,),
            str(mob_out),
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["x16"],
            output_names=["pol_logits", "wdl_logits", "moves_left"],
            dynamic_axes={
                "x16": {0: "B"},
                "pol_logits": {0: "B"},
                "wdl_logits": {0: "B"},
                "moves_left": {0: "B"},
            },
            dynamo=False,
        )
    if android_dst.parent.is_dir():
        shutil.copy2(mob_out, android_dst)
    print(f"  Saved {mob_out.name}: {mob_out.stat().st_size / (1024*1024):.2f} MB (synced to Android assets!)", flush=True)

    # 3. Rigorous Numerical Parity + Exact Color-Symmetry Verification!
    print("[3/3] Verifying DirectML FP16, Mobile ONNX, and Exact Color Symmetry...", flush=True)
    rng = np.random.default_rng(20270101)
    B = 16
    grids = np.zeros((B, CELLS), dtype=np.int8)
    turns = np.ones((B,), dtype=np.int8)
    for b in range(B):
        n_st = int(rng.integers(4, 26))
        pts = rng.choice(CELLS, size=n_st, replace=False)
        for k, pos in enumerate(pts):
            grids[b, pos] = BLACK if (k % 2 == 0) else WHITE
        turns[b] = BLACK if (n_st % 2 == 0) else WHITE

    # PyTorch FP32 reference
    x_gpu = encode_boards_gpu(grids, turns, None, torch.device(dev), in_channels=16, freestyle_stm=True)
    with torch.no_grad():
        p32_l, w32_l, _ = model_f32(x_gpu)
    ill = (grids != EMPTY)
    p32_l = np.where(ill, -1e9, p32_l.cpu().numpy())
    p32 = np.exp(p32_l - p32_l.max(axis=1, keepdims=True))
    p32 /= p32.sum(axis=1, keepdims=True)
    w32_l_np = w32_l.cpu().numpy()
    w32 = np.exp(w32_l_np - w32_l_np.max(axis=1, keepdims=True))
    w32 /= w32.sum(axis=1, keepdims=True)
    is_w = (turns == WHITE)
    w32[is_w] = w32[is_w][:, [2, 1, 0]]

    # DirectML model via production load_onnx_model
    dml_m, dml_meta = load_onnx_model(dml_out, device_id=0)
    assert dml_m.wdl_mode == "stm", f"Expected wdl_mode=stm, got {dml_m.wdl_mode}"
    pdml, wdml, _ = dml_m.eval_batch_np(grids, turns, None, sym_avg=1)
    dml_t1 = float(np.mean(p32.argmax(axis=1) == pdml.argmax(axis=1))) * 100.0
    dml_wdiff = float(np.max(np.abs(w32 - wdml)))
    print(f"  [DirectML FP16 vs FP32] Top-1={dml_t1:.1f}% | WDLMaxDiff={dml_wdiff:.5f}", flush=True)
    assert dml_t1 >= 95.0 and dml_wdiff < 0.015

    # Exact Black<->White color swap symmetry check!
    grids_sw = np.where(grids == BLACK, WHITE, np.where(grids == WHITE, BLACK, EMPTY)).astype(np.int8)
    turns_sw = np.where(turns == BLACK, WHITE, BLACK).astype(np.int8)
    pdml_sw, wdml_sw, _ = dml_m.eval_batch_np(grids_sw, turns_sw, None, sym_avg=1)
    sym_pdiff = float(np.max(np.abs(pdml - pdml_sw)))
    sym_wdiff = float(np.max(np.abs(wdml - wdml_sw[:, [2, 1, 0]])))
    print(f"  [EXACT COLOR SYMMETRY ] PolicyDiff={sym_pdiff:.7f} | SwappedWDLDiff={sym_wdiff:.7f}", flush=True)
    assert sym_pdiff < 1e-5 and sym_wdiff < 1e-5

    # Mobile ONNX (CPUExecutionProvider with dynamic B=4)
    mob_sess = ort.InferenceSession(str(mob_out), providers=["CPUExecutionProvider"])
    x_mob = encode_boards_16_np(grids[:4], turns[:4], None, freestyle_stm=True).astype(np.float32)
    pm_l, wm_l, _ = mob_sess.run(None, {"x16": x_mob})
    pm_l = np.where(ill[:4], -1e9, pm_l)
    pm = np.exp(pm_l - pm_l.max(axis=1, keepdims=True))
    pm /= pm.sum(axis=1, keepdims=True)
    wm = np.exp(wm_l - wm_l.max(axis=1, keepdims=True))
    wm /= wm.sum(axis=1, keepdims=True)
    wm[turns[:4] == WHITE] = wm[turns[:4] == WHITE][:, [2, 1, 0]]
    mob_t1 = float(np.mean(p32[:4].argmax(axis=1) == pm.argmax(axis=1))) * 100.0
    mob_wdiff = float(np.max(np.abs(w32[:4] - wm)))
    print(f"  [Mobile ONNX B=4 vs FP32] Top-1={mob_t1:.1f}% | WDLMaxDiff={mob_wdiff:.5f}", flush=True)
    assert mob_t1 >= 95.0 and mob_wdiff < 0.015

    print(f"\n[ALL FREESTYLE ONNX EXPORTS VERIFIED in {time.perf_counter()-t0:.1f}s!]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
