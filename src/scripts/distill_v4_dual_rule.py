"""Dual-Rule Distillation for AlphaRenju 4.5 C++20 MixNet (130K params) + 8-Fold Freestyle Opening Book Builder.

Runs 100% on CPU (zero GPU contention with 12.6M Freestyle training):
  - Evaluates BEFORE metrics on BOTH unseen Renju (4,096 boards) & unseen Freestyle (4,096 boards)
  - Interleaves 50% Renju (131K 73M Golden Anchor) + 50% Freestyle (fs15x_label28b shards 1200..1211, ~300K boards)
    using renju_v4_distill_batch_rule(renju_rule=1 / 0) so MixNet's native rule-switch features (f[80], f[62], pf[34], ctx16[15])
    learn exact Freestyle valuation & 3-3/4-4 tactics without forgetting Renju!
  - Preserves ALL 6,774 pro-verified Renju opening book entries AND merges high-consensus Freestyle canonical book entries
    (strictly isolated by Zobrist g_zobrist_renju flag!) into both Desktop & Android opening books!
"""
from __future__ import annotations

import ctypes
import json
import math
import os
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import numpy as np

SRC_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = SRC_ROOT.parent
SCRATCH = Path(os.environ.get("TIANYUAN_SCRATCH_DIR", str(PROJECT_ROOT / "scratch")))
FS_VAL_DIR = SCRATCH / "ms_fs15x_val"
FS_V4_TMP = SCRATCH / "ms_fs15x_v4_tmp"
BASE_URL = "https://modelscope.cn/datasets/sigmoid/katago-gomoku-distill-2025.5/resolve/master/fs15x_label28b/train"

sys.path.insert(0, str(SRC_ROOT))
from app.constants import BLACK, CELLS, EMPTY, WHITE
from app.engine_bridge import RenjuEngine


def download_shard(sid: int, dst: Path) -> Path:
    if dst.is_file() and dst.stat().st_size > 1_000_000:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    url = f"{BASE_URL}/data{sid}.npz"
    for att in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                raw = r.read()
            if len(raw) > 500_000:
                dst.write_bytes(raw)
                return dst
        except Exception as exc:
            if att == 4:
                raise RuntimeError(f"Failed downloading {url}: {exc}") from exc
            time.sleep(2.0 * (att + 1))
    return dst


def load_fs_for_v4(npz_path: Path, max_n: int = 0, flip_colors: bool = False):
    """Decode KataGomo fs15x shard into C++ MixNet v4 format: (grids[N,225] int8, turns[N] int32, wdl_black[N,3] f32, pos10, prob10).

    If flip_colors=True, randomly assigns Black/White color labels (50/50) since Freestyle is 100% color-symmetric!
    """
    z = np.load(npz_path)
    bin_in = np.unpackbits(z["binaryInputNCHWPacked"], axis=2)[:, :3, :CELLS]
    pol_raw = z["policyTargetsNCMove"][:, 0, :CELLS]
    val_raw = z["globalTargetsNC"][:, :3]
    if max_n > 0 and len(val_raw) > max_n:
        bin_in = bin_in[:max_n]
        pol_raw = pol_raw[:max_n]
        val_raw = val_raw[:max_n]

    n = len(val_raw)
    own = bin_in[:, 1, :]
    opp = bin_in[:, 2, :]
    diff = (own > 0).sum(axis=1) - (opp > 0).sum(axis=1)
    is_blk = (diff >= 0)
    if flip_colors:
        rng = np.random.default_rng(int(npz_path.stat().st_size) & 0xFFFFFFFF)
        flip = rng.random(n) < 0.5
        is_blk = is_blk ^ flip

    turns = np.where(is_blk, BLACK, WHITE).astype(np.int32)
    grids = np.zeros((n, CELLS), dtype=np.int8)
    b_m = is_blk[:, None]
    grids[b_m & (own > 0)] = BLACK
    grids[b_m & (opp > 0)] = WHITE
    grids[(~b_m) & (own > 0)] = WHITE
    grids[(~b_m) & (opp > 0)] = BLACK

    # Convert [stm_win, opp_win, draw] -> Black-perspective [P_black, P_draw, P_white]
    vr = np.maximum(0.0, val_raw.astype(np.float32))
    wdl = np.zeros((n, 3), dtype=np.float32)
    wdl[:, 0] = np.where(is_blk, vr[:, 0], vr[:, 1])
    wdl[:, 1] = vr[:, 2]
    wdl[:, 2] = np.where(is_blk, vr[:, 1], vr[:, 0])
    wdl /= np.maximum(1e-5, wdl.sum(axis=1, keepdims=True))

    pol_f = np.maximum(0.0, pol_raw.astype(np.float32))
    pol_f[grids != EMPTY] = 0.0
    top_idx = np.argpartition(pol_f, -10, axis=1)[:, -10:]
    top_vals = np.take_along_axis(pol_f, top_idx, axis=1)
    order = np.argsort(-top_vals, axis=1)
    pol_pos10 = np.take_along_axis(top_idx, order, axis=1).astype(np.int32)
    pol_val10 = np.take_along_axis(top_vals, order, axis=1)
    pol_pos10[pol_val10 <= 0.0] = -1
    psum = np.maximum(1e-5, pol_val10.sum(axis=1, keepdims=True))
    pol_prob10 = (pol_val10 / psum).astype(np.float32)

    return (
        np.ascontiguousarray(grids),
        np.ascontiguousarray(turns),
        np.ascontiguousarray(wdl),
        np.ascontiguousarray(pol_pos10),
        np.ascontiguousarray(pol_prob10),
    )


def load_renju_anchor_for_v4(anchor_npz: Path, start: int = 0, count: int = 0):
    z = np.load(anchor_npz)
    g = z["grids"]
    t = z["turns"]
    w = z["wdl"]
    pi = z["pol_idx"]
    pv = z["pol_val"]
    end = len(t) if count <= 0 else min(len(t), start + count)
    g = np.ascontiguousarray(g[start:end], dtype=np.int8)
    t = np.ascontiguousarray(t[start:end], dtype=np.int32)
    w = np.ascontiguousarray(w[start:end], dtype=np.float32)
    # Pad/slice policy top-K to exactly 10
    k = pi.shape[1]
    pp = np.full((len(t), 10), -1, dtype=np.int32)
    pr = np.zeros((len(t), 10), dtype=np.float32)
    take = min(10, k)
    pp[:, :take] = pi[start:end, :take].astype(np.int32)
    pr[:, :take] = np.maximum(0.0, pv[start:end, :take].astype(np.float32))
    pp[pr <= 0.0] = -1
    psum = np.maximum(1e-5, pr.sum(axis=1, keepdims=True))
    pr = (pr / psum).astype(np.float32)
    return g, t, w, np.ascontiguousarray(pp), np.ascontiguousarray(pr)


def eval_rule(eng: RenjuEngine, slot: int, renju_rule: int, g, t, w, pp, pr):
    vce = ctypes.c_double(0.0)
    pce = ctypes.c_double(0.0)
    t1 = ctypes.c_double(0.0)
    t3 = ctypes.c_double(0.0)
    eng._lib.renju_v4_eval_distill_batch_rule(
        slot,
        g.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        t.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        pp.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        pr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        len(t),
        int(renju_rule),
        ctypes.byref(vce),
        ctypes.byref(pce),
        ctypes.byref(t1),
        ctypes.byref(t3),
    )
    return vce.value, pce.value, t1.value, t3.value


def main() -> int:
    t0 = time.perf_counter()
    models_dir = PROJECT_ROOT / "models"
    pre_path = models_dir / "alpharenju_v4_pretrained.json"
    lat_path = models_dir / "alpharenju_v4_latest.json"
    mob_v4_path = PROJECT_ROOT / "mobile_app" / "android" / "app" / "src" / "main" / "assets" / "models" / "alpharenju_v4_pretrained.json"
    mob_book_src = models_dir / "mobile_opening_book.json"
    mob_book_dst = PROJECT_ROOT / "mobile_app" / "android" / "app" / "src" / "main" / "assets" / "models" / "mobile_opening_book.json"

    old_data = json.loads(pre_path.read_text(encoding="utf-8"))
    eng = RenjuEngine()
    eng.clear_stop()
    eng.clear_train_stop()
    eng.learner_reset()

    # Load existing champion weights into slots 0 & 2
    if "weightsB64" in old_data:
        eng.set_v4_weights_b64(0, old_data["weightsB64"])
        eng.set_v4_weights_b64(2, old_data["weightsB64"])
    elif "weights" in old_data:
        eng.set_v4_weights(0, old_data["weights"])
        eng.set_v4_weights(2, old_data["weights"])
    if "gen0WeightsB64" in old_data:
        eng.set_v4_weights_b64(1, old_data["gen0WeightsB64"])

    # Load existing 6,774 pro-verified Renju opening book first so Freestyle entries MERGE alongside it!
    eng.book_clear()
    if mob_book_src.is_file():
        renju_book = json.loads(mob_book_src.read_text(encoding="utf-8"))
        eng.book_import(renju_book)
    elif old_data.get("openingBook"):
        eng.book_import(old_data["openingBook"])
    renju_book_cnt = eng.book_size()
    print(f"[C++ 130K DUAL-RULE DISTILL] Loaded existing Renju book: {renju_book_cnt} entries", flush=True)

    # Validation sets: 4,096 Renju (anchor tail) + 4,096 Freestyle (held-out train_data0.npz!)
    anc_path = models_dir / "golden_anchor_gpu_v5.npz"
    vr_g, vr_t, vr_w, vr_pp, vr_pr = load_renju_anchor_for_v4(anc_path, start=0, count=4096)
    fs_val_p = FS_VAL_DIR / "train_data0.npz"
    if not fs_val_p.is_file():
        download_shard(0, fs_val_p)
    vf_g, vf_t, vf_w, vf_pp, vf_pr = load_fs_for_v4(fs_val_p, max_n=4096, flip_colors=False)

    b_r = eval_rule(eng, 2, 1, vr_g, vr_t, vr_w, vr_pp, vr_pr)
    b_f = eval_rule(eng, 2, 0, vf_g, vf_t, vf_w, vf_pp, vf_pr)
    print(f"  [BEFORE] Renju     : WDL_CE={b_r[0]:.4f} Pol_CE={b_r[1]:.4f} Top1={b_r[2]:.1f}% Top3={b_r[3]:.1f}%", flush=True)
    print(f"  [BEFORE] Freestyle : WDL_CE={b_f[0]:.4f} Pol_CE={b_f[1]:.4f} Top1={b_f[2]:.1f}% Top3={b_f[3]:.1f}%", flush=True)

    # Load Renju anti-forgetting pool (from anchor offset 4096..131072)
    tr_g, tr_t, tr_w, tr_pp, tr_pr = load_renju_anchor_for_v4(anc_path, start=4096, count=126000)

    # Interleave 10 Freestyle shards (1500..1509, ~252K boards) + Renju anchor (~252K boards) across 1.5 passes!
    shard_ids = list(range(1500, 1510))
    rng = np.random.default_rng(20270101)
    chunk_sz = 2048
    total_steps = len(shard_ids) * 24  # ~12 Freestyle + 12 Renju chunks per shard
    done_steps = 0
    best_score = b_r[0] + b_f[0]
    best_b64 = eng.get_v4_weights_b64(0)
    best_metrics = (b_r, b_f)

    FS_V4_TMP.mkdir(parents=True, exist_ok=True)
    try:
        for si, sid in enumerate(shard_ids):
            sp = FS_V4_TMP / f"data{sid}.npz"
            download_shard(sid, sp)
            fg, ft, fw, fpp, fpr = load_fs_for_v4(sp, flip_colors=True)
            sp.unlink(missing_ok=True)

            perm_f = rng.permutation(len(ft))
            fg, ft, fw, fpp, fpr = fg[perm_f], ft[perm_f], fw[perm_f], fpp[perm_f], fpr[perm_f]

            n_chunks_s = len(ft) // chunk_sz
            for ci in range(n_chunks_s):
                prog = min(1.0, done_steps / max(1, total_steps))
                lr = 0.00010 + 0.5 * (0.0014 - 0.00010) * (1.0 + math.cos(math.pi * prog))

                # 1. Freestyle step (renju_rule = 0, record Freestyle opening book!)
                s0, s1 = ci * chunk_sz, (ci + 1) * chunk_sz
                sg = np.ascontiguousarray(fg[s0:s1])
                st = np.ascontiguousarray(ft[s0:s1])
                sw = np.ascontiguousarray(fw[s0:s1])
                spp = np.ascontiguousarray(fpp[s0:s1])
                spr = np.ascontiguousarray(fpr[s0:s1])
                vl, pl, al = ctypes.c_double(0.0), ctypes.c_double(0.0), ctypes.c_double(0.0)
                eng._lib.renju_v4_distill_batch_rule(
                    sg.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                    st.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    sw.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    spp.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    spr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    chunk_sz, 0, lr, 20, 1, 4,
                    ctypes.byref(vl), ctypes.byref(pl), ctypes.byref(al),
                )
                done_steps += 1

                # 2. Renju anti-forgetting step (renju_rule = 1, keep book untouched!)
                ridx = rng.choice(len(tr_t), size=chunk_sz, replace=False)
                rg = np.ascontiguousarray(tr_g[ridx])
                rt = np.ascontiguousarray(tr_t[ridx])
                rw = np.ascontiguousarray(tr_w[ridx])
                rpp = np.ascontiguousarray(tr_pp[ridx])
                rpr = np.ascontiguousarray(tr_pr[ridx])
                eng._lib.renju_v4_distill_batch_rule(
                    rg.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                    rt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    rw.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    rpp.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    rpr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    chunk_sz, 1, lr * 0.85, 16, 0, 4,
                    ctypes.byref(vl), ctypes.byref(pl), ctypes.byref(al),
                )
                done_steps += 1

            ev_r = eval_rule(eng, 0, 1, vr_g, vr_t, vr_w, vr_pp, vr_pr)
            ev_f = eval_rule(eng, 0, 0, vf_g, vf_t, vf_w, vf_pp, vf_pr)
            comb = ev_r[0] + ev_f[0]
            if comb < best_score and ev_r[0] <= b_r[0] + 0.03:
                best_score = comb
                best_b64 = eng.get_v4_weights_b64(0)
                best_metrics = (ev_r, ev_f)
            print(
                f"  Shard {si+1:02d}/{len(shard_ids)} [{time.perf_counter()-t0:5.1f}s] lr={lr:.5f} | "
                f"Renju WDL={ev_r[0]:.4f} T1={ev_r[2]:.1f}% | "
                f"Free WDL={ev_f[0]:.4f} T1={ev_f[2]:.1f}% T3={ev_f[3]:.1f}% | Book={eng.book_size()}",
                flush=True,
            )
    finally:
        for p in FS_V4_TMP.glob("*.npz"):
            p.unlink(missing_ok=True)

    # Restore best dual-rule MixNet weights
    eng.set_v4_weights_b64(0, best_b64)
    er, ef = best_metrics
    print(f"\n[DONE C++ 130K DUAL-RULE] Elapsed {time.perf_counter()-t0:.1f}s", flush=True)
    print(f"  Renju     : WDL {b_r[0]:.4f} -> {er[0]:.4f} | Top1 {b_r[2]:.1f}% -> {er[2]:.1f}%", flush=True)
    print(f"  Freestyle : WDL {b_f[0]:.4f} -> {ef[0]:.4f} | Top1 {b_f[2]:.1f}% -> {ef[2]:.1f}% | Top3 {b_f[3]:.1f}% -> {ef[3]:.1f}%", flush=True)

    # Export combined Renju + Freestyle 8-fold Canonical Opening Book (up to 16,000 entries!)
    combined_book = eng.book_export(16000)
    print(f"  Combined Opening Book: {renju_book_cnt} -> {len(combined_book)} entries (+{len(combined_book)-renju_book_cnt} Freestyle entries!)", flush=True)

    # Save weights (both weightsB64 for desktop & float list for Android loader!)
    raw_bytes = eng.get_v4_weights_bytes(0)
    w_list = [round(float(x), 6) for x in np.frombuffer(raw_bytes, dtype=np.float32)]

    out_desktop = dict(old_data)
    out_desktop["savedAt"] = datetime.now().isoformat()
    out_desktop["weightsB64"] = best_b64
    out_desktop["weights"] = w_list
    out_desktop["dualRuleDistilled"] = True
    out_desktop["openingBook"] = combined_book[:8000]
    txt_desktop = json.dumps(out_desktop, ensure_ascii=False, separators=(",", ":"))
    pre_path.write_text(txt_desktop, encoding="utf-8")
    lat_path.write_text(txt_desktop, encoding="utf-8")

    # Mobile compact v4 json + full combined mobile_opening_book.json
    mob_v4 = {"savedAt": out_desktop["savedAt"], "dualRuleDistilled": True, "weights": w_list}
    if mob_v4_path.parent.is_dir():
        mob_v4_path.write_text(json.dumps(mob_v4, separators=(",", ":")), encoding="utf-8")
    book_txt = json.dumps(combined_book, separators=(",", ":"))
    mob_book_src.write_text(book_txt, encoding="utf-8")
    if mob_book_dst.parent.is_dir():
        mob_book_dst.write_text(book_txt, encoding="utf-8")
    print(f"  Saved desktop v4 + mobile v4 + combined {len(combined_book)}-entry opening book!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
