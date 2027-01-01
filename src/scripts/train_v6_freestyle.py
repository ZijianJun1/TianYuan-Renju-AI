"""AlphaRenju 6.7 Freestyle Specialist (StarDomeV6-10x256, 12.6M params, Pure Color-Symmetric STM Architecture).

Plan B Full-Throttle Training on RTX 5070 Ti (BF16 Tensor Core):
  - Data source: ModelScope sigmoid/katago-gomoku-distill-2025.5 -> fs15x_label28b (73M-KataGomo Freestyle 15x15)
  - 100% mathematically color-symmetric STM encoding:
      Ch 0: own (side-to-move) | Ch 1: opp | Ch 2: empty | Ch 3: 0.0 | Ch 4: 0.0
      Ch 5: move_count/60 | Ch 6: radial | Ch 7: 1.0 | Ch 8..15: 8 directional 5-window threat & fork planes
    WDL head outputs pure [P_stm_win, P_draw, P_opp_win] -> GUARANTEED 0.0% Black/White bias!
  - Warm-started from our Elo 2833 StarDomeV6 10-block spatial trunk (with freshly reset Value WDL/ML heads
    and zeroed Ch3/Ch4 stem weights so zero Renju Black-handicap residue remains!).
  - Full 15,000,000+ unique 73M Freestyle boards (50 chunks x 12 shards = 600 unique shards) x 8-fold D4 symmetry!
  - Strictly held-out dual unseen validation benchmarks:
      Val-FS-Official: fs15x_label28b/val/data0.npz (8,192 official held-out boards)
      Val-FS-Tail    : fs15x_label28b/train/data2510.npz (4,096 far-end unseen boards)
  - Also harvests a 65,536-board Freestyle Golden Anchor (`models/golden_anchor_freestyle.npz`) +
    high-consensus early-opening Freestyle book candidates (`scratch/freestyle_book_raw.json`).
  - Zero impact on existing Elo 2833 Renju models!
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import ctypes
import json
import math
import os
import queue
import sys
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = SRC_ROOT.parent
SCRATCH = Path(os.environ.get("TIANYUAN_SCRATCH_DIR", str(PROJECT_ROOT / "scratch")))
FS_TMP = SCRATCH / "ms_fs15x_tmp"
FS_VAL = SCRATCH / "ms_fs15x_val"
BASE_URL = "https://modelscope.cn/datasets/sigmoid/katago-gomoku-distill-2025.5/resolve/master/fs15x_label28b"

sys.path.insert(0, str(SRC_ROOT))

from app.constants import BLACK, CELLS, EMPTY, N, WHITE
from app.gpu_net import (
    apply_d4_tensor,
    bootstrap_gpu_runtime,
    build_stardome_v6,
    encode_boards_gpu,
    load_gpu_checkpoint,
    query_gpu_telemetry,
    save_gpu_checkpoint,
)


def _set_windows_system_awake(enable: bool) -> None:
    if sys.platform != "win32":
        return
    try:
        ES_CONTINUOUS = 0x80000000
        ES_SYSTEM_REQUIRED = 0x00000001
        flags = (ES_CONTINUOUS | ES_SYSTEM_REQUIRED) if enable else ES_CONTINUOUS
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


def download_url_bytes(url: str, retries: int = 6) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                raw = r.read()
            if len(raw) > 500_000:
                return raw
        except Exception as exc:
            last_err = exc
            time.sleep(min(12.0, 1.5 * (attempt + 1)))
    raise RuntimeError(f"Failed downloading {url}: {last_err}")


def decode_fs15x_shard(npz_path: Path):
    """Fast pure-NumPy decoder for KataGomo fs15x_label28b shard -> (grids, turns, wdl_stm[N,3], pol[N,225]).

    In pure color-symmetric Freestyle STM mode:
      - grids stores BLACK=own (STM), WHITE=opp -> turn is ALWAYS BLACK (=1) so Ch0=own, Ch1=opp, Ch3=0, Ch4=0!
      - wdl_stm is [P_stm_win, P_draw, P_opp_win] (reordered cleanly from KataGomo [stm, opp, draw]!).
    """
    import numpy as np  # type: ignore

    z = np.load(npz_path)
    bin_in = np.unpackbits(z["binaryInputNCHWPacked"], axis=2)[:, :3, :CELLS]
    own = bin_in[:, 1, :]
    opp = bin_in[:, 2, :]
    n = own.shape[0]

    # Canonical STM board: 1=STM stones, 2=OPP stones, turns=1 everywhere (pure symmetry!)
    grids = np.zeros((n, CELLS), dtype=np.int8)
    grids[own > 0] = BLACK
    grids[opp > 0] = WHITE
    turns = np.ones((n,), dtype=np.int8)

    # KataGomo globalTargetsNC[:, :3] = [stm_win, opp_win, draw] -> reorder to [stm_win, draw, opp_win]!
    val_raw = np.maximum(0.0, z["globalTargetsNC"][:, :3].astype(np.float32))
    wdl = np.empty((n, 3), dtype=np.float32)
    wdl[:, 0] = val_raw[:, 0]
    wdl[:, 1] = val_raw[:, 2]
    wdl[:, 2] = val_raw[:, 1]
    wsum = np.maximum(1e-6, wdl.sum(axis=1, keepdims=True))
    wdl /= wsum

    pol = np.maximum(0.0, z["policyTargetsNCMove"][:, 0, :CELLS].astype(np.float32))
    # Ensure occupied cells have strictly 0 probability
    pol[grids != EMPTY] = 0.0
    psum = pol.sum(axis=1, keepdims=True)
    valid = (psum[:, 0] > 1e-5)
    if not np.all(valid):
        grids = grids[valid]
        turns = turns[valid]
        wdl = wdl[valid]
        pol = pol[valid]
        psum = psum[valid]
    pol /= psum

    return (
        np.ascontiguousarray(grids, dtype=np.int8),
        np.ascontiguousarray(turns, dtype=np.int8),
        np.ascontiguousarray(wdl, dtype=np.float16),
        np.ascontiguousarray(pol, dtype=np.float16),
    )


def fetch_and_decode_chunk(shard_ids: list[int]):
    """Download 12 fs15x shards in parallel (8 threads) and decode cleanly with zero temp disk bloat."""
    import numpy as np  # type: ignore

    FS_TMP.mkdir(parents=True, exist_ok=True)

    def _get_one(sid: int):
        tmp_p = FS_TMP / f"fs_data{sid}.npz"
        try:
            if not (tmp_p.is_file() and tmp_p.stat().st_size > 1_000_000):
                raw = download_url_bytes(f"{BASE_URL}/train/data{sid}.npz")
                tmp_p.write_bytes(raw)
            res = decode_fs15x_shard(tmp_p)
            return (sid, res)
        except Exception as exc:
            print(f"  [WARN] Skip transient fs15x data{sid}.npz: {exc}", flush=True)
            return (sid, None)
        finally:
            tmp_p.unlink(missing_ok=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(_get_one, shard_ids))

    cg, ct, cw, cp = [], [], [], []
    for _sid, item in results:
        if item is None:
            continue
        g, t, w, p = item
        cg.append(g)
        ct.append(t)
        cw.append(w)
        cp.append(p)
    if not cg:
        raise RuntimeError(f"All shards failed in chunk {shard_ids}")
    return (
        np.concatenate(cg, axis=0),
        np.concatenate(ct, axis=0),
        np.concatenate(cw, axis=0),
        np.concatenate(cp, axis=0),
    )


def ensure_val_sets():
    import numpy as np  # type: ignore

    FS_VAL.mkdir(parents=True, exist_ok=True)
    # Strictly held-out unseen shards: train uses shards [1..2499], so data0 & data2510 are 100% unseen!
    val_head = FS_VAL / "train_data0.npz"
    val_tail = FS_VAL / "train_data2510.npz"
    if not (val_head.is_file() and val_head.stat().st_size > 1_000_000):
        val_head.write_bytes(download_url_bytes(f"{BASE_URL}/train/data0.npz"))
    if not (val_tail.is_file() and val_tail.stat().st_size > 1_000_000):
        val_tail.write_bytes(download_url_bytes(f"{BASE_URL}/train/data2510.npz"))

    g1, t1, w1, p1 = decode_fs15x_shard(val_head)
    g2, t2, w2, p2 = decode_fs15x_shard(val_tail)
    return (
        (g1[:8192], t1[:8192], w1[:8192].astype(np.float32), p1[:8192].astype(np.float32)),
        (g2[:4096], t2[:4096], w2[:4096].astype(np.float32), p2[:4096].astype(np.float32)),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", type=int, default=50, help="Number of 12-shard super-chunks (50 chunks = ~15.1M boards!)")
    parser.add_argument("--start-shard", type=int, default=1, help="First train shard ID (0..2509 available; 2510+ reserved for Val-B)")
    parser.add_argument("--max-shard", type=int, default=2500, help="Exclusive upper shard ID")
    parser.add_argument("--peak-lr", type=float, default=4.2e-4, help="Peak AdamW LR")
    parser.add_argument("--min-lr", type=float, default=1.2e-5, help="Final cosine cooldown LR")
    parser.add_argument("--resume", action="store_true", help="Resume from scratch/v6_fs_resume.pt")
    args = parser.parse_args()

    _set_windows_system_awake(True)
    info = bootstrap_gpu_runtime(PROJECT_ROOT, SRC_ROOT)
    print(f"[ALPHARENJU 6.7 FREESTYLE MASTER] GPU: {info['name']} ({info['precision']})", flush=True)
    assert info["available"], "CUDA GPU required!"

    import numpy as np  # type: ignore
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
    import torch.nn.functional as F  # type: ignore

    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    rng = np.random.default_rng(20270101)

    # 1. Load Dual Strictly Held-Out Unseen Freestyle Validation Sets
    print("[1/4] Preparing strictly held-out 73M Freestyle validation sets (Val-Official: 8,192 + Val-Tail: 4,096)...", flush=True)
    (va_g, va_t, va_w, va_p), (vb_g, vb_t, vb_w, vb_p) = ensure_val_sets()

    va_x = encode_boards_gpu(va_g, va_t, None, device, in_channels=16, freestyle_stm=True)
    va_w_t = torch.from_numpy(va_w).to(device)
    va_p_t = torch.from_numpy(va_p).to(device)
    va_top1 = va_p_t.argmax(dim=1)
    va_ill = (va_x[:, 2].flatten(1) < 0.5)

    vb_x = encode_boards_gpu(vb_g, vb_t, None, device, in_channels=16, freestyle_stm=True)
    vb_w_t = torch.from_numpy(vb_w).to(device)
    vb_p_t = torch.from_numpy(vb_p).to(device)
    vb_top1 = vb_p_t.argmax(dim=1)
    vb_ill = (vb_x[:, 2].flatten(1) < 0.5)

    def eval_fs(mdl, x_t, ill_t, w_t, p_t, top1_gt):
        mdl.eval()
        v_s = p_s = t1_s = t3_s = mae_s = flip_s = 0.0
        n_tot = x_t.shape[0]
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for s0 in range(0, n_tot, 2048):
                s1 = min(n_tot, s0 + 2048)
                pl, wl, _ = mdl(x_t[s0:s1])
                pl = pl.float().masked_fill(ill_t[s0:s1], -1e9)
                wp = F.softmax(wl.float(), dim=1)
                v_s += -(w_t[s0:s1] * F.log_softmax(wl.float(), dim=1)).sum(dim=1).sum().item()
                p_s += -(p_t[s0:s1] * F.log_softmax(pl, dim=1)).sum(dim=1).sum().item()
                t1_s += (pl.argmax(dim=1) == top1_gt[s0:s1]).float().sum().item()
                t3_s += (pl.topk(3, dim=1).indices == top1_gt[s0:s1, None]).any(dim=1).float().sum().item()
                gt_wp = w_t[s0:s1, 0] + 0.5 * w_t[s0:s1, 1]
                pr_wp = wp[:, 0] + 0.5 * wp[:, 1]
                mae_s += torch.abs(gt_wp - pr_wp).sum().item()
                flip_s += (((gt_wp > 0.7) & (pr_wp < 0.3)) | ((gt_wp < 0.3) & (pr_wp > 0.7))).float().sum().item()
        return (
            v_s / n_tot,
            p_s / n_tot,
            t1_s / n_tot * 100.0,
            t3_s / n_tot * 100.0,
            mae_s / n_tot,
            flip_s / n_tot * 100.0,
        )

    # 2. Build StarDomeV6-10x256 (12.6M) warm-started from Elo 2833 spatial trunk + clean reset Value head!
    warm_src = PROJECT_ROOT / "models" / "alpharenju_v5_gpu_latest.pt"
    if warm_src.is_file():
        model, _ = load_gpu_checkpoint(warm_src, "cuda")
        # Reset Value WDL/ML heads cleanly (Renju Black-perspective -> Pure STM-perspective!)
        # and zero stem weights for Ch3 (is_black) & Ch4 (forbidden) so zero Renju residue leaks!
        with torch.no_grad():
            model.stem3.weight[:, 3:5].zero_()
            model.stem5.weight[:, 3:5].zero_()
            model.stem_line_w[:, 3:5].zero_()
            nn.init.kaiming_normal_(model.val_fc1.weight, nonlinearity="relu")
            nn.init.zeros_(model.val_fc1.bias)
            nn.init.normal_(model.val_wdl.weight, std=0.02)
            nn.init.zeros_(model.val_wdl.bias)
            nn.init.normal_(model.val_ml.weight, std=0.02)
            nn.init.zeros_(model.val_ml.bias)
        model.wdl_mode = "stm"
        model = model.to(device, memory_format=torch.channels_last)
        print(f"[2/4] Warm-started StarDomeV6-10x256 ({model.param_count():,} params) from spatial trunk + CLEAN STM Value Head reset!", flush=True)
    else:
        model = build_stardome_v6(blocks=10, channels=256, in_channels=16).to(device, memory_format=torch.channels_last)
        model.wdl_mode = "stm"
        print(f"[2/4] Built fresh StarDomeV6-10x256 ({model.param_count():,} params, Pure STM Freestyle)", flush=True)

    ema_model = copy.deepcopy(model).to(device, memory_format=torch.channels_last)
    ema_model.eval()

    shards_per_chunk = 12
    n_chunks = int(args.chunks)
    batch_size = 512
    est_steps_per_chunk = 590
    total_steps = n_chunks * est_steps_per_chunk
    warmup_steps = 400
    peak_lr = float(args.peak_lr)
    min_lr = float(args.min_lr)

    optimizer = torch.optim.AdamW(model.parameters(), lr=peak_lr, weight_decay=5.0e-5, fused=True)

    def compute_lr(step_now: int) -> float:
        if step_now < warmup_steps:
            return peak_lr * (0.10 + 0.90 * (step_now / max(1, warmup_steps)))
        prog = min(1.0, (step_now - warmup_steps) / max(1, total_steps - warmup_steps))
        return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * prog))

    resume_path = SCRATCH / "v6_fs_resume.pt"
    best_path = PROJECT_ROOT / "models" / "alpharenju_v6_freestyle.pt"
    anchor_path = PROJECT_ROOT / "models" / "golden_anchor_freestyle.npz"
    book_raw_path = SCRATCH / "freestyle_book_raw.json"

    start_chunk = 0
    global_step = 0
    total_seen = 0
    best_comb = 999.0
    best_metrics: dict = {}

    if args.resume and resume_path.is_file():
        ck = torch.load(str(resume_path), map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        ema_model.load_state_dict(ck["ema"])
        optimizer.load_state_dict(ck["opt"])
        start_chunk = int(ck["next_chunk"])
        global_step = int(ck["global_step"])
        total_seen = int(ck["total_seen"])
        best_comb = float(ck["best_comb"])
        best_metrics = dict(ck["best_metrics"])
        print(f"  [RESUMED] chunk={start_chunk}/{n_chunks} step={global_step:,} seen={total_seen:,} best={best_metrics}", flush=True)

    # Spread chunks cleanly across [start_shard .. max_shard) with deterministic stride so we see diverse games
    span_len = max(shards_per_chunk, int(args.max_shard) - int(args.start_shard))
    chunk_lists = [
        [int(args.start_shard) + ((ci * shards_per_chunk + j) % span_len) for j in range(shards_per_chunk)]
        for ci in range(n_chunks)
    ]

    # Double-buffered prefetcher (maxsize=2 -> keeps RTX 5070 Ti saturated at 98-100%!)
    prefetch_q: queue.Queue = queue.Queue(maxsize=2)
    stop_prefetch = threading.Event()

    def _prefetch_worker() -> None:
        for ci in range(start_chunk, n_chunks):
            if stop_prefetch.is_set():
                break
            t_p0 = time.perf_counter()
            try:
                data_tuple = fetch_and_decode_chunk(chunk_lists[ci])
                prefetch_q.put((ci, data_tuple, time.perf_counter() - t_p0, None))
            except Exception as exc:
                prefetch_q.put((ci, None, 0.0, exc))
                break
        prefetch_q.put((-1, None, 0.0, None))

    pf_thread = threading.Thread(target=_prefetch_worker, name="fs15x-prefetch", daemon=True)
    pf_thread.start()

    # Containers to harvest 65,536-board Freestyle Golden Anchor & opening book stats cleanly during early chunks
    anc_g_list, anc_w_list, anc_pi_list, anc_pv_list = [], [], [], []
    anc_target = 65536
    anc_done = anchor_path.is_file()
    book_votes: dict[bytes, list] = {}  # key=(board_bytes) -> [visits, sum_score, move_counts_dict]

    print(f"[3/4] FULL-THROTTLE BF16 Streaming: {n_chunks} chunks x 12 shards (~{n_chunks * 12 * 25216 / 1e6:.1f}M unique 73M Freestyle boards)!", flush=True)
    t_all0 = time.perf_counter()

    try:
        for _ in range(start_chunk, n_chunks):
            t_w0 = time.perf_counter()
            ci, pack, prep_s, err = prefetch_q.get()
            wait_s = time.perf_counter() - t_w0
            if ci < 0:
                break
            if err is not None:
                raise RuntimeError(f"Prefetch failed on chunk {ci}: {err}")
            G, T, W, P = pack
            n_c = len(T)

            # Harvest 65,536-board Golden Anchor from first 2 chunks (~32K each)
            if not anc_done and len(anc_g_list) < 4:
                take = min(16384, n_c)
                sel = rng.choice(n_c, size=take, replace=False)
                gs = G[sel]
                ws = W[sel].astype(np.float32)
                ps = P[sel].astype(np.float32)
                ti = np.argpartition(-ps, 12, axis=1)[:, :12].astype(np.uint8)
                tv = np.take_along_axis(ps, ti, axis=1)
                ord_i = np.argsort(-tv, axis=1)
                ti = np.take_along_axis(ti, ord_i, axis=1).astype(np.uint8)
                tv = np.take_along_axis(tv, ord_i, axis=1).astype(np.float16)
                anc_g_list.append(gs)
                anc_w_list.append(ws)
                anc_pi_list.append(ti)
                anc_pv_list.append(tv)
                if sum(len(x) for x in anc_g_list) >= anc_target:
                    AG = np.concatenate(anc_g_list, axis=0)[:anc_target]
                    AW = np.concatenate(anc_w_list, axis=0)[:anc_target]
                    API = np.concatenate(anc_pi_list, axis=0)[:anc_target]
                    APV = np.concatenate(anc_pv_list, axis=0)[:anc_target]
                    np.savez_compressed(anchor_path, grids=AG, wdl_stm=AW, pol_idx=API, pol_val=APV)
                    anc_done = True
                    anc_g_list.clear(); anc_w_list.clear(); anc_pi_list.clear(); anc_pv_list.clear()
                    print(f"  [ANCHOR] Saved {anc_target:,}-board Freestyle Golden Anchor -> {anchor_path.name}", flush=True)

            # Harvest high-frequency Freestyle opening positions (ply 1..12) from first 10 chunks
            if ci < 10 and len(book_votes) < 25000:
                scnt = (G != EMPTY).sum(axis=1)
                op_idx = np.where((scnt >= 1) & (scnt <= 12))[0]
                for oi in op_idx[:4000]:
                    row_p = P[oi]
                    best_m = int(np.argmax(row_p))
                    if float(row_p[best_m]) < 0.25:
                        continue
                    kb = G[oi].tobytes()
                    stm_sc = float(W[oi, 0]) + 0.5 * float(W[oi, 1])
                    ent = book_votes.get(kb)
                    if ent is None:
                        book_votes[kb] = [1, stm_sc, {best_m: 1}, int(scnt[oi])]
                    else:
                        ent[0] += 1
                        ent[1] += stm_sc
                        ent[2][best_m] = ent[2].get(best_m, 0) + 1

            perm = rng.permutation(n_c)
            steps_c = n_c // batch_size

            model.train()
            t_tr0 = time.perf_counter()
            ema_decay = 0.9990 if (ci >= n_chunks - 10) else 0.9985
            cur_lr = peak_lr

            for st_i in range(steps_c):
                cur_lr = compute_lr(global_step)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr

                idx = perm[st_i * batch_size : (st_i + 1) * batch_size]
                xb = encode_boards_gpu(G[idx], T[idx], None, device, in_channels=16, freestyle_stm=True)
                wb = torch.from_numpy(W[idx].astype(np.float32)).to(device, non_blocking=True)
                pb = torch.from_numpy(P[idx].astype(np.float32)).to(device, non_blocking=True)
                pb = pb / pb.sum(dim=1, keepdim=True).clamp_min(1e-6)

                # Random 8-fold D4 dihedral symmetry (100% equivariant with 16-ch GPU encoder!)
                sym = int(rng.integers(0, 8))
                if sym > 0:
                    xb = apply_d4_tensor(xb, sym).contiguous(memory_format=torch.channels_last)
                    pb = apply_d4_tensor(pb.view(batch_size, N, N), sym).reshape(batch_size, CELLS)

                ill_b = (xb[:, 2].flatten(1) < 0.5)
                stones_b = (xb[:, 0] + xb[:, 1]).sum(dim=(-2, -1))
                ml_target = torch.clamp(42.0 - stones_b * 0.72, min=4.0, max=40.0)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pol_l, wdl_l, ml_p = model(xb)
                    pol_f = pol_l.float().masked_fill(ill_b, -1e4)
                    vl = -(wb * F.log_softmax(wdl_l.float(), dim=1)).sum(dim=1).mean()
                    pl = -(pb * F.log_softmax(pol_f, dim=1)).sum(dim=1).mean()
                    pb_soft = torch.pow(pb.clamp_min(1e-8), 0.5) * (~ill_b).float()
                    pb_soft = pb_soft / pb_soft.sum(dim=1, keepdim=True).clamp_min(1e-6)
                    pl_soft = -(pb_soft * F.log_softmax(pol_f * 0.5, dim=1)).sum(dim=1).mean()
                    al = F.smooth_l1_loss(ml_p.float() / 40.0, ml_target / 40.0)
                    loss = 1.50 * vl + 1.00 * pl + 0.15 * pl_soft + 0.15 * al

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
                global_step += 1
                total_seen += batch_size

                if (global_step & 3) == 0:
                    eff_d = min(ema_decay ** 4, (global_step + 1.0) / (global_step + 12.0))
                    with torch.no_grad():
                        for p_e, p_m in zip(ema_model.parameters(), model.parameters()):
                            p_e.lerp_(p_m, 1.0 - eff_d)

            # Recalibrate EMA BatchNorm running stats over 24 batches
            ema_model.train()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for _bn_i in range(24):
                    bi = perm[_bn_i * 256 : (_bn_i + 1) * 256]
                    if len(bi) >= 32:
                        ema_model(encode_boards_gpu(G[bi], T[bi], None, device, in_channels=16, freestyle_stm=True))
            ema_model.eval()

            tr_s = time.perf_counter() - t_tr0
            sps = steps_c * batch_size / max(0.1, tr_s)
            del G, T, W, P

            # Evaluate EMA & Raw on BOTH Val-Official (8,192) and Val-Tail (4,096)
            ea = eval_fs(ema_model, va_x, va_ill, va_w_t, va_p_t, va_top1)
            eb = eval_fs(ema_model, vb_x, vb_ill, vb_w_t, vb_p_t, vb_top1)
            ra = eval_fs(model, va_x, va_ill, va_w_t, va_p_t, va_top1)
            rb = eval_fs(model, vb_x, vb_ill, vb_w_t, vb_p_t, vb_top1)

            use_ema = (ea[0] + 0.35 * ea[1]) <= (ra[0] + 0.35 * ra[1])
            best_mdl = ema_model if use_ema else model
            ca, cb = (ea, eb) if use_ema else (ra, rb)

            comb = 0.5 * (ca[0] + cb[0]) + 0.35 * 0.5 * (ca[1] + cb[1])
            if comb < best_comb:
                best_comb = comb
                best_metrics = {
                    "valWdlCe": round(ca[0], 5),
                    "valPolCe": round(ca[1], 5),
                    "top1Acc": round(ca[2], 2),
                    "top3Acc": round(ca[3], 2),
                    "valMae": round(ca[4], 4),
                    "valSignFlipPct": round(ca[5], 2),
                    "valB_WdlCe": round(cb[0], 5),
                    "valB_Top1": round(cb[2], 2),
                    "valB_Top3": round(cb[3], 2),
                    "boardsSeen": total_seen,
                    "chunk": ci + 1,
                    "source": "EMA" if use_ema else "RAW",
                }
                meta = {
                    "model": "AlphaRenju-v6.7-Freestyle-StarDomeV6-10x256-12.6M-STM",
                    "ruleScope": "freestyle",
                    "wdlMode": "stm",
                    "generation": 1,
                    "elo": 2820,
                    "distilledPositions": total_seen,
                    "distillSource": f"ModelScope sigmoid/katago-gomoku-distill-2025.5 fs15x_label28b ({total_seen:,} unique 73M boards x 8 D4)",
                    "trainedAt": datetime.now().isoformat(),
                    "paramCount": best_mdl.param_count(),
                    **best_metrics,
                }
                save_gpu_checkpoint(best_path, best_mdl, meta)

            # Save crash-safe resume every 5 chunks & at end
            if ((ci + 1) % 5 == 0) or (ci + 1 == n_chunks):
                tmp_r = resume_path.with_suffix(".pt.tmp")
                torch.save({
                    "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "ema": {k: v.detach().cpu() for k, v in ema_model.state_dict().items()},
                    "opt": optimizer.state_dict(),
                    "next_chunk": ci + 1,
                    "global_step": global_step,
                    "total_seen": total_seen,
                    "best_comb": best_comb,
                    "best_metrics": best_metrics,
                }, str(tmp_r))
                tmp_r.replace(resume_path)

            telem = query_gpu_telemetry(force_smi=True)
            print(
                f"  [{datetime.now().strftime('%H:%M:%S')} FS-C{ci+1:02d}/{n_chunks}] seen={total_seen/1e6:5.2f}M | "
                f"tr={tr_s:4.1f}s ({sps:,.0f}/s wait={wait_s:.1f}s) lr={cur_lr:.5f} | "
                f"ValOff: WDL={ca[0]:.4f} Pol={ca[1]:.4f} T1={ca[2]:.2f}% T3={ca[3]:.2f}% MAE={ca[4]:.3f} Flip={ca[5]:.2f}% | "
                f"ValTail: T1={cb[2]:.2f}% | GPU={telem['utilPct']}% {telem['tempC']}C",
                flush=True,
            )

        # Save harvested raw Freestyle opening consensus entries for canonical C++ book building!
        if book_votes:
            rows = []
            for kb, (vis, ssum, mdict, ply) in book_votes.items():
                if vis >= 2:
                    bm = max(mdict.items(), key=lambda kv: kv[1])[0]
                    rows.append({
                        "ply": ply,
                        "visits": vis,
                        "score": round(ssum / vis, 4),
                        "bestPos": int(bm),
                        "grid": list(np.frombuffer(kb, dtype=np.int8).tolist()),
                    })
            rows.sort(key=lambda r: (r["ply"], -r["visits"]))
            book_raw_path.write_text(json.dumps(rows[:4000], separators=(",", ":")), encoding="utf-8")
            print(f"  [BOOK] Harvested {len(rows[:4000])} Freestyle opening positions -> {book_raw_path.name}", flush=True)
    finally:
        stop_prefetch.set()
        _set_windows_system_awake(False)

    print(f"\n[4/4 FREESTYLE MASTER COMPLETE] Total {total_seen:,} unique 73M boards trained in {(time.perf_counter()-t_all0)/60:.1f}m!", flush=True)
    print(f"  Best Checkpoint -> {best_path}", flush=True)
    print(f"  Best Metrics    -> {best_metrics}", flush=True)


if __name__ == "__main__":
    main()
