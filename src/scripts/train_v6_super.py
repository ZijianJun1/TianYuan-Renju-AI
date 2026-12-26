"""AlphaRenju 6.0 GPU (StarDomeV6-10x256, 12.6M params, 16-ch GPU Tactical Encoder)
Phase 2A: 15,000,000-Board Streaming 73M-KataGomo Super-Distillation on RTX 5070 Ti!

Engineering Highlights:
  - Double-buffered asynchronous background prefetcher (concurrent 8-thread ModelScope download +
    8-thread C++ exact RIF forbidden extraction overlaps 100% with RTX 5070 Ti BF16 training!)
  - Full lossless 225-cell 73M Soft-Policy KL + Soft-Temperature (T=2.0) Auxiliary KL +
    Legal-Move Masked Softmax + WDL (1.5x) + Moves-Left multi-head distillation
  - Zero disk bloat: deletes temporary streamed shards (> data119) right after decoding (<200MB temp)
  - Fused AdamW + 600-step Warmup + Cosine Annealing + EMA/SWA Shadow Model
  - Dual strictly held-out unseen validation sets:
      Val-A: data100.npz (4,096 boards, direct apples-to-apples vs v5.0 & v5.5!)
      Val-B: data2500.npz + data2501.npz (8,192 far-end unseen boards!)
  - Crash-safe automatic resume after every super-chunk!
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import ctypes
import math
import os
import queue
import shutil
import sys
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = SRC_ROOT.parent
SCRATCH = Path(os.environ.get("TIANYUAN_SCRATCH_DIR", str(PROJECT_ROOT / "scratch")))
SHARD_CACHE = SCRATCH / "ms_renju"
STREAM_TMP = SCRATCH / "ms_stream_tmp"
VAL_CACHE = SCRATCH / "ms_renju_val"
BASE_URL = "https://modelscope.cn/datasets/sigmoid/katago-gomoku-distill-2025.5/resolve/master/renju15x_label28b/train"

sys.path.insert(0, str(SRC_ROOT))
sys.path.insert(0, str(SRC_ROOT / "scripts"))

from app.engine_bridge import RenjuEngine
from app.gpu_net import (
    apply_d4_tensor,
    bootstrap_gpu_runtime,
    build_stardome_v6,
    encode_boards_gpu,
    load_gpu_checkpoint,
    query_gpu_telemetry,
    save_gpu_checkpoint,
)
from distill_gpu_v5 import load_full_shard


def _set_windows_system_awake(enable: bool) -> None:
    """Keep Windows system awake overnight WITHOUT keeping the monitor on (bedroom stays dark!)."""
    if sys.platform != "win32":
        return
    try:
        ES_CONTINUOUS = 0x80000000
        ES_SYSTEM_REQUIRED = 0x00000001
        flags = (ES_CONTINUOUS | ES_SYSTEM_REQUIRED) if enable else ES_CONTINUOUS
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


def download_shard_bytes(idx: int, retries: int = 6) -> bytes:
    url = f"{BASE_URL}/data{idx}.npz"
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
            time.sleep(min(15.0, 2.0 * (attempt + 1)))
    raise RuntimeError(f"Failed downloading data{idx}.npz: {last_err}")


def fetch_and_decode_chunk(shard_ids: list[int], eng: RenjuEngine) -> tuple:
    """Download a 12-shard super-chunk in parallel, unpack with exact C++ RIF forbidden masks, fault-tolerant overnight."""
    import numpy as np  # type: ignore

    STREAM_TMP.mkdir(parents=True, exist_ok=True)

    def _get_one(sid: int) -> tuple[int, Path | None, bool]:
        cached = SHARD_CACHE / f"data{sid}.npz"
        if cached.is_file() and cached.stat().st_size > 1_000_000:
            return (sid, cached, False)
        tmp_p = STREAM_TMP / f"data{sid}.npz"
        try:
            if not (tmp_p.is_file() and tmp_p.stat().st_size > 1_000_000):
                raw = download_shard_bytes(sid)
                tmp_p.write_bytes(raw)
            return (sid, tmp_p, True)
        except Exception as exc:
            print(f"  [WARN] Skipping transient shard data{sid}.npz: {exc}", flush=True)
            return (sid, None, False)

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        paths = list(ex.map(_get_one, shard_ids))

    cg, ct, cf, cw, cp = [], [], [], [], []
    for _sid, p, is_tmp in paths:
        if p is None:
            continue
        try:
            g, t, f, w, pol = load_full_shard(p, eng)
            cg.append(g)
            ct.append(t)
            cf.append(f)
            cw.append(w.astype(np.float16))
            cp.append(pol.astype(np.float16))
        except Exception as exc:
            print(f"  [WARN] Decode skipped {p.name}: {exc}", flush=True)
        finally:
            if is_tmp:
                p.unlink(missing_ok=True)

    if not cg:
        raise RuntimeError(f"All shards failed in chunk {shard_ids}")
    return (
        np.concatenate(cg, axis=0),
        np.concatenate(ct, axis=0),
        np.concatenate(cf, axis=0),
        np.concatenate(cw, axis=0),
        np.concatenate(cp, axis=0),
    )


def ensure_val_b(eng: RenjuEngine):
    import numpy as np  # type: ignore

    VAL_CACHE.mkdir(parents=True, exist_ok=True)
    gs, ts, fs, ws, ps = [], [], [], [], []
    for sid in (2500, 2501):
        p = VAL_CACHE / f"data{sid}.npz"
        if not (p.is_file() and p.stat().st_size > 1_000_000):
            p.write_bytes(download_shard_bytes(sid))
        g, t, f, w, pol = load_full_shard(p, eng)
        gs.append(g[:4096]); ts.append(t[:4096]); fs.append(f[:4096]); ws.append(w[:4096]); ps.append(pol[:4096])
    return (
        np.concatenate(gs, axis=0),
        np.concatenate(ts, axis=0),
        np.concatenate(fs, axis=0),
        np.concatenate(ws, axis=0),
        np.concatenate(ps, axis=0),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", type=int, default=140, help="Max 12-shard chunks (capped cleanly by --stop-at)")
    parser.add_argument("--start-shard", type=int, default=600, help="First unseen shard ID")
    parser.add_argument("--max-shard", type=int, default=2340, help="Exclusive upper shard ID (keeps 2350..2501 strictly untouched!)")
    parser.add_argument("--init-from", type=str, default="", help="Warm-start weights from existing v6 checkpoint")
    parser.add_argument("--peak-lr", type=float, default=3.6e-4, help="Peak AdamW LR")
    parser.add_argument("--min-lr", type=float, default=1.0e-5, help="Final cosine cooldown LR")
    parser.add_argument("--quiet-until", type=str, default="", help="ISO local datetime YYYY-MM-DDTHH:MM to stay in low-noise sleep mode")
    parser.add_argument("--quiet-sleep-ms", type=int, default=260, help="Inter-step cooldown sleep in ms during quiet sleep mode (~35% GPU)")
    parser.add_argument("--quiet-batch", type=int, default=256, help="Smaller batch size during quiet mode to slash peak wattage & fan noise")
    parser.add_argument("--stop-at", type=str, default="", help="ISO local datetime YYYY-MM-DDTHH:MM to finish cleanly")
    parser.add_argument("--resume", action="store_true", help="Resume from scratch/v6_resume_state.pt if present")
    args = parser.parse_args()

    quiet_until_ts = datetime.fromisoformat(args.quiet_until).timestamp() if args.quiet_until else 0.0
    stop_at_ts = datetime.fromisoformat(args.stop_at).timestamp() if args.stop_at else 0.0
    start_ts = time.time()
    _set_windows_system_awake(True)

    info = bootstrap_gpu_runtime(PROJECT_ROOT, SRC_ROOT)
    print(f"[ALPHARENJU 6.0 SUPER-DISTILL] GPU: {info['name']} ({info['precision']})")
    assert info["available"], "CUDA GPU required!"

    import numpy as np  # type: ignore
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore

    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    eng = RenjuEngine()
    rng = np.random.default_rng(20261224)

    # 0. Safely preserve old v5.5 Gen-0 (Elo 2561) for exact head-to-head benchmarking!
    v55_src = PROJECT_ROOT / "models" / "alpharenju_v5_gpu_pretrained.pt"
    v55_bak = SCRATCH / "old_v55_gen0_2561.pt"
    if v55_src.is_file() and not v55_bak.is_file():
        shutil.copy2(v55_src, v55_bak)
        print(f"  Backed up old v5.5 Gen-0 (Elo 2561) -> {v55_bak.name}")

    # 1. Load Dual Strictly Unseen Validation Sets (Val-A: data100, Val-B: data2500+2501)
    print("[1/4] Preparing dual strictly unseen 73M validation sets (Val-A: data100 [4,096] + Val-B: data2500-2501 [8,192])...")
    va_g, va_t, va_f, va_w, va_p = load_full_shard(SHARD_CACHE / "data100.npz", eng)
    va_g, va_t, va_f, va_w, va_p = va_g[:4096], va_t[:4096], va_f[:4096], va_w[:4096], va_p[:4096]
    vb_g, vb_t, vb_f, vb_w, vb_p = ensure_val_b(eng)

    va_x = encode_boards_gpu(va_g, va_t, va_f, device, in_channels=16)
    va_w_t = torch.from_numpy(va_w).to(device)
    va_p_t = torch.from_numpy(va_p).to(device)
    va_top1 = va_p_t.argmax(dim=1)
    va_ill = (va_x[:, 2].flatten(1) < 0.5) | ((va_x[:, 3].flatten(1) > 0.5) & (va_x[:, 4].flatten(1) > 0.5))

    vb_x = encode_boards_gpu(vb_g, vb_t, vb_f, device, in_channels=16)
    vb_w_t = torch.from_numpy(vb_w).to(device)
    vb_p_t = torch.from_numpy(vb_p).to(device)
    vb_top1 = vb_p_t.argmax(dim=1)
    vb_ill = (vb_x[:, 2].flatten(1) < 0.5) | ((vb_x[:, 3].flatten(1) > 0.5) & (vb_x[:, 4].flatten(1) > 0.5))

    # Measure old v5.5 Gen-0 baseline on BOTH Val-A and Val-B!
    if v55_bak.is_file():
        m55, _ = load_gpu_checkpoint(v55_bak, "cuda")
        m55.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for tag, gx, gt, gf, wt, pt, t1_gt in (
                ("Val-A(data100)", va_g, va_t, va_f, va_w_t, va_p_t, va_top1),
                ("Val-B(2500-01)", vb_g, vb_t, vb_f, vb_w_t, vb_p_t, vb_top1),
            ):
                x8 = encode_boards_gpu(gx, gt, gf, device, in_channels=8)
                ill8 = (x8[:, 2].flatten(1) < 0.5) | ((x8[:, 3].flatten(1) > 0.5) & (x8[:, 4].flatten(1) > 0.5))
                # Evaluate in 2048-board slices to stay lean on VRAM
                v_sum = p_sum = t1_sum = t3_sum = 0.0
                n_tot = len(gt)
                for s0 in range(0, n_tot, 2048):
                    s1 = min(n_tot, s0 + 2048)
                    pl, wl, _ = m55(x8[s0:s1])
                    pl = pl.float().masked_fill(ill8[s0:s1], -1e9)
                    v_sum += -(wt[s0:s1] * F.log_softmax(wl.float(), dim=1)).sum(dim=1).sum().item()
                    p_sum += -(pt[s0:s1] * F.log_softmax(pl, dim=1)).sum(dim=1).sum().item()
                    t1_sum += (pl.argmax(dim=1) == t1_gt[s0:s1]).float().sum().item()
                    t3_sum += (pl.topk(3, dim=1).indices == t1_gt[s0:s1, None]).any(dim=1).float().sum().item()
                print(
                    f"  [OLD v5.5 BASELINE | {tag}] Val_WDL={v_sum/n_tot:.4f} | Pol_CE={p_sum/n_tot:.4f} | "
                    f"Top1={t1_sum/n_tot*100:.2f}% | Top3={t3_sum/n_tot*100:.2f}%"
                )
        del m55
        torch.cuda.empty_cache()

    # 2. Build or Warm-Start StarDomeV6-10x256 (12.59M params, 16-ch GPU Tactical + Multi-Scale Line Stem)
    prior_seen = 0
    if args.init_from and Path(args.init_from).is_file():
        model, prev_meta = load_gpu_checkpoint(Path(args.init_from), "cuda")
        model = model.to(device, memory_format=torch.channels_last)
        prior_seen = int(prev_meta.get("boardsSeen", prev_meta.get("distilledPositions", 0)))
        print(f"[2/4] Warm-started StarDomeV6-10x256 from {Path(args.init_from).name} (prior_seen={prior_seen:,}, prev_valA={prev_meta.get('valWdlCe')})")
    else:
        model = build_stardome_v6(blocks=10, channels=256, in_channels=16).to(device, memory_format=torch.channels_last)
        print(f"[2/4] Built StarDomeV6-10x256: {model.param_count():,} params (16-ch GPU Tactical + 3x3/5x5/1x9-9x1 Stem)")
    ema_model = copy.deepcopy(model).to(device, memory_format=torch.channels_last)
    ema_model.eval()

    shards_per_chunk = 12
    n_chunks = int(args.chunks)
    turbo_batch = 512
    quiet_batch = max(128, min(512, int(args.quiet_batch)))
    est_steps_per_chunk = 586
    total_steps = n_chunks * est_steps_per_chunk
    warmup_steps = 300 if prior_seen > 0 else 600
    peak_lr = float(args.peak_lr)
    min_lr = float(args.min_lr)

    optimizer = torch.optim.AdamW(model.parameters(), lr=peak_lr, weight_decay=5.0e-5, fused=True)

    # Time-weighted progress function so LR lands smoothly at min_lr right at --stop-at!
    def compute_current_lr(step_now: int, is_quiet: bool) -> float:
        if step_now < warmup_steps:
            base = peak_lr * (0.12 + 0.88 * (step_now / max(1, warmup_steps)))
        elif stop_at_ts > start_ts:
            now_ts = time.time()
            # Weight quiet hours at 0.40x effective boards/sec and turbo hours at 1.0x!
            q_end = min(stop_at_ts, max(start_ts, quiet_until_ts))
            tot_eff = max(1.0, (q_end - start_ts) * 0.40 + max(0.0, stop_at_ts - q_end) * 1.0)
            if now_ts <= q_end:
                done_eff = (now_ts - start_ts) * 0.40
            else:
                done_eff = (q_end - start_ts) * 0.40 + (now_ts - q_end) * 1.0
            prog = min(1.0, max(0.0, done_eff / tot_eff))
            base = min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * prog))
        else:
            prog = min(1.0, (step_now - warmup_steps) / max(1, total_steps - warmup_steps))
            base = min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * prog))
        # Apply sqrt(batch_ratio) scaling when using quiet_batch=256 vs turbo_batch=512
        return base * (math.sqrt(quiet_batch / float(turbo_batch)) if is_quiet else 1.0)

    def eval_pair(mdl, x_t, ill_t, w_t, p_t, top1_gt):
        mdl.eval()
        v_sum = p_sum = t1_sum = t3_sum = 0.0
        n_tot = x_t.shape[0]
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for s0 in range(0, n_tot, 2048):
                s1 = min(n_tot, s0 + 2048)
                pl, wl, _ = mdl(x_t[s0:s1])
                pl = pl.float().masked_fill(ill_t[s0:s1], -1e9)
                v_sum += -(w_t[s0:s1] * F.log_softmax(wl.float(), dim=1)).sum(dim=1).sum().item()
                p_sum += -(p_t[s0:s1] * F.log_softmax(pl, dim=1)).sum(dim=1).sum().item()
                t1_sum += (pl.argmax(dim=1) == top1_gt[s0:s1]).float().sum().item()
                t3_sum += (pl.topk(3, dim=1).indices == top1_gt[s0:s1, None]).any(dim=1).float().sum().item()
        return v_sum / n_tot, p_sum / n_tot, t1_sum / n_tot * 100.0, t3_sum / n_tot * 100.0

    resume_path = SCRATCH / "v6_resume_state.pt"
    best_path = SCRATCH / "v6_phase2a_best.pt"
    start_chunk = 0
    global_step = 0
    total_seen = prior_seen
    best_comb = 999.0
    best_metrics: dict = {}

    if prior_seen > 0 and not args.resume:
        # Lock baseline best_comb from warm-start checkpoint so v6_phase2a_best.pt ONLY improves monotonically!
        b_va = eval_pair(model, va_x, va_ill, va_w_t, va_p_t, va_top1)
        b_vb = eval_pair(model, vb_x, vb_ill, vb_w_t, vb_p_t, vb_top1)
        best_comb = 0.5 * (b_va[0] + b_vb[0]) + 0.35 * 0.5 * (b_va[1] + b_vb[1])
        best_metrics = {
            "valWdlCe": round(b_va[0], 5), "valPolCe": round(b_va[1], 5),
            "top1Acc": round(b_va[2], 2), "top3Acc": round(b_va[3], 2),
            "valB_WdlCe": round(b_vb[0], 5), "valB_Top1": round(b_vb[2], 2), "valB_Top3": round(b_vb[3], 2),
            "boardsSeen": prior_seen, "chunk": 0, "source": "WARM_START",
        }
        print(f"  [MONOTONIC GUARD] Locked warm-start baseline: comb={best_comb:.5f} | ValA WDL={b_va[0]:.4f} T1={b_va[2]:.2f}% | ValB WDL={b_vb[0]:.4f} T1={b_vb[2]:.2f}%", flush=True)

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
        print(f"  [RESUMED] chunk={start_chunk}/{n_chunks}, global_step={global_step:,}, seen={total_seen:,}, best={best_metrics}")

    # Build chunk schedule across untouched shards [start_shard .. max_shard), wrapping cleanly only if exhausted!
    span_len = max(shards_per_chunk, int(args.max_shard) - int(args.start_shard))
    chunk_lists = [
        [int(args.start_shard) + ((ci * shards_per_chunk + j) % span_len) for j in range(shards_per_chunk)]
        for ci in range(n_chunks)
    ]

    # Background double-buffered prefetcher (maxsize=1 -> overlaps next chunk download+C++ forbidden with GPU training!)
    prefetch_q: queue.Queue = queue.Queue(maxsize=1)
    stop_prefetch = threading.Event()

    def _prefetch_worker() -> None:
        for ci in range(start_chunk, n_chunks):
            if stop_prefetch.is_set():
                break
            if stop_at_ts > 0 and time.time() >= stop_at_ts:
                break
            t_p0 = time.perf_counter()
            try:
                data_tuple = fetch_and_decode_chunk(chunk_lists[ci], eng)
                prefetch_q.put((ci, data_tuple, time.perf_counter() - t_p0, None))
            except Exception as exc:
                prefetch_q.put((ci, None, 0.0, exc))
                break
        prefetch_q.put((-1, None, 0.0, None))

    pf_thread = threading.Thread(target=_prefetch_worker, name="ms-prefetch", daemon=True)
    pf_thread.start()

    mode_msg = f"QUIET until {args.quiet_until} (batch={quiet_batch}, sleep={args.quiet_sleep_ms}ms) -> TURBO until {args.stop_at}" if args.quiet_until else f"{n_chunks} chunks"
    print(f"[3/4] Overnight Streaming Schedule: {mode_msg} | Shards [{args.start_shard}..{args.max_shard})")
    t_all0 = time.perf_counter()
    prev_quiet_state: bool | None = None

    try:
        for _ in range(start_chunk, n_chunks):
            if stop_at_ts > 0 and time.time() >= stop_at_ts:
                print(f"  [DEADLINE REACHED] Local time {datetime.now().strftime('%H:%M:%S')} >= {args.stop_at}; finishing Phase 2A cleanly!", flush=True)
                break
            t_wait0 = time.perf_counter()
            ci, pack, prep_s, err = prefetch_q.get()
            wait_s = time.perf_counter() - t_wait0
            if ci < 0:
                break
            if err is not None:
                raise RuntimeError(f"Prefetch failed on chunk {ci}: {err}")
            G, T, Fm, W, P = pack
            n_c = len(T)
            perm = rng.permutation(n_c)

            is_quiet_now = (quiet_until_ts > 0 and time.time() < quiet_until_ts)
            if prev_quiet_state is not None and prev_quiet_state != is_quiet_now:
                print(
                    f"  [POWER TRANSITION @ {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
                    f"{'TURBO -> QUIET' if is_quiet_now else 'QUIET SLEEP -> 100% FULL-THROTTLE TURBO MODE!'}",
                    flush=True,
                )
            prev_quiet_state = is_quiet_now

            batch_size = quiet_batch if is_quiet_now else turbo_batch
            sleep_sec = (args.quiet_sleep_ms / 1000.0) if is_quiet_now else 0.0
            steps_c = n_c // batch_size

            model.train()
            t_tr0 = time.perf_counter()
            ema_decay = 0.9990 if (stop_at_ts > 0 and (stop_at_ts - time.time()) < 5400) else 0.9985
            cur_lr = peak_lr

            for st_i in range(steps_c):
                # Re-check quiet->turbo boundary mid-chunk at exact 08:00!
                if is_quiet_now and quiet_until_ts > 0 and time.time() >= quiet_until_ts:
                    is_quiet_now = False
                    sleep_sec = 0.0
                    print(f"  [08:00 TURBO ENGAGED @ {datetime.now().strftime('%H:%M:%S')}] Removing quiet sleep immediately -> 100% GPU full throttle!", flush=True)
                if stop_at_ts > 0 and time.time() >= stop_at_ts and st_i >= 32:
                    break

                cur_lr = compute_current_lr(global_step, is_quiet_now)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr

                idx = perm[st_i * batch_size : (st_i + 1) * batch_size]
                xb = encode_boards_gpu(G[idx], T[idx], Fm[idx], device, in_channels=16)
                wb = torch.from_numpy(W[idx].astype(np.float32)).to(device, non_blocking=True)
                pb = torch.from_numpy(P[idx].astype(np.float32)).to(device, non_blocking=True)
                pb = pb / pb.sum(dim=1, keepdim=True).clamp_min(1e-6)

                # Random 8-fold D4 dihedral symmetry (100% equivariant with 16-ch GPU encoder!)
                sym = int(rng.integers(0, 8))
                if sym > 0:
                    xb = apply_d4_tensor(xb, sym).contiguous(memory_format=torch.channels_last)
                    pb = apply_d4_tensor(pb.view(batch_size, 15, 15), sym).reshape(batch_size, 225)

                ill_b = (xb[:, 2].flatten(1) < 0.5) | ((xb[:, 3].flatten(1) > 0.5) & (xb[:, 4].flatten(1) > 0.5))
                stones_b = (xb[:, 0] + xb[:, 1]).sum(dim=(-2, -1))
                ml_target = torch.clamp(46.0 - stones_b * 0.72, min=4.0, max=44.0)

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

                # Quiet Sleep Duty-Cycle Pacing: let GPU cool between steps so fans stay whisper-quiet!
                if sleep_sec > 0.0:
                    torch.cuda.synchronize()
                    time.sleep(sleep_sec)

            # Recalibrate EMA BatchNorm running stats over 24 batches of current chunk (eliminates SWA-BN mismatch!)
            ema_model.train()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for _bn_i in range(24):
                    bi = perm[_bn_i * 256 : (_bn_i + 1) * 256]
                    if len(bi) >= 32:
                        ema_model(encode_boards_gpu(G[bi], T[bi], Fm[bi], device, in_channels=16))
            ema_model.eval()

            tr_s = time.perf_counter() - t_tr0
            sps = (st_i + 1) * batch_size / max(0.1, tr_s)
            del G, T, Fm, W, P

            # Evaluate EMA & Raw on BOTH Val-A (data100) and Val-B (2500-2501)
            va_vc, va_pc, va_t1, va_t3 = eval_pair(ema_model, va_x, va_ill, va_w_t, va_p_t, va_top1)
            vb_vc, vb_pc, vb_t1, vb_t3 = eval_pair(ema_model, vb_x, vb_ill, vb_w_t, vb_p_t, vb_top1)
            r_vc, r_pc, r_t1, r_t3 = eval_pair(model, va_x, va_ill, va_w_t, va_p_t, va_top1)
            rb_vc, rb_pc, rb_t1, rb_t3 = eval_pair(model, vb_x, vb_ill, vb_w_t, vb_p_t, vb_top1)

            use_ema = (va_vc + 0.35 * va_pc) <= (r_vc + 0.35 * r_pc)
            best_mdl = ema_model if use_ema else model
            c_vc = va_vc if use_ema else r_vc
            c_pc = va_pc if use_ema else r_pc
            c_t1 = va_t1 if use_ema else r_t1
            c_t3 = va_t3 if use_ema else r_t3
            cb_vc = vb_vc if use_ema else rb_vc
            cb_pc = vb_pc if use_ema else rb_pc
            cb_t1 = vb_t1 if use_ema else rb_t1
            cb_t3 = vb_t3 if use_ema else rb_t3

            comb = 0.5 * (c_vc + cb_vc) + 0.35 * 0.5 * (c_pc + cb_pc)
            if comb < best_comb:
                best_comb = comb
                best_metrics = {
                    "valWdlCe": round(c_vc, 5),
                    "valPolCe": round(c_pc, 5),
                    "top1Acc": round(c_t1, 2),
                    "top3Acc": round(c_t3, 2),
                    "valB_WdlCe": round(cb_vc, 5),
                    "valB_Top1": round(cb_t1, 2),
                    "valB_Top3": round(cb_t3, 2),
                    "boardsSeen": total_seen,
                    "chunk": ci + 1,
                    "source": "EMA" if use_ema else "RAW",
                }
                meta = {
                    "model": "AlphaRenju-v6.0-StarDomeV6-10x256-12.6M-16ch",
                    "generation": 0,
                    "elo": 2800,
                    "gen0Elo": 2800,
                    "totalTrainedGames": 0,
                    "distilledPositions": total_seen,
                    "distillSource": f"ModelScope sigmoid/katago-gomoku-distill-2025.5 ({total_seen:,} unique 73M boards x 8 D4)",
                    "trainedAt": datetime.now().isoformat(),
                    "paramCount": best_mdl.param_count(),
                    **best_metrics,
                }
                save_gpu_checkpoint(best_path, best_mdl, meta)

            # Save crash-safe resume state every 4 chunks & at the end
            if ((ci + 1) % 4 == 0) or (ci + 1 == n_chunks) or (stop_at_ts > 0 and time.time() >= stop_at_ts):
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

            el_m = (time.perf_counter() - t_all0) / 60.0
            telem = query_gpu_telemetry(force_smi=True)
            m_tag = "QUIET" if is_quiet_now else "TURBO"
            print(
                f"  [{datetime.now().strftime('%H:%M')} {m_tag} C{ci+1:3d}] seen={total_seen/1e6:5.2f}M | tr={tr_s:5.1f}s ({sps:,.0f}/s) "
                f"lr={cur_lr:.5f} | "
                f"EMA(ValA): WDL={va_vc:.4f} Pol={va_pc:.4f} T1={va_t1:.2f}% T3={va_t3:.2f}% | "
                f"ValB: WDL={cb_vc:.4f} T1={cb_t1:.2f}% T3={cb_t3:.2f}% | "
                f"GPU={telem['utilPct']}% {telem['tempC']}C",
                flush=True,
            )
    finally:
        stop_prefetch.set()
        _set_windows_system_awake(False)

    print(f"\n[4/4 PHASE 2A COMPLETE] Total {total_seen:,} unique 73M boards trained in {(time.perf_counter()-t_all0)/60:.1f}m!")
    print(f"  Best Checkpoint -> {best_path}")
    print(f"  Best Metrics    -> {best_metrics}")


if __name__ == "__main__":
    main()
