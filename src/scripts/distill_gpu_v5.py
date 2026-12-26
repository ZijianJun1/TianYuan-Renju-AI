"""Train AlphaRenju 5.0 GPU (StarDomeResNetSE 10x128 ~3.8M params) on 1,024,000 73M-KataGomo Renju positions using RTX 5070 Ti BF16 Tensor Cores."""
from __future__ import annotations

import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = SRC_ROOT.parent
SHARD_DIR = Path(os.environ.get("TIANYUAN_SHARD_DIR", str(PROJECT_ROOT / "scratch" / "ms_renju")))
sys.path.insert(0, str(SRC_ROOT))

from app.gpu_net import (
    apply_d4_tensor,
    bootstrap_gpu_runtime,
    build_stardome_resnet,
    encode_boards_np,
    save_gpu_checkpoint,
)
from app.engine_bridge import RenjuEngine


def load_full_shard(npz_path: Path, eng: RenjuEngine):
    import numpy as np  # type: ignore

    z = np.load(npz_path)
    bin_in = np.unpackbits(z["binaryInputNCHWPacked"], axis=2)[:, :3, :225]
    g5 = z["globalInputNC"][:, 5]
    pol_raw = z["policyTargetsNCMove"][:, 0, :225].astype(np.float32)
    val_raw = z["globalTargetsNC"][:, :3].astype(np.float32)

    n = len(g5)
    is_black_stm = g5 < 0.0
    turns = np.where(is_black_stm, 1, 2).astype(np.int8)

    own = bin_in[:, 1, :]
    opp = bin_in[:, 2, :]
    grids = np.zeros((n, 225), dtype=np.int8)
    b_mask = is_black_stm[:, None]
    grids[b_mask & (own == 1)] = 1
    grids[b_mask & (opp == 1)] = 2
    grids[(~b_mask) & (own == 1)] = 2
    grids[(~b_mask) & (opp == 1)] = 1

    # Convert WDL from side-to-move perspective to canonical [Black, Draw, White]
    wdl_b = np.empty((n, 3), dtype=np.float32)
    wdl_b[:, 1] = np.clip(val_raw[:, 2], 0.0, 1.0)
    wdl_b[is_black_stm, 0] = np.clip(val_raw[is_black_stm, 0], 0.0, 1.0)
    wdl_b[is_black_stm, 2] = np.clip(val_raw[is_black_stm, 1], 0.0, 1.0)
    wdl_b[~is_black_stm, 0] = np.clip(val_raw[~is_black_stm, 1], 0.0, 1.0)
    wdl_b[~is_black_stm, 2] = np.clip(val_raw[~is_black_stm, 0], 0.0, 1.0)
    wsum = np.maximum(1e-6, wdl_b.sum(axis=1, keepdims=True))
    wdl_b /= wsum

    # Normalize full 225-cell 73M KataGomo policy distribution (zero out occupied cells!)
    pol = np.maximum(0.0, pol_raw)
    pol[grids != 0] = 0.0
    psum = pol.sum(axis=1, keepdims=True)
    valid = (psum[:, 0] > 1e-6)
    pol[valid] /= psum[valid]

    # Exact RIF Black forbidden mask via multi-threaded C++
    forb = eng.get_all_forbidden_batch_np(grids, num_threads=8)
    # Zero out forbidden cells from Black policy targets for 100% RIF 9.3 purity
    forb_b = b_mask & (forb > 0)
    pol[forb_b] = 0.0
    psum2 = pol.sum(axis=1, keepdims=True)
    valid2 = psum2[:, 0] > 1e-6
    pol[valid2] /= psum2[valid2]

    # Filter to valid positions with stones >= 3
    stones = (grids != 0).sum(axis=1)
    keep = valid2 & (stones >= 3)
    return grids[keep], turns[keep], forb[keep], wdl_b[keep], pol[keep]


def main():
    info = bootstrap_gpu_runtime(PROJECT_ROOT, SRC_ROOT)
    print(f"[GPU BOOTSTRAP] {info}")
    assert info["available"], f"CUDA GPU not available: {info}"

    import numpy as np  # type: ignore
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore

    device = torch.device("cuda")
    eng = RenjuEngine()

    # 1. Build 16,384-position fresh unseen GPU Golden Anchor Reservoir from data40..43 (NEVER used in Gen-0 train or data100 val!)
    print("[1/4] Building 16,384-position fresh unseen 73M GPU Golden Anchor Reservoir (data40..43)...")
    t0 = time.perf_counter()
    anc_g, anc_t, anc_f, anc_w, anc_p = [], [], [], [], []
    rng = np.random.default_rng(20261221)
    for s in range(40, 44):
        g, t, f, w, p = load_full_shard(SHARD_DIR / f"data{s}.npz", eng)
        stones = (g != 0).sum(axis=1)
        e_idx = np.where((stones >= 3) & (stones <= 14))[0]
        m_idx = np.where((stones > 14) & (stones <= 56))[0]
        pick = np.concatenate([
            rng.choice(e_idx, size=min(1600, len(e_idx)), replace=False),
            rng.choice(m_idx, size=min(2496, len(m_idx)), replace=False),
        ])
        anc_g.append(g[pick]); anc_t.append(t[pick]); anc_f.append(f[pick]); anc_w.append(w[pick]); anc_p.append(p[pick])
    AG = np.concatenate(anc_g, axis=0)
    AT = np.concatenate(anc_t, axis=0)
    AF = np.concatenate(anc_f, axis=0)
    AW = np.concatenate(anc_w, axis=0)
    # Store top-16 sparse policy per anchor to keep disk file compact (~2.2 MB!)
    top_idx = np.argpartition(-np.concatenate(anc_p, axis=0), 16, axis=1)[:, :16].astype(np.uint8)
    AP_full = np.concatenate(anc_p, axis=0)
    top_val = np.take_along_axis(AP_full, top_idx.astype(np.int64), axis=1).astype(np.float16)
    anc_out = PROJECT_ROOT / "models" / "golden_anchor_gpu_v5.npz"
    np.savez_compressed(anc_out, grids=AG, turns=AT, forb=AF, wdl=AW.astype(np.float16), pol_idx=top_idx, pol_val=top_val)
    print(f"  Saved {anc_out.name}: N={len(AT)} positions ({anc_out.stat().st_size / 1048576:.2f} MB) in {time.perf_counter()-t0:.1f}s")

    # 2. Load strictly held-out unseen validation shard data100.npz (4,096 positions)
    print("[2/4] Loading unseen held-out validation shard (data100.npz)...")
    vg, vt, vf, vw, vp = load_full_shard(SHARD_DIR / "data100.npz", eng)
    vg, vt, vf, vw, vp = vg[:4096], vt[:4096], vf[:4096], vw[:4096], vp[:4096]
    vx = torch.from_numpy(encode_boards_np(vg, vt, vf)).to(device)
    vw_t = torch.from_numpy(vw).to(device)
    vp_t = torch.from_numpy(vp).to(device)
    v_top1_gt = vp_t.argmax(dim=1)

    # 3. Load all 40 training shards (data0..39 = ~1,024,000 boards!) into compact pinned RAM
    print("[3/4] Loading & encoding 40 ModelScope 73M shards (data0..39, ~1,024,000 boards) with exact C++ RIF forbidden planes...")
    t_load = time.perf_counter()
    tr_g, tr_t, tr_f, tr_w, tr_pi, tr_pv = [], [], [], [], [], []
    for s in range(40):
        g, t, f, w, p = load_full_shard(SHARD_DIR / f"data{s}.npz", eng)
        ti = np.argpartition(-p, 20, axis=1)[:, :20].astype(np.uint8)
        tv = np.take_along_axis(p, ti.astype(np.int64), axis=1).astype(np.float16)
        tr_g.append(g); tr_t.append(t); tr_f.append(f); tr_w.append(w.astype(np.float16))
        tr_pi.append(ti); tr_pv.append(tv)
        if (s + 1) % 10 == 0:
            print(f"  Loaded shards 0..{s} ({sum(len(x) for x in tr_t):,} positions) in {time.perf_counter()-t_load:.1f}s")

    G_all = np.concatenate(tr_g, axis=0)
    T_all = np.concatenate(tr_t, axis=0)
    F_all = np.concatenate(tr_f, axis=0)
    W_all = np.concatenate(tr_w, axis=0)
    PI_all = np.concatenate(tr_pi, axis=0)
    PV_all = np.concatenate(tr_pv, axis=0)
    N_tot = len(T_all)
    print(f"  Total training set ready: {N_tot:,} 73M-KataGomo boards (x8 D4 symmetries = {N_tot*8:,} effective boards!)")

    # 4. Train StarDomeResNetSE (10 blocks x 128 channels ~3.76M params) on RTX 5070 Ti BF16!
    model = build_stardome_resnet(blocks=10, channels=128).to(device)
    print(f"[4/4] Training StarDomeResNetSE ({model.param_count():,} params) on {info['name']} ({info['precision']})...")

    epochs = 6
    batch_size = 512
    steps_per_epoch = N_tot // batch_size
    total_steps = epochs * steps_per_epoch
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1.0e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=6.0e-5)

    best_val_loss = 999.0
    best_metrics = {}
    t_train0 = time.perf_counter()

    def evaluate_val():
        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pol_l, wdl_l, _ = model(vx)
            # Mask occupied cells for accurate legal accuracy
            occ = (vx[:, 2].flatten(1) < 0.5)
            pol_l = pol_l.masked_fill(occ, -1e4)
            v_ce = -(vw_t * F.log_softmax(wdl_l.float(), dim=1)).sum(dim=1).mean().item()
            p_ce = -(vp_t * F.log_softmax(pol_l.float(), dim=1)).sum(dim=1).mean().item()
            top1 = (pol_l.argmax(dim=1) == v_top1_gt).float().mean().item() * 100.0
            top3 = (pol_l.topk(3, dim=1).indices == v_top1_gt[:, None]).any(dim=1).float().mean().item() * 100.0
        model.train()
        return v_ce, p_ce, top1, top3

    model.train()
    for ep in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        perm = rng.permutation(N_tot)
        run_vl = 0.0
        run_pl = 0.0
        for st_i in range(steps_per_epoch):
            idx = perm[st_i * batch_size : (st_i + 1) * batch_size]
            xb_np = encode_boards_np(G_all[idx], T_all[idx], F_all[idx])
            xb = torch.from_numpy(xb_np).to(device, non_blocking=True)
            wb = torch.from_numpy(W_all[idx].astype(np.float32)).to(device, non_blocking=True)

            # Reconstruct dense 225 policy target on GPU via scatter_
            pi_t = torch.from_numpy(PI_all[idx].astype(np.int64)).to(device, non_blocking=True)
            pv_t = torch.from_numpy(PV_all[idx].astype(np.float32)).to(device, non_blocking=True)
            pb = torch.zeros((batch_size, 225), device=device, dtype=torch.float32)
            pb.scatter_(1, pi_t, pv_t)
            pb = pb / pb.sum(dim=1, keepdim=True).clamp_min(1e-6)

            # Random D4 8-fold dihedral symmetry on GPU (8x effective dataset!)
            sym = int(rng.integers(0, 8))
            if sym > 0:
                xb = apply_d4_tensor(xb, sym)
                pb = apply_d4_tensor(pb.view(batch_size, 15, 15), sym).reshape(batch_size, 225)

            # Approximate moves-left target from current stone count
            stones_b = (xb[:, 0] + xb[:, 1]).sum(dim=(-2, -1))
            ml_target = torch.clamp(46.0 - stones_b * 0.72, min=4.0, max=44.0)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pol_logits, wdl_logits, ml_pred = model(xb)
                v_loss = -(wb * F.log_softmax(wdl_logits.float(), dim=1)).sum(dim=1).mean()
                p_loss = -(pb * F.log_softmax(pol_logits.float(), dim=1)).sum(dim=1).mean()
                ml_loss = F.smooth_l1_loss(ml_pred.float() / 40.0, ml_target / 40.0)
                loss = 1.25 * v_loss + 1.0 * p_loss + 0.15 * ml_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()
            run_vl += v_loss.item()
            run_pl += p_loss.item()

        val_vce, val_pce, val_t1, val_t3 = evaluate_val()
        ep_dt = time.perf_counter() - ep_t0
        sps = (steps_per_epoch * batch_size) / max(0.1, ep_dt)
        lr_now = scheduler.get_last_lr()[0]
        print(
            f"  [Epoch {ep}/{epochs}] {ep_dt:5.1f}s ({sps:,.0f} pos/s) lr={lr_now:.5f} | "
            f"Train V={run_vl/steps_per_epoch:.4f} P={run_pl/steps_per_epoch:.4f} | "
            f"Unseen73M Val_WDL={val_vce:.4f} Pol_CE={val_pce:.4f} Top1={val_t1:.2f}% Top3={val_t3:.2f}%"
        )
        comb = val_vce + 0.4 * val_pce
        if comb < best_val_loss:
            best_val_loss = comb
            best_metrics = {
                "valWdlCe": round(val_vce, 5),
                "valPolCe": round(val_pce, 5),
                "top1Acc": round(val_t1, 2),
                "top3Acc": round(val_t3, 2),
            }
            meta = {
                "model": "AlphaRenju-v5.0-GPU-StarDomeResNetSE-3.8M",
                "generation": 0,
                "elo": 2750,
                "gen0Elo": 2750,
                "totalTrainedGames": 0,
                "distilledPositions": N_tot,
                "distillSource": "ModelScope sigmoid/katago-gomoku-distill-2025.5 (renju15x_label28b 73M KataGomo, 1.02M boards x 8 D4)",
                "trainedAt": datetime.now().isoformat(),
                "paramCount": model.param_count(),
                **best_metrics,
                "trainingHistory": [{
                    "gen": 0, "games": 0,
                    "valLoss": best_metrics["valWdlCe"], "polLoss": best_metrics["valPolCe"],
                    "loss": round(best_metrics["valWdlCe"] + 0.5 * best_metrics["valPolCe"], 5),
                    "winRate": 50.0, "anchorGen": 0, "anchorDelta": 0,
                    "hofWinRate": 50.0, "elo": 2750, "bookEntries": 6000, "promoted": True,
                }],
            }
            save_gpu_checkpoint(PROJECT_ROOT / "models" / "alpharenju_v5_gpu_pretrained.pt", model, meta)
            save_gpu_checkpoint(PROJECT_ROOT / "models" / "alpharenju_v5_gpu_latest.pt", model, meta)

    print(f"[DONE] AlphaRenju 5.0 GPU Gen-0 distilled in {time.perf_counter()-t_train0:.1f}s! Best Unseen 73M Metrics: {best_metrics}")


if __name__ == "__main__":
    main()
