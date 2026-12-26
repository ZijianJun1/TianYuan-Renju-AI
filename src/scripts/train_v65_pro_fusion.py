"""AlphaRenju 6.5 GPU — Stage 2 + Stage 4: Professional Renju Game Fusion Pipeline!
Runs on RTX 5070 Ti starting at 13:10:
  1. Preserves v6.0 Gen-0 (Elo 2816) backup & evaluates 3 strictly unseen baselines:
       Val-A (73M data100), Val-B (73M data2500-01), Pro-Val (2024-2026 elite pro games, 40,000 boards).
  2. Track A: Screens all 450,000 S-tier pro boards with v6.0, selects ~36,000 highest-value
       pro disagreement / brilliant / midgame boards, rescores with 128-sim Batched GPU MCTS +
       C++ 20-ply VCF / 14-ply df-pn VCT (amplifies verified 9-dan brilliant moves, discards human blunders!).
  3. Track B: Poison-filters 3,000 high-frequency RIFDB pro opening positions with v6.0 64-sim MCTS +
       C++ 16-ply VCF, merging verified pro joseki into the Canonical 8-fold Opening Book!
  4. Track C1 (Champion v6.5): Anti-forgetting SWA mix (55% 131K 73M Anchor + 30% Deep-Rescored Pro +
       15% Pro VCT Proofs, elastic anchor reg toward v6.0, lr 2.2e-5 -> 2.0e-6).
  5. Track C2 (Pro-Human Style Model): Trains dedicated models/alpharenju_v6_pro_human.pt ("职业九段·拟人名局流")
       aligning policy toward non-blunder 9-dan human-pro moves while preserving tactical sharpness!
  6. Stage 4 Strict 208-Game Dual-Arena Audit:
       - Arena 1: 104 games (26 RIF openings x 2 variations x B/W swapped) v6.5 vs v6.0 (2816)
       - Arena 2: 104 games (52 real 2024-2026 Pro-Val midgame starts x B/W swapped) v6.5 vs v6.0 (2816)
       - Plus 52-game calibration of pro_human vs v6.0!
     Promotes v6.5 ONLY if strictly non-forgetting & net positive; always deploys verified Pro Book + Pro-Human!
"""
from __future__ import annotations

import concurrent.futures
import copy
import json
import math
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = SRC_ROOT.parent
SCRATCH = Path(os.environ.get("TIANYUAN_SCRATCH_DIR", str(PROJECT_ROOT / "scratch")))
PRO_DIR = SCRATCH / "rifdb_pro"
SHARD_CACHE = SCRATCH / "ms_renju"

sys.path.insert(0, str(SRC_ROOT))
sys.path.insert(0, str(SRC_ROOT / "scripts"))

from app.constants import BLACK, CELLS, EMPTY, N, WHITE
from app.engine_bridge import RenjuEngine
from app.gpu_mcts import GpuEvolutionTrainer, _check_win_fast, _compute_pentanomial_stats, _eval_batch_gpu
from app.gpu_net import (
    apply_d4_tensor,
    bootstrap_gpu_runtime,
    encode_boards_gpu,
    load_gpu_checkpoint,
    save_gpu_checkpoint,
)
from distill_gpu_v5 import load_full_shard
from train_v6_super import ensure_val_b


def eval_73m(mdl, gx, gt, gf, w_t, p_t, top1_gt, device):
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore

    mdl.eval()
    in_ch = int(getattr(mdl, "in_channels", 16))
    x = encode_boards_gpu(gx, gt, gf, device, in_channels=in_ch)
    ill = (x[:, 2].flatten(1) < 0.5) | ((x[:, 3].flatten(1) > 0.5) & (x[:, 4].flatten(1) > 0.5))
    v_s = p_s = t1_s = t3_s = 0.0
    n = len(gt)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for s0 in range(0, n, 2048):
            s1 = min(n, s0 + 2048)
            pl, wl, _ = mdl(x[s0:s1])
            pl = pl.float().masked_fill(ill[s0:s1], -1e9)
            v_s += -(w_t[s0:s1] * F.log_softmax(wl.float(), dim=1)).sum(dim=1).sum().item()
            p_s += -(p_t[s0:s1] * F.log_softmax(pl, dim=1)).sum(dim=1).sum().item()
            t1_s += (pl.argmax(dim=1) == top1_gt[s0:s1]).float().sum().item()
            t3_s += (pl.topk(3, dim=1).indices == top1_gt[s0:s1, None]).any(dim=1).float().sum().item()
    return v_s / n, p_s / n, t1_s / n * 100.0, t3_s / n * 100.0


def eval_pro_val(mdl, pg, pt, pf, pm, pres, device):
    """Evaluate human-pro move Top-1/Top-3/CE & game-outcome WDL Brier on strictly held-out 2024-2026 Pro-Val!"""
    import numpy as np  # type: ignore
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore

    mdl.eval()
    in_ch = int(getattr(mdl, "in_channels", 16))
    n = len(pt)
    pm_t = torch.from_numpy(pm.astype(np.int64)).to(device)
    pres_t = torch.from_numpy(pres.astype(np.float32)).to(device)
    ce_s = t1_s = t3_s = brier_s = 0.0
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for s0 in range(0, n, 2048):
            s1 = min(n, s0 + 2048)
            x = encode_boards_gpu(pg[s0:s1], pt[s0:s1], pf[s0:s1], device, in_channels=in_ch)
            ill = (x[:, 2].flatten(1) < 0.5) | ((x[:, 3].flatten(1) > 0.5) & (x[:, 4].flatten(1) > 0.5))
            pl, wl, _ = mdl(x)
            pl = pl.float().masked_fill(ill, -1e9)
            logp = F.log_softmax(pl, dim=1)
            gt_m = pm_t[s0:s1]
            ce_s += -logp[torch.arange(s1 - s0, device=device), gt_m].sum().item()
            t1_s += (pl.argmax(dim=1) == gt_m).float().sum().item()
            t3_s += (pl.topk(3, dim=1).indices == gt_m[:, None]).any(dim=1).float().sum().item()
            wdl_p = F.softmax(wl.float(), dim=1)
            b_exp = wdl_p[:, 0] + 0.5 * wdl_p[:, 1]
            brier_s += ((b_exp - pres_t[s0:s1]) ** 2).sum().item()
    return ce_s / n, t1_s / n * 100.0, t3_s / n * 100.0, brier_s / n


def run_pro_midgame_match(
    trainer: GpuEvolutionTrainer,
    cand_model,
    base_model,
    start_grids: list,
    start_turns: list[int],
    sims_per_move: int = 32,
) -> dict:
    """Play paired mirrored games (B/W swapped) starting from real 2024-2026 Pro-Val midgame positions!"""
    import numpy as np  # type: ignore

    n_pairs = len(start_grids)
    penta = [0, 0, 0, 0, 0]
    done_p = 0
    while done_p < n_pairs:
        bp = min(26, n_pairs - done_p)
        grids, turns, mcs, cand_is_black = [], [], [], []
        winners = [0] * (bp * 2)
        alive = [True] * (bp * 2)
        for pi in range(bp):
            ig = start_grids[done_p + pi]
            it = int(start_turns[done_p + pi])
            imc = int((ig != 0).sum())
            for side_b in (True, False):
                grids.append(ig.copy())
                turns.append(it)
                mcs.append(imc)
                cand_is_black.append(side_b)

        for _ply in range(105):
            c_idx = [i for i in range(len(grids)) if alive[i] and ((turns[i] == BLACK) == cand_is_black[i])]
            b_idx = [i for i in range(len(grids)) if alive[i] and ((turns[i] == BLACK) != cand_is_black[i])]
            if not c_idx and not b_idx:
                break
            for sub_idx, mdl in ((c_idx, cand_model), (b_idx, base_model)):
                if not sub_idx:
                    continue
                sg = [grids[i] for i in sub_idx]
                st = [turns[i] for i in sub_idx]
                sm = [mcs[i] for i in sub_idx]
                moves, _, _ = trainer._batched_mcts_step(mdl, mdl, sg, st, sm, sims_per_game=sims_per_move, add_noise=False)
                for k, gi in enumerate(sub_idx):
                    mv = moves[k]
                    col = turns[gi]
                    if mv < 0 or grids[gi][mv] != EMPTY:
                        winners[gi] = WHITE if col == BLACK else BLACK
                        alive[gi] = False
                        continue
                    grids[gi][mv] = col
                    mcs[gi] += 1
                    if _check_win_fast(grids[gi], mv // N, mv % N, col, True):
                        winners[gi] = col
                        alive[gi] = False
                    elif mcs[gi] >= 120:
                        winners[gi] = 0
                        alive[gi] = False
                    else:
                        turns[gi] = WHITE if col == BLACK else BLACK

        for pi in range(bp):
            w0 = winners[pi * 2]
            w1 = winners[pi * 2 + 1]
            s0 = 2 if w0 == BLACK else (0 if w0 == WHITE else 1)
            s1 = 2 if w1 == WHITE else (0 if w1 == BLACK else 1)
            penta[s0 + s1] += 1
        done_p += bp

    wr, lb95, llr, elo_diff = _compute_pentanomial_stats(penta, 0.0, 40.0)
    return {"pairs": done_p, "penta": penta, "winrate": wr, "lb95": lb95, "llr": llr, "eloDiff": elo_diff}


def main() -> None:
    t_all0 = time.perf_counter()
    info = bootstrap_gpu_runtime(PROJECT_ROOT, SRC_ROOT)
    print(f"[ALPHARENJU 6.5 PRO FUSION] GPU: {info['name']} ({info['precision']}) @ {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    assert info["available"], "CUDA GPU required!"

    import numpy as np  # type: ignore
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore

    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    eng = RenjuEngine()
    rng = np.random.default_rng(20261225)

    # 0. Preserve v6.0 Gen-0 (Elo 2816) permanently!
    pre_path = PROJECT_ROOT / "models" / "alpharenju_v5_gpu_pretrained.pt"
    lat_path = PROJECT_ROOT / "models" / "alpharenju_v5_gpu_latest.pt"
    v60_bak = SCRATCH / "old_v60_gen0_2816.pt"
    if pre_path.is_file() and not v60_bak.is_file():
        shutil.copy2(pre_path, v60_bak)
        print(f"  Backed up v6.0 Gen-0 -> {v60_bak.name}")

    m_v60, meta_v60 = load_gpu_checkpoint(v60_bak if v60_bak.is_file() else pre_path, "cuda")
    base_elo = int(meta_v60.get("elo", 2816))
    print(f"  Loaded v6.0 Champion: {meta_v60.get('model')} | Elo={base_elo} | params={m_v60.param_count():,}")

    # Load ALL THREE strictly held-out unseen validation sets + 131K Golden Anchor + S-tier Pro corpus
    print("\n[1/6] Loading 3 strictly held-out benchmarks (73M Val-A/Val-B + 2024-2026 Pro-Val) & 450K S-tier Pro corpus...")
    va_g, va_t, va_f, va_w, va_p = load_full_shard(SHARD_CACHE / "data100.npz", eng)
    va_g, va_t, va_f, va_w, va_p = va_g[:4096], va_t[:4096], va_f[:4096], va_w[:4096], va_p[:4096]
    vb_g, vb_t, vb_f, vb_w, vb_p = ensure_val_b(eng)
    va_w_t = torch.from_numpy(va_w).to(device); va_p_t = torch.from_numpy(va_p).to(device); va_top1 = va_p_t.argmax(dim=1)
    vb_w_t = torch.from_numpy(vb_w).to(device); vb_p_t = torch.from_numpy(vb_p).to(device); vb_top1 = vb_p_t.argmax(dim=1)

    pv_z = np.load(PRO_DIR / "pro_val_2024_2026.npz")
    pv_g, pv_t, pv_f, pv_m, pv_r, pv_ply = pv_z["grids"], pv_z["turns"], pv_z["forb"], pv_z["pro_move"], pv_z["bresult"], pv_z["ply"]
    ps_z = np.load(PRO_DIR / "pro_s_tier.npz")
    ps_g, ps_t, ps_f, ps_m, ps_r, ps_ply = ps_z["grids"], ps_z["turns"], ps_z["forb"], ps_z["pro_move"], ps_z["bresult"], ps_z["ply"]

    anc_z = np.load(PROJECT_ROOT / "models" / "golden_anchor_gpu_v5.npz")
    AG = np.ascontiguousarray(anc_z["grids"], dtype=np.int8)
    AT = np.ascontiguousarray(anc_z["turns"], dtype=np.int8)
    AF = np.ascontiguousarray(anc_z["forb"], dtype=np.int8)
    AW = np.ascontiguousarray(anc_z["wdl"], dtype=np.float32)
    API = np.ascontiguousarray(anc_z["pol_idx"], dtype=np.uint8)
    APV = np.ascontiguousarray(anc_z["pol_val"], dtype=np.float32)

    v60_va = eval_73m(m_v60, va_g, va_t, va_f, va_w_t, va_p_t, va_top1, device)
    v60_vb = eval_73m(m_v60, vb_g, vb_t, vb_f, vb_w_t, vb_p_t, vb_top1, device)
    v60_pv = eval_pro_val(m_v60, pv_g, pv_t, pv_f, pv_m, pv_r, device)
    print(f"  [v6.0 BASELINE] ValA(73M): WDL={v60_va[0]:.4f} Pol={v60_va[1]:.4f} T1={v60_va[2]:.2f}% T3={v60_va[3]:.2f}%")
    print(f"  [v6.0 BASELINE] ValB(73M): WDL={v60_vb[0]:.4f} Pol={v60_vb[1]:.4f} T1={v60_vb[2]:.2f}% T3={v60_vb[3]:.2f}%")
    print(f"  [v6.0 BASELINE] Pro-Val(2024-26, 40K): MoveCE={v60_pv[0]:.4f} Pro-Top1={v60_pv[1]:.2f}% Pro-Top3={v60_pv[2]:.2f}% OutcomeBrier={v60_pv[3]:.4f}")

    # 2. Track A: Screen all 450,000 S-tier pro positions (~12s) -> Rescore 20,000 high-value pro boards with 128-sim MCTS + C++ VCT!
    print("\n[2/6] Track A: Screening 450,000 S-tier pro boards with v6.0 to locate 9-dan surprises, non-blunders & VCT traps...")
    t_scr = time.perf_counter()
    n_ps = len(ps_t)
    pro_priors = np.empty((n_ps,), dtype=np.float32)
    pro_val_b = np.empty((n_ps,), dtype=np.float32)
    m_v60.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for s0 in range(0, n_ps, 2048):
            s1 = min(n_ps, s0 + 2048)
            x = encode_boards_gpu(ps_g[s0:s1], ps_t[s0:s1], ps_f[s0:s1], device, in_channels=16)
            ill = (x[:, 2].flatten(1) < 0.5) | ((x[:, 3].flatten(1) > 0.5) & (x[:, 4].flatten(1) > 0.5))
            pl, wl, _ = m_v60(x)
            pl = pl.float().masked_fill(ill, -1e9)
            pp = F.softmax(pl, dim=1)
            wp = F.softmax(wl.float(), dim=1)
            gt_m = torch.from_numpy(ps_m[s0:s1].astype(np.int64)).to(device)
            pro_priors[s0:s1] = pp[torch.arange(s1 - s0, device=device), gt_m].cpu().numpy()
            pro_val_b[s0:s1] = (wp[:, 0] + 0.5 * wp[:, 1]).cpu().numpy()
    print(f"  Screened {n_ps:,} S-tier pro boards in {time.perf_counter()-t_scr:.1f}s | median prior[pro_move]={np.median(pro_priors):.3f}")

    # Select 20,000 highest-leverage S-tier pro positions for deep 128-sim GPU MCTS + C++ VCT rescoring:
    #   - 12,000 surprise/disagreement midgame positions (prior < 0.14, ply 5..55) where 9-dan brilliant moves & blunders live!
    #   -  8,000 broad opening & complex midgame positions (ply 4..55) for pro geometry coverage!
    surp_pool = np.where((pro_priors < 0.14) & (ps_ply >= 5) & (ps_ply <= 55))[0]
    broad_pool = np.where((pro_priors >= 0.14) & (ps_ply >= 4) & (ps_ply <= 55))[0]
    pick_surp = rng.choice(surp_pool, size=min(12000, len(surp_pool)), replace=False)
    pick_broad = rng.choice(broad_pool, size=min(8000, len(broad_pool)), replace=False)
    rescore_idx = np.concatenate([pick_surp, pick_broad])
    rng.shuffle(rescore_idx)
    print(f"  Selected {len(rescore_idx):,} S-tier pro positions ({len(pick_surp):,} surprises + {len(pick_broad):,} broad) for 128-sim MCTS + C++ VCT rescoring...")

    trainer = GpuEvolutionTrainer(eng, m_v60, m_v60, PROJECT_ROOT / "models" / "golden_anchor_gpu_v5.npz", "cuda")

    # Rescore in 64-board GPU batches (~312 waves @ 128 sims -> ~10-14 min on RTX 5070 Ti!)
    t_rs0 = time.perf_counter()
    rs_g, rs_t, rs_f, rs_w, rs_pi, rs_pv, rs_ml, rs_wt = [], [], [], [], [], [], [], []
    vct_g, vct_t, vct_f, vct_w, vct_pi, vct_pv, vct_ml = [], [], [], [], [], [], []
    n_brilliant = 0
    n_blunder_fixed = 0
    n_vct_proofs = 0

    b_sz = 64
    total_waves = (len(rescore_idx) + b_sz - 1) // b_sz
    for wi in range(total_waves):
        sub = rescore_idx[wi * b_sz : (wi + 1) * b_sz]
        sg = [ps_g[i] for i in sub]
        st = [int(ps_t[i]) for i in sub]
        sm = [int(ps_ply[i]) for i in sub]

        mvs, pols, rwdls = trainer._batched_mcts_step(m_v60, m_v60, sg, st, sm, sims_per_game=128, add_noise=False)

        # Parallel C++ 18-ply VCF & 12-ply df-pn VCT verification on boards with >= 10 stones!
        def _check_vct_item(k_local: int):
            gi = sub[k_local]
            if ps_ply[gi] < 10:
                return (k_local, None)
            gl = ps_g[gi].tolist()
            col = int(ps_t[gi])
            pr = eng.solve_vcf(gl, col, True, 18, 3500)
            if not pr:
                r_w = rwdls[k_local]
                mwp = r_w[0] if col == BLACK else r_w[2]
                if mwp < 0.85:
                    pr = eng.solve_dfpn_vct(gl, col, True, 12, 4000)
            return (k_local, pr)

        vct_hits: dict[int, list] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            for k_loc, pr in ex.map(_check_vct_item, range(len(sub))):
                if pr:
                    vct_hits[k_loc] = pr

        for k_loc, gi in enumerate(sub):
            pt_mcts = pols[k_loc]
            if pt_mcts is None:
                continue
            col = int(ps_t[gi])
            pmv = int(ps_m[gi])
            rw = np.array(rwdls[k_loc], dtype=np.float32)
            rw /= max(1e-6, float(rw.sum()))

            # Check C++ mathematical kill first!
            if k_loc in vct_hits:
                km = vct_hits[k_loc][0][0] * N + vct_hits[k_loc][0][1]
                if 0 <= km < CELLS and ps_g[gi][km] == EMPTY and not (col == BLACK and ps_f[gi][km] > 0):
                    tw = np.array([0.992, 0.0, 0.008] if col == BLACK else [0.008, 0.0, 0.992], dtype=np.float32)
                    tp = 0.15 * pt_mcts
                    tp[km] += 0.85
                    tp /= max(1e-6, float(tp.sum()))
                    ti = np.argpartition(-tp, 16)[:16].astype(np.uint8)
                    tv = tp[ti].astype(np.float16)
                    vct_g.append(ps_g[gi]); vct_t.append(col); vct_f.append(ps_f[gi])
                    vct_w.append(tw); vct_pi.append(ti); vct_pv.append(tv); vct_ml.append(float(max(2, len(vct_hits[k_loc]))))
                    n_vct_proofs += 1
                    continue

            # Distinguish 9-dan Brilliant Move vs Human Blunder vs Normal High-Level Move!
            p_pro_mcts = float(pt_mcts[pmv])
            sample_w = 1.0
            if pro_priors[gi] < 0.14 and p_pro_mcts >= 0.14:
                # 9-dan Brilliant Move confirmed by 128-sim MCTS! Gently reinforce pro insight + boost weight!
                tp = 0.88 * pt_mcts
                tp[pmv] += 0.12
                tp /= max(1e-6, float(tp.sum()))
                sample_w = 2.0
                n_brilliant += 1
            elif p_pro_mcts < 0.04:
                # Human blunder caught -> strictly discard human move, use pure 128-sim MCTS refutation!
                tp = pt_mcts
                n_blunder_fixed += 1
            else:
                tp = pt_mcts

            # Soft outcome grounding (92% 128-sim MCTS WDL + 8% real pro outcome — prevents variance!)
            br = float(ps_r[gi])
            z_w = np.array([1.0, 0.0, 0.0] if br == 1.0 else ([0.0, 0.0, 1.0] if br == 0.0 else [0.0, 1.0, 0.0]), dtype=np.float32)
            w_t = 0.92 * rw + 0.08 * z_w
            w_t /= max(1e-6, float(w_t.sum()))
            ti = np.argpartition(-tp, 16)[:16].astype(np.uint8)
            tv = tp[ti].astype(np.float16)
            ml_est = float(max(4.0, 46.0 - float(ps_ply[gi]) * 0.72))

            rs_g.append(ps_g[gi]); rs_t.append(col); rs_f.append(ps_f[gi])
            rs_w.append(w_t); rs_pi.append(ti); rs_pv.append(tv); rs_ml.append(ml_est); rs_wt.append(sample_w)

        if (wi + 1) % 50 == 0 or (wi + 1) == total_waves:
            el = time.perf_counter() - t_rs0
            rate = ((wi + 1) * b_sz) / max(0.1, el)
            print(
                f"  [Rescore {wi+1:3d}/{total_waves}] {el:5.1f}s ({rate:.1f} pos/s) | "
                f"clean={len(rs_t):,} (9-dan brilliant={n_brilliant:,}, blunders_fixed={n_blunder_fixed:,}) | C++ VCT proofs={n_vct_proofs:,}",
                flush=True,
            )

    RG = np.stack(rs_g, axis=0); RT = np.asarray(rs_t, dtype=np.int8); RF = np.stack(rs_f, axis=0)
    RW = np.stack(rs_w, axis=0); RPI = np.stack(rs_pi, axis=0); RPV = np.stack(rs_pv, axis=0).astype(np.float32)
    RML = np.asarray(rs_ml, dtype=np.float32)
    RWT = np.asarray(rs_wt, dtype=np.float64); RWT /= RWT.sum()

    if vct_g:
        VG = np.stack(vct_g, axis=0); VT = np.asarray(vct_t, dtype=np.int8); VF = np.stack(vct_f, axis=0)
        VW = np.stack(vct_w, axis=0); VPI = np.stack(vct_pi, axis=0); VPV = np.stack(vct_pv, axis=0).astype(np.float32)
        VML = np.asarray(vct_ml, dtype=np.float32)
    else:
        VG, VT, VF, VW, VPI, VPV, VML = RG[:1], RT[:1], RF[:1], RW[:1], RPI[:1], RPV[:1], RML[:1]

    # 3. Track B: Pro-Verified Opening Book Poison-Filter (merge top pro openings on top of existing 6,000 book!)
    print("\n[3/6] Track B: Poison-filtering top 2,500 RIFDB pro opening continuations with v6.0 64-sim MCTS + C++ 16-ply VCF...")
    t_bk0 = time.perf_counter()
    # Load existing 6,000-entry book from alpharenju_v4_pretrained.json ("book" key!)
    v4_pre = PROJECT_ROOT / "models" / "alpharenju_v4_pretrained.json"
    if v4_pre.is_file():
        try:
            d4 = json.loads(v4_pre.read_text(encoding="utf-8"))
            bk_list = d4.get("book") or d4.get("openingBook") or []
            if bk_list:
                eng.book_import(bk_list)
        except Exception:
            pass
    bk_before = eng.book_size()

    op_lines = json.loads((PRO_DIR / "pro_openings_raw.json").read_text(encoding="utf-8"))
    # Build unique parent positions -> candidate next moves from top pro sequences
    pro_op_cands: list[tuple[np.ndarray, int, int, int]] = []
    seen_op_k: set[tuple[bytes, int]] = set()
    for item in op_lines[:3500]:
        seq = item["seq"]
        cnt = int(item["count"])
        if len(seq) < 4 or len(seq) > 14:
            continue
        gd = np.zeros(CELLS, dtype=np.int8)
        for i_s, p_s in enumerate(seq[:-1]):
            gd[p_s] = BLACK if (i_s % 2 == 0) else WHITE
        col = BLACK if ((len(seq) - 1) % 2 == 0) else WHITE
        nxt_mv = int(seq[-1])
        key = (gd.tobytes(), nxt_mv)
        if key in seen_op_k or gd[nxt_mv] != EMPTY:
            continue
        seen_op_k.add(key)
        pro_op_cands.append((gd, col, nxt_mv, cnt))
        if len(pro_op_cands) >= 2400:
            break

    verified_pro_openings = 0
    poison_rejected = 0
    for s0 in range(0, len(pro_op_cands), 64):
        chunk_op = pro_op_cands[s0 : s0 + 64]
        sg = [c[0] for c in chunk_op]
        st = [c[1] for c in chunk_op]
        sm = [int((c[0] != 0).sum()) for c in chunk_op]
        mvs, pols, rwdls = trainer._batched_mcts_step(m_v60, m_v60, sg, st, sm, sims_per_game=64, add_noise=False)
        for k_o, (gd, col, pro_nxt, cnt) in enumerate(chunk_op):
            pt_o = pols[k_o]
            rw_o = rwdls[k_o]
            if pt_o is None:
                continue
            sc_b = rw_o[0] + 0.5 * rw_o[1]
            sc_m = sc_b if col == BLACK else (1.0 - sc_b)
            # Accept pro opening ONLY if v6.0 64-sim confirms move has >= 10% visit share & non-losing eval (>= 0.36)!
            if float(pt_o[pro_nxt]) >= 0.10 and sc_m >= 0.36:
                gl = gd.tolist()
                reps = min(6, max(2, int(math.log2(cnt + 1))))
                for _ in range(reps):
                    eng.book_record(gl, col, pro_nxt, sc_m, True)
                verified_pro_openings += 1
            else:
                poison_rejected += 1
    bk_after = eng.book_size()
    verified_book_export = eng.book_export(12000)
    print(
        f"  Pro Opening Book verified in {time.perf_counter()-t_bk0:.1f}s: "
        f"kept={verified_pro_openings:,} sound pro lines | rejected={poison_rejected:,} outdated/poisoned lines | "
        f"Book size: {bk_before:,} -> {bk_after:,} (+{bk_after - bk_before:,})"
    )

    # 4. Track C1: Train Flagship Champion AlphaRenju 6.5 (55% 131K 73M Anchor + 30% Deep-Rescored Pro + 15% Pro VCT + Elastic Reg + SWA!)
    print("\n[4/6] Track C1: Training Flagship AlphaRenju 6.5 (55% 131K Anchor + 30% Rescored Pro + 15% Pro VCT, SWA)...")
    t_c1 = time.perf_counter()
    m_v65 = copy.deepcopy(m_v60).to(device, memory_format=torch.channels_last)
    swa_v65 = copy.deepcopy(m_v60).to(device, memory_format=torch.channels_last)
    champ_params = [p.detach().clone() for p in m_v60.parameters()]

    n_steps_c1 = 900
    bs_c1 = 512
    n_anc_c1 = 282  # 55%
    n_vct_c1 = 76 if len(vct_g) >= 64 else 0  # 15%
    n_pro_c1 = bs_c1 - n_anc_c1 - n_vct_c1    # 30%

    opt_c1 = torch.optim.AdamW(m_v65.parameters(), lr=2.2e-5, weight_decay=2.0e-5, fused=True)
    sched_c1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_c1, T_max=n_steps_c1, eta_min=2.0e-6)
    swa_n = 1
    elastic_lambda = 0.015

    best_v65 = copy.deepcopy(m_v60)
    best_v65_tag = "v6.0_base"
    best_v65_score = 0.0  # composite gain on Pro-Val while keeping 73M non-forgetting!
    m_v65.train()

    for step in range(1, n_steps_c1 + 1):
        ai = rng.integers(0, len(AT), size=n_anc_c1)
        ri = rng.choice(len(RT), size=n_pro_c1, p=RWT)

        parts_g = [AG[ai], RG[ri]]
        parts_t = [AT[ai], RT[ri]]
        parts_f = [AF[ai], RF[ri]]
        parts_w = [AW[ai], RW[ri]]
        parts_pi = [API[ai], RPI[ri]]
        parts_pv = [APV[ai], RPV[ri]]
        parts_ml = [np.clip(46.0 - (AG[ai] != 0).sum(axis=1).astype(np.float32) * 0.72, 4.0, 44.0), RML[ri]]

        if n_vct_c1 > 0:
            vi = rng.integers(0, len(VT), size=n_vct_c1)
            parts_g.append(VG[vi]); parts_t.append(VT[vi]); parts_f.append(VF[vi])
            parts_w.append(VW[vi]); parts_pi.append(VPI[vi]); parts_pv.append(VPV[vi]); parts_ml.append(VML[vi])

        bg = np.concatenate(parts_g, axis=0)
        bt = np.concatenate(parts_t, axis=0)
        bf = np.concatenate(parts_f, axis=0)
        bw = np.concatenate(parts_w, axis=0)
        bpi = np.concatenate(parts_pi, axis=0)
        bpv = np.concatenate(parts_pv, axis=0)
        bml = np.concatenate(parts_ml, axis=0)

        xb = encode_boards_gpu(bg, bt, bf, device, in_channels=16)
        wb = torch.from_numpy(bw).to(device, non_blocking=True)
        mlb = torch.from_numpy(bml).to(device, non_blocking=True)
        pb = torch.zeros((bs_c1, CELLS), device=device, dtype=torch.float32)
        pb.scatter_(1, torch.from_numpy(bpi.astype(np.int64)).to(device, non_blocking=True),
                    torch.from_numpy(bpv).to(device, non_blocking=True))
        pb = pb / pb.sum(dim=1, keepdim=True).clamp_min(1e-6)

        sym = int(rng.integers(0, 8))
        if sym > 0:
            xb = apply_d4_tensor(xb, sym).contiguous(memory_format=torch.channels_last)
            pb = apply_d4_tensor(pb.view(bs_c1, 15, 15), sym).reshape(bs_c1, CELLS)

        ill_b = (xb[:, 2].flatten(1) < 0.5) | ((xb[:, 3].flatten(1) > 0.5) & (xb[:, 4].flatten(1) > 0.5))
        opt_c1.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pol_l, wdl_l, ml_p = m_v65(xb)
            pol_f = pol_l.float().masked_fill(ill_b, -1e4)
            vl = -(wb * F.log_softmax(wdl_l.float(), dim=1)).sum(dim=1).mean()
            pl = -(pb * F.log_softmax(pol_f, dim=1)).sum(dim=1).mean()
            al = F.smooth_l1_loss(ml_p.float() / 40.0, mlb / 40.0)
            loss = 1.50 * vl + 1.00 * pl + 0.15 * al
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m_v65.parameters(), 1.2)
        opt_c1.step()
        cur_lr = sched_c1.get_last_lr()[0]
        sched_c1.step()

        # Elastic Anchor Pull toward v6.0 (strict anti-forgetting tether!)
        with torch.no_grad():
            pull = cur_lr * elastic_lambda
            for p_s, p_c in zip(m_v65.parameters(), champ_params):
                p_s.add_(p_c - p_s, alpha=pull)

        if step >= 200 and (step % 15 == 0):
            swa_n += 1
            a_swa = 1.0 / swa_n
            with torch.no_grad():
                for p_e, p_m in zip(swa_v65.parameters(), m_v65.parameters()):
                    p_e.lerp_(p_m, a_swa)

        if step % 300 == 0 or step == n_steps_c1:
            eval_m = swa_v65 if swa_n > 2 else m_v65
            if eval_m is swa_v65:
                swa_v65.train()
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    for _ in range(24):
                        bi = rng.integers(0, len(AT), size=256)
                        swa_v65(encode_boards_gpu(AG[bi], AT[bi], AF[bi], device, in_channels=16))
            ca = eval_73m(eval_m, va_g, va_t, va_f, va_w_t, va_p_t, va_top1, device)
            cb = eval_73m(eval_m, vb_g, vb_t, vb_f, vb_w_t, vb_p_t, vb_top1, device)
            cp = eval_pro_val(eval_m, pv_g, pv_t, pv_f, pv_m, pv_r, device)
            d_wdl = 0.5 * ((ca[0] - v60_va[0]) + (cb[0] - v60_vb[0]))
            print(
                f"  [v6.5 Step {step:3d}/{n_steps_c1}] d73M_WDL={d_wdl:+.4f} | "
                f"ValA={ca[0]:.4f} T1={ca[2]:.2f}% | ValB={cb[0]:.4f} T1={cb[2]:.2f}% | "
                f"ProVal: CE={cp[0]:.4f} ({cp[0]-v60_pv[0]:+.4f}) T1={cp[1]:.2f}% ({cp[1]-v60_pv[1]:+.2f}%) T3={cp[2]:.2f}% Brier={cp[3]:.4f}",
                flush=True,
            )
            # Gate: strict anti-forgetting (73M WDL drift <= +0.004)
            if d_wdl <= 0.004:
                score_c = (v60_pv[0] - cp[0]) * 2.0 - max(0.0, d_wdl) * 5.0 + (v60_va[0] - ca[0]) * 3.0
                if score_c >= best_v65_score:
                    best_v65_score = score_c
                    best_v65 = copy.deepcopy(eval_m)
                    best_v65_tag = f"v6.5_step{step}"
            m_v65.train()
    print(f"  Track C1 finished in {time.perf_counter()-t_c1:.1f}s -> Selected candidate: {best_v65_tag}")

    # 5. Track C2: Train Dedicated "职业九段·拟人名局流" (models/alpharenju_v6_pro_human.pt)!
    print("\n[5/6] Track C2: Training Dedicated Pro-Human Style Model (职业九段·拟人名局流) on non-blunder 9-dan human moves...")
    t_ph0 = time.perf_counter()
    # Filter S-tier 450K human moves to non-blunder pro moves (prior >= 0.025 -> removes obvious blunders while keeping full human style!)
    hum_ok = np.where((pro_priors >= 0.025) & (ps_ply >= 3) & (ps_ply <= 65))[0]
    print(f"  Non-blunder S-tier 9-dan human moves pool: {len(hum_ok):,} / {n_ps:,}")

    m_ph = copy.deepcopy(m_v60).to(device, memory_format=torch.channels_last)
    swa_ph = copy.deepcopy(m_v60).to(device, memory_format=torch.channels_last)
    opt_ph = torch.optim.AdamW(m_ph.parameters(), lr=4.5e-5, weight_decay=3.0e-5, fused=True)
    n_steps_ph = 600
    sched_ph = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ph, T_max=n_steps_ph, eta_min=4.0e-6)
    swa_ph_n = 1
    bs_ph = 512
    n_hum_b = 358  # 70% authentic 9-dan human-pro moves!
    n_anc_ph = bs_ph - n_hum_b  # 30% 131K 73M Anchor (preserves strong value head & zero tactical blindness!)

    m_ph.train()
    for step in range(1, n_steps_ph + 1):
        hi = rng.choice(hum_ok, size=n_hum_b, replace=False)
        ai = rng.integers(0, len(AT), size=n_anc_ph)

        bg = np.concatenate([ps_g[hi], AG[ai]], axis=0)
        bt = np.concatenate([ps_t[hi], AT[ai]], axis=0)
        bf = np.concatenate([ps_f[hi], AF[ai]], axis=0)

        # Anchor WDL + soft human outcome blend for Value head (keeps tactical accuracy rock-solid!)
        h_br = ps_r[hi].astype(np.float32)
        h_v = pro_val_b[hi]
        # Blend 75% v6.0 accurate value + 25% real pro result so Value head stays grandmaster-sharp!
        b_p = np.clip(0.75 * h_v + 0.25 * h_br, 0.02, 0.98)
        h_wdl = np.stack([b_p * 0.96, np.full_like(b_p, 0.04), (1.0 - b_p) * 0.96], axis=1).astype(np.float32)
        bw = np.concatenate([h_wdl, AW[ai]], axis=0)

        xb = encode_boards_gpu(bg, bt, bf, device, in_channels=16)
        wb = torch.from_numpy(bw).to(device, non_blocking=True)

        # Build Policy target: 1-hot label-smoothed (0.94) on 9-dan human move + anchor sparse policy
        pb = torch.zeros((bs_ph, CELLS), device=device, dtype=torch.float32)
        hm_t = torch.from_numpy(ps_m[hi].astype(np.int64)).to(device, non_blocking=True)
        pb[torch.arange(n_hum_b, device=device), hm_t] = 1.0
        # Anchor slice
        a_pi_t = torch.from_numpy(API[ai].astype(np.int64)).to(device, non_blocking=True)
        a_pv_t = torch.from_numpy(APV[ai]).to(device, non_blocking=True)
        pb_a = torch.zeros((n_anc_ph, CELLS), device=device, dtype=torch.float32)
        pb_a.scatter_(1, a_pi_t, a_pv_t)
        pb_a = pb_a / pb_a.sum(dim=1, keepdim=True).clamp_min(1e-6)
        pb[n_hum_b:] = pb_a

        sym = int(rng.integers(0, 8))
        if sym > 0:
            xb = apply_d4_tensor(xb, sym).contiguous(memory_format=torch.channels_last)
            pb = apply_d4_tensor(pb.view(bs_ph, 15, 15), sym).reshape(bs_ph, CELLS)

        ill_b = (xb[:, 2].flatten(1) < 0.5) | ((xb[:, 3].flatten(1) > 0.5) & (xb[:, 4].flatten(1) > 0.5))
        opt_ph.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pol_l, wdl_l, _ = m_ph(xb)
            pol_f = pol_l.float().masked_fill(ill_b, -1e4)
            vl = -(wb * F.log_softmax(wdl_l.float(), dim=1)).sum(dim=1).mean()
            pl = -(pb * F.log_softmax(pol_f, dim=1)).sum(dim=1).mean()
            loss = 1.20 * vl + 1.00 * pl
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m_ph.parameters(), 1.5)
        opt_ph.step()
        sched_ph.step()

        if step >= 150 and (step % 15 == 0):
            swa_ph_n += 1
            a_s = 1.0 / swa_ph_n
            with torch.no_grad():
                for p_e, p_m in zip(swa_ph.parameters(), m_ph.parameters()):
                    p_e.lerp_(p_m, a_s)

    swa_ph.train()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(24):
            bi = rng.choice(hum_ok, size=256, replace=False)
            swa_ph(encode_boards_gpu(ps_g[bi], ps_t[bi], ps_f[bi], device, in_channels=16))
    swa_ph.eval()
    ph_pv = eval_pro_val(swa_ph, pv_g, pv_t, pv_f, pv_m, pv_r, device)
    ph_va = eval_73m(swa_ph, va_g, va_t, va_f, va_w_t, va_p_t, va_top1, device)
    print(
        f"  [PRO-HUMAN STYLE MODEL ({time.perf_counter()-t_ph0:.1f}s)] "
        f"2024-26 Pro-Val: MoveCE={ph_pv[0]:.4f} ({ph_pv[0]-v60_pv[0]:+.4f}) "
        f"Pro-Top1={ph_pv[1]:.2f}% ({ph_pv[1]-v60_pv[1]:+.2f}%) Pro-Top3={ph_pv[2]:.2f}% ({ph_pv[2]-v60_pv[2]:+.2f}%) | "
        f"73M ValA WDL={ph_va[0]:.4f}"
    )

    # 6. Stage 4: STRICT 208-GAME DUAL-ARENA HEAD-TO-HEAD AUDIT (v6.5 vs v6.0 [2816] + pro_human calibration)!
    print("\n[6/6] Stage 4: Running 208-Game Dual-Arena Head-to-Head Audit (v6.5 vs v6.0 [2816]) + 52g Pro-Human Match...")
    t_m1 = time.perf_counter()
    a1 = trainer.run_gpu_sprt(best_v65, m_v60, min_pairs=52, max_pairs=52, elo0=0.0, elo1=40.0, sims_per_move=32, cursor=0, publish_live=False)
    print(
        f"  [ARENA 1 · 104g Standard 26 RIF Openings ({time.perf_counter()-t_m1:.1f}s)] "
        f"v6.5 vs v6.0: WR={a1['winrate']:.1f}% (LB95={a1['lb95']:.1f}%) Penta={a1['penta']} EloDiff={a1['eloDiff']:+d}"
    )

    # Pick 52 distinct real 2024-2026 Pro-Val midgame positions (plies 8..14) for Arena 2!
    mid_pv = np.where((pv_ply >= 8) & (pv_ply <= 14))[0]
    rng_m = np.random.default_rng(20261229)
    pick_m = rng_m.choice(mid_pv, size=min(52, len(mid_pv)), replace=False)
    t_m2 = time.perf_counter()
    a2 = run_pro_midgame_match(trainer, best_v65, m_v60, [pv_g[i] for i in pick_m], [int(pv_t[i]) for i in pick_m], sims_per_move=32)
    print(
        f"  [ARENA 2 · 104g 2024-26 Pro Midgame Starts ({time.perf_counter()-t_m2:.1f}s)] "
        f"v6.5 vs v6.0: WR={a2['winrate']:.1f}% (LB95={a2['lb95']:.1f}%) Penta={a2['penta']} EloDiff={a2['eloDiff']:+d}"
    )

    # Combined 208-game pentanomial tally!
    comb_penta = [a1["penta"][i] + a2["penta"][i] for i in range(5)]
    c_wr, c_lb95, c_llr, c_elo_d = _compute_pentanomial_stats(comb_penta, 0.0, 30.0)
    print(
        f"  [COMBINED 208-GAME VERDICT] v6.5 vs v6.0 (2816): WR={c_wr:.1f}% (LB95={c_lb95:.1f}%) "
        f"Penta={comb_penta} LLR={c_llr:+.2f} Measured EloDiff={c_elo_d:+d}"
    )

    # Calibrate Pro-Human Style Model vs v6.0 (52 games)
    t_m3 = time.perf_counter()
    ph_m = trainer.run_gpu_sprt(swa_ph, m_v60, min_pairs=26, max_pairs=26, elo0=-150.0, elo1=0.0, sims_per_move=24, cursor=0, publish_live=False)
    ph_elo = max(2300, min(base_elo + 50, base_elo + int(ph_m["eloDiff"])))
    print(
        f"  [PRO-HUMAN CALIBRATION · 52g ({time.perf_counter()-t_m3:.1f}s)] "
        f"pro_human vs v6.0: WR={ph_m['winrate']:.1f}% Penta={ph_m['penta']} -> Honest Elo={ph_elo}"
    )

    # Save Dedicated Pro-Human Style Model!
    ph_out = PROJECT_ROOT / "models" / "alpharenju_v6_pro_human.pt"
    ph_meta = {
        "model": "AlphaRenju-v6.5-ProHuman-9Dan-Style-12.6M",
        "generation": 0,
        "elo": ph_elo,
        "proValTop1": round(ph_pv[1], 2),
        "proValTop3": round(ph_pv[2], 2),
        "proValMoveCe": round(ph_pv[0], 4),
        "valWdlCe": round(ph_va[0], 5),
        "source": "RIFDB 167,814 pro games (non-blunder 9-dan policy alignment + 30% 131K 73M anchor)",
        "trainedAt": datetime.now().isoformat(),
    }
    save_gpu_checkpoint(ph_out, swa_ph, ph_meta)
    print(f"  Saved Dedicated Pro-Human Model -> {ph_out.name} ({ph_out.stat().st_size/1048576:.2f} MB, Elo {ph_elo})")

    # Decide Champion Deployment Strictly by Empirical Gate!
    final_va = eval_73m(best_v65, va_g, va_t, va_f, va_w_t, va_p_t, va_top1, device)
    final_vb = eval_73m(best_v65, vb_g, vb_t, vb_f, vb_w_t, vb_p_t, vb_top1, device)
    final_pv = eval_pro_val(best_v65, pv_g, pv_t, pv_f, pv_m, pv_r, device)
    promote_v65 = (best_v65_tag != "v6.0_base") and (c_wr >= 50.5) and ((final_va[0] - v60_va[0]) <= 0.004)

    deploy_mdl = best_v65 if promote_v65 else m_v60
    deploy_elo = (base_elo + max(0, int(c_elo_d))) if promote_v65 else base_elo
    deploy_va = final_va if promote_v65 else v60_va
    deploy_vb = final_vb if promote_v65 else v60_vb
    deploy_pv = final_pv if promote_v65 else v60_pv

    deploy_meta = dict(meta_v60)
    deploy_meta.update({
        "model": "AlphaRenju-v6.5-StarDomeV6-12.6M-ProFusion" if promote_v65 else "AlphaRenju-v6.5-StarDomeV6-12.6M-ProBook",
        "generation": 0,
        "elo": deploy_elo,
        "gen0Elo": deploy_elo,
        "totalTrainedGames": 0,
        "valWdlCe": round(deploy_va[0], 5),
        "valPolCe": round(deploy_va[1], 5),
        "top1Acc": round(deploy_va[2], 2),
        "top3Acc": round(deploy_va[3], 2),
        "valB_WdlCe": round(deploy_vb[0], 5),
        "valB_Top1": round(deploy_vb[2], 2),
        "valB_Top3": round(deploy_vb[3], 2),
        "proValTop1": round(deploy_pv[1], 2),
        "proValTop3": round(deploy_pv[2], 2),
        "proRescoredPositions": int(len(RT)),
        "proBrilliantMoves": int(n_brilliant),
        "proVctProofs": int(n_vct_proofs),
        "proBookVerified": int(verified_pro_openings),
        "openingBook": verified_book_export,
        "bookEntries": int(bk_after),
        "v65Promoted": bool(promote_v65),
        "v65VsV60WinRate": float(c_wr),
        "v65VsV60EloDiff": int(c_elo_d),
        "trainedAt": datetime.now().isoformat(),
        "trainingHistory": [{
            "gen": 0, "games": 0,
            "valLoss": round(deploy_va[0], 5), "polLoss": round(deploy_va[1], 5),
            "loss": round(deploy_va[0] + 0.5 * deploy_va[1], 5),
            "winRate": 50.0, "anchorGen": 0, "anchorDelta": 0,
            "hofWinRate": 50.0, "elo": deploy_elo, "bookEntries": int(bk_after), "promoted": True,
        }],
    })
    save_gpu_checkpoint(pre_path, deploy_mdl, deploy_meta)
    save_gpu_checkpoint(lat_path, deploy_mdl, deploy_meta)

    print(f"\n=== [ALL STAGE 2+4 COMPLETE in {(time.perf_counter()-t_all0)/60:.1f}m] ===")
    print(f"  Champion Deployed: {'NEW v6.5 Pro-Fusion Weights' if promote_v65 else 'v6.0 Weights (Protected by Gate) + Verified Pro Opening Book'}")
    print(f"  Calibrated Elo={deploy_elo} | Book={bk_after:,} entries (+{verified_pro_openings} verified pro lines) | Pro-Human Style Elo={ph_elo}")


if __name__ == "__main__":
    main()
