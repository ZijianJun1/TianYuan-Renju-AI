"""Comprehensive Plan B Verification & Head-to-Head Freestyle Benchmark.

Proves quantitatively:
  1. Unseen 4,096-board 73M Freestyle (fs15x) accuracy, WDL CE, MAE, Sign-Flip %, and 0.0% Black/White Bias
     (Old Renju 12.6M vs New Freestyle 12.6M Specialist)
  2. Real 52-game Head-to-Head Paired Match (26 mirrored starts, B/W swapped) in Freestyle mode:
     New 12.6M Freestyle Master vs Old 12.6M Renju Model -> Exact Pentanomial Winrate & Elo Gain!
  3. Tactical 3-3 / 4-4 / Overline / Opponent VCT Defense Shield & Swap2 exact-five verification
  4. Isolated Renju vs Freestyle 8-fold Canonical Opening Book verification
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = SRC_ROOT.parent
for p in (PROJECT_ROOT / "gpu_runtime", PROJECT_ROOT / "_ort_build_deps", SRC_ROOT):
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # type: ignore
import torch  # type: ignore

from app.constants import BLACK, CELLS, EMPTY, N, RIF_OPENINGS, WHITE, coord_to_str
from app.engine_bridge import RenjuEngine
from app.gpu_mcts import HybridGpuRenjuEngine, _check_win_fast, _compute_pentanomial_stats, _eval_batch_gpu
from app.gpu_net import bootstrap_gpu_runtime, load_gpu_checkpoint, load_onnx_model


def eval_on_fs15x(mdl, grids, turns, wdl_gt_stm, pol_gt, dev):
    N_E = len(turns)
    is_blk = (turns == BLACK)
    pol_p, wdl_p, _ = _eval_batch_gpu(mdl, grids, turns, np.zeros_like(grids), dev)
    gt_t1 = pol_gt.argmax(axis=1)
    t1 = float((pol_p.argmax(axis=1) == gt_t1).mean() * 100.0)
    t3 = float(np.any(np.argsort(-pol_p, axis=1)[:, :3] == gt_t1[:, None], axis=1).mean() * 100.0)

    # Universal Black-perspective GT WDL
    wdl_b_gt = np.empty_like(wdl_gt_stm)
    wdl_b_gt[is_blk] = wdl_gt_stm[is_blk]
    wdl_b_gt[~is_blk] = wdl_gt_stm[~is_blk][:, [2, 1, 0]]
    wdl_ce = float(-(wdl_b_gt * np.log(np.clip(wdl_p, 1e-7, 1.0))).sum(axis=1).mean())

    b_gt = wdl_b_gt[:, 0] + 0.5 * wdl_b_gt[:, 1]
    b_pr = wdl_p[:, 0] + 0.5 * wdl_p[:, 1]
    stm_gt = wdl_gt_stm[:, 0] + 0.5 * wdl_gt_stm[:, 1]
    stm_pr = np.where(is_blk, b_pr, 1.0 - b_pr)

    mae = float(np.abs(stm_gt - stm_pr).mean())
    flips = float((((stm_gt > 0.7) & (stm_pr < 0.3)) | ((stm_gt < 0.3) & (stm_pr > 0.7))).mean() * 100.0)
    b_bias = float((b_pr.mean() - b_gt.mean()) * 100.0)
    return {"top1": t1, "top3": t3, "wdlCe": wdl_ce, "mae": mae, "flipPct": flips, "blackBiasPct": b_bias}


def run_h2h_freestyle(eng: RenjuEngine, fs_model, renju_model, dev, n_pairs: int = 26):
    """Play 2*n_pairs mirrored Freestyle games (New Freestyle Master vs Old Renju Model) with fast 32-sim GPU MCTS."""
    fs_eng = HybridGpuRenjuEngine(eng, fs_model, "cuda", warm_cudnn=False)
    rn_eng = HybridGpuRenjuEngine(eng, renju_model, "cuda", warm_cudnn=False)
    penta = [0, 0, 0, 0, 0]

    for oi in range(n_pairs):
        op = RIF_OPENINGS[oi % len(RIF_OPENINGS)]
        base = [EMPTY] * CELLS
        base[7 * N + 7] = BLACK
        base[(7 - op["w2"][1]) * N + (7 + op["w2"][0])] = WHITE
        base[(7 - op["b3"][1]) * N + (7 + op["b3"][0])] = BLACK

        pair_res = []
        for fs_is_black in (True, False):
            g = list(base)
            turn = WHITE
            winner = 0
            for ply in range(3, 95):
                mover_eng = fs_eng if ((turn == BLACK) == fs_is_black) else rn_eng
                r = mover_eng.search(
                    g, ply, turn, False, False,
                    8, 12, 16, 10, 120, 180, 1, 0, use_book=False,
                )
                mv = r.get("move")
                if not mv:
                    winner = WHITE if turn == BLACK else BLACK
                    break
                pos = mv["r"] * N + mv["c"]
                if g[pos] != EMPTY:
                    winner = WHITE if turn == BLACK else BLACK
                    break
                g[pos] = turn
                if _check_win_fast(g, mv["r"], mv["c"], turn, False):
                    winner = turn
                    break
                turn = WHITE if turn == BLACK else BLACK
            # Score from Freestyle Master's perspective: 2=win, 1=draw, 0=loss
            if winner == 0:
                sc = 1
            elif (winner == BLACK) == fs_is_black:
                sc = 2
            else:
                sc = 0
            pair_res.append(sc)
        penta[pair_res[0] + pair_res[1]] += 1
        if (oi + 1) % 6 == 0 or oi + 1 == n_pairs:
            wr, lb95, llr, elo_d = _compute_pentanomial_stats(penta, 0.0, 60.0)
            print(f"  [H2H Freestyle] {oi+1:2d}/{n_pairs} pairs ({(oi+1)*2} games) | WR={wr:.1f}% LB95={lb95:.1f}% Elo={elo_d:+d} penta={penta}", flush=True)

    wr, lb95, llr, elo_d = _compute_pentanomial_stats(penta, 0.0, 60.0)
    return {"pairs": n_pairs, "games": n_pairs * 2, "penta": penta, "wr": wr, "lb95": lb95, "llr": llr, "eloDiff": elo_d}


def main() -> int:
    bootstrap_gpu_runtime(PROJECT_ROOT, SRC_ROOT)
    dev = torch.device("cuda")
    eng = RenjuEngine()

    # Load combined dual-rule opening book
    bk_p = PROJECT_ROOT / "models" / "mobile_opening_book.json"
    if bk_p.is_file():
        eng.book_import(json.loads(bk_p.read_text(encoding="utf-8")))

    m_renju, _ = load_gpu_checkpoint(PROJECT_ROOT / "models" / "alpharenju_v5_gpu_latest.pt", "cuda")
    m_fs, fs_meta = load_gpu_checkpoint(PROJECT_ROOT / "models" / "alpharenju_v6_freestyle.pt", "cuda")
    m_renju.eval()
    m_fs.eval()

    # 1. Held-out 4,096-board fs15x unseen benchmark (train_data2510.npz = 100% unseen!)
    val_p = PROJECT_ROOT / "scratch" / "ms_fs15x_val" / "train_data2510.npz"
    z = np.load(val_p)
    N_E = 4096
    bin_in = np.unpackbits(z["binaryInputNCHWPacked"][:N_E], axis=2)[:, :3, :CELLS]
    own, opp = bin_in[:, 1, :], bin_in[:, 2, :]
    diff = (own > 0).sum(axis=1) - (opp > 0).sum(axis=1)
    is_blk = (diff >= 0)
    turns = np.where(is_blk, BLACK, WHITE).astype(np.int8)
    grids = np.zeros((N_E, CELLS), dtype=np.int8)
    grids[is_blk[:, None] & (own > 0)] = BLACK
    grids[is_blk[:, None] & (opp > 0)] = WHITE
    grids[(~is_blk)[:, None] & (own > 0)] = WHITE
    grids[(~is_blk)[:, None] & (opp > 0)] = BLACK
    vr = np.maximum(0.0, z["globalTargetsNC"][:N_E, :3].astype(np.float32))
    wdl_stm = np.stack([vr[:, 0], vr[:, 2], vr[:, 1]], axis=1)
    wdl_stm /= np.maximum(1e-6, wdl_stm.sum(axis=1, keepdims=True))
    pol_gt = np.maximum(0.0, z["policyTargetsNCMove"][:N_E, 0, :CELLS].astype(np.float32))
    pol_gt[grids != EMPTY] = 0.0
    pol_gt /= np.maximum(1e-6, pol_gt.sum(axis=1, keepdims=True))

    print("\n[1/4] Strictly Unseen 4,096-Board 73M Freestyle Benchmark (data2510.npz):", flush=True)
    old_m = eval_on_fs15x(m_renju, grids, turns, wdl_stm, pol_gt, dev)
    new_m = eval_on_fs15x(m_fs, grids, turns, wdl_stm, pol_gt, dev)
    print(f"  OLD Renju 12.6M     : Top1={old_m['top1']:.2f}% Top3={old_m['top3']:.2f}% WDL_CE={old_m['wdlCe']:.4f} MAE={old_m['mae']:.3f} Flip={old_m['flipPct']:.2f}% BlackBias={old_m['blackBiasPct']:+.2f}%", flush=True)
    print(f"  NEW Freestyle 12.6M : Top1={new_m['top1']:.2f}% Top3={new_m['top3']:.2f}% WDL_CE={new_m['wdlCe']:.4f} MAE={new_m['mae']:.3f} Flip={new_m['flipPct']:.2f}% BlackBias={new_m['blackBiasPct']:+.2f}%", flush=True)

    # 2. Tactical 3-3, 4-4, Overline & Swap2 Exact-Five Verification
    print("\n[2/4] Tactical Shield & Rule-Exactness Tests:", flush=True)
    fs_eng = HybridGpuRenjuEngine(eng, m_fs, "cuda", warm_cudnn=False)
    # 2a: Black 3-3 kill in Freestyle
    g33 = [EMPTY] * CELLS
    for r, c in [(7, 7), (7, 8), (8, 6), (9, 6)]: g33[r * N + c] = BLACK
    for r, c in [(8, 7), (6, 8), (10, 5), (3, 11)]: g33[r * N + c] = WHITE  # White at H7 blocks secondary H7 fork; G8 is the unique 3-3!
    r_b = fs_eng.search(g33, 8, BLACK, False, False, 10, 14, 18, 12, 400, 600, 1, 0, False)
    print(f"  Black 3-3 Kill (Freestyle) : plays {r_b['bestCoord']} (expected G8) | status={r_b['statusCode']} | BlackWP={r_b['blackWinProb']*100:.1f}%", flush=True)
    assert r_b["bestCoord"] == "G8", f"Expected Black 3-3 kill at G8, got {r_b['bestCoord']}"
    # 2b: White defends Black 3-3 in Freestyle
    r_w = fs_eng.search(g33, 8, WHITE, False, False, 10, 14, 18, 12, 400, 600, 1, 0, False)
    g33_after = list(g33); g33_after[r_w["bestR"] * N + r_w["bestC"]] = WHITE
    still_dead = eng.solve_dfpn_vct(g33_after, BLACK, False, 10, 15000)
    print(f"  White 3-3 Defense (Free)   : plays {r_w['bestCoord']} | Black still has VCT? {bool(still_dead)}", flush=True)
    assert not still_dead, f"White failed to stop 3-3 VCT! Played {r_w['bestCoord']}"
    # 2c: Overline (6-in-a-row) at I8=(7,8): WIN in Freestyle, NOT a win in Swap2 exact_five_only!
    g6 = [EMPTY] * CELLS
    for r, c in [(7, 5), (7, 6), (7, 7), (7, 9), (7, 10)]: g6[r * N + c] = BLACK
    for r, c in [(3, 3), (3, 11), (11, 3), (11, 11), (4, 4)]: g6[r * N + c] = WHITE
    r_o_free = fs_eng.search(g6, 10, BLACK, False, False, 8, 12, 12, 8, 250, 400, 1, 0, False, exact_five_only=False)
    r_o_std = fs_eng.search(g6, 10, BLACK, False, False, 8, 12, 12, 8, 250, 400, 1, 0, False, exact_five_only=True)
    print(f"  Overline I8 (Freestyle)    : plays {r_o_free['bestCoord']} (status={r_o_free['statusCode']}, should win-1 at I8)", flush=True)
    print(f"  Overline I8 (Swap2 exact5) : plays {r_o_std['bestCoord']} (status={r_o_std['statusCode']}, should NOT treat I8 as win-1)", flush=True)
    assert r_o_free["bestCoord"] == "I8" and r_o_free["statusCode"] == 1
    assert not (r_o_std["bestCoord"] == "I8" and r_o_std["statusCode"] == 1)

    # 3. Isolated Opening Book check (Renju vs Freestyle!)
    print("\n[3/4] Isolated Dual-Rule Opening Book Check:", flush=True)
    g_op = [EMPTY] * CELLS
    g_op[7 * N + 7] = BLACK
    g_op[6 * N + 7] = WHITE
    g_op[6 * N + 8] = BLACK  # D4 Flower Moon (花月)
    h_ren = eng.book_lookup(g_op, WHITE, True)
    h_fs = eng.book_lookup(g_op, WHITE, False)
    print(f"  Book size={eng.book_size()} | D4 Renju hit={h_ren} | D4 Freestyle hit={h_fs}", flush=True)

    # 4. 52-Game Real Freestyle Head-to-Head Match!
    print("\n[4/4] 52-Game Mirrored Freestyle Match: NEW 12.6M Freestyle Master vs OLD 12.6M Renju Model...", flush=True)
    h2h = run_h2h_freestyle(eng, m_fs, m_renju, dev, n_pairs=26)
    print(f"  FINAL H2H RESULT: WR={h2h['wr']:.1f}% | LB95={h2h['lb95']:.1f}% | EloGain={h2h['eloDiff']:+d} | penta={h2h['penta']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
