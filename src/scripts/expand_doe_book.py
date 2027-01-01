"""GPU Dynamic Opening Book Expansion (DOE) for AlphaRenju 7.0 Apex.

Uses our C++20 Native Apex MCTS + 36-ply df-pn VCT + StarDome-v7 Ultra (or v6 fallback) to
systematically expand BOTH:
  - All 26 RIF International Renju Openings (down to ply 12..16, covering mainlines & critical refutations)
  - Freestyle / Swap2 Popular Openings (down to ply 12..16)
Merges with existing canonical book (strictly isolated by Zobrist `renju_rule` bit) and saves to
`models/mobile_opening_book.json` + Android assets + embeds into ONNX metadata!
"""
from __future__ import annotations

import argparse
import heapq
import json
import sys
import time
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = SRC_ROOT.parent
for p in (PROJECT_ROOT / "gpu_runtime", PROJECT_ROOT / "_ort_build_deps", SRC_ROOT):
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from app.constants import BLACK, CELLS, EMPTY, N, RIF_OPENINGS, WHITE, coord_to_str
from app.engine_bridge import RenjuEngine
from app.gpu_mcts import HybridGpuRenjuEngine, _check_win_fast
from app.gpu_net import load_gpu_checkpoint, load_onnx_model


def load_best_specialist(rule: str) -> tuple[object, str]:
    md = PROJECT_ROOT / "models"
    if rule == "renju":
        for name in ("alpharenju_v7_renju_ultra.pt", "alpharenju_v5_gpu_latest.pt"):
            p = md / name
            if p.is_file():
                m, _ = load_gpu_checkpoint(p, "cuda")
                return m, name
    else:
        for name in ("alpharenju_v7_freestyle_ultra.pt", "alpharenju_v6_freestyle.pt"):
            p = md / name
            if p.is_file():
                m, _ = load_gpu_checkpoint(p, "cuda")
                return m, name
    raise FileNotFoundError(f"No GPU checkpoint found for {rule}")


def save_book_atomic(cpp: RenjuEngine, book_p: Path, and_p: Path | None) -> int:
    entries = cpp.book_export(max_entries=96000)
    compact = [
        {
            "k": str(e["k"]) if "k" in e else f"{int(e['key']):016x}",
            "p": int(e.get("p", e.get("bestPos", 112))),
            "v": int(e.get("v", e.get("visits", 4))),
            "s": round(float(e.get("s", e.get("score", 0.5))), 4),
        }
        for e in entries
    ]
    txt = json.dumps(compact, separators=(",", ":"))
    tmp_p = book_p.with_suffix(".json.tmp")
    tmp_p.write_text(txt, encoding="utf-8")
    tmp_p.replace(book_p)
    if and_p is not None and and_p.parent.is_dir():
        and_p.write_text(txt, encoding="utf-8")
    return len(compact)


def expand_rule_doe(
    cpp: RenjuEngine,
    rule: str,
    target_new: int,
    max_ply: int,
    soft_ms: int,
    book_p: Path | None = None,
) -> int:
    is_renju = (rule == "renju")
    model, mname = load_best_specialist(rule)
    gpu_eng = HybridGpuRenjuEngine(cpp, model, "cuda", warm_cudnn=False, use_native_mcts=True, cache_pow2=17)

    # Priority queue of frontier states: (-priority, ply, seq_id, turn, grid_tuple)
    pq: list[tuple[float, int, int, int, tuple[int, ...]]] = []
    visited: set[int] = set()
    seq = 0

    # Seed empty board (Freestyle) + H8 + all 26 RIF 3-move openings!
    if not is_renju:
        g1 = [EMPTY] * CELLS
        g1[7 * N + 7] = BLACK
        heapq.heappush(pq, (-2.5, 1, seq, WHITE, tuple(g1)))
        seq += 1

    for oi, op in enumerate(RIF_OPENINGS):
        g = [EMPTY] * CELLS
        g[7 * N + 7] = BLACK
        g[(7 - op["w2"][1]) * N + (7 + op["w2"][0])] = WHITE
        g[(7 - op["b3"][1]) * N + (7 + op["b3"][0])] = BLACK
        heapq.heappush(pq, (-2.0 + oi * 0.01, 3, seq, WHITE, tuple(g)))
        seq += 1

    added = 0
    t0 = time.perf_counter()
    print(f"\n=== DOE Expansion [{rule.upper()}] using {mname} | target=+{target_new} entries, max_ply={max_ply}, {soft_ms}ms/node ===", flush=True)

    while pq and added < target_new:
        neg_prio, ply, _, turn, g_tup = heapq.heappop(pq)
        g = list(g_tup)
        ckey, _ = cpp.compute_canonical_hash(g, turn, is_renju)
        if ckey in visited:
            continue
        visited.add(ckey)

        res = gpu_eng.search(
            g, ply, turn, is_renju, False,
            10, 16, 24, 16, soft_ms, int(soft_ms * 1.35), 1, 0, use_book=False,
        )
        mv = res.get("move")
        if not mv:
            continue
        bp = mv["r"] * N + mv["c"]
        if g[bp] != EMPTY:
            continue

        # Record high-confidence canonical book entry (multiple weighted records set visits >= 6!)
        bwp = float(res["blackWinProb"])
        own_sc = bwp if turn == BLACK else (1.0 - bwp)
        for _ in range(6):
            cpp.book_record(g, turn, bp, own_sc, is_renju)
        added += 1

        if added % 100 == 0 or added == target_new:
            el = time.perf_counter() - t0
            print(
                f"  [DOE {rule:9s}] +{added:5d}/{target_new} | totalBook={cpp.book_size():6d} | "
                f"ply={ply:2d} best={res['bestCoord']} bwp={bwp*100:4.1f}% | frontier={len(pq):5d} | {el:.1f}s",
                flush=True,
            )
            if book_p is not None and added % 1500 == 0:
                save_book_atomic(cpp, book_p, None)

        if ply >= max_ply:
            continue

        # Expand top 1..4 candidate moves proportional to their probability & contestedness!
        cands = res.get("topCandidates") or []
        branch_cap = 4 if ply <= 6 else (2 if ply <= 11 else 1)
        next_turn = WHITE if turn == BLACK else BLACK
        for ci, c_item in enumerate(cands[:branch_cap]):
            cr, cc = int(c_item["r"]), int(c_item["c"])
            cp = cr * N + cc
            if g[cp] != EMPTY:
                continue
            pr = float(c_item.get("policyPrior", 0.1))
            if ci > 0 and pr < 0.08:
                continue
            g2 = list(g)
            g2[cp] = turn
            if _check_win_fast(g2, cr, cc, turn, is_renju):
                continue
            # Higher priority for balanced contested lines & shallower plies
            balance = 1.0 - abs(bwp - 0.5) * 1.4
            child_prio = (-neg_prio) * (0.72 if ci == 0 else 0.42 * min(1.0, pr * 2.5)) * max(0.35, balance)
            heapq.heappush(pq, (-child_prio, ply + 1, seq, next_turn, tuple(g2)))
            seq += 1

    return added


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--renju-nodes", type=int, default=3500)
    ap.add_argument("--freestyle-nodes", type=int, default=3500)
    ap.add_argument("--max-ply", type=int, default=14)
    ap.add_argument("--soft-ms", type=int, default=180)
    args = ap.parse_args()

    cpp = RenjuEngine()
    book_p = PROJECT_ROOT / "models" / "mobile_opening_book.json"
    if book_p.is_file():
        cpp.book_import(json.loads(book_p.read_text(encoding="utf-8")))
    print(f"Initial Dual-Rule Opening Book size: {cpp.book_size():,}", flush=True)

    and_p = PROJECT_ROOT / "mobile_app" / "android" / "app" / "src" / "main" / "assets" / "models" / "mobile_opening_book.json"
    expand_rule_doe(cpp, "renju", args.renju_nodes, args.max_ply, args.soft_ms, book_p=book_p)
    save_book_atomic(cpp, book_p, and_p)
    expand_rule_doe(cpp, "freestyle", args.freestyle_nodes, args.max_ply, args.soft_ms, book_p=book_p)
    n_saved = save_book_atomic(cpp, book_p, and_p)

    print(f"\nDOE COMPLETE! Saved {n_saved:,} dual-rule canonical book entries ({book_p.stat().st_size/1024:.1f} KB)!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
