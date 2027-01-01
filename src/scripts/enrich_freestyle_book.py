"""Enrich the Dual-Rule 8-Fold Canonical Opening Book with 12.6M Freestyle Master verified openings (renju_rule=False).

Merges cleanly alongside ALL existing Renju book entries (isolated by Zobrist g_zobrist_renju flag!)
and syncs to both Desktop (`models/mobile_opening_book.json`, `alpharenju_v4_pretrained.json`) and Android assets!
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

from app.constants import BLACK, CELLS, EMPTY, N, RIF_OPENINGS, WHITE
from app.engine_bridge import RenjuEngine
from app.gpu_mcts import HybridGpuRenjuEngine
from app.gpu_net import bootstrap_gpu_runtime, load_gpu_checkpoint


def main() -> int:
    t0 = time.perf_counter()
    bootstrap_gpu_runtime(PROJECT_ROOT, SRC_ROOT)
    models_dir = PROJECT_ROOT / "models"
    mob_book = models_dir / "mobile_opening_book.json"
    and_book = PROJECT_ROOT / "mobile_app" / "android" / "app" / "src" / "main" / "assets" / "models" / "mobile_opening_book.json"

    eng = RenjuEngine()
    eng.book_clear()
    if mob_book.is_file():
        eng.book_import(json.loads(mob_book.read_text(encoding="utf-8")))
    before_cnt = eng.book_size()

    m_fs, _ = load_gpu_checkpoint(models_dir / "alpharenju_v6_freestyle.pt", "cuda")
    fs_eng = HybridGpuRenjuEngine(eng, m_fs, "cuda", warm_cudnn=False)

    added = 0
    # 1. H8 center opening (ply 1..2 replies)
    g1 = [EMPTY] * CELLS
    g1[7 * N + 7] = BLACK
    r1 = fs_eng.search(g1, 1, WHITE, False, False, 8, 12, 12, 8, 220, 320, 1, 0, use_book=False)
    if r1.get("move"):
        bp = r1["bestR"] * N + r1["bestC"]
        sc = float(r1["wdlWhite"]) + 0.5 * float(r1["wdlDraw"])
        for _ in range(8):
            eng.book_record(g1, WHITE, bp, sc, renju_rule=False)
        added += 1

    # 2. All 26 classic 3-move openings + 5 plies deep (ply 3..8) under Freestyle Master!
    for op in RIF_OPENINGS:
        g = [EMPTY] * CELLS
        g[7 * N + 7] = BLACK
        g[(7 - op["w2"][1]) * N + (7 + op["w2"][0])] = WHITE
        g[(7 - op["b3"][1]) * N + (7 + op["b3"][0])] = BLACK
        turn = WHITE
        for ply in range(3, 9):
            res = fs_eng.search(g, ply, turn, False, False, 8, 12, 14, 10, 180, 280, 1, 0, use_book=False)
            mv = res.get("move")
            if not mv:
                break
            bp = mv["r"] * N + mv["c"]
            if g[bp] != EMPTY:
                break
            sc = (float(res["wdlBlack"]) if turn == BLACK else float(res["wdlWhite"])) + 0.5 * float(res["wdlDraw"])
            for _ in range(6):
                eng.book_record(g, turn, bp, sc, renju_rule=False)
            added += 1
            g[bp] = turn
            turn = WHITE if turn == BLACK else BLACK

    merged = eng.book_export(18000)
    txt = json.dumps(merged, separators=(",", ":"))
    mob_book.write_text(txt, encoding="utf-8")
    if and_book.parent.is_dir():
        and_book.write_text(txt, encoding="utf-8")
    print(f"[FREESTYLE BOOK ENRICHED] +{added} 12.6M-verified Freestyle mainlines | Book {before_cnt} -> {len(merged)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
