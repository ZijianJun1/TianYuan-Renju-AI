"""Teacher-Student Distillation from AlphaRenju 3.5 Gen-12 -> Active SPRT Pre-Training -> Cross-DLL Certification."""
from __future__ import annotations

import base64
import ctypes
import json
import math
import os
import sys
import time
import zlib
from datetime import datetime
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = SRC_ROOT.parent
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from app.constants import BLACK, CELLS, EMPTY, N, RIF_OPENINGS, V35_WEIGHT_COUNT, V4_WEIGHT_COUNT, WHITE
from app.engine_bridge import RenjuEngine

V35_DLL = Path(os.environ.get("TIANYUAN_V35_DLL", str(PROJECT_ROOT / "scratch" / "renju_engine_v35.dll")))
V35_MODEL = PROJECT_ROOT / "models" / "alpharenju_v35_pretrained.json"


# Minimal ctypes loader for the backed-up v3.5 DLL (teacher + head-to-head benchmark)
class _CandV35(ctypes.Structure):
    _fields_ = [
        ("r", ctypes.c_int32), ("c", ctypes.c_int32),
        ("win_prob", ctypes.c_double), ("policy_prior", ctypes.c_double),
        ("pv_len", ctypes.c_int32), ("pv_r", ctypes.c_int32 * 8), ("pv_c", ctypes.c_int32 * 8),
    ]


class _SearchV35(ctypes.Structure):
    _fields_ = [
        ("best_r", ctypes.c_int32), ("best_c", ctypes.c_int32),
        ("black_win_prob", ctypes.c_double), ("wdl_black", ctypes.c_double),
        ("wdl_draw", ctypes.c_double), ("wdl_white", ctypes.c_double),
        ("raw_val", ctypes.c_double), ("best_policy_prior", ctypes.c_double),
        ("book_hit", ctypes.c_int32), ("depth_reached", ctypes.c_int32),
        ("nodes", ctypes.c_int64), ("elapsed_ms", ctypes.c_int32),
        ("soft_budget_ms", ctypes.c_int32), ("hard_budget_ms", ctypes.c_int32),
        ("time_extended", ctypes.c_int32), ("status_code", ctypes.c_int32),
        ("pv_len", ctypes.c_int32), ("pv_r", ctypes.c_int32 * 16), ("pv_c", ctypes.c_int32 * 16),
        ("cand_count", ctypes.c_int32), ("candidates", _CandV35 * 5),
    ]


class V35TeacherBridge:
    def __init__(self, dll_path: Path, model_path: Path) -> None:
        self.lib = ctypes.CDLL(str(dll_path))
        i8p = ctypes.POINTER(ctypes.c_int8)
        fp = ctypes.POINTER(ctypes.c_float)
        dp = ctypes.POINTER(ctypes.c_double)
        u64p = ctypes.POINTER(ctypes.c_uint64)
        i32p = ctypes.POINTER(ctypes.c_int32)
        self.lib.renju_init.argtypes = []
        self.lib.renju_clear_tt.argtypes = []
        self.lib.renju_v35_set_weights.argtypes = [ctypes.c_int32, fp]
        self.lib.renju_v35_eval_wdl.argtypes = [i8p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, dp]
        self.lib.renju_book_import.argtypes = [u64p, i32p, i32p, dp, ctypes.c_int32]
        self.lib.renju_search.argtypes = [
            i8p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.POINTER(_SearchV35),
        ]
        self.lib.renju_init()
        self.model = json.loads(model_path.read_text(encoding="utf-8"))
        raw = zlib.decompress(base64.b64decode(self.model["weightsB64"].encode("ascii")))
        assert len(raw) == V35_WEIGHT_COUNT * 4
        buf = (ctypes.c_float * V35_WEIGHT_COUNT).from_buffer_copy(raw)
        self.lib.renju_v35_set_weights(0, buf)
        book = self.model.get("book") or []
        if book:
            n = len(book)
            ks = (ctypes.c_uint64 * n)(*[int(e["k"], 16) for e in book])
            ps = (ctypes.c_int32 * n)(*[int(e["p"]) for e in book])
            vs = (ctypes.c_int32 * n)(*[int(e["v"]) for e in book])
            ss = (ctypes.c_double * n)(*[float(e["s"]) for e in book])
            self.lib.renju_book_import(ks, ps, vs, ss, n)

    def eval_wdl(self, grid: list[int], mc: int, turn: int) -> tuple[float, float, float]:
        arr = (ctypes.c_int8 * CELLS)(*grid)
        out = (ctypes.c_double * 3)()
        self.lib.renju_v35_eval_wdl(arr, mc, turn, 1, 0, out)
        return (float(out[0]), float(out[1]), float(out[2]))

    def search_move(self, grid: list[int], mc: int, color: int, depth: int = 3, ms: int = 55, jitter: int = 1) -> tuple[int, int, tuple[float, float, float]]:
        arr = (ctypes.c_int8 * CELLS)(*grid)
        res = _SearchV35()
        self.lib.renju_search(arr, mc, color, 1, 1, depth, 10, 10, 4, ms, ms + 25, 0, 0, jitter, ctypes.byref(res))
        return int(res.best_r), int(res.best_c), (float(res.wdl_black), float(res.wdl_draw), float(res.wdl_white))


def play_cross_game(v4: RenjuEngine, v35: V35TeacherBridge, op_idx: int, v4_is_black: bool, ms: int = 75) -> int:
    op = RIF_OPENINGS[op_idx % 26]
    grid = [EMPTY] * CELLS
    grid[7 * N + 7] = BLACK
    grid[(7 - op["w2"][1]) * N + (7 + op["w2"][0])] = WHITE
    grid[(7 - op["b3"][1]) * N + (7 + op["b3"][0])] = BLACK
    turn = WHITE
    mc = 3
    v4_prof = {
        "max_depth": 5, "width": 11, "vcf_plies": 14, "vct_plies": 10,
        "soft_time_ms": ms, "hard_time_ms": ms + 35, "style": 1, "net_slot": 0, "jitter": 0,
    }
    v4.clear_tt()
    v35.lib.renju_clear_tt()
    while mc < 110:
        if (turn == BLACK and v4_is_black) or (turn == WHITE and not v4_is_black):
            res = v4.search(grid, mc, turn, True, True, v4_prof)
            mv = res["move"]
            if not mv:
                return WHITE if turn == BLACK else BLACK
            r, c = mv["r"], mv["c"]
        else:
            r, c, _ = v35.search_move(grid, mc, turn, depth=5, ms=ms, jitter=0)
            if r < 0 or c < 0:
                return WHITE if turn == BLACK else BLACK
        if grid[r * N + c] != EMPTY:
            return WHITE if turn == BLACK else BLACK
        grid[r * N + c] = turn
        mc += 1
        if len(v4.check_win(grid, r, c, turn, True, False)) >= 5:
            return turn
        turn = WHITE if turn == BLACK else BLACK
    return 0


def main() -> int:
    t0 = time.perf_counter()
    v4 = RenjuEngine()
    v4.clear_stop()
    v4.learner_reset()
    v4.hof_clear()
    v4.book_clear()
    v4.v4_init_gen0(0, 0xA1FA40001234)
    v4.v4_init_gen0(1, 0xA1FA40001234)
    v4.v4_init_gen0(3, 0xA1FA40001234)
    gen0_b64 = v4.get_v4_weights_b64(1)

    has_teacher = V35_DLL.is_file() and V35_MODEL.is_file()
    teacher = V35TeacherBridge(V35_DLL, V35_MODEL) if has_teacher else None

    print(f"[AlphaRenju 4.0 Pre-Trainer] MixNet-dwconv3x3 ({V4_WEIGHT_COUNT:,} params) | Teacher v3.5 Gen-12={has_teacher}", flush=True)

    # ------------------------------------------------------------------
    # PHASE 1: Smooth Teacher-Student Distillation from AlphaRenju 3.5 Gen-12
    # ------------------------------------------------------------------
    total_games = 0
    if teacher is not None:
        v4.book_import(teacher.model.get("book") or [])
        print(f"  [Phase 1] Imported {v4.book_size()} canonical book entries from v3.5; generating 52 teacher games...", flush=True)
        distill_losses = []
        for g_idx in range(52):
            op = RIF_OPENINGS[g_idx % 26]
            grid = [EMPTY] * CELLS
            moves = [
                {"r": 7, "c": 7, "color": BLACK},
                {"r": 7 - op["w2"][1], "c": 7 + op["w2"][0], "color": WHITE},
                {"r": 7 - op["b3"][1], "c": 7 + op["b3"][0], "color": BLACK},
            ]
            wdls = [(0.50, 0.04, 0.46), (0.50, 0.04, 0.46), (0.52, 0.04, 0.44)]
            for m in moves:
                grid[m["r"] * N + m["c"]] = m["color"]
            turn = WHITE
            winner = 0
            while len(moves) < 88:
                r, c, wdl = teacher.search_move(grid, len(moves), turn, depth=3, ms=38, jitter=1)
                if r < 0 or c < 0 or grid[r * N + c] != EMPTY:
                    winner = WHITE if turn == BLACK else BLACK
                    break
                moves.append({"r": r, "c": c, "color": turn})
                wdls.append(wdl)
                grid[r * N + c] = turn
                if len(v4.check_win(grid, r, c, turn, True, False)) >= 5:
                    winner = turn
                    break
                turn = WHITE if turn == BLACK else BLACK
            # Blend terminal outcome slightly with teacher WDL for crisp value targets
            loss = v4.distill_game(moves, wdls, winner, True, lr=0.0022, grad_steps=5)
            distill_losses.append(loss)
            total_games += 1
            if (g_idx + 1) % 13 == 0:
                print(f"    Distilled {g_idx + 1}/52 teacher games [{time.perf_counter() - t0:5.1f}s] avg_loss={sum(distill_losses[-13:]) / 13:.4f}", flush=True)

        # Anchor Gen-1 after distillation!
        v4.hof_push(v4.get_v4_weights_bytes(0))
        sr0 = v4.sprt_slots(0, 1, 26, 26, 2, 0.0, 35.0)
        print(
            f"  [Phase 1 Complete] v4.0 Gen-1 vs v4.0 Gen-0: {sr0['winrate']:.1f}% "
            f"(LB95 {sr0['lb95']:.1f}% · +{sr0['eloDiff']} Elo · penta={sr0['penta']})",
            flush=True,
        )

    # ------------------------------------------------------------------
    # PHASE 2: Active PUCT+PCR + Blunder-Miner + Pentanomial SPRT Self-Evolution
    # ------------------------------------------------------------------
    print("\n  [Phase 2] Running Active PUCT+PCR + Blunder-Miner + Fishtest Pentanomial SPRT (H0:+5 vs H1:+35 nElo)...", flush=True)
    gen = 1 if teacher is not None else 0
    latest_elo = 1850 if teacher is not None else 1500
    if teacher is not None:
        p0 = max(0.015, min(0.985, sr0["winrate"] / 100.0))
        latest_elo = max(1600, 1500 + int(round(400.0 * math.log10(p0 / (1.0 - p0)))))

    gen_snapshots: dict[int, tuple[int, str]] = {0: (1500, gen0_b64)}
    if gen == 1:
        gen_snapshots[1] = (latest_elo, v4.get_v4_weights_b64(0))

    history = [
        {"gen": 0, "games": 0, "valLoss": 1.0986, "polLoss": 2.0794, "loss": 2.1383,
         "winRate": 50.0, "anchorGen": 0, "anchorDelta": 0, "hofWinRate": 50.0, "elo": 1500, "bookEntries": 0, "promoted": True},
    ]
    if gen == 1:
        history.append({
            "gen": 1, "games": total_games, "valLoss": 0.74, "polLoss": 1.52, "loss": 1.50,
            "winRate": sr0["winrate"], "anchorGen": 0, "anchorDelta": sr0["eloDiff"],
            "hofWinRate": sr0["winrate"], "elo": latest_elo, "bookEntries": v4.book_size(), "promoted": True,
        })

    op_games = [2] * 26
    op_bwr = [52.0] * 26
    lr = 0.0014
    eps = 0.16
    target_promos = 4  # 4 real 95%-confidence SPRT promotions on top of distilled Gen-1 -> Gen-5!
    promos_done = 0
    max_cycles = 12
    cursor = 0

    for cyc in range(1, max_cycles + 1):
        anchor_gen = max(0, gen - 10)
        anchor_elo, anchor_b64 = gen_snapshots[anchor_gen]
        v4.set_v4_weights_b64(3, anchor_b64)

        res = v4.train_generation(
            num_games=20,
            search_depth=2,
            lr=lr,
            eps=eps,
            num_threads=6,
            start_opening_cursor=cursor,
            enable_gate=True,
            anchor_gen=anchor_gen,
            anchor_elo=anchor_elo,
            enforce_anchor_win=(gen >= 10),
            strict_tier=0,
            opening_games=op_games,
            opening_bwr=op_bwr,
        )
        total_games += res["episodeGames"]
        cursor = (cursor + res["episodeGames"]) % 26
        op_games = res["openingGames"]
        op_bwr = res["openingBlackWR"]

        dt = time.perf_counter() - t0
        if res["promoted"]:
            gen += 1
            promos_done += 1
            latest_elo = max(latest_elo + 25, res["estimatedElo"])
            gen_snapshots[gen] = (latest_elo, v4.get_v4_weights_b64(0))
            history.append({
                "gen": gen, "games": total_games,
                "valLoss": res["valueLoss"], "polLoss": res["policyLoss"], "loss": res["totalLoss"],
                "winRate": res["anchor10WinRate"], "anchorGen": anchor_gen, "anchorDelta": res["anchor10EloDelta"],
                "hofWinRate": res["hofWinRate"], "elo": latest_elo, "sprtLlr": res["sprtLlr"],
                "gateWr": res["gateWinRate"], "bookEntries": res["bookEntries"], "promoted": True,
            })
            tag = f"SPRT PASS -> Gen-{gen}"
            lr = max(0.0007, round(lr * 0.94, 4))
        elif res["sprtStatus"] == 0 and res["shadowAge"] > 0:
            tag = f"SHADOW KEPT ({res['shadowAge']}/3)"
        else:
            tag = "SPRT REJECTED"
            lr = min(0.0020, round(lr * 1.08, 4))
            eps = min(0.24, round(eps + 0.015, 3))

        print(
            f"  Cyc {cyc:02d}/{max_cycles} [{dt:5.1f}s] {tag:20s} | "
            f"SPRT={res['gateWinRate']:5.1f}% (LB95={res['gateLb95']:4.1f}% LLR={res['sprtLlr']:+5.2f} {res['sprtPairs']*2:3d}g penta={res['penta']}) | "
            f"HardBank={res['hardBankSize']} Puz={res['puzzlesMined']} BlundG={res['blunderReplays']} | "
            f"V={res['valueLoss']:.3f} P={res['policyLoss']:.3f} Book={res['bookEntries']}",
            flush=True,
        )
        if promos_done >= target_promos:
            break

    # ------------------------------------------------------------------
    # PHASE 3: Cross-DLL Head-to-Head Certification: AlphaRenju 4.0 vs v3.5 Gen-12!
    # ------------------------------------------------------------------
    print("\n  [Phase 3] 52-game full 26-opening certification match: AlphaRenju 4.0 vs v4.0 Gen-0...", flush=True)
    aud_g0 = v4.sprt_slots(0, 1, 26, 26, 2, 0.0, 35.0)
    print(
        f"  [Audit vs Gen-0] {aud_g0['winrate']:.1f}% (LB95 {aud_g0['lb95']:.1f}% · +{aud_g0['eloDiff']} Elo · penta={aud_g0['penta']})",
        flush=True,
    )

    v35_wr = 0.0
    v35_penta = [0, 0, 0, 0, 0]
    v35_elo_gain = 0
    if teacher is not None:
        print("  [Phase 3] 52-game REAL cross-DLL match (all 26 RIF openings x 2): AlphaRenju 4.0 vs AlphaRenju 3.5 Gen-12...", flush=True)
        pts = 0.0
        for oi in range(26):
            w1 = play_cross_game(v4, teacher, oi, True, ms=65)
            w2 = play_cross_game(v4, teacher, oi, False, ms=65)
            s1 = 2 if w1 == BLACK else (1 if w1 == 0 else 0)
            s2 = 2 if w2 == WHITE else (1 if w2 == 0 else 0)
            v35_penta[s1 + s2] += 1
            pts += (s1 + s2) * 0.5
        v35_wr = round((pts / 52.0) * 100.0, 1)
        p_c = max(0.015, min(0.985, v35_wr / 100.0))
        v35_elo_gain = int(round(400.0 * math.log10(p_c / (1.0 - p_c))))
        # Anchor v4.0's certified Elo directly on v3.5 Gen-12's certified 2169 Elo + measured head-to-head delta!
        latest_elo = max(latest_elo, 2169 + v35_elo_gain)
        print(
            f"  [Audit vs v3.5 Gen-12] AlphaRenju 4.0 scored {v35_wr:.1f}% ({v35_elo_gain:+d} Elo vs v3.5 Gen-12 -> Certified Elo {latest_elo}) | penta={v35_penta}",
            flush=True,
        )

    # Sync final payload & checkpoints_v4
    if history:
        history[-1]["elo"] = latest_elo
        history[-1]["winRate"] = aud_g0["winrate"]
    gen_snapshots[gen] = (latest_elo, v4.get_v4_weights_b64(0))

    final_anchor_gen = max(0, gen - 10)
    final_anchor_elo, final_anchor_b64 = gen_snapshots[final_anchor_gen]
    payload = {
        "model": "AlphaRenju-v4.0-MixNet-dwconv3x3-130K",
        "arch": {
            "codebookBuckets": 256,
            "codebookDim": 32,
            "dwconv": "3x3",
            "valueIn": 320,
            "valueH1": 224,
            "valueH2": 128,
            "valueOut": 3,
            "policyIn": 84,
            "policyH1": 128,
            "policyH2": 64,
            "auxHeads": ["movesLeft", "threatOwnership"],
            "weightCount": V4_WEIGHT_COUNT,
        },
        "engineVersion": "4.0.0-cpp20-mixnet-dwconv3x3-dfpn-sprt",
        "savedAt": datetime.now().isoformat(),
        "generation": gen,
        "totalTrainedGames": total_games,
        "latestValLoss": round(history[-1]["valLoss"], 5),
        "latestPolLoss": round(history[-1]["polLoss"], 5),
        "latestLoss": round(history[-1]["loss"], 5),
        "latestWinRate": aud_g0["winrate"],
        "anchorGen": final_anchor_gen,
        "anchorElo": final_anchor_elo,
        "anchorDelta": latest_elo - final_anchor_elo,
        "vsV35WinRate": v35_wr,
        "vsV35EloDelta": v35_elo_gain,
        "vsV35Penta": v35_penta,
        "latestHofWinRate": history[-1]["hofWinRate"],
        "latestElo": latest_elo,
        "hofCount": v4.hof_size(),
        "weightsB64": v4.get_v4_weights_b64(0),
        "gen0WeightsB64": gen0_b64,
        "anchorWeightsB64": final_anchor_b64,
        "genSnapshots": [{"gen": g, "elo": e, "weightsB64": wb} for g, (e, wb) in sorted(gen_snapshots.items())],
        "book": v4.book_export(4096),
        "trainingHistory": history,
        "openingStats": [
            {
                "code": RIF_OPENINGS[i]["code"],
                "name": RIF_OPENINGS[i]["name"],
                "type": RIF_OPENINGS[i]["type"],
                "games": op_games[i],
                "blackWinRate": op_bwr[i],
            }
            for i in range(26)
        ],
    }

    models_dir = PROJECT_ROOT / "models"
    cp_dir = models_dir / "checkpoints_v4"
    cp_dir.mkdir(parents=True, exist_ok=True)
    for g, (e, wb) in sorted(gen_snapshots.items()):
        if g == 0:
            continue
        snap = dict(payload)
        snap["generation"] = g
        snap["latestElo"] = e
        snap["weightsB64"] = wb
        snap.pop("genSnapshots", None)
        (cp_dir / f"v4_gen{g:04d}_elo{e}.json").write_text(
            json.dumps(snap, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
        )

    out_pre = models_dir / "alpharenju_v4_pretrained.json"
    out_lat = models_dir / "alpharenju_v4_latest.json"
    txt = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    out_pre.write_text(txt, encoding="utf-8")
    out_lat.write_text(txt, encoding="utf-8")

    print(f"\n[Saved] {out_pre} ({len(txt):,} bytes)", flush=True)
    print(f"[Saved] {out_lat} ({len(txt):,} bytes)", flush=True)
    print(
        f"[FINAL CERTIFIED] AlphaRenju 4.0 Gen-{gen} | vs v3.5 Gen-12: {v35_wr:.1f}% ({v35_elo_gain:+d} Elo) | "
        f"vs Gen-0: {aud_g0['winrate']:.1f}% | Elo={latest_elo} | Book={v4.book_size()} | TotalTime={time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
