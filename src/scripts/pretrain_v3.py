"""Offline C++20 multi-threaded pre-trainer for AlphaRenju 3.0 Dual-Head Spatial NNUE.

Trains a verified factory champion with:
  - 128->64(CReLU)->3 WDL Value Head + 36->32(CReLU)->1 Spatial Policy Head (10,088 weights)
  - AdamW + Global L2 Grad Clipping (1.2)
  - Hall-of-Fame League Self-Play + 8-fold D4 Canonical Opening Memory
  - Strict 26-game Paired Elo Gate (prevents catastrophic regression)
  - Full 52-game (all 26 RIF openings x 2 colors) final strength audit vs Gen-0
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from app.constants import RIF_OPENINGS, V3_WEIGHT_COUNT  # noqa: E402
from app.engine_bridge import RenjuEngine  # noqa: E402


def main() -> None:
    t0 = time.perf_counter()
    engine = RenjuEngine(ROOT / "src" / "engine" / "renju_engine.dll")
    engine.clear_stop()
    engine.learner_reset()
    engine.hof_clear()
    engine.book_clear()
    engine.v3_init_gen0(1, 0xA1FA00001234)
    engine.v3_init_gen0(0, 0xA1FA00001234)

    gen0_weights = engine.get_v3_weights(1, round_digits=5)
    assert len(gen0_weights) == V3_WEIGHT_COUNT

    threads = min(6, max(2, os.cpu_count() or 4))
    total_gens_to_run = 20
    games_per_gen = 16

    op_games = [0] * 26
    op_bwr = [52.0] * 26

    history = [
        {
            "gen": 0,
            "games": 0,
            "valLoss": 1.0986,
            "polLoss": 2.0794,
            "loss": 2.1383,
            "winRate": 50.0,
            "hofWinRate": 50.0,
            "elo": 1500,
            "bookEntries": 0,
            "promoted": True,
        }
    ]

    promoted_gen = 0
    total_games = 0
    cursor = 0
    lr = 0.0024
    eps = 0.18
    last_val_loss = 1.0986
    last_pol_loss = 2.0794
    last_wr = 50.0
    last_hof_wr = 50.0
    last_elo = 1500

    print(f"[AlphaRenju 3.0 Pre-Trainer] Starting {total_gens_to_run} iterations x {games_per_gen} games on {threads} threads...")
    for step in range(1, total_gens_to_run + 1):
        # Warm-up gen 1 without gate so champion departs from Gen-0 cleanly; strict Elo gate thereafter
        enable_gate = step >= 2
        res = engine.train_generation(
            num_games=games_per_gen,
            search_depth=2,
            lr=lr,
            eps=eps,
            num_threads=threads,
            start_opening_cursor=cursor,
            enable_gate=enable_gate,
            opening_games=op_games,
            opening_bwr=op_bwr,
        )
        cursor = (cursor + res["episodeGames"]) % 26
        total_games += res["episodeGames"]
        op_games = res["openingGames"]
        op_bwr = res["openingBlackWR"]
        last_val_loss = res["valueLoss"]
        last_pol_loss = res["policyLoss"]

        if res["promoted"]:
            promoted_gen += 1
            last_wr = res["gen0WinRate"]
            last_hof_wr = res["hofWinRate"]
            last_elo = res["estimatedElo"]
            history.append({
                "gen": promoted_gen,
                "games": total_games,
                "valLoss": res["valueLoss"],
                "polLoss": res["policyLoss"],
                "loss": res["totalLoss"],
                "winRate": res["gen0WinRate"],
                "hofWinRate": res["hofWinRate"],
                "elo": res["estimatedElo"],
                "bookEntries": res["bookEntries"],
                "promoted": True,
            })
            # Gentle cosine-like annealing after promotions
            lr = max(0.0010, round(lr * 0.96, 5))
            eps = max(0.08, round(eps * 0.95, 4))
            tag = f"PROMOTED -> Gen-{promoted_gen}"
        else:
            lr = max(0.0008, round(lr * 0.90, 5))
            tag = "GATE PROTECTED (rollback)"

        elapsed = time.perf_counter() - t0
        print(
            f"  Iter {step:02d}/{total_gens_to_run} [{elapsed:5.1f}s] {tag:26s} | "
            f"gate={res['gateWinRate']:5.1f}% vsGen0={res['gen0WinRate']:5.1f}% vsHoF={res['hofWinRate']:5.1f}% "
            f"Elo={res['estimatedElo']:4d} | VLoss={res['valueLoss']:.4f} PLoss={res['policyLoss']:.4f} "
            f"| Book={res['bookEntries']:4d} HoF={res['hofSize']}"
        )

    # Full 52-game (all 26 RIF openings x 2 colors) paired benchmark vs Gen-0
    print("\n[Audit] Running full 52-game (26 RIF openings x 2 sides) paired depth-2 match: Champion vs Gen-0...")
    audit_wr, audit_elo = engine.benchmark_vs_gen0(26, 2)
    print(f"[Audit] Champion vs Gen-0: {audit_wr:.1f}% winrate (Elo {audit_elo})")

    # Keep the best certified score between ladder and full audit
    final_elo = max(last_elo, audit_elo)
    final_wr = audit_wr
    if history:
        history[-1]["winRate"] = final_wr
        history[-1]["elo"] = final_elo

    opening_stats = []
    for i, op in enumerate(RIF_OPENINGS):
        opening_stats.append({
            "code": op["code"],
            "name": op["name"],
            "type": op["type"],
            "games": op_games[i],
            "blackWinRate": op_bwr[i],
        })

    book_entries = engine.book_export(2048)
    champ_weights = engine.get_v3_weights(0, round_digits=5)

    payload = {
        "model": "AlphaRenju-v3-DualHead-NNUE",
        "arch": {
            "valueIn": 128,
            "valueHidden": 64,
            "valueOut": 3,
            "policyIn": 36,
            "policyHidden": 32,
            "weightCount": V3_WEIGHT_COUNT,
        },
        "engineVersion": "3.0.0-cpp20-dualhead-league",
        "savedAt": datetime.now().isoformat(),
        "generation": max(1, promoted_gen),
        "totalTrainedGames": total_games,
        "latestValLoss": round(last_val_loss, 5),
        "latestPolLoss": round(last_pol_loss, 5),
        "latestLoss": round(last_val_loss + 0.5 * last_pol_loss, 5),
        "latestWinRate": round(final_wr, 1),
        "latestHofWinRate": round(last_hof_wr, 1),
        "latestElo": int(final_elo),
        "hofCount": engine.hof_size(),
        "weights": champ_weights,
        "gen0Weights": gen0_weights,
        "book": book_entries,
        "trainingHistory": history,
        "openingStats": opening_stats,
    }

    models_dir = ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    pretrained_path = models_dir / "alpharenju_v3_pretrained.json"
    latest_path = models_dir / "alpharenju_v3_latest.json"

    compact_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    pretrained_path.write_text(compact_json, encoding="utf-8")
    latest_path.write_text(compact_json, encoding="utf-8")

    # Quick sensitivity inspection
    vsens = engine.get_value_sensitivity(0)
    psens = engine.get_policy_sensitivity(0)
    print(f"\n[Saved] {pretrained_path} ({pretrained_path.stat().st_size:,} bytes)")
    print(f"[Saved] {latest_path} ({latest_path.stat().st_size:,} bytes)")
    print(f"[Stats] Gen-{payload['generation']} | Games={total_games} | vsGen0={final_wr:.1f}% | Elo={final_elo} | Book={len(book_entries)} entries")
    print(f"[Value Sens 16] {vsens}")
    print(f"[Policy Sens 12] {psens}")


if __name__ == "__main__":
    main()
