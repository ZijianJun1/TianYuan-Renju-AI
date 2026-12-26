"""Offline C++20 multi-threaded pre-trainer for AlphaRenju 3.5 (76,792-param MixNet NNUE).

Key upgrades verified during pre-training:
  - 76,792 float32 AVX2/FMA SIMD parameters:
      * 128x32 Rapfi-inspired 4-Direction Pattern Codebook + 4 Spatial Quadrant Value Groups
      * Deep 2-Layer Residual Value NNUE: 288 -> 160 (CReLU) -> 96 (CReLU) -> 3 WDL
      * Deep 2-Layer Dynamic Policy Head: 52 (36 local + 16 board ctx) -> 96 -> 48 -> 1
  - Rolling 10-Generation Anchor Comparison: every generation is evaluated & gated against
    Gen-(max(0, N-10)) in slot 3, computing non-saturating Cumulative Rolling Elo!
  - Anti-plateau Cosine Warm-Restart LR/eps scheduling + 6-ply tactical VCF inside self-play
  - 8-fold D4 Canonical Opening Memory up to ply 16 (up to 12,000 entries)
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

from app.constants import RIF_OPENINGS, V35_WEIGHT_COUNT  # noqa: E402
from app.engine_bridge import RenjuEngine  # noqa: E402


def main() -> None:
    t0 = time.perf_counter()
    engine = RenjuEngine(ROOT / "src" / "engine" / "renju_engine.dll")
    engine.clear_stop()
    engine.learner_reset()
    engine.hof_clear()
    engine.book_clear()
    engine.v35_init_gen0(1, 0xA1FA00001234)
    engine.v35_init_gen0(0, 0xA1FA00001234)
    engine.v35_init_gen0(3, 0xA1FA00001234)

    gen0_b64 = engine.get_v35_weights_b64(1)
    # Archive: gen -> (elo, weightsB64)
    gen_archive: dict[int, tuple[int, str]] = {0: (1500, gen0_b64)}

    threads = min(6, max(2, os.cpu_count() or 4))
    max_iters = 26
    target_promoted_gens = 12  # Cross Gen-10 so rolling Gen-(N-10) anchor is live right out of the box!
    games_per_gen = 14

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
            "anchorGen": 0,
            "anchorDelta": 0,
            "hofWinRate": 50.0,
            "elo": 1500,
            "bookEntries": 0,
            "promoted": True,
        }
    ]

    promoted_gen = 0
    total_games = 0
    cursor = 0
    lr = 0.0020
    eps = 0.16
    reject_streak = 0
    last_val_loss = 1.0986
    last_pol_loss = 2.0794
    last_anchor_wr = 50.0
    last_anchor_gen = 0
    last_anchor_delta = 0
    last_hof_wr = 50.0
    last_elo = 1500

    cp_dir = ROOT / "models" / "checkpoints_v35"
    cp_dir.mkdir(parents=True, exist_ok=True)
    for old in cp_dir.glob("v35_gen*.json"):
        try:
            old.unlink()
        except OSError:
            pass

    print(
        f"[AlphaRenju 3.5 Pre-Trainer] 76,792-param MixNet NNUE | "
        f"Up to {max_iters} iters (target Gen-{target_promoted_gens}) x {games_per_gen} games on {threads} threads..."
    )

    for step in range(1, max_iters + 1):
        anchor_gen = max(0, promoted_gen - 10)
        # Pick exact anchor_gen or closest available <= anchor_gen
        avail = [g for g in gen_archive.keys() if g <= anchor_gen]
        resolved_anchor_gen = max(avail) if avail else 0
        anchor_elo, anchor_b64 = gen_archive[resolved_anchor_gen]
        engine.set_v35_weights_b64(3, anchor_b64)

        enable_gate = step >= 2
        enforce_anchor = promoted_gen >= 10

        res = engine.train_generation(
            num_games=games_per_gen,
            search_depth=2,
            lr=lr,
            eps=eps,
            num_threads=threads,
            start_opening_cursor=cursor,
            enable_gate=enable_gate,
            anchor_gen=resolved_anchor_gen,
            anchor_elo=anchor_elo,
            enforce_anchor_win=enforce_anchor,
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
            reject_streak = 0
            last_anchor_gen = resolved_anchor_gen
            last_anchor_wr = res["anchor10WinRate"]
            last_anchor_delta = res["anchor10EloDelta"]
            last_hof_wr = res["hofWinRate"]
            last_elo = res["estimatedElo"]

            champ_b64 = engine.get_v35_weights_b64(0)
            gen_archive[promoted_gen] = (last_elo, champ_b64)

            history.append({
                "gen": promoted_gen,
                "games": total_games,
                "valLoss": res["valueLoss"],
                "polLoss": res["policyLoss"],
                "loss": res["totalLoss"],
                "winRate": res["anchor10WinRate"],
                "anchorGen": resolved_anchor_gen,
                "anchorDelta": res["anchor10EloDelta"],
                "hofWinRate": res["hofWinRate"],
                "elo": res["estimatedElo"],
                "bookEntries": res["bookEntries"],
                "promoted": True,
            })

            # Save promoted checkpoint snapshot so Gen-(N-10) anchor is permanently persisted on disk!
            snap_payload = {
                "model": "AlphaRenju-v3.5-MixNet-76K",
                "generation": promoted_gen,
                "totalTrainedGames": total_games,
                "latestElo": last_elo,
                "latestWinRate": last_anchor_wr,
                "anchorGen": resolved_anchor_gen,
                "weightsB64": champ_b64,
            }
            (cp_dir / f"v35_gen{promoted_gen:04d}_elo{last_elo}.json").write_text(
                json.dumps(snap_payload, ensure_ascii=False, separators=(",", ":")),
                encoding="utf-8",
            )

            lr = max(0.0009, round(lr * 0.96, 5))
            eps = max(0.09, round(eps * 0.96, 4))
            tag = f"PROMOTED -> Gen-{promoted_gen}"
        else:
            reject_streak += 1
            if reject_streak >= 2:
                # Anti-Plateau Cosine Warm-Restart!
                lr = min(0.0022, round(lr * 1.18, 5))
                eps = min(0.22, round(eps + 0.03, 4))
                tag = "GATE + WARM RESTART"
                reject_streak = 0
            else:
                lr = max(0.0007, round(lr * 0.90, 5))
                tag = "GATE PROTECTED"

        elapsed = time.perf_counter() - t0
        sign = "+" if res["anchor10EloDelta"] >= 0 else ""
        print(
            f"  Iter {step:02d}/{max_iters} [{elapsed:5.1f}s] {tag:20s} | "
            f"gate={res['gateWinRate']:5.1f}% vsG{resolved_anchor_gen:<2d}={res['anchor10WinRate']:5.1f}% ({sign}{res['anchor10EloDelta']:d}) "
            f"Elo={res['estimatedElo']:4d} | V={res['valueLoss']:.3f} P={res['policyLoss']:.3f} "
            f"| Book={res['bookEntries']:4d} HoF={res['hofSize']}"
        )
        if promoted_gen >= target_promoted_gens:
            break

    # Final full 52-game audit vs BOTH Gen-0 AND Gen-(max(0, N-10))!
    final_anchor_gen = max(0, promoted_gen - 10)
    avail = [g for g in gen_archive.keys() if g <= final_anchor_gen]
    final_anchor_gen = max(avail) if avail else 0
    final_anchor_elo, final_anchor_b64 = gen_archive[final_anchor_gen]
    engine.set_v35_weights_b64(3, final_anchor_b64)

    print(f"\n[Audit 1] 52-game full 26-opening match: Gen-{promoted_gen} vs Gen-{final_anchor_gen} (10-Gen Anchor)...")
    a10_wr, a10_elo, a10_diff = engine.benchmark_vs_anchor10(26, 2, final_anchor_elo)
    print(f"[Audit 1] Gen-{promoted_gen} vs Gen-{final_anchor_gen}: {a10_wr:.1f}% (Delta {a10_diff:+d} Elo -> Rolling Elo {a10_elo})")

    print(f"[Audit 2] 52-game full 26-opening match: Gen-{promoted_gen} vs Gen-0 (Original Baseline)...")
    g0_wr, g0_diff = engine.benchmark_slots(0, 1, 26, 2)
    print(f"[Audit 2] Gen-{promoted_gen} vs Gen-0: {g0_wr:.1f}% (Elo {1500 + g0_diff})")

    final_elo = max(last_elo, a10_elo)
    if history:
        history[-1]["winRate"] = a10_wr
        history[-1]["anchorGen"] = final_anchor_gen
        history[-1]["anchorDelta"] = a10_diff
        history[-1]["elo"] = final_elo

    opening_stats = [
        {"code": op["code"], "name": op["name"], "type": op["type"], "games": op_games[i], "blackWinRate": op_bwr[i]}
        for i, op in enumerate(RIF_OPENINGS)
    ]
    book_entries = engine.book_export(4096)
    champ_b64 = engine.get_v35_weights_b64(0)

    # Embed anchor10 + recent snapshots inside factory JSON so even a fresh install has Gen-(N-10) immediately!
    embedded_snaps = []
    for g in sorted(gen_archive.keys()):
        if g == final_anchor_gen or g >= max(1, promoted_gen - 2):
            embedded_snaps.append({"gen": g, "elo": gen_archive[g][0], "weightsB64": gen_archive[g][1]})

    payload = {
        "model": "AlphaRenju-v3.5-MixNet-76K",
        "arch": {
            "codebookBuckets": 128,
            "codebookDim": 32,
            "valueIn": 288,
            "valueH1": 160,
            "valueH2": 96,
            "valueOut": 3,
            "policyIn": 52,
            "policyH1": 96,
            "policyH2": 48,
            "weightCount": V35_WEIGHT_COUNT,
        },
        "engineVersion": "3.5.0-cpp20-mixnet-gen10anchor",
        "savedAt": datetime.now().isoformat(),
        "generation": max(1, promoted_gen),
        "totalTrainedGames": total_games,
        "latestValLoss": round(last_val_loss, 5),
        "latestPolLoss": round(last_pol_loss, 5),
        "latestLoss": round(last_val_loss + 0.5 * last_pol_loss, 5),
        "latestWinRate": round(a10_wr, 1),
        "anchorGen": final_anchor_gen,
        "anchorElo": final_anchor_elo,
        "anchorDelta": a10_diff,
        "vsGen0WinRate": round(g0_wr, 1),
        "latestHofWinRate": round(last_hof_wr, 1),
        "latestElo": int(final_elo),
        "hofCount": engine.hof_size(),
        "weightsB64": champ_b64,
        "gen0WeightsB64": gen0_b64,
        "genSnapshots": embedded_snaps,
        "book": book_entries,
        "trainingHistory": history,
        "openingStats": opening_stats,
    }

    models_dir = ROOT / "models"
    pretrained_path = models_dir / "alpharenju_v35_pretrained.json"
    latest_path = models_dir / "alpharenju_v35_latest.json"
    compact_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    pretrained_path.write_text(compact_json, encoding="utf-8")
    latest_path.write_text(compact_json, encoding="utf-8")

    print(f"\n[Saved] {pretrained_path} ({pretrained_path.stat().st_size:,} bytes)")
    print(f"[Saved] {latest_path} ({latest_path.stat().st_size:,} bytes)")
    print(f"[Stats] v3.5 Gen-{payload['generation']} | vs Gen-{final_anchor_gen}: {a10_wr:.1f}% ({a10_diff:+d}) | vs Gen-0: {g0_wr:.1f}% | Rolling Elo={final_elo} | Book={len(book_entries)}")


if __name__ == "__main__":
    main()
