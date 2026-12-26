"""Golden test suite & statistical SPRT / df-pn / active RL benchmark for AlphaRenju 4.0."""
from __future__ import annotations

import json
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.audio_fx import AcousticAudioFX
from app.constants import AI_PROFILES, BLACK, CELLS, EMPTY, N, RIF_OPENINGS, V4_WEIGHT_COUNT, WHITE
from app.engine_bridge import RenjuEngine, decode_weights_b64


def empty_grid() -> list[int]:
    return [EMPTY] * CELLS


def put(grid: list[int], stones: list[tuple[int, int, int]]) -> list[int]:
    for r, c, col in stones:
        grid[r * N + c] = col
    return grid


def transform_grid(grid: list[int], sym: int) -> list[int]:
    out = [EMPTY] * CELLS
    for r in range(N):
        for c in range(N):
            v = grid[r * N + c]
            if v == EMPTY:
                continue
            dx, dy = c - 7, 7 - r
            tx, ty = [
                (dx, dy), (-dy, dx), (-dx, -dy), (dy, -dx),
                (-dx, dy), (dx, -dy), (dy, dx), (-dy, -dx),
            ][sym]
            out[(7 - ty) * N + (7 + tx)] = v
    return out


class AlphaRenjuV4GoldenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = RenjuEngine()
        model_path = ROOT.parent / "models" / "alpharenju_v4_pretrained.json"
        with model_path.open("r", encoding="utf-8") as f:
            cls.factory = json.load(f)
        raw_w = decode_weights_b64(cls.factory["weightsB64"])
        assert len(raw_w) == V4_WEIGHT_COUNT * 4
        cls.engine.set_v4_weights(0, raw_w)
        cls.engine.set_v4_weights_b64(1, cls.factory["gen0WeightsB64"])
        anchor_b64 = cls.factory.get("anchorWeightsB64") or cls.factory["gen0WeightsB64"]
        cls.engine.set_v4_weights_b64(3, anchor_b64)
        cls.engine.book_import(cls.factory.get("book", []))

    def test_01_double_three_forbidden_and_segments(self) -> None:
        g = put(empty_grid(), [(7, 6, BLACK), (7, 8, BLACK), (6, 7, BLACK), (8, 7, BLACK)])
        self.assertEqual(self.engine.get_forbidden_type(g, 7, 7), 3)
        det = self.engine.get_forbidden_detail(g, 7, 7)
        self.assertEqual(det["type"], 3)
        self.assertGreaterEqual(len(det["segments"]), 2)

    def test_02_jump_double_three_forbidden(self) -> None:
        g = put(empty_grid(), [(7, 5, BLACK), (7, 8, BLACK), (6, 7, BLACK), (8, 7, BLACK)])
        self.assertEqual(self.engine.get_forbidden_type(g, 7, 7), 3)

    def test_03_single_line_double_four_forbidden(self) -> None:
        g = put(empty_grid(), [(7, 4, BLACK), (7, 6, BLACK), (7, 8, BLACK), (7, 10, BLACK)])
        self.assertEqual(self.engine.get_forbidden_type(g, 7, 7), 2)
        det = self.engine.get_forbidden_detail(g, 7, 7)
        self.assertEqual(det["type"], 2)
        self.assertEqual(len(det["segments"]), 2)

    def test_04_cross_double_four_forbidden(self) -> None:
        g = put(empty_grid(), [
            (7, 4, BLACK), (7, 5, BLACK), (7, 6, BLACK),
            (4, 7, BLACK), (5, 7, BLACK), (6, 7, BLACK),
        ])
        self.assertEqual(self.engine.get_forbidden_type(g, 7, 7), 2)

    def test_05_overline_forbidden_and_five_priority(self) -> None:
        g = put(empty_grid(), [
            (7, 5, BLACK), (7, 6, BLACK), (7, 7, BLACK), (7, 9, BLACK), (7, 10, BLACK),
            (10, 5, BLACK), (10, 6, BLACK), (10, 7, BLACK), (10, 8, BLACK),
            (9, 9, BLACK), (11, 9, BLACK),
        ])
        self.assertEqual(self.engine.get_forbidden_type(g, 7, 8), 1)
        self.assertEqual(self.engine.get_forbidden_type(g, 10, 9), 0)

    def test_06_rif_9_3_false_live_three_legal(self) -> None:
        g = put(empty_grid(), [
            (7, 6, BLACK), (7, 4, WHITE), (7, 8, BLACK),
            (6, 7, BLACK), (8, 7, BLACK),
            (5, 9, BLACK), (6, 9, BLACK), (8, 9, BLACK),
        ])
        self.assertEqual(self.engine.get_forbidden_type(g, 7, 7), 0)

    def test_07_white_overline_wins_and_black_overline_blocked(self) -> None:
        g = put(empty_grid(), [(7, 4, WHITE), (7, 5, WHITE), (7, 6, WHITE), (7, 7, WHITE), (7, 8, WHITE), (7, 9, WHITE)])
        self.assertEqual(len(self.engine.check_win(g, 7, 7, WHITE, True, False)), 6)
        g2 = put(empty_grid(), [(7, 4, BLACK), (7, 5, BLACK), (7, 6, BLACK), (7, 7, BLACK), (7, 8, BLACK), (7, 9, BLACK)])
        self.assertEqual(len(self.engine.check_win(g2, 7, 7, BLACK, True, False)), 0)

    def test_08_all_26_openings_all_8_symmetries(self) -> None:
        def tf(dx: int, dy: int, sym: int) -> tuple[int, int]:
            return [
                (dx, dy), (-dy, dx), (-dx, -dy), (dy, -dx),
                (-dx, dy), (dx, -dy), (dy, dx), (-dy, -dx),
            ][sym]

        for idx, op in enumerate(RIF_OPENINGS):
            for sym in range(8):
                wx, wy = tf(op["w2"][0], op["w2"][1], sym)
                bx, by = tf(op["b3"][0], op["b3"][1], sym)
                moves = [{"r": 7, "c": 7}, {"r": 7 - wy, "c": 7 + wx}, {"r": 7 - by, "c": 7 + bx}]
                self.assertEqual(self.engine.identify_opening(moves), idx)

    def test_09_fifth_move_symmetry_detection(self) -> None:
        g = put(empty_grid(), [(7, 7, BLACK), (6, 7, WHITE), (5, 7, BLACK), (8, 7, WHITE)])
        self.assertTrue(self.engine.are_fifth_symmetrical(g, 6, 6, 6, 8))
        self.assertFalse(self.engine.are_fifth_symmetrical(g, 6, 6, 8, 8))

    def test_10_zobrist_and_d4_canonical_8fold_invariance(self) -> None:
        g = put(empty_grid(), [(7, 7, BLACK), (6, 7, WHITE), (6, 8, BLACK), (8, 9, WHITE), (7, 9, BLACK)])
        h_ref, _ = self.engine.compute_canonical_hash(g, WHITE, True)
        for sym in range(8):
            hs, _ = self.engine.compute_canonical_hash(transform_grid(g, sym), WHITE, True)
            self.assertEqual(hs, h_ref)
        h_black, _ = self.engine.compute_canonical_hash(g, BLACK, True)
        self.assertNotEqual(h_ref, h_black)

    def test_11_mixnet_v4_130k_wdl_and_sensitivities(self) -> None:
        self.assertEqual(self.engine.weight_count(), V4_WEIGHT_COUNT)
        self.assertEqual(len(self.engine.get_v4_weights_bytes(0)), V4_WEIGHT_COUNT * 4)
        g = put(empty_grid(), [(7, 7, BLACK), (6, 7, WHITE), (6, 8, BLACK), (8, 8, WHITE), (7, 8, BLACK)])
        wb, wd, ww = self.engine.eval_wdl(g, 5, WHITE, True, 0)
        self.assertAlmostEqual(wb + wd + ww, 1.0, places=5)
        vs = self.engine.get_value_sensitivity(0)
        ps = self.engine.get_policy_sensitivity(0)
        self.assertEqual(len(vs), 16)
        self.assertEqual(len(ps), 12)
        self.assertGreater(ps[0], 0.5)
        self.assertGreater(ps[5], 0.5)

    def test_12_vcf_and_dfpn_vct_continuous_threat_solver(self) -> None:
        # 1. Black double-4 forbidden blocked in VCF/df-pn
        g_d4_b = put(empty_grid(), [
            (7, 5, BLACK), (7, 6, BLACK), (7, 7, BLACK),
            (5, 8, BLACK), (6, 8, BLACK), (8, 8, BLACK),
            (7, 4, WHITE), (4, 8, WHITE),
        ])
        self.assertEqual(self.engine.get_forbidden_type(g_d4_b, 7, 8), 2)
        self.assertEqual(len(self.engine.solve_vcf(g_d4_b, BLACK, True, 10)), 0)

        # 2. White double-4 legal VCF win
        g_d4_w = put(empty_grid(), [
            (7, 5, WHITE), (7, 6, WHITE), (7, 7, WHITE),
            (5, 8, WHITE), (6, 8, WHITE), (8, 8, WHITE),
            (7, 4, BLACK), (4, 8, BLACK),
        ])
        pv_w = self.engine.solve_vcf(g_d4_w, WHITE, True, 10)
        self.assertGreaterEqual(len(pv_w), 1)
        self.assertEqual(pv_w[0], (7, 8))

        # 3. Multi-step df-pn VCT (White live-3 -> forced block -> winning double-3 / 4-3!)
        g_vct_w = put(empty_grid(), [
            (7, 6, WHITE), (7, 7, WHITE),
            (6, 8, WHITE), (8, 8, WHITE),
            (5, 7, WHITE),
            (2, 2, BLACK), (2, 3, BLACK), (12, 12, BLACK), (12, 11, BLACK),
        ])
        pv_vct = self.engine.solve_dfpn_vct(g_vct_w, WHITE, True, 12, 30000)
        self.assertGreaterEqual(len(pv_vct), 1, "df-pn VCT failed to find forced White threat kill!")
        print(f"\n[df-pn VCT] Solved White VCT kill in {len(pv_vct)} plies: {pv_vct[:6]}")

    def test_13_proactive_sharp_clock_aware_search(self) -> None:
        g = put(empty_grid(), [
            (7, 7, BLACK), (6, 7, WHITE), (6, 8, BLACK), (8, 8, WHITE),
            (7, 8, BLACK), (7, 6, WHITE),
        ])
        self.engine.clear_tt()
        self.engine.clear_stop()
        prof = dict(AI_PROFILES["master"])
        prof["soft_time_ms"] = 850
        prof["hard_time_ms"] = 1600
        prof["style"] = 1
        t0 = time.perf_counter()
        res = self.engine.search(g, 6, BLACK, True, True, prof)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.assertIsNotNone(res["move"])
        self.assertGreaterEqual(res["depthReached"], 4)
        self.assertGreater(res["estMovesLeft"], 1.0)
        self.assertGreater(len(res["topCandidates"]), 0)
        self.assertIn("threatOwn", res["topCandidates"][0])
        print(
            f"[Benchmark v4.0] Sharp Master Search: depth={res['depthReached']}, nodes={res['nodes']:,}, "
            f"time={dt_ms:.1f}ms (ext={res['timeExtended']}), movesLeft={res['estMovesLeft']}, "
            f"PV={' -> '.join(res['pv'][:6])}"
        )

    def test_14_pentanomial_sprt_statistical_rigor(self) -> None:
        self.engine.clear_train_stop()
        # 1. Identical 73M-KataGomo Gen-0 vs Gen-0 MUST NOT falsely pass SPRT!
        self.engine.set_v4_weights(2, self.engine.get_v4_weights_bytes(0))
        sr_same = self.engine.sprt_slots(0, 2, min_pairs=26, max_pairs=26, depth=1, elo0=6.0, elo1=56.0)
        self.assertNotEqual(sr_same["verdict"], 1, f"Identical models falsely passed SPRT! {sr_same}")
        self.assertLess(sr_same["llr"], 2.94)

        # 2. 73M-KataGomo Distilled Gen-0 vs Untrained Random Net MUST decisively pass SPRT (LLR >= +2.944)!
        self.engine.v4_init_gen0(2, 0xCAFEBABE1234)
        sr_strong = self.engine.sprt_slots(0, 2, min_pairs=26, max_pairs=26, depth=2, elo0=5.0, elo1=35.0)
        self.assertEqual(sr_strong["verdict"], 1, f"73M-Gen0 failed SPRT vs Untrained Net: {sr_strong}")
        self.assertGreaterEqual(sr_strong["winrate"], 80.0)
        self.assertGreaterEqual(sr_strong["lb95"], 72.0)
        print(
            f"[SPRT Rigor] Same vs Same: WR={sr_same['winrate']}% LLR={sr_same['llr']:+.2f} verdict={sr_same['verdict']} | "
            f"73M-Gen0 vs Untrained: WR={sr_strong['winrate']}% LB95={sr_strong['lb95']}% LLR={sr_strong['llr']:+.2f} penta={sr_strong['penta']}"
        )

    def test_15_active_puct_pcr_blunder_miner_and_sprt_cycle(self) -> None:
        self.engine.clear_stop()
        self.engine.learner_reset()
        og = [10] * 26
        ob = [52.0] * 26
        t0 = time.perf_counter()
        tr = self.engine.train_generation(
            num_games=12, search_depth=1, lr=0.0014, eps=0.16,
            num_threads=6, start_opening_cursor=0, enable_gate=True,
            anchor_gen=0, anchor_elo=1500, enforce_anchor_win=False, strict_tier=0,
            opening_games=og, opening_bwr=ob,
        )
        dt = time.perf_counter() - t0
        self.assertEqual(tr["episodeGames"], 12)
        self.assertGreaterEqual(tr["sprtPairs"], 26)
        self.assertGreater(tr["replaySize"], 40)
        self.assertGreater(tr["valueLoss"], 0.0)
        self.assertGreater(tr["policyLoss"], 0.0)
        print(
            f"[Active v4.0 Cycle] 12 PUCT+PCR games + {tr['sprtPairs']*2}-game SPRT in {dt:.2f}s | "
            f"WR={tr['gateWinRate']}% LB95={tr['gateLb95']}% LLR={tr['sprtLlr']:+.2f} status={tr['sprtStatus']} shadowAge={tr['shadowAge']} | "
            f"HardBank={tr['hardBankSize']} Puz={tr['puzzlesMined']} VLoss={tr['valueLoss']:.3f} PLoss={tr['policyLoss']:.3f}"
        )

    def test_16_native_winmm_audio_engine(self) -> None:
        import os

        audio = AcousticAudioFX(ROOT / "assets" / "audio")
        try:
            allowed_backends = ("winmm_mixer", "winsound_fallback") if os.environ.get("CI") else ("winmm_mixer",)
            self.assertIn(audio.backend_name, allowed_backends)
            self.assertEqual(audio.loaded_count, 11)
            audio.set_volume(0.45)
            audio.play_stone(True)
            time.sleep(0.06)
            audio.play_stone(False)
            time.sleep(0.06)
            audio.play_chime()
            time.sleep(0.15)
        finally:
            audio.shutdown()
        print(f"[PASS] Native WinMM PCM Audio Mixer verified: backend={audio.backend_name}, loaded={audio.loaded_count}/11")

    def test_17_stop_flag_isolation_abort_guard_and_2stage_sprt(self) -> None:
        import threading

        og = [10] * 26
        ob = [52.0] * 26

        # 1. Fail-Closed Training Stop Circuit-Breaker: NEVER promote or mutate Champion when train_stop is set!
        w_before = self.engine.get_v4_weights_b64(0)
        self.engine.request_train_stop()
        tr_abort = self.engine.train_generation(
            num_games=16, search_depth=1, lr=0.0007, eps=0.16,
            num_threads=4, start_opening_cursor=0, enable_gate=True,
            anchor_gen=0, anchor_elo=1500, enforce_anchor_win=False, strict_tier=0,
            opening_games=og, opening_bwr=ob,
        )
        w_after = self.engine.get_v4_weights_b64(0)
        self.assertTrue(tr_abort["aborted"], f"Expected aborted=True on train_stop: {tr_abort}")
        self.assertFalse(tr_abort["promoted"], f"CRITICAL: Aborted cycle falsely promoted! {tr_abort}")
        self.assertEqual(tr_abort["sprtStatus"], -2)
        self.assertEqual(tr_abort["episodeGames"], 0)
        self.assertEqual(w_before, w_after, "CRITICAL: Champion weights mutated during aborted cycle!")

        # 2. Strict Stop-Flag Isolation + 2-Stage Fast-Checkin:
        #    Hammering foreground search request_stop() mid-training MUST NOT disturb background training!
        self.engine.clear_train_stop()
        self.engine.shadow_reset()
        stop_hammer_done = threading.Event()

        def hammer_search_stop() -> None:
            while not stop_hammer_done.is_set():
                self.engine.request_stop()
                time.sleep(0.02)

        th = threading.Thread(target=hammer_search_stop, daemon=True)
        th.start()
        try:
            t0 = time.perf_counter()
            tr_iso = self.engine.train_generation(
                num_games=16, search_depth=1, lr=0.0007, eps=0.16,
                num_threads=6, start_opening_cursor=0, enable_gate=True,
                anchor_gen=0, anchor_elo=1500, enforce_anchor_win=False, strict_tier=0,
                opening_games=og, opening_bwr=ob,
            )
            dt = time.perf_counter() - t0
        finally:
            stop_hammer_done.set()
            th.join(timeout=1.0)
            self.engine.clear_stop()

        self.assertFalse(tr_iso["aborted"], f"Foreground search stop bled into training! {tr_iso}")
        self.assertEqual(tr_iso["episodeGames"], 16)
        self.assertGreaterEqual(tr_iso["sprtPairs"], 13)
        print(
            f"[PASS] Stop-Isolation & Abort Guard verified: aborted_cycle_safe=True | "
            f"foreground_stop_hammer_survived=True (16g + {tr_iso['sprtPairs']*2}g 2-stage checkin in {dt:.2f}s, "
            f"WR={tr_iso['gateWinRate']}%, shadowAge={tr_iso['shadowAge']})"
        )

    def test_18_golden_anchor_anti_forgetting_loader(self):
        anchor_path = Path(__file__).resolve().parents[2] / "models" / "golden_anchor_v4.bin.z"
        self.assertTrue(anchor_path.is_file(), f"Missing offline Golden Anchor file: {anchor_path}")
        t0 = time.perf_counter()
        n = self.engine.load_golden_anchor_file(anchor_path, num_threads=4)
        ms = (time.perf_counter() - t0) * 1000.0
        self.assertEqual(n, 4096)
        self.assertEqual(self.engine.anchor_size(), 4096)
        print(f"[PASS] Pure-Python 73M Golden Anchor Reservoir loaded: {n} positions in {ms:.1f}ms (zero numpy)")


if __name__ == "__main__":
    unittest.main(verbosity=2)
