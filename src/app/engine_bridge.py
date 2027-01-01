from __future__ import annotations

import base64
import ctypes
import struct
import sys
import zlib
from pathlib import Path
from typing import Any

from .constants import CELLS, STATUS_LABELS, TRAIN_STAGE_LABELS, V4_WEIGHT_COUNT, coord_to_str


class RenjuCandidateC(ctypes.Structure):
    _fields_ = [
        ("r", ctypes.c_int32),
        ("c", ctypes.c_int32),
        ("win_prob", ctypes.c_double),
        ("policy_prior", ctypes.c_double),
        ("threat_own", ctypes.c_double),
        ("pv_len", ctypes.c_int32),
        ("pv_r", ctypes.c_int32 * 8),
        ("pv_c", ctypes.c_int32 * 8),
    ]


class RenjuSearchResultC(ctypes.Structure):
    _fields_ = [
        ("best_r", ctypes.c_int32),
        ("best_c", ctypes.c_int32),
        ("black_win_prob", ctypes.c_double),
        ("wdl_black", ctypes.c_double),
        ("wdl_draw", ctypes.c_double),
        ("wdl_white", ctypes.c_double),
        ("raw_val", ctypes.c_double),
        ("best_policy_prior", ctypes.c_double),
        ("est_moves_left", ctypes.c_double),
        ("book_hit", ctypes.c_int32),
        ("depth_reached", ctypes.c_int32),
        ("nodes", ctypes.c_int64),
        ("elapsed_ms", ctypes.c_int32),
        ("soft_budget_ms", ctypes.c_int32),
        ("hard_budget_ms", ctypes.c_int32),
        ("time_extended", ctypes.c_int32),
        ("status_code", ctypes.c_int32),
        ("pv_len", ctypes.c_int32),
        ("pv_r", ctypes.c_int32 * 16),
        ("pv_c", ctypes.c_int32 * 16),
        ("cand_count", ctypes.c_int32),
        ("candidates", RenjuCandidateC * 5),
    ]


class RenjuSearchLiveC(ctypes.Structure):
    _fields_ = [
        ("active", ctypes.c_int32),
        ("depth_reached", ctypes.c_int32),
        ("nodes", ctypes.c_int64),
        ("elapsed_ms", ctypes.c_int32),
        ("soft_budget_ms", ctypes.c_int32),
        ("hard_budget_ms", ctypes.c_int32),
        ("best_r", ctypes.c_int32),
        ("best_c", ctypes.c_int32),
    ]


class RenjuLineSegmentC(ctypes.Structure):
    _fields_ = [
        ("r1", ctypes.c_int32),
        ("c1", ctypes.c_int32),
        ("r2", ctypes.c_int32),
        ("c2", ctypes.c_int32),
        ("kind", ctypes.c_int32),
    ]


class RenjuForbiddenDetailC(ctypes.Structure):
    _fields_ = [
        ("forbidden_type", ctypes.c_int32),
        ("segment_count", ctypes.c_int32),
        ("segments", RenjuLineSegmentC * 8),
    ]


class RenjuMoveAnalysisC(ctypes.Structure):
    _fields_ = [
        ("move_index", ctypes.c_int32),
        ("black_win_prob", ctypes.c_double),
        ("winrate_drop", ctypes.c_double),
        ("best_r", ctypes.c_int32),
        ("best_c", ctypes.c_int32),
        ("missed_vcf", ctypes.c_int32),
        ("classification", ctypes.c_int32),
    ]


class RenjuTrainGenResultC(ctypes.Structure):
    _fields_ = [
        ("episode_games", ctypes.c_int32),
        ("promoted", ctypes.c_int32),
        ("sprt_status", ctypes.c_int32),
        ("shadow_age", ctypes.c_int32),
        ("sprt_llr", ctypes.c_double),
        ("sprt_lower", ctypes.c_double),
        ("sprt_upper", ctypes.c_double),
        ("sprt_pairs", ctypes.c_int32),
        ("penta", ctypes.c_int32 * 5),
        ("gate_winrate", ctypes.c_double),
        ("gate_lb95", ctypes.c_double),
        ("anchor10_winrate", ctypes.c_double),
        ("anchor10_lb95", ctypes.c_double),
        ("anchor10_pairs", ctypes.c_int32),
        ("hof_winrate", ctypes.c_double),
        ("anchor10_elo_delta", ctypes.c_int32),
        ("estimated_elo", ctypes.c_int32),
        ("value_loss", ctypes.c_double),
        ("policy_loss", ctypes.c_double),
        ("aux_loss", ctypes.c_double),
        ("total_loss", ctypes.c_double),
        ("replay_size", ctypes.c_int32),
        ("hard_bank_size", ctypes.c_int32),
        ("puzzles_mined", ctypes.c_int32),
        ("blunder_replays", ctypes.c_int32),
        ("book_entries", ctypes.c_int32),
        ("hof_size", ctypes.c_int32),
        ("opening_games", ctypes.c_int32 * 26),
        ("opening_black_wr", ctypes.c_double * 26),
        ("aborted", ctypes.c_int32),
        ("gate_elo_diff", ctypes.c_int32),
    ]


class RenjuTrainProgressC(ctypes.Structure):
    _fields_ = [
        ("done_games", ctypes.c_int32),
        ("target_games", ctypes.c_int32),
        ("opening_idx", ctypes.c_int32),
        ("move_count", ctypes.c_int32),
        ("last_winner", ctypes.c_int32),
        ("stage_code", ctypes.c_int32),
        ("last_val_loss", ctypes.c_double),
        ("last_pol_loss", ctypes.c_double),
        ("live_llr", ctypes.c_double),
        ("live_pairs", ctypes.c_int32),
        ("hard_bank_size", ctypes.c_int32),
        ("preview_grid", ctypes.c_int8 * CELLS),
    ]


class RenjuMctsStatsC(ctypes.Structure):
    _fields_ = [
        ("root_visits", ctypes.c_int32),
        ("reused_visits", ctypes.c_int32),
        ("cache_hits", ctypes.c_int32),
        ("cache_misses", ctypes.c_int32),
        ("vcf_probes", ctypes.c_int32),
        ("vcf_terminals", ctypes.c_int32),
        ("max_tree_depth", ctypes.c_int32),
        ("total_nodes", ctypes.c_int32),
    ]


class RenjuSprtResultC(ctypes.Structure):
    _fields_ = [
        ("pairs", ctypes.c_int32),
        ("penta", ctypes.c_int32 * 5),
        ("winrate", ctypes.c_double),
        ("lb95", ctypes.c_double),
        ("llr", ctypes.c_double),
        ("elo_diff", ctypes.c_int32),
        ("sprt_verdict", ctypes.c_int32),
    ]


def encode_weights_b64(raw_f32_bytes: bytes) -> str:
    """Losslessly compress 130,042 float32 weights into compact base64 (~390 KB, <5ms)."""
    return base64.b64encode(zlib.compress(raw_f32_bytes, level=6)).decode("ascii")


def decode_weights_b64(b64_text: str) -> bytes:
    raw = zlib.decompress(base64.b64decode(b64_text.encode("ascii")))
    if len(raw) != V4_WEIGHT_COUNT * 4:
        raise ValueError(f"Expected {V4_WEIGHT_COUNT * 4} bytes of v4 float32 weights, got {len(raw)}")
    return raw


def _find_engine_dll() -> Path:
    candidates: list[Path] = []
    if getattr(sys, "frozen", False):
        meipass = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
        candidates.append(meipass / "engine" / "renju_engine.dll")
        candidates.append(meipass / "renju_engine.dll")
        candidates.append(Path(sys.executable).resolve().parent / "engine" / "renju_engine.dll")
    here = Path(__file__).resolve()
    candidates.append(here.parents[1] / "engine" / "renju_engine.dll")
    candidates.append(here.parents[2] / "src" / "engine" / "renju_engine.dll")
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(f"未找到原生引擎动态库 renju_engine.dll，搜索路径: {candidates}")


class RenjuEngine:
    """Thread-safe ctypes wrapper around the AlphaRenju 4.0 C++20 MixNet-dwconv3x3 + df-pn + SPRT DLL."""

    def __init__(self, dll_path: Path | None = None) -> None:
        self.dll_path = dll_path or _find_engine_dll()
        self._lib = ctypes.CDLL(str(self.dll_path))
        self._bind_signatures()
        self._lib.renju_init()

    def _bind_signatures(self) -> None:
        L = self._lib
        i8p = ctypes.POINTER(ctypes.c_int8)
        i32p = ctypes.POINTER(ctypes.c_int32)
        u64p = ctypes.POINTER(ctypes.c_uint64)
        fp = ctypes.POINTER(ctypes.c_float)
        dp = ctypes.POINTER(ctypes.c_double)

        L.renju_init.argtypes = []
        L.renju_clear_tt.argtypes = []
        L.renju_request_stop.argtypes = []
        L.renju_clear_stop.argtypes = []
        L.renju_request_train_stop.argtypes = []
        L.renju_clear_train_stop.argtypes = []

        L.renju_get_forbidden_type.argtypes = [i8p, ctypes.c_int32, ctypes.c_int32]
        L.renju_get_forbidden_type.restype = ctypes.c_int32
        L.renju_get_forbidden_detail.argtypes = [i8p, ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(RenjuForbiddenDetailC)]
        L.renju_get_all_forbidden.argtypes = [i8p, i8p]
        L.renju_get_all_forbidden_batch.argtypes = [i8p, ctypes.c_int32, i8p, ctypes.c_int32]
        L.renju_find_immediate_batch.argtypes = [i8p, i8p, i8p, ctypes.c_int32, ctypes.c_int32, i32p, i32p, i32p]

        L.renju_check_win.argtypes = [i8p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, i32p, i32p]
        L.renju_check_win.restype = ctypes.c_int32
        L.renju_identify_opening.argtypes = [i32p, i32p, ctypes.c_int32]
        L.renju_identify_opening.restype = ctypes.c_int32
        L.renju_are_fifth_symmetrical.argtypes = [i8p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
        L.renju_are_fifth_symmetrical.restype = ctypes.c_int32
        L.renju_compute_hash.argtypes = [i8p, ctypes.c_int32, ctypes.c_int32]
        L.renju_compute_hash.restype = ctypes.c_uint64
        L.renju_compute_canonical_hash.argtypes = [i8p, ctypes.c_int32, ctypes.c_int32, i32p]
        L.renju_compute_canonical_hash.restype = ctypes.c_uint64

        L.renju_v4_weight_count.argtypes = []
        L.renju_v4_weight_count.restype = ctypes.c_int32
        L.renju_v4_init_gen0.argtypes = [ctypes.c_int32, ctypes.c_uint64]
        L.renju_v4_set_weights.argtypes = [ctypes.c_int32, fp]
        L.renju_v4_get_weights.argtypes = [ctypes.c_int32, fp]
        L.renju_v4_eval_wdl.argtypes = [i8p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, dp]
        L.renju_eval_position.argtypes = [i8p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
        L.renju_eval_position.restype = ctypes.c_double
        L.renju_v4_get_value_sensitivity.argtypes = [ctypes.c_int32, dp]
        L.renju_v4_get_policy_sensitivity.argtypes = [ctypes.c_int32, dp]

        L.renju_hof_clear.argtypes = []
        L.renju_hof_push.argtypes = [fp]
        L.renju_hof_size.argtypes = []
        L.renju_hof_size.restype = ctypes.c_int32

        L.renju_book_clear.argtypes = []
        L.renju_book_size.argtypes = []
        L.renju_book_size.restype = ctypes.c_int32
        L.renju_book_export.argtypes = [u64p, i32p, i32p, dp, ctypes.c_int32]
        L.renju_book_export.restype = ctypes.c_int32
        L.renju_book_import.argtypes = [u64p, i32p, i32p, dp, ctypes.c_int32]
        if hasattr(L, "renju_book_merge"):
            L.renju_book_merge.argtypes = [u64p, i32p, i32p, dp, ctypes.c_int32]
        L.renju_book_lookup.argtypes = [i8p, ctypes.c_int32, ctypes.c_int32, i32p, dp, i32p]
        L.renju_book_lookup.restype = ctypes.c_int32
        L.renju_book_record.argtypes = [i8p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_double]

        L.renju_search.argtypes = [
            i8p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.POINTER(RenjuSearchResultC),
        ]
        L.renju_get_search_live.argtypes = [ctypes.POINTER(RenjuSearchLiveC)]

        L.renju_solve_vcf.argtypes = [i8p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, i32p, i32p, ctypes.c_int32]
        L.renju_solve_vcf.restype = ctypes.c_int32
        L.renju_solve_dfpn_vct.argtypes = [i8p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, i32p, i32p, ctypes.c_int32]
        L.renju_solve_dfpn_vct.restype = ctypes.c_int32
        if hasattr(L, "renju_get_tactical_hotspots"):
            L.renju_get_tactical_hotspots.argtypes = [i8p, ctypes.c_int32, ctypes.c_int32, i32p, ctypes.c_int32]
            L.renju_get_tactical_hotspots.restype = ctypes.c_int32
        if hasattr(L, "renju_solve_vcf_ex"):
            L.renju_solve_vcf_ex.argtypes = [i8p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, i32p, i32p, ctypes.c_int32]
            L.renju_solve_vcf_ex.restype = ctypes.c_int32
        if hasattr(L, "renju_solve_dfpn_vct_ex"):
            L.renju_solve_dfpn_vct_ex.argtypes = [i8p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, i32p, i32p, ctypes.c_int32]
            L.renju_solve_dfpn_vct_ex.restype = ctypes.c_int32
        if hasattr(L, "renju_mcts_create"):
            L.renju_mcts_create.argtypes = [ctypes.c_int32]
            L.renju_mcts_create.restype = ctypes.c_int32
            L.renju_mcts_destroy.argtypes = [ctypes.c_int32]
            L.renju_mcts_reset.argtypes = [ctypes.c_int32, ctypes.c_int32]
            L.renju_mcts_begin.argtypes = [
                ctypes.c_int32, i8p, ctypes.c_int32, ctypes.c_int32,
                ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64,
                ctypes.c_int32, ctypes.c_int32, ctypes.c_double, ctypes.c_double, ctypes.c_int32,
            ]
            L.renju_mcts_begin.restype = ctypes.c_int32
            L.renju_mcts_filter_root.argtypes = [ctypes.c_int32, i32p, ctypes.c_int32, i32p, ctypes.c_int32]
            L.renju_mcts_collect_batch.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, fp, i8p]
            L.renju_mcts_collect_batch.restype = ctypes.c_int32
            L.renju_mcts_submit_batch.argtypes = [ctypes.c_int32, ctypes.c_int32, fp, fp, fp]
            L.renju_mcts_should_extend.argtypes = [ctypes.c_int32]
            L.renju_mcts_should_extend.restype = ctypes.c_int32
            L.renju_mcts_extract.argtypes = [
                ctypes.c_int32, ctypes.c_int32,
                ctypes.POINTER(RenjuSearchResultC), ctypes.POINTER(RenjuMctsStatsC),
            ]
            L.renju_encode_boards_16.argtypes = [i8p, i8p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, fp]
        if hasattr(L, "renju_nnue_load_file"):
            L.renju_nnue_load_file.argtypes = [ctypes.c_char_p]
            L.renju_nnue_load_file.restype = ctypes.c_int32
            L.renju_nnue_load_bytes.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            L.renju_nnue_load_bytes.restype = ctypes.c_int32
            L.renju_nnue_is_loaded.argtypes = [ctypes.c_int32]
            L.renju_nnue_is_loaded.restype = ctypes.c_int32
            L.renju_nnue_eval.argtypes = [i8p, ctypes.c_int32, ctypes.c_int32, dp, fp]
            L.renju_nnue_search.argtypes = [
                i8p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(RenjuSearchResultC),
            ]

        L.renju_analyze_game.argtypes = [
            i32p, i32p, i32p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.POINTER(RenjuMoveAnalysisC),
        ]
        L.renju_analyze_game.restype = ctypes.c_int32

        L.renju_learner_reset.argtypes = []
        L.renju_shadow_reset.argtypes = []
        L.renju_learner_buffer_size.argtypes = []
        L.renju_learner_buffer_size.restype = ctypes.c_int32
        L.renju_hard_bank_size.argtypes = []
        L.renju_hard_bank_size.restype = ctypes.c_int32

        L.renju_v4_distill_game.argtypes = [
            i32p, i32p, i32p, dp, dp, dp,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_double, ctypes.c_int32,
        ]
        L.renju_v4_distill_game.restype = ctypes.c_double

        L.renju_v4_distill_batch.argtypes = [
            i8p, i32p, fp, i32p, fp,
            ctypes.c_int32, ctypes.c_double, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            dp, dp, dp,
        ]
        if hasattr(L, "renju_v4_distill_batch_rule"):
            L.renju_v4_distill_batch_rule.argtypes = [
                i8p, i32p, fp, i32p, fp,
                ctypes.c_int32, ctypes.c_int32, ctypes.c_double, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                dp, dp, dp,
            ]
        L.renju_v4_eval_distill_batch.argtypes = [
            ctypes.c_int32, i8p, i32p, fp, i32p, fp, ctypes.c_int32,
            dp, dp, dp, dp,
        ]
        if hasattr(L, "renju_v4_eval_distill_batch_rule"):
            L.renju_v4_eval_distill_batch_rule.argtypes = [
                ctypes.c_int32, i8p, i32p, fp, i32p, fp, ctypes.c_int32, ctypes.c_int32,
                dp, dp, dp, dp,
            ]
        L.renju_v4_load_anchor_batch.argtypes = [
            i8p, i32p, fp, i32p, fp, ctypes.c_int32, ctypes.c_int32,
        ]
        L.renju_v4_load_anchor_batch.restype = ctypes.c_int32
        L.renju_v4_anchor_size.argtypes = []
        L.renju_v4_anchor_size.restype = ctypes.c_int32

        L.renju_learn_from_game.argtypes = [
            i32p, i32p, i32p, dp, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_double, ctypes.c_int32, ctypes.c_int32, i32p, dp,
        ]
        L.renju_learn_from_game.restype = ctypes.c_double

        L.renju_train_generation.argtypes = [
            ctypes.c_int32, ctypes.c_int32, ctypes.c_double, ctypes.c_double,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            i32p, dp, ctypes.POINTER(RenjuTrainGenResultC),
        ]
        L.renju_get_train_progress.argtypes = [ctypes.POINTER(RenjuTrainProgressC)]

        L.renju_sprt_slots.argtypes = [
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_double, ctypes.c_double, ctypes.POINTER(RenjuSprtResultC),
        ]
        L.renju_benchmark_slots.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, i32p]
        L.renju_benchmark_slots.restype = ctypes.c_double
        L.renju_benchmark_vs_anchor10.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, i32p, i32p]
        L.renju_benchmark_vs_anchor10.restype = ctypes.c_double

    @staticmethod
    def _to_grid_c(grid: list[int] | bytearray) -> ctypes.Array:
        arr = (ctypes.c_int8 * CELLS)()
        for i in range(CELLS):
            arr[i] = grid[i]
        return arr

    @staticmethod
    def _to_f32_buf(weights: bytes | bytearray | list[float]) -> ctypes.Array:
        if isinstance(weights, (bytes, bytearray)):
            if len(weights) != V4_WEIGHT_COUNT * 4:
                raise ValueError(f"Expected {V4_WEIGHT_COUNT * 4} bytes, got {len(weights)}")
            return (ctypes.c_float * V4_WEIGHT_COUNT).from_buffer_copy(weights)
        if len(weights) != V4_WEIGHT_COUNT:
            raise ValueError(f"Expected {V4_WEIGHT_COUNT} float weights, got {len(weights)}")
        return (ctypes.c_float * V4_WEIGHT_COUNT)(*[float(v) for v in weights])

    def clear_tt(self) -> None:
        self._lib.renju_clear_tt()

    def request_stop(self) -> None:
        self._lib.renju_request_stop()

    def clear_stop(self) -> None:
        self._lib.renju_clear_stop()

    def request_train_stop(self) -> None:
        self._lib.renju_request_train_stop()

    def clear_train_stop(self) -> None:
        self._lib.renju_clear_train_stop()

    def get_forbidden_type(self, grid: list[int], r: int, c: int) -> int:
        return int(self._lib.renju_get_forbidden_type(self._to_grid_c(grid), r, c))

    def get_forbidden_detail(self, grid: list[int], r: int, c: int) -> dict[str, Any]:
        det = RenjuForbiddenDetailC()
        self._lib.renju_get_forbidden_detail(self._to_grid_c(grid), r, c, ctypes.byref(det))
        segs = []
        for i in range(det.segment_count):
            s = det.segments[i]
            segs.append({"r1": int(s.r1), "c1": int(s.c1), "r2": int(s.r2), "c2": int(s.c2), "kind": int(s.kind)})
        return {"type": int(det.forbidden_type), "segments": segs}

    def get_all_forbidden(self, grid: list[int]) -> list[int]:
        out = (ctypes.c_int8 * CELLS)()
        self._lib.renju_get_all_forbidden(self._to_grid_c(grid), out)
        return [int(out[i]) for i in range(CELLS)]

    def get_all_forbidden_batch_np(self, grids_i8_2d: Any, num_threads: int = 8) -> Any:
        """Compute exact RIF forbidden maps for (B, 225) int8 numpy array via multi-threaded C++."""
        import numpy as np  # type: ignore

        g = np.ascontiguousarray(grids_i8_2d, dtype=np.int8)
        b = int(g.shape[0])
        out = np.zeros((b, CELLS), dtype=np.int8)
        self._lib.renju_get_all_forbidden_batch(
            g.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            b,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            max(1, int(num_threads)),
        )
        return out

    def nnue_load_file(self, path: str | Path) -> int:
        if not hasattr(self._lib, "renju_nnue_load_file"):
            return 0
        raw = Path(path).read_bytes()
        buf = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
        return int(self._lib.renju_nnue_load_bytes(buf, len(raw)))

    def nnue_is_loaded(self, renju_rule: bool = True) -> bool:
        if not hasattr(self._lib, "renju_nnue_is_loaded"):
            return False
        return bool(self._lib.renju_nnue_is_loaded(1 if renju_rule else 0))

    def nnue_eval(self, grid: list[int] | Any, turn: int, renju_rule: bool = True) -> tuple[tuple[float, float, float], Any]:
        import numpy as np  # type: ignore

        wdl = (ctypes.c_double * 3)()
        pol = np.empty((CELLS,), dtype=np.float32)
        self._lib.renju_nnue_eval(
            self._to_grid_c(grid), int(turn), 1 if renju_rule else 0,
            wdl, pol.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return (float(wdl[0]), float(wdl[1]), float(wdl[2])), pol

    def find_immediate_batch_np(
        self, grids_i8_2d: Any, turns_i8_1d: Any, forbs_i8_2d: Any | None = None, renju_rule: bool = True
    ) -> tuple[Any, Any, Any]:
        """300x faster C++20 immediate-5 win & must-block-4 detector for (B, 225) boards (<0.08ms for B=40)."""
        import numpy as np  # type: ignore

        g = np.ascontiguousarray(grids_i8_2d, dtype=np.int8)
        t = np.ascontiguousarray(turns_i8_1d, dtype=np.int8)
        b = int(g.shape[0])
        out_win = np.full((b,), -1, dtype=np.int32)
        out_blk = np.full((b,), -1, dtype=np.int32)
        out_cnt = np.zeros((b,), dtype=np.int32)
        f_ptr = None
        if forbs_i8_2d is not None:
            f = np.ascontiguousarray(forbs_i8_2d, dtype=np.int8)
            f_ptr = f.ctypes.data_as(ctypes.POINTER(ctypes.c_int8))
        self._lib.renju_find_immediate_batch(
            g.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            t.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            f_ptr,
            b,
            1 if renju_rule else 0,
            out_win.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_blk.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_cnt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return out

    def nnue_load_file(self, path: str | Path) -> int:
        if not hasattr(self._lib, "renju_nnue_load_file"):
            return 0
        raw = Path(path).read_bytes()
        buf = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
        return int(self._lib.renju_nnue_load_bytes(buf, len(raw)))

    def nnue_is_loaded(self, renju_rule: bool = True) -> bool:
        if not hasattr(self._lib, "renju_nnue_is_loaded"):
            return False
        return bool(self._lib.renju_nnue_is_loaded(1 if renju_rule else 0))

    def nnue_eval(self, grid: list[int] | Any, turn: int, renju_rule: bool = True) -> tuple[tuple[float, float, float], Any]:
        import numpy as np  # type: ignore

        wdl = (ctypes.c_double * 3)()
        pol = np.empty((CELLS,), dtype=np.float32)
        self._lib.renju_nnue_eval(
            self._to_grid_c(grid), int(turn), 1 if renju_rule else 0,
            wdl, pol.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return (float(wdl[0]), float(wdl[1]), float(wdl[2])), pol_win, out_blk, out_cnt

    def book_lookup(self, grid: list[int] | Any, turn: int, renju_rule: bool = True) -> tuple[bool, int, float, int]:
        pos = ctypes.c_int32(-1)
        sc = ctypes.c_double(0.5)
        vis = ctypes.c_int32(0)
        hit = bool(self._lib.renju_book_lookup(
            self._to_grid_c(grid), int(turn), 1 if renju_rule else 0,
            ctypes.byref(pos), ctypes.byref(sc), ctypes.byref(vis),
        ))
        return (hit, int(pos.value), float(sc.value), int(vis.value))

    def book_record(self, grid: list[int] | Any, turn: int, pos: int, score: float, renju_rule: bool = True) -> None:
        self._lib.renju_book_record(self._to_grid_c(grid), int(turn), 1 if renju_rule else 0, int(pos), float(score))

    def check_win(self, grid: list[int], r: int, c: int, color: int, renju_rule: bool, exact_five_only: bool = False) -> list[tuple[int, int]]:
        out_r = (ctypes.c_int32 * 15)()
        out_c = (ctypes.c_int32 * 15)()
        length = int(self._lib.renju_check_win(
            self._to_grid_c(grid), r, c, color, 1 if renju_rule else 0, 1 if exact_five_only else 0, out_r, out_c
        ))
        return [(int(out_r[i]), int(out_c[i])) for i in range(length)]

    def identify_opening(self, moves: list[dict[str, Any]]) -> int:
        if len(moves) < 3:
            return -1
        mr = (ctypes.c_int32 * 3)(moves[0]["r"], moves[1]["r"], moves[2]["r"])
        mc = (ctypes.c_int32 * 3)(moves[0]["c"], moves[1]["c"], moves[2]["c"])
        return int(self._lib.renju_identify_opening(mr, mc, 3))

    def are_fifth_symmetrical(self, grid: list[int], r1: int, c1: int, r2: int, c2: int) -> bool:
        return bool(self._lib.renju_are_fifth_symmetrical(self._to_grid_c(grid), r1, c1, r2, c2))

    def compute_hash(self, grid: list[int], turn: int, renju_rule: bool) -> int:
        return int(self._lib.renju_compute_hash(self._to_grid_c(grid), turn, 1 if renju_rule else 0))

    def compute_canonical_hash(self, grid: list[int], turn: int, renju_rule: bool) -> tuple[int, int]:
        sym = ctypes.c_int32(0)
        h = int(self._lib.renju_compute_canonical_hash(self._to_grid_c(grid), turn, 1 if renju_rule else 0, ctypes.byref(sym)))
        return h, int(sym.value)

    # ------------------------------------------------------------------
    # AlphaRenju 4.0 MixNet-dwconv3x3 Weights, WDL, Sensitivity, HoF & Book
    # ------------------------------------------------------------------
    def weight_count(self) -> int:
        return int(self._lib.renju_v4_weight_count())

    def v4_init_gen0(self, slot: int = 1, seed: int = 0xA1FA40001234) -> None:
        self._lib.renju_v4_init_gen0(int(slot), int(seed))

    def set_v4_weights(self, slot: int, weights: bytes | bytearray | list[float]) -> None:
        self._lib.renju_v4_set_weights(int(slot), self._to_f32_buf(weights))

    def set_v4_weights_b64(self, slot: int, b64_text: str) -> None:
        self.set_v4_weights(slot, decode_weights_b64(b64_text))

    def get_v4_weights_bytes(self, slot: int = 0) -> bytes:
        buf = (ctypes.c_float * V4_WEIGHT_COUNT)()
        self._lib.renju_v4_get_weights(int(slot), buf)
        return bytes(buf)

    def get_v4_weights_b64(self, slot: int = 0) -> str:
        return encode_weights_b64(self.get_v4_weights_bytes(slot))

    def eval_wdl(self, grid: list[int], move_count: int, turn: int, renju_rule: bool, slot: int = 0) -> tuple[float, float, float]:
        out = (ctypes.c_double * 3)()
        self._lib.renju_v4_eval_wdl(self._to_grid_c(grid), move_count, turn, 1 if renju_rule else 0, int(slot), out)
        return (float(out[0]), float(out[1]), float(out[2]))

    def eval_position(self, grid: list[int], move_count: int, turn: int, renju_rule: bool, slot: int = 0) -> float:
        return float(self._lib.renju_eval_position(self._to_grid_c(grid), move_count, turn, 1 if renju_rule else 0, int(slot)))

    def get_value_sensitivity(self, slot: int = 0) -> list[float]:
        out = (ctypes.c_double * 16)()
        self._lib.renju_v4_get_value_sensitivity(int(slot), out)
        return [round(float(out[i]), 4) for i in range(16)]

    def get_policy_sensitivity(self, slot: int = 0) -> list[float]:
        out = (ctypes.c_double * 12)()
        self._lib.renju_v4_get_policy_sensitivity(int(slot), out)
        return [round(float(out[i]), 4) for i in range(12)]

    def hof_clear(self) -> None:
        self._lib.renju_hof_clear()

    def hof_push(self, weights: bytes | bytearray | list[float]) -> None:
        self._lib.renju_hof_push(self._to_f32_buf(weights))

    def hof_push_b64(self, b64_text: str) -> None:
        self.hof_push(decode_weights_b64(b64_text))

    def hof_size(self) -> int:
        return int(self._lib.renju_hof_size())

    def book_clear(self) -> None:
        self._lib.renju_book_clear()

    def book_size(self) -> int:
        return int(self._lib.renju_book_size())

    def book_export(self, max_entries: int = 12000) -> list[dict[str, Any]]:
        n_max = max(1, min(max_entries, 24000))
        keys = (ctypes.c_uint64 * n_max)()
        pos = (ctypes.c_int32 * n_max)()
        visits = (ctypes.c_int32 * n_max)()
        scores = (ctypes.c_double * n_max)()
        cnt = int(self._lib.renju_book_export(keys, pos, visits, scores, n_max))
        return [
            {"k": f"{int(keys[i]):016x}", "p": int(pos[i]), "v": int(visits[i]), "s": round(float(scores[i]), 4)}
            for i in range(cnt)
        ]

    def book_import(self, entries: list[dict[str, Any]]) -> None:
        if not entries:
            self.book_clear()
            return
        valid = []
        for e in entries[:24000]:
            try:
                k_val = int(e["k"], 16) if isinstance(e["k"], str) else int(e["k"])
                valid.append((k_val, int(e["p"]), int(e["v"]), float(e["s"])))
            except Exception:
                continue
        n = len(valid)
        if n == 0:
            self.book_clear()
            return
        keys = (ctypes.c_uint64 * n)(*[v[0] for v in valid])
        pos = (ctypes.c_int32 * n)(*[v[1] for v in valid])
        visits = (ctypes.c_int32 * n)(*[v[2] for v in valid])
        scores = (ctypes.c_double * n)(*[v[3] for v in valid])
        self._lib.renju_book_import(keys, pos, visits, scores, n)

    def book_merge(self, entries: list[dict[str, Any]]) -> None:
        if not entries or not hasattr(self._lib, "renju_book_merge"):
            return
        valid = []
        for e in entries[:24000]:
            try:
                k_val = int(e["k"], 16) if isinstance(e["k"], str) else int(e["k"])
                valid.append((k_val, int(e["p"]), int(e["v"]), float(e["s"])))
            except Exception:
                continue
        n = len(valid)
        if n == 0:
            return
        keys = (ctypes.c_uint64 * n)(*[v[0] for v in valid])
        pos = (ctypes.c_int32 * n)(*[v[1] for v in valid])
        visits = (ctypes.c_int32 * n)(*[v[2] for v in valid])
        scores = (ctypes.c_double * n)(*[v[3] for v in valid])
        self._lib.renju_book_merge(keys, pos, visits, scores, n)

    # ------------------------------------------------------------------
    # Clock-Aware Deep Search, df-pn VCT/VCF & Live Telemetry
    # ------------------------------------------------------------------
    def solve_vcf(
        self, grid: list[int], attacker: int, renju_rule: bool, max_plies: int = 16, max_nodes: int = 40000, exact_five_only: bool = False
    ) -> list[tuple[int, int]]:
        out_r = (ctypes.c_int32 * 32)()
        out_c = (ctypes.c_int32 * 32)()
        if hasattr(self._lib, "renju_solve_vcf_ex"):
            n = int(self._lib.renju_solve_vcf_ex(
                self._to_grid_c(grid), attacker, 1 if renju_rule else 0, 1 if exact_five_only else 0,
                max_plies, max_nodes, out_r, out_c, 32,
            ))
        else:
            n = int(self._lib.renju_solve_vcf(
                self._to_grid_c(grid), attacker, 1 if renju_rule else 0, max_plies, max_nodes, out_r, out_c, 32
            ))
        return [(int(out_r[i]), int(out_c[i])) for i in range(n)]

    def solve_dfpn_vct(
        self, grid: list[int], attacker: int, renju_rule: bool, max_plies: int = 24, max_nodes: int = 65000, exact_five_only: bool = False
    ) -> list[tuple[int, int]]:
        out_r = (ctypes.c_int32 * 32)()
        out_c = (ctypes.c_int32 * 32)()
        if hasattr(self._lib, "renju_solve_dfpn_vct_ex"):
            n = int(self._lib.renju_solve_dfpn_vct_ex(
                self._to_grid_c(grid), attacker, 1 if renju_rule else 0, 1 if exact_five_only else 0,
                max_plies, max_nodes, out_r, out_c, 32,
            ))
        else:
            n = int(self._lib.renju_solve_dfpn_vct(
                self._to_grid_c(grid), attacker, 1 if renju_rule else 0, max_plies, max_nodes, out_r, out_c, 32
            ))
        return [(int(out_r[i]), int(out_c[i])) for i in range(n)]

    # ------------------------------------------------------------------
    # AlphaRenju 7.0 Apex: Native C++20 Batched DAG-MCTS + 8-Fold NN Cache
    # ------------------------------------------------------------------
    def has_native_mcts(self) -> bool:
        return hasattr(self._lib, "renju_mcts_create")

    def mcts_create(self, cache_pow2: int = 16) -> int:
        return int(self._lib.renju_mcts_create(int(cache_pow2)))

    def mcts_destroy(self, handle: int) -> None:
        if handle > 0 and hasattr(self._lib, "renju_mcts_destroy"):
            self._lib.renju_mcts_destroy(int(handle))

    def mcts_reset(self, handle: int, clear_cache: bool = False) -> None:
        if handle > 0:
            self._lib.renju_mcts_reset(int(handle), 1 if clear_cache else 0)

    def mcts_begin(
        self,
        handle: int,
        grid: list[int] | Any,
        move_count: int,
        turn: int,
        renju_rule: bool,
        exact_five_only: bool,
        freestyle_stm: bool,
        model_sig: int,
        style_code: int = 1,
        root_width: int = 20,
        c_puct: float = 1.60,
        fpu_reduction: float = 0.22,
        enable_tree_vcf: bool = True,
    ) -> int:
        return int(self._lib.renju_mcts_begin(
            int(handle),
            self._to_grid_c(grid),
            int(move_count),
            int(turn),
            1 if renju_rule else 0,
            1 if exact_five_only else 0,
            1 if freestyle_stm else 0,
            ctypes.c_uint64(model_sig & 0xFFFFFFFFFFFFFFFF),
            int(style_code),
            int(root_width),
            float(c_puct),
            float(fpu_reduction),
            1 if enable_tree_vcf else 0,
        ))

    def mcts_filter_root(
        self, handle: int, allowed_moves: list[int] | None, inject_moves: list[int] | None
    ) -> None:
        a_arr = (ctypes.c_int32 * len(allowed_moves))(*allowed_moves) if allowed_moves else None
        i_arr = (ctypes.c_int32 * len(inject_moves))(*inject_moves) if inject_moves else None
        self._lib.renju_mcts_filter_root(
            int(handle),
            a_arr,
            len(allowed_moves) if allowed_moves else 0,
            i_arr,
            len(inject_moves) if inject_moves else 0,
        )

    def mcts_collect_batch_np(
        self, handle: int, max_batch: int, max_total_steps: int, out_x16_f32: Any, out_turns_i8: Any
    ) -> int:
        return int(self._lib.renju_mcts_collect_batch(
            int(handle),
            int(max_batch),
            int(max_total_steps),
            out_x16_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_turns_i8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        ))

    def mcts_submit_batch_np(
        self, handle: int, batch_n: int, pol_probs_f32: Any, wdl_black_f32: Any, moves_left_f32: Any
    ) -> None:
        import numpy as np  # type: ignore

        p = np.ascontiguousarray(pol_probs_f32, dtype=np.float32)
        w = np.ascontiguousarray(wdl_black_f32, dtype=np.float32)
        m = np.ascontiguousarray(moves_left_f32, dtype=np.float32)
        self._lib.renju_mcts_submit_batch(
            int(handle),
            int(batch_n),
            p.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            m.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )

    def mcts_should_extend(self, handle: int) -> bool:
        return bool(self._lib.renju_mcts_should_extend(int(handle)))

    def mcts_extract(self, handle: int, jitter: int = 0) -> tuple[RenjuSearchResultC, dict[str, int]]:
        res = RenjuSearchResultC()
        st = RenjuMctsStatsC()
        self._lib.renju_mcts_extract(int(handle), int(jitter), ctypes.byref(res), ctypes.byref(st))
        stats = {
            "rootVisits": int(st.root_visits),
            "reusedVisits": int(st.reused_visits),
            "cacheHits": int(st.cache_hits),
            "cacheMisses": int(st.cache_misses),
            "vcfProbes": int(st.vcf_probes),
            "vcfTerminals": int(st.vcf_terminals),
            "maxTreeDepth": int(st.max_tree_depth),
            "totalNodes": int(st.total_nodes),
        }
        return res, stats

    def encode_boards_16_cpp(self, grids_i8_2d: Any, turns_i8_1d: Any, renju_rule: bool, freestyle_stm: bool) -> Any:
        import numpy as np  # type: ignore

        g = np.ascontiguousarray(grids_i8_2d, dtype=np.int8)
        if g.ndim == 1:
            g = g[None, :]
        t = np.ascontiguousarray(turns_i8_1d, dtype=np.int8).reshape(-1)
        b = int(g.shape[0])
        out = np.empty((b, 16, 15, 15), dtype=np.float32)
        self._lib.renju_encode_boards_16(
            g.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            t.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            b,
            1 if renju_rule else 0,
            1 if freestyle_stm else 0,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return out

    def nnue_load_file(self, path: str | Path) -> int:
        if not hasattr(self._lib, "renju_nnue_load_file"):
            return 0
        raw = Path(path).read_bytes()
        buf = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
        return int(self._lib.renju_nnue_load_bytes(buf, len(raw)))

    def nnue_is_loaded(self, renju_rule: bool = True) -> bool:
        if not hasattr(self._lib, "renju_nnue_is_loaded"):
            return False
        return bool(self._lib.renju_nnue_is_loaded(1 if renju_rule else 0))

    def nnue_eval(self, grid: list[int] | Any, turn: int, renju_rule: bool = True) -> tuple[tuple[float, float, float], Any]:
        import numpy as np  # type: ignore

        wdl = (ctypes.c_double * 3)()
        pol = np.empty((CELLS,), dtype=np.float32)
        self._lib.renju_nnue_eval(
            self._to_grid_c(grid), int(turn), 1 if renju_rule else 0,
            wdl, pol.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return (float(wdl[0]), float(wdl[1]), float(wdl[2])), pol

    def get_tactical_hotspots(self, grid: list[int], color: int, renju_rule: bool, max_out: int = 8) -> list[int]:
        if not hasattr(self._lib, "renju_get_tactical_hotspots"):
            return []
        cap = max(1, min(24, int(max_out)))
        out = (ctypes.c_int32 * cap)()
        n = int(self._lib.renju_get_tactical_hotspots(
            self._to_grid_c(grid), int(color), 1 if renju_rule else 0, out, cap
        ))
        return [int(out[i]) for i in range(n)]

    def get_search_live(self) -> dict[str, Any]:
        lv = RenjuSearchLiveC()
        self._lib.renju_get_search_live(ctypes.byref(lv))
        return {
            "active": bool(lv.active),
            "depthReached": int(lv.depth_reached),
            "nodes": int(lv.nodes),
            "elapsedMs": int(lv.elapsed_ms),
            "softBudgetMs": int(lv.soft_budget_ms),
            "hardBudgetMs": int(lv.hard_budget_ms),
            "bestCoord": coord_to_str(int(lv.best_r), int(lv.best_c)) if lv.best_r >= 0 else "-",
        }

    def search(
        self,
        grid: list[int],
        move_count: int,
        color: int,
        renju_rule: bool,
        require_center_first: bool,
        profile: dict[str, Any],
    ) -> dict[str, Any]:
        res = RenjuSearchResultC()
        net_slot = int(profile.get("net_slot", profile.get("use_gen0", 0)))
        soft_ms = int(profile.get("soft_time_ms", profile.get("time_budget_ms", 1200)))
        hard_ms = int(profile.get("hard_time_ms", max(soft_ms, int(soft_ms * 1.8))))
        self._lib.renju_search(
            self._to_grid_c(grid),
            move_count,
            color,
            1 if renju_rule else 0,
            1 if require_center_first else 0,
            int(profile.get("max_depth", 8)),
            int(profile.get("width", 14)),
            int(profile.get("vcf_plies", 18)),
            int(profile.get("vct_plies", 14)),
            soft_ms,
            hard_ms,
            int(profile.get("style", 1)),
            net_slot,
            int(profile.get("jitter", 0)),
            ctypes.byref(res),
        )
        pv_coords = [(int(res.pv_r[i]), int(res.pv_c[i])) for i in range(res.pv_len)]
        pv_strs = [coord_to_str(r, c) for r, c in pv_coords]
        candidates = []
        for i in range(res.cand_count):
            c_item = res.candidates[i]
            cpv = [{"r": int(c_item.pv_r[k]), "c": int(c_item.pv_c[k])} for k in range(c_item.pv_len)]
            candidates.append({
                "r": int(c_item.r),
                "c": int(c_item.c),
                "coord": coord_to_str(int(c_item.r), int(c_item.c)),
                "winProb": round(float(c_item.win_prob), 4),
                "policyPrior": round(float(c_item.policy_prior), 4),
                "threatOwn": round(float(c_item.threat_own), 4),
                "pv": cpv,
            })
        elapsed = max(1, int(res.elapsed_ms))
        nps = int(round((int(res.nodes) / elapsed) * 1000))
        status_code = int(res.status_code)
        status_text = STATUS_LABELS.get(status_code, "空间卷积深算")
        if status_code == 3:
            status_text = f"{res.pv_len} 手 VCF 连续冲四绝杀!"
        elif status_code == 4:
            status_text = f"{res.pv_len} 手 df-pn VCT 连续威胁绝杀!"
        return {
            "move": {"r": int(res.best_r), "c": int(res.best_c)} if res.best_r >= 0 else None,
            "blackWinProb": float(res.black_win_prob),
            "wdlBlack": round(float(res.wdl_black), 4),
            "wdlDraw": round(float(res.wdl_draw), 4),
            "wdlWhite": round(float(res.wdl_white), 4),
            "rawVal": float(res.raw_val),
            "bestPolicyPrior": round(float(res.best_policy_prior), 4),
            "estMovesLeft": round(float(res.est_moves_left), 1),
            "bookHit": bool(res.book_hit),
            "depthReached": int(res.depth_reached),
            "nodes": int(res.nodes),
            "elapsedMs": elapsed,
            "softBudgetMs": int(res.soft_budget_ms),
            "hardBudgetMs": int(res.hard_budget_ms),
            "timeExtended": bool(res.time_extended),
            "nps": nps,
            "statusCode": status_code,
            "statusText": status_text,
            "pv": pv_strs,
            "pvCoords": [{"r": r, "c": c} for r, c in pv_coords],
            "topCandidates": candidates,
        }

    def analyze_game(self, moves: list[dict[str, Any]], renju_rule: bool, depth: int = 3, time_per_move_ms: int = 80) -> list[dict[str, Any]]:
        n = len(moves)
        if n == 0:
            return []
        mr = (ctypes.c_int32 * n)(*[int(m["r"]) for m in moves])
        mc = (ctypes.c_int32 * n)(*[int(m["c"]) for m in moves])
        col = (ctypes.c_int32 * n)(*[int(m["color"]) for m in moves])
        out = (RenjuMoveAnalysisC * n)()
        done = int(self._lib.renju_analyze_game(mr, mc, col, n, 1 if renju_rule else 0, depth, time_per_move_ms, out))
        return [
            {
                "step": int(out[i].move_index) + 1,
                "blackWinProb": round(float(out[i].black_win_prob), 4),
                "winrateDrop": round(float(out[i].winrate_drop), 4),
                "bestR": int(out[i].best_r),
                "bestC": int(out[i].best_c),
                "bestCoord": coord_to_str(int(out[i].best_r), int(out[i].best_c)),
                "missedVcf": bool(out[i].missed_vcf),
                "classification": int(out[i].classification),
            }
            for i in range(done)
        ]

    # ------------------------------------------------------------------
    # Active Evolution Engine 4.0 (PUCT+PCR + Blunder Miner + Pentanomial SPRT)
    # ------------------------------------------------------------------
    def learner_reset(self) -> None:
        self._lib.renju_learner_reset()

    def shadow_reset(self) -> None:
        self._lib.renju_shadow_reset()

    def learner_buffer_size(self) -> int:
        return int(self._lib.renju_learner_buffer_size())

    def hard_bank_size(self) -> int:
        return int(self._lib.renju_hard_bank_size())

    def anchor_size(self) -> int:
        return int(self._lib.renju_v4_anchor_size())

    def load_golden_anchor_file(self, path: Path, num_threads: int = 4) -> int:
        """Load compact offline 73M-KataGomo Golden Anchor Reservoir (GA41 zero-GIL / GA40 compat) via pure stdlib."""
        if not path.is_file():
            return 0
        raw = zlib.decompress(path.read_bytes())
        if len(raw) < 8 or raw[:4] not in (b"GA41", b"GA40"):
            raise ValueError(f"Invalid Golden Anchor header in {path}")
        magic = raw[:4]
        count = struct.unpack_from("<I", raw, 4)[0]
        if count <= 0:
            return 0
        off = 8
        g_len = count * CELLS
        g_c = (ctypes.c_int8 * g_len).from_buffer_copy(raw[off : off + g_len])
        off += g_len
        if magic == b"GA41":
            t_len = count * 4
            t_c = (ctypes.c_int32 * count).from_buffer_copy(raw[off : off + t_len])
            off += t_len
            w_len = count * 3 * 4
            w_c = (ctypes.c_float * (count * 3)).from_buffer_copy(raw[off : off + w_len])
            off += w_len
            pp_len = count * 10 * 4
            pp_c = (ctypes.c_int32 * (count * 10)).from_buffer_copy(raw[off : off + pp_len])
            off += pp_len
            pr_len = count * 10 * 4
            pr_c = (ctypes.c_float * (count * 10)).from_buffer_copy(raw[off : off + pr_len])
        else:
            t_c = (ctypes.c_int32 * count)(*raw[off : off + count])
            off += count
            w_len = count * 3 * 4
            w_c = (ctypes.c_float * (count * 3)).from_buffer_copy(raw[off : off + w_len])
            off += w_len
            pp_vals = struct.unpack_from(f"<{count * 10}h", raw, off)
            pp_c = (ctypes.c_int32 * (count * 10))(*pp_vals)
            off += count * 10 * 2
            pr_vals = struct.unpack_from(f"<{count * 10}e", raw, off)
            pr_c = (ctypes.c_float * (count * 10))(*pr_vals)
        return int(self._lib.renju_v4_load_anchor_batch(g_c, t_c, w_c, pp_c, pr_c, int(count), max(1, int(num_threads))))

    def distill_game(
        self,
        moves: list[dict[str, Any]],
        teacher_wdls: list[tuple[float, float, float]],
        winner_color: int,
        renju_rule: bool = True,
        lr: float = 0.0020,
        grad_steps: int = 4,
    ) -> float:
        n = len(moves)
        if n < 4:
            return 0.0
        mr = (ctypes.c_int32 * n)(*[int(m["r"]) for m in moves])
        mc = (ctypes.c_int32 * n)(*[int(m["c"]) for m in moves])
        col = (ctypes.c_int32 * n)(*[int(m["color"]) for m in moves])
        wb = (ctypes.c_double * n)(*[float(teacher_wdls[i][0]) for i in range(n)])
        wd = (ctypes.c_double * n)(*[float(teacher_wdls[i][1]) for i in range(n)])
        ww = (ctypes.c_double * n)(*[float(teacher_wdls[i][2]) for i in range(n)])
        return float(self._lib.renju_v4_distill_game(
            mr, mc, col, wb, wd, ww, n, winner_color, 1 if renju_rule else 0, float(lr), int(grad_steps)
        ))

    def learn_from_game(
        self,
        moves: list[dict[str, Any]],
        search_vals_black: list[float],
        winner_color: int,
        renju_rule: bool,
        lr: float = 0.0014,
        enable_gate: bool = True,
        is_human_game: bool = False,
    ) -> tuple[float, float, bool]:
        n = len(moves)
        if n < 4:
            return (0.0, 0.0, False)
        mr = (ctypes.c_int32 * n)(*[int(m["r"]) for m in moves])
        mc = (ctypes.c_int32 * n)(*[int(m["c"]) for m in moves])
        col = (ctypes.c_int32 * n)(*[int(m["color"]) for m in moves])
        sv = (ctypes.c_double * n)(*[float(search_vals_black[i]) if i < len(search_vals_black) else 0.0 for i in range(n)])
        promoted = ctypes.c_int32(0)
        pol_loss = ctypes.c_double(0.0)
        val_loss = float(self._lib.renju_learn_from_game(
            mr, mc, col, sv, n, winner_color, 1 if renju_rule else 0,
            float(lr), 1 if enable_gate else 0, 1 if is_human_game else 0,
            ctypes.byref(promoted), ctypes.byref(pol_loss),
        ))
        return (val_loss, float(pol_loss.value), bool(promoted.value))

    def train_generation(
        self,
        num_games: int,
        search_depth: int,
        lr: float,
        eps: float,
        num_threads: int,
        start_opening_cursor: int,
        enable_gate: bool,
        anchor_gen: int,
        anchor_elo: int,
        enforce_anchor_win: bool,
        strict_tier: int,
        opening_games: list[int],
        opening_bwr: list[float],
    ) -> dict[str, Any]:
        og = (ctypes.c_int32 * 26)(*[int(v) for v in opening_games[:26]])
        ob = (ctypes.c_double * 26)(*[float(v) for v in opening_bwr[:26]])
        res = RenjuTrainGenResultC()
        self._lib.renju_train_generation(
            num_games, search_depth, float(lr), float(eps), num_threads, start_opening_cursor,
            1 if enable_gate else 0, int(anchor_gen), int(anchor_elo),
            1 if enforce_anchor_win else 0, int(strict_tier),
            og, ob, ctypes.byref(res),
        )
        return {
            "episodeGames": int(res.episode_games),
            "promoted": bool(res.promoted),
            "sprtStatus": int(res.sprt_status),
            "shadowAge": int(res.shadow_age),
            "sprtLlr": round(float(res.sprt_llr), 3),
            "sprtLower": round(float(res.sprt_lower), 3),
            "sprtUpper": round(float(res.sprt_upper), 3),
            "sprtPairs": int(res.sprt_pairs),
            "penta": [int(res.penta[i]) for i in range(5)],
            "gateWinRate": round(float(res.gate_winrate), 1),
            "gateLb95": round(float(res.gate_lb95), 1),
            "anchor10WinRate": round(float(res.anchor10_winrate), 1),
            "anchor10Lb95": round(float(res.anchor10_lb95), 1),
            "anchor10Pairs": int(res.anchor10_pairs),
            "hofWinRate": round(float(res.hof_winrate), 1),
            "anchor10EloDelta": int(res.anchor10_elo_delta),
            "estimatedElo": int(res.estimated_elo),
            "valueLoss": round(float(res.value_loss), 5),
            "policyLoss": round(float(res.policy_loss), 5),
            "auxLoss": round(float(res.aux_loss), 5),
            "totalLoss": round(float(res.total_loss), 5),
            "replaySize": int(res.replay_size),
            "hardBankSize": int(res.hard_bank_size),
            "puzzlesMined": int(res.puzzles_mined),
            "blunderReplays": int(res.blunder_replays),
            "bookEntries": int(res.book_entries),
            "hofSize": int(res.hof_size),
            "openingGames": [int(res.opening_games[i]) for i in range(26)],
            "openingBlackWR": [round(float(res.opening_black_wr[i]), 1) for i in range(26)],
            "aborted": bool(res.aborted),
            "gateEloDiff": int(res.gate_elo_diff),
        }

    def get_train_progress(self) -> dict[str, Any]:
        p = RenjuTrainProgressC()
        self._lib.renju_get_train_progress(ctypes.byref(p))
        stage = int(p.stage_code)
        return {
            "doneGames": int(p.done_games),
            "targetGames": int(p.target_games),
            "openingIdx": int(p.opening_idx),
            "moveCount": int(p.move_count),
            "lastWinner": int(p.last_winner),
            "stageCode": stage,
            "stageText": TRAIN_STAGE_LABELS.get(stage, "训练中"),
            "lastValLoss": round(float(p.last_val_loss), 4),
            "lastPolLoss": round(float(p.last_pol_loss), 4),
            "liveLlr": round(float(p.live_llr), 2),
            "livePairs": int(p.live_pairs),
            "hardBankSize": int(p.hard_bank_size),
            "previewGrid": [int(p.preview_grid[i]) for i in range(CELLS)],
        }

    def sprt_slots(
        self,
        slot_a: int,
        slot_b: int,
        min_pairs: int = 26,
        max_pairs: int = 78,
        depth: int = 2,
        elo0: float = 5.0,
        elo1: float = 35.0,
    ) -> dict[str, Any]:
        sr = RenjuSprtResultC()
        self._lib.renju_sprt_slots(
            int(slot_a), int(slot_b), int(min_pairs), int(max_pairs),
            int(depth), float(elo0), float(elo1), ctypes.byref(sr),
        )
        return {
            "pairs": int(sr.pairs),
            "penta": [int(sr.penta[i]) for i in range(5)],
            "winrate": round(float(sr.winrate), 1),
            "lb95": round(float(sr.lb95), 1),
            "llr": round(float(sr.llr), 3),
            "eloDiff": int(sr.elo_diff),
            "verdict": int(sr.sprt_verdict),
        }

    def benchmark_slots(self, slot_a: int, slot_b: int, num_openings: int = 26, depth: int = 2) -> tuple[float, int]:
        diff = ctypes.c_int32(0)
        wr = float(self._lib.renju_benchmark_slots(int(slot_a), int(slot_b), int(num_openings), int(depth), ctypes.byref(diff)))
        return (round(wr, 1), int(diff.value))

    def benchmark_vs_anchor10(self, num_openings: int = 26, depth: int = 2, anchor_elo: int = 1500) -> tuple[float, int, int]:
        elo = ctypes.c_int32(anchor_elo)
        diff = ctypes.c_int32(0)
        wr = float(self._lib.renju_benchmark_vs_anchor10(int(num_openings), int(depth), int(anchor_elo), ctypes.byref(elo), ctypes.byref(diff)))
        return (round(wr, 1), int(elo.value), int(diff.value))
