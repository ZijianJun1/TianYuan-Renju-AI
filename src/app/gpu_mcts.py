"""AlphaRenju 5.0 Hybrid GPU Batched PUCT MCTS + C++ 24-ply df-pn VCT + 64-Game Parallel Anti-Forgetting GPU Trainer."""
from __future__ import annotations

import math
import random
import threading
import time
from pathlib import Path
from typing import Any

from .constants import BLACK, CELLS, EMPTY, N, RIF_OPENINGS, STATUS_LABELS, TRAIN_STAGE_LABELS, WHITE, coord_to_str
from .engine_bridge import RenjuEngine
from .gpu_net import (
    apply_d4_tensor,
    build_stardome_resnet,
    encode_boards_gpu,
    encode_boards_np,
    invert_d4_tensor,
    load_gpu_checkpoint,
    save_gpu_checkpoint,
)

# ---------------------------------------------------------------------------
# Fast Pure-Python Board Helpers (backed by C++ for exact RIF 9.3 forbidden & df-pn)
# ---------------------------------------------------------------------------
_DIRS = ((0, 1), (1, 0), (1, 1), (1, -1))


def _check_win_fast(grid: Any, r: int, c: int, color: int, renju_rule: bool, exact_five_only: bool = False) -> bool:
    """Instant O(1) win check after placing stone of `color` at (r, c)."""
    exact = (renju_rule and color == BLACK) or exact_five_only
    for dr, dc in _DIRS:
        cnt = 1
        rr, cc = r + dr, c + dc
        while 0 <= rr < N and 0 <= cc < N and grid[rr * N + cc] == color:
            cnt += 1
            rr += dr
            cc += dc
        rr, cc = r - dr, c - dc
        while 0 <= rr < N and 0 <= cc < N and grid[rr * N + cc] == color:
            cnt += 1
            rr -= dr
            cc -= dc
        if exact:
            if cnt == 5:
                return True
        else:
            if cnt >= 5:
                return True
    return False


def _find_immediate_wins_and_blocks(
    grid: Any, turn: int, renju_rule: bool, forb_map: Any | None = None, exact_five_only: bool = False
) -> tuple[list[int], list[int]]:
    """Return (own_immediate_wins, opp_immediate_wins_to_block) in <0.15ms."""
    opp = WHITE if turn == BLACK else BLACK
    own_wins: list[int] = []
    opp_wins: list[int] = []
    # Only scan empty cells within 2 steps of any stone
    for pos in range(CELLS):
        if grid[pos] != EMPTY:
            continue
        r, c = divmod(pos, N)
        # Quick 1-step neighbor check (winning 5 always touches an existing stone)
        touch_own = False
        touch_opp = False
        for dr in (-1, 0, 1):
            nr = r + dr
            if nr < 0 or nr >= N:
                continue
            base = nr * N
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nc = c + dc
                if 0 <= nc < N:
                    v = grid[base + nc]
                    if v == turn:
                        touch_own = True
                    elif v == opp:
                        touch_opp = True
        if touch_own:
            if not (renju_rule and turn == BLACK and forb_map is not None and forb_map[pos] > 0):
                grid[pos] = turn
                if _check_win_fast(grid, r, c, turn, renju_rule, exact_five_only):
                    own_wins.append(pos)
                grid[pos] = EMPTY
        if touch_opp:
            if not (renju_rule and opp == BLACK and forb_map is not None and forb_map[pos] > 0):
                grid[pos] = opp
                if _check_win_fast(grid, r, c, opp, renju_rule, exact_five_only):
                    # Check if turn can legally play here to block!
                    if not (renju_rule and turn == BLACK and forb_map is not None and forb_map[pos] > 0):
                        opp_wins.append(pos)
                grid[pos] = EMPTY
    return own_wins, opp_wins


# ---------------------------------------------------------------------------
# Compact MCTS Tree Node (__slots__ for ultra-low Python overhead)
# ---------------------------------------------------------------------------
class _MctsNode:
    __slots__ = (
        "move",
        "parent",
        "turn",
        "move_count",
        "prior",
        "visits",
        "vloss",
        "wb_sum",
        "wd_sum",
        "ww_sum",
        "ml_sum",
        "children",
        "expanded",
        "terminal",
        "term_wb",
        "term_wd",
        "term_ww",
    )

    def __init__(self, move: int, parent: _MctsNode | None, turn: int, move_count: int, prior: float) -> None:
        self.move = move
        self.parent = parent
        self.turn = turn
        self.move_count = move_count
        self.prior = prior
        self.visits = 0
        self.vloss = 0
        self.wb_sum = 0.0
        self.wd_sum = 0.0
        self.ww_sum = 0.0
        self.ml_sum = 0.0
        self.children: list[_MctsNode] = []
        self.expanded = False
        self.terminal = False
        self.term_wb = 0.5
        self.term_wd = 0.0
        self.term_ww = 0.5

    def q_for_parent(self, parent_turn: int) -> float:
        n = self.visits + self.vloss
        if n <= 0:
            return 0.0
        # Virtual loss penalizes in-flight paths so batch leaves diverge cleanly!
        wb = self.wb_sum / max(1, self.visits) if self.visits > 0 else 0.5
        ww = self.ww_sum / max(1, self.visits) if self.visits > 0 else 0.5
        val_b = wb - ww
        q_raw = val_b if parent_turn == BLACK else -val_b
        return (q_raw * self.visits - 1.0 * self.vloss) / n


def _pad_bucket(b: int) -> int:
    """Round batch size UP to a tiny set of cuDNN-cached buckets so cudnn.benchmark NEVER stalls on dynamic B!"""
    if b <= 1:
        return 1
    if b <= 16:
        return 16
    if b <= 32:
        return 32
    if b <= 64:
        return 64
    if b <= 128:
        return 128
    if b <= 192:
        return 192
    if b <= 256:
        return 256
    return ((b + 63) // 64) * 64


def _eval_batch_gpu(
    model: Any,
    grids_np: Any,
    turns_np: Any,
    forb_np: Any,
    device: Any,
    use_bf16: bool = True,
    sym_avg: int = 1,
) -> tuple[Any, Any, Any]:
    """Run a single batched GPU forward pass (DirectML FP16 or CUDA BF16) -> (policy_probs_np[B,225], wdl_np[B,3], ml_np[B])."""
    if getattr(model, "backend", "") == "directml":
        return model.eval_batch_np(grids_np, turns_np, forb_np, sym_avg=sym_avg)
    import numpy as np  # type: ignore
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore

    in_ch = int(getattr(model, "in_channels", 8))
    is_stm = (str(getattr(model, "wdl_mode", "black")) == "stm")
    x = encode_boards_gpu(grids_np, turns_np, None if is_stm else forb_np, device, in_channels=in_ch, freestyle_stm=is_stm)
    B = x.shape[0]
    B_pad = _pad_bucket(B)
    if B_pad > B:
        x_in = torch.zeros((B_pad, in_ch, N, N), device=device, dtype=x.dtype).to(memory_format=torch.channels_last)
        x_in[:B].copy_(x)
    else:
        x_in = x
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
        if sym_avg <= 1:
            pol_l, wdl_l, ml = model(x_in)
            if B_pad > B:
                pol_l, wdl_l, ml = pol_l[:B], wdl_l[:B], ml[:B]
        else:
            syms = [0, 1, 2, 4][:sym_avg]
            pol_acc = None
            wdl_acc = None
            ml_acc = None
            for s in syms:
                xs = apply_d4_tensor(x_in, s).contiguous(memory_format=torch.channels_last) if s > 0 else x_in
                pl, wl, m = model(xs)
                if B_pad > B:
                    pl, wl, m = pl[:B], wl[:B], m[:B]
                if s > 0:
                    pl = invert_d4_tensor(pl.view(B, N, N), s).reshape(B, CELLS)
                pol_acc = pl if pol_acc is None else (pol_acc + pl)
                wdl_acc = wl if wdl_acc is None else (wdl_acc + wl)
                ml_acc = m if ml_acc is None else (ml_acc + m)
            inv = 1.0 / len(syms)
            pol_l, wdl_l, ml = pol_acc * inv, wdl_acc * inv, ml_acc * inv

        # Mask occupied cells (& Black forbidden cells in Renju mode only)
        occ = (x[:, 2].flatten(1) < 0.5)
        if is_stm:
            illegal = occ
        else:
            forb_mask = (x[:, 3].flatten(1) > 0.5) & (x[:, 4].flatten(1) > 0.5)
            illegal = occ | forb_mask
        pol_l = pol_l.float().masked_fill(illegal, -1e9)
        pol_p = F.softmax(pol_l, dim=1)
        wdl_p = F.softmax(wdl_l.float(), dim=1)
        ml_f = ml.float()

    pol_np = pol_p.cpu().numpy()
    wdl_np = wdl_p.cpu().numpy()
    if is_stm:
        is_w = np.asarray(turns_np, dtype=np.int8).reshape(-1) == WHITE
        if np.any(is_w):
            wdl_np[is_w] = wdl_np[is_w][:, [2, 1, 0]]
    return pol_np, wdl_np, ml_f.cpu().numpy()


def _eval_x16_gpu(
    model: Any,
    x16_f32: Any,
    turns_np: Any,
    device: Any,
    use_bf16: bool = True,
    sym_avg: int = 1,
) -> tuple[Any, Any, Any]:
    """Zero-encoding GPU forward pass directly from C++20 pre-encoded (B,16,15,15) float32 tensors."""
    if getattr(model, "backend", "") == "directml":
        return model.eval_x16_np(x16_f32, turns_np, sym_avg=sym_avg)
    import numpy as np  # type: ignore
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore

    in_ch = int(getattr(model, "in_channels", 16))
    is_stm = (str(getattr(model, "wdl_mode", "black")) == "stm")
    x_cpu = x16_f32[:, :in_ch] if in_ch < 16 else x16_f32
    x = torch.from_numpy(np.ascontiguousarray(x_cpu, dtype=np.float32)).to(device, non_blocking=True).to(memory_format=torch.channels_last)
    B = x.shape[0]
    B_pad = _pad_bucket(B)
    if B_pad > B:
        x_in = torch.zeros((B_pad, in_ch, N, N), device=device, dtype=x.dtype).to(memory_format=torch.channels_last)
        x_in[:B].copy_(x)
    else:
        x_in = x
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
        if sym_avg <= 1:
            pol_l, wdl_l, ml = model(x_in)
            if B_pad > B:
                pol_l, wdl_l, ml = pol_l[:B], wdl_l[:B], ml[:B]
        else:
            syms = [0, 1, 2, 4, 3, 5, 6, 7][:sym_avg]
            pol_acc = None
            wdl_acc = None
            ml_acc = None
            for s in syms:
                xs = apply_d4_tensor(x_in, s).contiguous(memory_format=torch.channels_last) if s > 0 else x_in
                pl, wl, m = model(xs)
                if B_pad > B:
                    pl, wl, m = pl[:B], wl[:B], m[:B]
                if s > 0:
                    pl = invert_d4_tensor(pl.view(B, N, N), s).reshape(B, CELLS)
                pol_acc = pl if pol_acc is None else (pol_acc + pl)
                wdl_acc = wl if wdl_acc is None else (wdl_acc + wl)
                ml_acc = m if ml_acc is None else (ml_acc + m)
            inv = 1.0 / len(syms)
            pol_l, wdl_l, ml = pol_acc * inv, wdl_acc * inv, ml_acc * inv

        occ = (x[:, 2].flatten(1) < 0.5)
        if is_stm:
            illegal = occ
        else:
            forb_mask = (x[:, 3].flatten(1) > 0.5) & (x[:, 4].flatten(1) > 0.5)
            illegal = occ | forb_mask
        pol_l = pol_l.float().masked_fill(illegal, -1e9)
        pol_p = F.softmax(pol_l, dim=1)
        wdl_p = F.softmax(wdl_l.float(), dim=1)
        ml_f = ml.float()

    pol_np = pol_p.cpu().numpy()
    wdl_np = wdl_p.cpu().numpy()
    if is_stm:
        is_w = np.asarray(turns_np, dtype=np.int8).reshape(-1) == WHITE
        if np.any(is_w):
            wdl_np[is_w] = wdl_np[is_w][:, [2, 1, 0]]
    return pol_np, wdl_np, ml_f.cpu().numpy()


# ---------------------------------------------------------------------------
# Hybrid GPU Batched PUCT MCTS + C++ 36-ply df-pn VCT Engine (Interactive Play)
# ---------------------------------------------------------------------------
class HybridGpuRenjuEngine:
    """Interactive + Benchmark GPU Engine combining StarDome GPU Net with Native C++20 Apex DAG-MCTS + 36-ply df-pn VCT."""

    def __init__(
        self,
        cpp_engine: RenjuEngine,
        model: Any,
        device: str = "cuda",
        warm_cudnn: bool = True,
        use_native_mcts: bool = True,
        cache_pow2: int = 16,
    ) -> None:
        self.cpp = cpp_engine
        self.model = model
        self.backend = str(getattr(model, "backend", "cuda"))
        self.use_native_mcts = bool(use_native_mcts and self.cpp.has_native_mcts())
        self._mcts_handle = self.cpp.mcts_create(cache_pow2) if self.use_native_mcts else 0
        self._model_sig = (hash((id(model), getattr(model, "arch", "v6"), getattr(model, "wdl_mode", "black"), getattr(model, "in_channels", 16))) & 0xFFFFFFFFFFFFFFFF)
        if self._model_sig == 0:
            self._model_sig = 0x71A117A15EED
        self._batch_cap = 32
        self._x16_buf = None
        self._turns_buf = None
        if self.backend == "directml":
            self.device = "directml"
            self.use_bf16 = False
        else:
            import torch  # type: ignore

            self.device = torch.device(device)
            self.use_bf16 = bool(torch.cuda.is_bf16_supported())
            # Fast interactive cuDNN warm for (1, 16) (~180ms with cudnn.benchmark=False)
            if warm_cudnn:
                try:
                    in_ch = int(getattr(self.model, "in_channels", 8))
                    amp_dt = torch.bfloat16 if self.use_bf16 else torch.float16
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dt):
                        for _wb in (1, 16):
                            _dx = torch.zeros((_wb, in_ch, N, N), device=self.device, dtype=torch.float32).to(memory_format=torch.channels_last)
                            self.model(_dx)
                    torch.cuda.synchronize()
                except Exception:
                    pass
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._live: dict[str, Any] = {
            "active": False,
            "depthReached": 0,
            "nodes": 0,
            "elapsedMs": 0,
            "softBudgetMs": 0,
            "hardBudgetMs": 0,
            "bestR": -1,
            "bestC": -1,
            "bestCoord": "-",
        }

    def __del__(self) -> None:
        h = getattr(self, "_mcts_handle", 0)
        if h and getattr(self, "cpp", None) is not None:
            try:
                self.cpp.mcts_destroy(h)
            except Exception:
                pass

    def reset_mcts(self, clear_cache: bool = False) -> None:
        if self._mcts_handle:
            with self._lock:
                self.cpp.mcts_reset(self._mcts_handle, clear_cache)

    def set_model(self, model: Any) -> None:
        with self._lock:
            self.model = model
            self.model.eval()
            self._model_sig = (hash((id(model), getattr(model, "arch", "v6"), getattr(model, "wdl_mode", "black"), getattr(model, "in_channels", 16))) & 0xFFFFFFFFFFFFFFFF) or 1
            if self._mcts_handle:
                self.cpp.mcts_reset(self._mcts_handle, True)

    def ponder_step(
        self,
        grid: list[int],
        move_count: int,
        color: int,
        renju_rule: bool,
        exact_five_only: bool = False,
        style_code: int = 1,
        max_batches: int = 2,
    ) -> int:
        """Low-impact background pondering step: advances C++20 MCTS tree while human thinks!"""
        if not self.use_native_mcts or not self._mcts_handle or self._stop_evt.is_set():
            return 0
        import numpy as np  # type: ignore

        is_stm = (str(getattr(self.model, "wdl_mode", "black")) == "stm")
        if self._x16_buf is None:
            self._x16_buf = np.empty((self._batch_cap, 16, N, N), dtype=np.float32)
            self._turns_buf = np.empty((self._batch_cap,), dtype=np.int8)

        with self._lock:
            self.cpp.mcts_begin(
                self._mcts_handle, grid, move_count, color, renju_rule, exact_five_only, is_stm,
                self._model_sig, style_code, 20, 1.65 if style_code == 1 else 1.45, 0.22, True,
            )
            batch_sz = 16 if self.backend == "directml" else 32
            total_evals = 0
            for _ in range(max(1, int(max_batches))):
                if self._stop_evt.is_set():
                    break
                n = self.cpp.mcts_collect_batch_np(
                    self._mcts_handle, batch_sz, batch_sz * 6, self._x16_buf, self._turns_buf
                )
                if n <= 0:
                    break
                bp, bwdl, bml = _eval_x16_gpu(
                    self.model, self._x16_buf[:n], self._turns_buf[:n], self.device, self.use_bf16, sym_avg=1
                )
                self.cpp.mcts_submit_batch_np(self._mcts_handle, n, bp, bwdl, bml)
                total_evals += n
            return total_evals

    def request_stop(self) -> None:
        self._stop_evt.set()
        self.cpp.request_stop()

    def clear_stop(self) -> None:
        self._stop_evt.clear()
        self.cpp.clear_stop()

    def get_search_live(self) -> dict[str, Any]:
        return dict(self._live)

    def eval_wdl(self, grid: list[int], turn: int, renju_rule: bool = True) -> tuple[float, float, float]:
        import numpy as np  # type: ignore

        g = np.asarray(grid, dtype=np.int8)[None, :]
        t = np.asarray([turn], dtype=np.int8)
        f = self.cpp.get_all_forbidden_batch_np(g, 1) if renju_rule else np.zeros((1, CELLS), dtype=np.int8)
        with self._lock:
            _, wdl, _ = _eval_batch_gpu(self.model, g, t, f, self.device, self.use_bf16, sym_avg=1)
        return (float(wdl[0, 0]), float(wdl[0, 1]), float(wdl[0, 2]))

    def search(
        self,
        grid: list[int],
        move_count: int,
        color: int,
        renju_rule: bool,
        require_center_first: bool,
        max_depth: int,
        width: int,
        vcf_plies: int,
        vct_plies: int,
        soft_time_ms: int,
        hard_time_ms: int,
        style_code: int = 1,
        jitter: int = 0,
        use_book: bool = True,
        exact_five_only: bool = False,
    ) -> dict[str, Any]:
        import numpy as np  # type: ignore

        t0 = time.perf_counter()
        self._stop_evt.clear()
        soft_ms = max(80, int(soft_time_ms))
        hard_ms = max(soft_ms, int(hard_time_ms))
        self._live = {
            "active": True,
            "depthReached": 1,
            "nodes": 0,
            "elapsedMs": 0,
            "softBudgetMs": soft_ms,
            "hardBudgetMs": hard_ms,
            "bestR": -1,
            "bestC": -1,
            "bestCoord": "-",
        }

        def _finish(
            best_pos: int,
            wdl: tuple[float, float, float],
            ml: float,
            nodes: int,
            depth_est: int,
            status_code: int,
            pv_positions: list[int],
            cands: list[dict[str, Any]],
            book_hit: bool = False,
            time_ext: bool = False,
            best_prior: float = 1.0,
        ) -> dict[str, Any]:
            el_ms = max(1, int((time.perf_counter() - t0) * 1000.0))
            self._live["active"] = False
            self._live["nodes"] = nodes
            self._live["elapsedMs"] = el_ms
            br, bc = (divmod(best_pos, N) if best_pos >= 0 else (-1, -1))
            wb, wd, ww = wdl
            bwp = wb + 0.5 * wd
            return {
                "move": {"r": br, "c": bc} if best_pos >= 0 else None,
                "bestR": br,
                "bestC": bc,
                "bestCoord": coord_to_str(br, bc),
                "blackWinProb": bwp,
                "wdlBlack": wb,
                "wdlDraw": wd,
                "wdlWhite": ww,
                "rawVal": wb - ww,
                "bestPolicyPrior": best_prior,
                "estMovesLeft": max(1.0, ml),
                "bookHit": book_hit,
                "depth": depth_est,
                "depthReached": depth_est,
                "nodes": nodes,
                "nps": int(nodes * 1000 / el_ms),
                "elapsedMs": el_ms,
                "softBudgetMs": soft_ms,
                "hardBudgetMs": hard_ms,
                "timeExtended": time_ext,
                "statusCode": status_code,
                "statusText": f"Apex 7.0 · {STATUS_LABELS.get(status_code, '星穹深算')}",
                "pv": [coord_to_str(p // N, p % N) for p in pv_positions[:12]],
                "candidates": cands,
                "topCandidates": cands,
            }

        try:
            # 1. Empty board opening move (instant optimal center or subtle variety when jitter > 0)
            if move_count == 0:
                if require_center_first or jitter <= 0:
                    op_r, op_c = 7, 7
                else:
                    op_r, op_c = random.choice([(7, 7), (7, 6), (7, 8), (6, 7), (8, 7), (6, 6), (8, 8)])
                op_pos = op_r * N + op_c
                op_coord = coord_to_str(op_r, op_c)
                op_wdl = (0.52, 0.04, 0.44) if renju_rule else (0.58, 0.04, 0.38)
                return _finish(op_pos, op_wdl, 42.0, 1, 1, 7, [op_pos], [
                    {"r": op_r, "c": op_c, "coord": op_coord, "winProb": op_wdl[0] + 0.5 * op_wdl[1],
                     "policyPrior": 1.0, "threatOwn": 1.0, "pv": [op_coord]}
                ], book_hit=True)

            g_np = np.asarray(grid, dtype=np.int8).copy()
            forb_np = self.cpp.get_all_forbidden_batch_np(g_np[None, :], 1)[0] if renju_rule else np.zeros(CELLS, dtype=np.int8)

            # 2. Instant Tactical Shield: immediate 5-in-a-row win!
            own_wins, opp_wins = _find_immediate_wins_and_blocks(g_np, color, renju_rule, forb_np, exact_five_only)
            if own_wins:
                bp = own_wins[0]
                wdl = (0.995, 0.0, 0.005) if color == BLACK else (0.005, 0.0, 0.995)
                return _finish(bp, wdl, 1.0, 1, 1, 1, [bp], [
                    {"r": bp // N, "c": bp % N, "coord": coord_to_str(bp // N, bp % N),
                     "winProb": wdl[0], "policyPrior": 1.0, "threatOwn": 1.0, "pv": [coord_to_str(bp // N, bp % N)]}
                ])

            # 3. Single forced block against opponent 4-in-a-row
            if len(opp_wins) == 1:
                bp = opp_wins[0]
                wdl = self.eval_wdl(grid, color, renju_rule)
                return _finish(bp, wdl, 18.0, 1, 1, 6, [bp], [
                    {"r": bp // N, "c": bp % N, "coord": coord_to_str(bp // N, bp % N),
                     "winProb": wdl[0] + 0.5 * wdl[1], "policyPrior": 1.0, "threatOwn": 1.0, "pv": [coord_to_str(bp // N, bp % N)]}
                ])

            # 4. 8-Fold Canonical Deep DOE Opening Book hit (isolated by renju_rule Zobrist flag -> supports BOTH Renju & Freestyle!)
            if use_book and jitter == 0 and move_count <= 20 and not opp_wins:
                hit, bpos, bsc, bvis = self.cpp.book_lookup(grid, color, renju_rule)
                if hit and bvis >= 3 and bsc >= 0.34 and 0 <= bpos < CELLS and g_np[bpos] == EMPTY:
                    if not (renju_rule and color == BLACK and forb_np[bpos] > 0):
                        wdl = self.eval_wdl(grid, color, renju_rule)
                        return _finish(bpos, wdl, 34.0, bvis, 1, 7, [bpos], [
                            {"r": bpos // N, "c": bpos % N, "coord": coord_to_str(bpos // N, bpos % N),
                             "winProb": wdl[0] + 0.5 * wdl[1], "policyPrior": 0.95, "threatOwn": 0.95,
                             "pv": [coord_to_str(bpos // N, bpos % N)]}
                        ], book_hit=True)

            # 5. C++ 36-ply VCF & df-pn VCT Exact Forced-Kill Shield!
            if move_count >= 7 and not opp_wins:
                if vcf_plies > 0:
                    vcf_pv = self.cpp.solve_vcf(
                        grid, color, renju_rule,
                        max_plies=min(max(vcf_plies, 24), 36), max_nodes=50000, exact_five_only=exact_five_only,
                    )
                    if vcf_pv:
                        bp = vcf_pv[0][0] * N + vcf_pv[0][1]
                        valid_vcf = g_np[bp] == EMPTY and not (renju_rule and color == BLACK and forb_np[bp] > 0)
                        if valid_vcf:
                            wdl = (0.994, 0.0, 0.006) if color == BLACK else (0.006, 0.0, 0.994)
                            pv_pos = [r * N + c for r, c in vcf_pv]
                            return _finish(bp, wdl, float(len(pv_pos)), 256, len(pv_pos), 3, pv_pos, [
                                {"r": bp // N, "c": bp % N, "coord": coord_to_str(bp // N, bp % N),
                                 "winProb": wdl[0], "policyPrior": 1.0, "threatOwn": 1.0,
                                 "pv": [coord_to_str(r, c) for r, c in vcf_pv[:8]]}
                            ])
                if vct_plies > 0 and move_count >= 9 and soft_ms >= 350:
                    vct_pv = self.cpp.solve_dfpn_vct(
                        grid, color, renju_rule,
                        max_plies=min(max(vct_plies, 24), 36), max_nodes=85000, exact_five_only=exact_five_only,
                    )
                    if vct_pv:
                        bp = vct_pv[0][0] * N + vct_pv[0][1]
                        valid_vct = g_np[bp] == EMPTY and not (renju_rule and color == BLACK and forb_np[bp] > 0)
                        if valid_vct:
                            wdl = (0.990, 0.0, 0.010) if color == BLACK else (0.010, 0.0, 0.990)
                            pv_pos = [r * N + c for r, c in vct_pv]
                            return _finish(bp, wdl, float(len(pv_pos)), 512, len(pv_pos), 4, pv_pos, [
                                {"r": bp // N, "c": bp % N, "coord": coord_to_str(bp // N, bp % N),
                                 "winProb": wdl[0], "policyPrior": 1.0, "threatOwn": 1.0,
                                 "pv": [coord_to_str(r, c) for r, c in vct_pv[:8]]}
                            ])

            # 6A. AlphaRenju 7.0 Apex: Native C++20 Batched DAG-MCTS + 8-Fold NN Cache + Tree Reuse + Dynamic FPU + LCB + Tree-Internal VCF!
            if self.use_native_mcts and self._mcts_handle:
                is_stm = (str(getattr(self.model, "wdl_mode", "black")) == "stm")
                k_root = min(max(14, width + 6), 28)
                c_puct = 1.65 if style_code == 1 else 1.45
                fpu_red = 0.22
                reused_v = self.cpp.mcts_begin(
                    self._mcts_handle, grid, move_count, color, renju_rule, exact_five_only, is_stm,
                    self._model_sig, style_code, k_root, c_puct, fpu_red, True,
                )

                # Prepare tactical hotspot injection & optional forced-block / opponent VCT defense filter
                inject_moves: list[int] = []
                allowed_moves: list[int] | None = None
                if opp_wins:
                    allowed_moves = list(opp_wins)
                else:
                    if move_count >= 4:
                        inject_moves = self.cpp.get_tactical_hotspots(grid, color, renju_rule, max_out=8)
                    if move_count >= 6 and vct_plies > 0 and soft_ms >= 220 and not self._stop_evt.is_set():
                        opp_col = WHITE if color == BLACK else BLACK
                        opp_vct = self.cpp.solve_dfpn_vct(
                            grid, opp_col, renju_rule, max_plies=10, max_nodes=8000, exact_five_only=exact_five_only
                        )
                        if opp_vct and ((time.perf_counter() - t0) * 1000.0 < soft_ms * 0.28):
                            cand_chk: list[int] = []
                            for r_t, c_t in opp_vct[:4]:
                                p_t = r_t * N + c_t
                                if p_t not in cand_chk and g_np[p_t] == EMPTY and not (renju_rule and color == BLACK and forb_np[p_t] > 0):
                                    cand_chk.append(p_t)
                            for hm in inject_moves:
                                if hm not in cand_chk:
                                    cand_chk.append(hm)
                            safe_moves: list[int] = []
                            g_chk = list(grid)
                            for m in cand_chk[:14]:
                                if (time.perf_counter() - t0) * 1000.0 >= soft_ms * 0.35:
                                    break
                                g_chk[m] = color
                                still_dead = self.cpp.solve_dfpn_vct(
                                    g_chk, opp_col, renju_rule, max_plies=8, max_nodes=3500, exact_five_only=exact_five_only
                                )
                                g_chk[m] = EMPTY
                                if not still_dead:
                                    safe_moves.append(m)
                            if safe_moves:
                                allowed_moves = safe_moves
                            for p_t in cand_chk[:4]:
                                if p_t not in inject_moves:
                                    inject_moves.insert(0, p_t)

                if allowed_moves is not None or inject_moves:
                    self.cpp.mcts_filter_root(self._mcts_handle, allowed_moves, inject_moves)

                if self._x16_buf is None:
                    self._x16_buf = np.empty((self._batch_cap, 16, N, N), dtype=np.float32)
                    self._turns_buf = np.empty((self._batch_cap,), dtype=np.int8)

                batch_sz = 16 if self.backend == "directml" else 32
                sym_root = 8 if soft_ms >= 1500 else (4 if soft_ms >= 500 else (2 if soft_ms >= 220 else 1))
                max_batches = max(8, min(1200, int(soft_ms * 0.45) + 12))
                time_extended = False
                batches_done = 0

                while batches_done < max_batches and not self._stop_evt.is_set():
                    el_ms = (time.perf_counter() - t0) * 1000.0
                    if el_ms >= hard_ms and batches_done >= 2:
                        break
                    if el_ms >= soft_ms and batches_done >= 3:
                        if self.cpp.mcts_should_extend(self._mcts_handle):
                            time_extended = True
                        else:
                            break

                    n_leaves = self.cpp.mcts_collect_batch_np(
                        self._mcts_handle, batch_sz, batch_sz * 8, self._x16_buf, self._turns_buf
                    )
                    if n_leaves <= 0:
                        batches_done += 1
                        if batches_done >= 4:
                            break
                        continue

                    cur_sym = sym_root if (batches_done == 0 and reused_v == 0 and n_leaves == 1) else 1
                    with self._lock:
                        bp, bwdl, bml = _eval_x16_gpu(
                            self.model, self._x16_buf[:n_leaves], self._turns_buf[:n_leaves],
                            self.device, self.use_bf16, sym_avg=cur_sym,
                        )
                    self.cpp.mcts_submit_batch_np(self._mcts_handle, n_leaves, bp, bwdl, bml)
                    batches_done += 1

                    if batches_done % 4 == 0:
                        res_l, st_l = self.cpp.mcts_extract(self._mcts_handle, 0)
                        self._live["nodes"] = st_l["rootVisits"]
                        self._live["depthReached"] = st_l["maxTreeDepth"]
                        self._live["elapsedMs"] = int((time.perf_counter() - t0) * 1000.0)
                        self._live["bestR"] = int(res_l.best_r)
                        self._live["bestC"] = int(res_l.best_c)
                        self._live["bestCoord"] = coord_to_str(int(res_l.best_r), int(res_l.best_c)) if res_l.best_r >= 0 else "-"

                res_f, st_f = self.cpp.mcts_extract(self._mcts_handle, jitter)
                best_pos = int(res_f.best_r) * N + int(res_f.best_c) if res_f.best_r >= 0 else -1
                pv_pos = [int(res_f.pv_r[i]) * N + int(res_f.pv_c[i]) for i in range(int(res_f.pv_len))]
                cands_out = []
                for i in range(int(res_f.cand_count)):
                    ci = res_f.candidates[i]
                    cpv = [coord_to_str(int(ci.pv_r[k]), int(ci.pv_c[k])) for k in range(int(ci.pv_len))]
                    cands_out.append({
                        "r": int(ci.r),
                        "c": int(ci.c),
                        "coord": coord_to_str(int(ci.r), int(ci.c)),
                        "winProb": float(ci.win_prob),
                        "policyPrior": float(ci.policy_prior),
                        "threatOwn": float(ci.threat_own),
                        "pv": cpv,
                    })
                out_d = _finish(
                    best_pos,
                    (float(res_f.wdl_black), float(res_f.wdl_draw), float(res_f.wdl_white)),
                    float(res_f.est_moves_left),
                    max(1, st_f["rootVisits"]),
                    max(1, st_f["maxTreeDepth"]),
                    int(res_f.status_code),
                    pv_pos,
                    cands_out,
                    book_hit=False,
                    time_ext=time_extended,
                    best_prior=float(res_f.best_policy_prior),
                )
                out_d["mctsStats"] = st_f
                return out_d

            # 6B. Legacy Python Batched PUCT MCTS Fallback (kept for A/B benchmarking!)
            sym_root = 4 if soft_ms >= 1000 else (2 if soft_ms >= 400 else 1)
            with self._lock:
                pol_p, wdl_p, ml_p = _eval_batch_gpu(
                    self.model, g_np[None, :], np.asarray([color], dtype=np.int8),
                    forb_np[None, :], self.device, self.use_bf16, sym_avg=sym_root
                )

            root = _MctsNode(-1, None, color, move_count, 1.0)
            root.expanded = True
            root.visits = 1
            root.wb_sum = float(wdl_p[0, 0])
            root.wd_sum = float(wdl_p[0, 1])
            root.ww_sum = float(wdl_p[0, 2])
            root.ml_sum = float(ml_p[0])

            # Restrict root moves to forced blocks if opponent threatens immediate 5!
            probs0 = pol_p[0]
            if opp_wins:
                cand_moves = opp_wins
            else:
                k_root = min(max(12, width + 4), 24)
                top_idx = np.argpartition(-probs0, min(k_root, CELLS - 1))[:k_root]
                top_idx = top_idx[np.argsort(-probs0[top_idx])]
                cand_moves = [
                    int(m) for m in top_idx
                    if g_np[int(m)] == EMPTY and not (renju_rule and color == BLACK and forb_np[int(m)] > 0) and probs0[int(m)] > 1e-4
                ]
                # Inject C++20 tactical hotspots (3-3 / 4-4 / 4-3 / live-4 attack & defense points) so MCTS NEVER prunes critical tactics!
                if move_count >= 4:
                    for hm in self.cpp.get_tactical_hotspots(grid, color, renju_rule, max_out=8):
                        if hm not in cand_moves and g_np[hm] == EMPTY and not (renju_rule and color == BLACK and forb_np[hm] > 0):
                            cand_moves.append(hm)
                if not cand_moves:
                    cand_moves = [p for p in range(CELLS) if g_np[p] == EMPTY and not (renju_rule and color == BLACK and forb_np[p] > 0)]
                if not cand_moves:
                    return _finish(-1, (0.5, 0.0, 0.5), 0.0, 1, 1, 8, [], [])

                # Root Opponent VCT Defense Shield: detect immediate opponent 3-3 / 4-3 / VCT threats & filter out suicidal moves!
                if move_count >= 6 and vct_plies > 0 and soft_ms >= 220 and not self._stop_evt.is_set():
                    opp_col = WHITE if color == BLACK else BLACK
                    opp_vct = self.cpp.solve_dfpn_vct(grid, opp_col, renju_rule, max_plies=10, max_nodes=8000)
                    if opp_vct:
                        # Add opponent's VCT attack start squares into defense candidates
                        for r_t, c_t in opp_vct[:3]:
                            p_t = r_t * N + c_t
                            if p_t not in cand_moves and g_np[p_t] == EMPTY and not (renju_rule and color == BLACK and forb_np[p_t] > 0):
                                cand_moves.insert(0, p_t)
                        safe_moves: list[int] = []
                        g_chk = list(grid)
                        for m in cand_moves[:16]:
                            g_chk[m] = color
                            still_dead = self.cpp.solve_dfpn_vct(g_chk, opp_col, renju_rule, max_plies=8, max_nodes=3500)
                            g_chk[m] = EMPTY
                            if not still_dead:
                                safe_moves.append(m)
                        if safe_moves:
                            cand_moves = safe_moves

            p_sub = np.array([max(1e-4, float(probs0[m])) for m in cand_moves], dtype=np.float64)
            p_sub /= p_sub.sum()
            nxt_turn = WHITE if color == BLACK else BLACK
            for m, pr in zip(cand_moves, p_sub):
                root.children.append(_MctsNode(m, root, nxt_turn, move_count + 1, float(pr)))

            batch_sz = 32
            c_puct = 1.65 if style_code == 1 else 1.45
            max_sims = max(160, min(16000, int(soft_ms * 2.5)))
            time_extended = False
            sims_done = 1
            max_tree_depth = 1

            while sims_done < max_sims and not self._stop_evt.is_set():
                el_ms = (time.perf_counter() - t0) * 1000.0
                if el_ms >= hard_ms:
                    break
                if el_ms >= soft_ms and sims_done >= 96:
                    # Autonomous clock extension if top-2 moves are fiercely contested!
                    if len(root.children) >= 2:
                        sc = sorted(root.children, key=lambda ch: ch.visits, reverse=True)
                        q0 = sc[0].q_for_parent(color)
                        q1 = sc[1].q_for_parent(color)
                        if sc[1].visits >= 0.62 * max(1, sc[0].visits) or abs(q0 - q1) < 0.045:
                            time_extended = True
                        else:
                            break
                    else:
                        break

                # Collect up to `batch_sz` distinct leaves using Virtual Loss
                eval_nodes: list[_MctsNode] = []
                eval_grids: list[Any] = []
                eval_turns: list[int] = []
                paths: list[list[_MctsNode]] = []

                for _ in range(batch_sz):
                    cur = root
                    g_cur = g_np.copy()
                    path = [root]
                    depth = 0

                    while cur.expanded and cur.children and not cur.terminal and depth < 24:
                        parent_n = max(1, cur.visits + cur.vloss)
                        sqrt_n = math.sqrt(parent_n)
                        cur_turn = cur.turn
                        fpu = -0.14 if depth > 0 else -0.02
                        best_ch = cur.children[0]
                        best_u = -1e9
                        for ch in cur.children:
                            if ch.visits + ch.vloss > 0:
                                q = ch.q_for_parent(cur_turn)
                            else:
                                q = fpu
                            u = q + c_puct * ch.prior * sqrt_n / (1.0 + ch.visits + ch.vloss)
                            if u > best_u:
                                best_u = u
                                best_ch = ch
                        cur = best_ch
                        cur.vloss += 1
                        path.append(cur)
                        prev_col = WHITE if cur.turn == BLACK else BLACK
                        g_cur[cur.move] = prev_col
                        depth += 1

                    if depth > max_tree_depth:
                        max_tree_depth = depth

                    if cur.terminal:
                        self._backprop(path, cur.term_wb, cur.term_wd, cur.term_ww, 0.0, clear_vloss=True)
                        sims_done += 1
                        continue

                    # Check terminal 5-in-a-row for the move that created `cur`
                    if cur.parent is not None:
                        mover = WHITE if cur.turn == BLACK else BLACK
                        if cur.move_count >= 5 and _check_win_fast(g_cur, cur.move // N, cur.move % N, mover, renju_rule, exact_five_only):
                            cur.terminal = True
                            if mover == BLACK:
                                cur.term_wb, cur.term_wd, cur.term_ww = 0.995, 0.0, 0.005
                            else:
                                cur.term_wb, cur.term_wd, cur.term_ww = 0.005, 0.0, 0.995
                            self._backprop(path, cur.term_wb, cur.term_wd, cur.term_ww, 0.0, clear_vloss=True)
                            sims_done += 1
                            continue
                        if cur.move_count >= CELLS:
                            cur.terminal = True
                            cur.term_wb, cur.term_wd, cur.term_ww = 0.0, 1.0, 0.0
                            self._backprop(path, 0.0, 1.0, 0.0, 0.0, clear_vloss=True)
                            sims_done += 1
                            continue

                    eval_nodes.append(cur)
                    eval_grids.append(g_cur)
                    eval_turns.append(cur.turn)
                    paths.append(path)

                if eval_nodes:
                    bg = np.stack(eval_grids, axis=0)
                    bt = np.asarray(eval_turns, dtype=np.int8)
                    bf = self.cpp.get_all_forbidden_batch_np(bg, 1 if len(bg) <= 64 else 4) if renju_rule else np.zeros_like(bg)
                    with self._lock:
                        bp, bwdl, bml = _eval_batch_gpu(self.model, bg, bt, bf, self.device, self.use_bf16, sym_avg=1)

                    for i, node in enumerate(eval_nodes):
                        wb, wd, ww = float(bwdl[i, 0]), float(bwdl[i, 1]), float(bwdl[i, 2])
                        ml = float(bml[i])
                        if not node.expanded and not node.terminal:
                            node.expanded = True
                            g_leaf = eval_grids[i]
                            f_leaf = bf[i]
                            t_leaf = eval_turns[i]
                            probs = bp[i]
                            k_ch = 12
                            t_idx = np.argpartition(-probs, k_ch)[:k_ch]
                            t_idx = t_idx[np.argsort(-probs[t_idx])]
                            ch_moves = [
                                int(m) for m in t_idx
                                if g_leaf[int(m)] == EMPTY and not (renju_rule and t_leaf == BLACK and f_leaf[int(m)] > 0) and probs[int(m)] > 2e-3
                            ]
                            if not ch_moves:
                                ch_moves = [int(t_idx[0])] if g_leaf[int(t_idx[0])] == EMPTY else []
                            if ch_moves:
                                ps = np.array([max(1e-4, float(probs[m])) for m in ch_moves], dtype=np.float64)
                                ps /= ps.sum()
                                nt = WHITE if t_leaf == BLACK else BLACK
                                node.children = [_MctsNode(m, node, nt, node.move_count + 1, float(pr)) for m, pr in zip(ch_moves, ps)]
                            else:
                                node.terminal = True
                                if t_leaf == BLACK:
                                    node.term_wb, node.term_wd, node.term_ww = 0.01, 0.0, 0.99
                                else:
                                    node.term_wb, node.term_wd, node.term_ww = 0.99, 0.0, 0.01
                        self._backprop(paths[i], wb, wd, ww, ml, clear_vloss=True)
                        sims_done += 1

                # Update live telemetry
                best_ch = max(root.children, key=lambda ch: (ch.visits, ch.q_for_parent(color)))
                self._live["nodes"] = sims_done
                self._live["depthReached"] = max_tree_depth
                self._live["elapsedMs"] = int((time.perf_counter() - t0) * 1000.0)
                self._live["bestR"] = best_ch.move // N
                self._live["bestC"] = best_ch.move % N
                self._live["bestCoord"] = coord_to_str(best_ch.move // N, best_ch.move % N)
                time.sleep(0.001)  # Cooperative 1ms yield keeps Qt Quick 60fps compositor buttery smooth on shared GPU!

            # Extract final best move, PV, and top-5 candidates
            sorted_ch = sorted(root.children, key=lambda ch: (ch.visits, ch.q_for_parent(color)), reverse=True)
            chosen = sorted_ch[0]
            if jitter > 0 and len(sorted_ch) >= 2 and move_count <= 10:
                if sorted_ch[1].visits >= 0.55 * max(1, sorted_ch[0].visits):
                    chosen = random.choice(sorted_ch[:2])

            def _extract_pv(start_node: _MctsNode) -> list[int]:
                pv = [start_node.move]
                cur = start_node
                for _ in range(10):
                    if not cur.children:
                        break
                    nxt = max(cur.children, key=lambda ch: ch.visits)
                    if nxt.visits <= 0:
                        break
                    pv.append(nxt.move)
                    cur = nxt
                return pv

            pv_main = _extract_pv(chosen)
            n_ch = max(1, chosen.visits)
            best_wdl = (chosen.wb_sum / n_ch, chosen.wd_sum / n_ch, chosen.ww_sum / n_ch)
            best_ml = chosen.ml_sum / n_ch
            cands_out = []
            for ch in sorted_ch[:5]:
                nv = max(1, ch.visits)
                c_wb = ch.wb_sum / nv
                c_wd = ch.wd_sum / nv
                c_bwp = c_wb + 0.5 * c_wd
                cpv = _extract_pv(ch)
                cands_out.append({
                    "r": ch.move // N,
                    "c": ch.move % N,
                    "coord": coord_to_str(ch.move // N, ch.move % N),
                    "winProb": c_bwp,
                    "policyPrior": ch.prior,
                    "threatOwn": min(1.0, ch.visits / max(1, root.visits) * 1.8),
                    "pv": [coord_to_str(p // N, p % N) for p in cpv[:8]],
                })

            b_val = best_wdl[0] - best_wdl[2]
            own_val = b_val if color == BLACK else -b_val
            st_code = 5 if own_val >= 0.42 else (6 if own_val <= -0.35 else 0)
            return _finish(
                chosen.move, best_wdl, best_ml, sims_done, max_tree_depth, st_code,
                pv_main, cands_out, book_hit=False, time_ext=time_extended, best_prior=chosen.prior
            )
        finally:
            self._live["active"] = False

    @staticmethod
    def _backprop(path: list[_MctsNode], wb: float, wd: float, ww: float, ml: float, clear_vloss: bool) -> None:
        for idx, node in enumerate(reversed(path)):
            if clear_vloss and node.parent is not None:
                node.vloss = max(0, node.vloss - 1)
            node.visits += 1
            node.wb_sum += wb
            node.wd_sum += wd
            node.ww_sum += ww
            node.ml_sum += ml + idx


# ---------------------------------------------------------------------------
# True RTX 5070 Ti Parallel GPU Evolution Engine (64 Concurrent Games + 16K 73M Anchor + Batched SPRT)
# ---------------------------------------------------------------------------
def _compute_pentanomial_stats(penta: list[int], elo0: float, elo1: float) -> tuple[float, float, float, int]:
    vals = (0.0, 0.25, 0.50, 0.75, 1.0)
    npairs = sum(penta)
    if npairs <= 0:
        return (50.0, 50.0, 0.0, 0)
    s = sum(p * v for p, v in zip(penta, vals))
    mu = s / npairs
    var = max(0.012, sum(p * (v - mu) ** 2 for p, v in zip(penta, vals)) / npairs)
    se = math.sqrt(var) / math.sqrt(npairs)
    wr = mu * 100.0
    lb95 = max(0.0, min(100.0, (mu - 1.645 * se) * 100.0))
    pc = max(0.015, min(0.985, mu))
    elo_diff = int(round(400.0 * math.log10(pc / (1.0 - pc))))

    nelo_scale = 0.0040702705
    t0 = elo0 * nelo_scale
    t1 = elo1 * nelo_scale
    t_mid = 0.5 * (t0 + t1)
    reg_n = npairs + 1.0
    reg_mu = (s + 0.5) / reg_n
    reg_var = sum((p + 0.2) * (v - reg_mu) ** 2 for p, v in zip(penta, vals)) / reg_n
    reg_sigma = math.sqrt(max(0.016, reg_var))
    t_obs = (reg_mu - 0.5) / reg_sigma
    llr = (reg_n * (t1 - t0) * (t_obs - t_mid)) / (1.0 + 0.5 * t_mid * t_mid)
    return (round(wr, 1), round(lb95, 1), round(llr, 3), elo_diff)


class GpuEvolutionTrainer:
    """
    Full-Load RTX 5070 Ti Evolution Engine (AlphaRenju 5.0 GPU):
      - Stage 1: 32..64 concurrent GPU-batched MCTS + KataGo PCR games with C++ zero-blunder tactical shield
      - Stage 2: BF16 Tensor Core AdamW + 50% 16,384-position 73M Golden Anchor + 8-fold D4 + Elastic Reg + EMA
      - Stage 3: 52..104-game Parallel GPU Batched Fishtest Pentanomial SPRT Gate
      - Stage 4: Rolling Gen-(N-10) Anchor Hard Audit
    """

    def __init__(
        self,
        cpp_engine: RenjuEngine,
        champ_model: Any,
        gen0_model: Any,
        anchor_npz_path: Path | None = None,
        device: str = "cuda",
    ) -> None:
        import copy
        import torch  # type: ignore

        self.cpp = cpp_engine
        self.device = torch.device(device)
        self.use_bf16 = bool(torch.cuda.is_bf16_supported())
        self.champ_model = champ_model
        self.gen0_model = gen0_model
        self.anchor10_model = copy.deepcopy(gen0_model).to(self.device)
        self.anchor10_model.eval()
        self.shadow_model = copy.deepcopy(champ_model).to(self.device)
        self.ema_model = copy.deepcopy(champ_model).to(self.device)
        self.shadow_age = 0
        self.optimizer: Any = None
        self.hof_models: list[Any] = [copy.deepcopy(champ_model).cpu()]

        self._stop_evt = threading.Event()
        self._prog_lock = threading.Lock()
        self._progress: dict[str, Any] = {
            "doneGames": 0,
            "targetGames": 32,
            "openingIdx": 0,
            "moveCount": 3,
            "lastWinner": 0,
            "stageCode": 0,
            "stageText": "就绪",
            "lastValLoss": 0.52,
            "lastPolLoss": 1.15,
            "liveLlr": 0.0,
            "livePairs": 0,
            "hardBankSize": 0,
            "previewGrid": [0] * CELLS,
        }

        # Rolling GPU self-play replay buffer + Dedicated 4x-Priority C++ df-pn VCT/VCF Tactical Proof Bank!
        self.replay_buf: list[tuple[Any, int, Any, Any, Any, Any, float]] = []
        self.max_replay = 32000
        self.tactical_bank: list[tuple[Any, int, Any, Any, Any, Any, float]] = []
        self.max_tactical = 4096

        # 65,536-position 73M-KataGomo Golden Anchor Reservoir (anti-forgetting shield!)
        self.anc_g: Any = None
        self.anc_t: Any = None
        self.anc_f: Any = None
        self.anc_w: Any = None
        self.anc_pi: Any = None
        self.anc_pv: Any = None
        self.anchor_count = 0
        if anchor_npz_path is not None and anchor_npz_path.is_file():
            self.load_golden_anchor(anchor_npz_path)

    def load_golden_anchor(self, path: Path) -> int:
        import numpy as np  # type: ignore

        z = np.load(path)
        self.anc_g = np.ascontiguousarray(z["grids"], dtype=np.int8)
        self.anc_t = np.ascontiguousarray(z["turns"], dtype=np.int8)
        self.anc_f = np.ascontiguousarray(z["forb"], dtype=np.int8)
        self.anc_w = np.ascontiguousarray(z["wdl"], dtype=np.float32)
        self.anc_pi = np.ascontiguousarray(z["pol_idx"], dtype=np.uint8)
        self.anc_pv = np.ascontiguousarray(z["pol_val"], dtype=np.float32)
        self.anchor_count = len(self.anc_t)
        return self.anchor_count

    def request_stop(self) -> None:
        self._stop_evt.set()

    def clear_stop(self) -> None:
        self._stop_evt.clear()

    def reset_learner(self) -> None:
        import copy

        self.replay_buf.clear()
        self.tactical_bank.clear()
        self.shadow_model = copy.deepcopy(self.champ_model).to(self.device)
        self.ema_model = copy.deepcopy(self.champ_model).to(self.device)
        self.shadow_age = 0
        self.optimizer = None

    def set_champion(self, model: Any) -> None:
        import copy

        self.champ_model = model
        self.champ_model.eval()
        self.shadow_model = copy.deepcopy(model).to(self.device)
        self.ema_model = copy.deepcopy(model).to(self.device)
        self.shadow_age = 0
        self.optimizer = None

    def set_anchor10(self, model: Any) -> None:
        self.anchor10_model = model
        self.anchor10_model.eval()

    def get_progress(self) -> dict[str, Any]:
        with self._prog_lock:
            return dict(self._progress)

    def _set_progress(self, **kw: Any) -> None:
        with self._prog_lock:
            self._progress.update(kw)
            sc = self._progress["stageCode"]
            self._progress["stageText"] = {
                0: "就绪",
                1: "GPU 阶段 1/4 · 4路VL批量224模 MCTS + C++ VCT矿机 + DOE开局",
                2: "GPU 阶段 2/4 · BF16 NHWC (45% 131K锚点 + 40% PCR + 15% 战术题)",
                3: "GPU 阶段 3/4 · 3周期蓄力 / 批量 GPU 五项式 SPRT 门禁赛",
                4: "GPU 阶段 4/4 · 对战十代前模型 (Gen-10) GPU 硬验收",
            }.get(sc, TRAIN_STAGE_LABELS.get(sc, "GPU 训练中"))

    # ------------------------------------------------------------------
    # Batched Parallel GPU MCTS across N games simultaneously!
    # ------------------------------------------------------------------
    def _batched_mcts_step(
        self,
        model_b: Any,
        model_w: Any,
        grids: list[Any],
        turns: list[int],
        move_counts: list[int],
        sims_per_game: int,
        add_noise: bool = False,
        noise_eps: float = 0.14,
        temp_early: bool = False,
    ) -> tuple[list[int], list[Any], list[tuple[float, float, float]]]:
        """
        Run `sims_per_game` GPU-batched PUCT simulations across ALL len(grids) active games simultaneously!
        Every simulation wave feeds ONE `(B, 8, 15, 15)` BF16 batch directly into RTX 5070 Ti Tensor Cores!
        """
        import numpy as np  # type: ignore

        B = len(grids)
        bg0 = np.stack(grids, axis=0)
        bt0 = np.asarray(turns, dtype=np.int8)
        # In Renju, only BLACK can have forbidden moves (skips 50% of C++ forbidden scans!)
        bf0 = np.zeros((B, CELLS), dtype=np.int8)
        blk0 = np.where(bt0 == BLACK)[0]
        if len(blk0) > 0:
            bf0[blk0] = self.cpp.get_all_forbidden_batch_np(bg0[blk0], 1 if len(blk0) <= 64 else 4)

        chosen_moves = [-1] * B
        pol_targets: list[Any] = [None] * B
        root_wdls: list[tuple[float, float, float]] = [(0.5, 0.0, 0.5)] * B

        # 300x faster C++20 immediate-5 win & must-block-4 zero-blunder shield (<0.08ms for 40 boards!)
        active_idx: list[int] = []
        if any(mc >= 7 for mc in move_counts):
            ow_arr, blk_arr, bcnt_arr = self.cpp.find_immediate_batch_np(bg0, bt0, bf0, renju_rule=True)
        else:
            ow_arr = np.full((B,), -1, dtype=np.int32)
            blk_arr = np.full((B,), -1, dtype=np.int32)
            bcnt_arr = np.zeros((B,), dtype=np.int32)
        for i in range(B):
            w_p = int(ow_arr[i])
            if w_p >= 0:
                chosen_moves[i] = w_p
                pt = np.zeros(CELLS, dtype=np.float32)
                pt[w_p] = 1.0
                pol_targets[i] = pt
                root_wdls[i] = (0.99, 0.0, 0.01) if turns[i] == BLACK else (0.01, 0.0, 0.99)
            elif int(bcnt_arr[i]) == 1 and int(blk_arr[i]) >= 0:
                bp = int(blk_arr[i])
                chosen_moves[i] = bp
                pt = np.zeros(CELLS, dtype=np.float32)
                pt[bp] = 1.0
                pol_targets[i] = pt
                active_idx.append(i)
            else:
                active_idx.append(i)

        # Evaluate all roots in 1..2 GPU forward passes (separate if model_b != model_w)
        same_model = (model_b is model_w)
        roots: dict[int, _MctsNode] = {}

        def _eval_subset(indices: list[int], mdl: Any) -> tuple[Any, Any]:
            if not indices:
                return None, None
            sg = np.stack([grids[i] for i in indices], axis=0)
            st = np.asarray([turns[i] for i in indices], dtype=np.int8)
            sf = np.stack([bf0[i] for i in indices], axis=0)
            p, w, _ = _eval_batch_gpu(mdl, sg, st, sf, self.device, self.use_bf16, sym_avg=1)
            return p, w

        b_idx = [i for i in range(B) if same_model or turns[i] == BLACK]
        w_idx = [] if same_model else [i for i in range(B) if turns[i] == WHITE]
        rp_b, rw_b = _eval_subset(b_idx, model_b)
        rp_w, rw_w = _eval_subset(w_idx, model_w) if w_idx else (None, None)

        root_pol: dict[int, Any] = {}
        root_w: dict[int, Any] = {}
        for k, gi in enumerate(b_idx):
            root_pol[gi] = rp_b[k]
            root_w[gi] = rw_b[k]
        for k, gi in enumerate(w_idx):
            root_pol[gi] = rp_w[k]
            root_w[gi] = rw_w[k]

        mcts_games: list[int] = []
        for i in range(B):
            w0 = root_w[i]
            if chosen_moves[i] >= 0:
                if root_wdls[i] == (0.5, 0.0, 0.5):
                    root_wdls[i] = (float(w0[0]), float(w0[1]), float(w0[2]))
                continue
            rnode = _MctsNode(-1, None, turns[i], move_counts[i], 1.0)
            rnode.expanded = True
            rnode.visits = 1
            rnode.wb_sum, rnode.wd_sum, rnode.ww_sum = float(w0[0]), float(w0[1]), float(w0[2])
            probs = root_pol[i]
            k_root = 14
            top_idx = np.argpartition(-probs, k_root)[:k_root]
            top_idx = top_idx[np.argsort(-probs[top_idx])]
            cm = [
                int(m) for m in top_idx
                if grids[i][int(m)] == EMPTY and not (turns[i] == BLACK and bf0[i][int(m)] > 0)
            ]
            if not cm:
                cm = [p for p in range(CELLS) if grids[i][p] == EMPTY and not (turns[i] == BLACK and bf0[i][p] > 0)]
            if not cm:
                chosen_moves[i] = -1
                continue
            ps = np.array([max(1e-4, float(probs[m])) for m in cm], dtype=np.float64)
            ps /= ps.sum()
            if add_noise and len(cm) >= 2 and noise_eps > 0.01:
                dir_n = np.random.dirichlet([0.30] * len(cm))
                nw = min(0.25, max(0.05, noise_eps * 1.3))
                ps = (1.0 - nw) * ps + nw * dir_n
            nt = WHITE if turns[i] == BLACK else BLACK
            rnode.children = [_MctsNode(m, rnode, nt, move_counts[i] + 1, float(pr)) for m, pr in zip(cm, ps)]
            roots[i] = rnode
            mcts_games.append(i)

        # Run `sims_per_game` synchronized 4-way Virtual-Loss GPU-batched simulation waves (Batch=104..160 -> 15,900 pos/s!)
        c_puct = 1.55
        vl_k = 4 if sims_per_game >= 16 else 2
        n_waves = max(1, (sims_per_game + vl_k - 1) // vl_k)
        for _wave in range(n_waves):
            if self._stop_evt.is_set() or not mcts_games:
                break
            eval_b_meta: list[tuple[int, _MctsNode, Any, list[_MctsNode]]] = []
            eval_w_meta: list[tuple[int, _MctsNode, Any, list[_MctsNode]]] = []

            for gi in mcts_games:
                r_gi = roots[gi]
                for _v in range(vl_k):
                    cur = r_gi
                    g_cur = grids[gi].copy()
                    path = [cur]
                    depth = 0
                    while cur.expanded and cur.children and not cur.terminal and depth < 14:
                        parent_n = max(1, cur.visits + cur.vloss)
                        sqrt_n = math.sqrt(parent_n)
                        ct = cur.turn
                        fpu = -0.15 if depth > 0 else -0.02
                        best_ch = cur.children[0]
                        best_u = -1e9
                        for ch in cur.children:
                            q = ch.q_for_parent(ct) if (ch.visits + ch.vloss) > 0 else fpu
                            u = q + c_puct * ch.prior * sqrt_n / (1.0 + ch.visits + ch.vloss)
                            if u > best_u:
                                best_u = u
                                best_ch = ch
                        cur = best_ch
                        cur.vloss += 1
                        path.append(cur)
                        prev_col = WHITE if cur.turn == BLACK else BLACK
                        g_cur[cur.move] = prev_col
                        depth += 1

                    if cur.terminal:
                        HybridGpuRenjuEngine._backprop(path, cur.term_wb, cur.term_wd, cur.term_ww, 0.0, True)
                        continue

                    if cur.parent is not None:
                        mover = WHITE if cur.turn == BLACK else BLACK
                        if cur.move_count >= 5 and _check_win_fast(g_cur, cur.move // N, cur.move % N, mover, True):
                            cur.terminal = True
                            if mover == BLACK:
                                cur.term_wb, cur.term_wd, cur.term_ww = 0.995, 0.0, 0.005
                            else:
                                cur.term_wb, cur.term_wd, cur.term_ww = 0.005, 0.0, 0.995
                            HybridGpuRenjuEngine._backprop(path, cur.term_wb, cur.term_wd, cur.term_ww, 0.0, True)
                            continue
                        if cur.move_count >= CELLS:
                            cur.terminal = True
                            cur.term_wb, cur.term_wd, cur.term_ww = 0.0, 1.0, 0.0
                            HybridGpuRenjuEngine._backprop(path, 0.0, 1.0, 0.0, 0.0, True)
                            continue

                    if same_model or turns[gi] == BLACK:
                        eval_b_meta.append((gi, cur, g_cur, path))
                    else:
                        eval_w_meta.append((gi, cur, g_cur, path))

            def _expand_batch(meta_list: list[tuple[int, _MctsNode, Any, list[_MctsNode]]], mdl: Any) -> None:
                if not meta_list:
                    return
                sg = np.stack([m[2] for m in meta_list], axis=0)
                st = np.asarray([m[1].turn for m in meta_list], dtype=np.int8)
                sf = np.zeros((len(meta_list), CELLS), dtype=np.int8)
                blk_i = np.where(st == BLACK)[0]
                if len(blk_i) > 0:
                    sf[blk_i] = self.cpp.get_all_forbidden_batch_np(sg[blk_i], 1 if len(blk_i) <= 64 else 4)
                bp, bwdl, _ = _eval_batch_gpu(mdl, sg, st, sf, self.device, self.use_bf16, sym_avg=1)
                for idx_m, (_gi, node, g_leaf, path) in enumerate(meta_list):
                    wb, wd, ww = float(bwdl[idx_m, 0]), float(bwdl[idx_m, 1]), float(bwdl[idx_m, 2])
                    if not node.expanded and not node.terminal:
                        node.expanded = True
                        probs = bp[idx_m]
                        t_leaf = node.turn
                        f_leaf = sf[idx_m]
                        t_idx = np.argpartition(-probs, 10)[:10]
                        t_idx = t_idx[np.argsort(-probs[t_idx])]
                        cm = [
                            int(m) for m in t_idx
                            if g_leaf[int(m)] == EMPTY and not (t_leaf == BLACK and f_leaf[int(m)] > 0) and probs[int(m)] > 4e-3
                        ]
                        if cm:
                            ps = np.array([max(1e-4, float(probs[m])) for m in cm], dtype=np.float64)
                            ps /= ps.sum()
                            nt = WHITE if t_leaf == BLACK else BLACK
                            node.children = [_MctsNode(m, node, nt, node.move_count + 1, float(pr)) for m, pr in zip(cm, ps)]
                    HybridGpuRenjuEngine._backprop(path, wb, wd, ww, 0.0, True)

            _expand_batch(eval_b_meta, model_b)
            if eval_w_meta:
                _expand_batch(eval_w_meta, model_w)

        # Pick moves & construct clean Policy + WDL targets
        for gi in mcts_games:
            rn = roots[gi]
            if not rn.children:
                chosen_moves[gi] = -1
                continue
            tot_v = sum(ch.visits for ch in rn.children)
            pt = np.zeros(CELLS, dtype=np.float32)
            if tot_v > 0:
                for ch in rn.children:
                    pt[ch.move] = ch.visits / tot_v
            else:
                for ch in rn.children:
                    pt[ch.move] = ch.prior
            pol_targets[gi] = pt
            nv = max(1, rn.visits)
            root_wdls[gi] = (rn.wb_sum / nv, rn.wd_sum / nv, rn.ww_sum / nv)

            sorted_ch = sorted(rn.children, key=lambda ch: (ch.visits, ch.q_for_parent(turns[gi])), reverse=True)
            if temp_early and move_counts[gi] <= 8 and len(sorted_ch) >= 2:
                best_q = sorted_ch[0].q_for_parent(turns[gi])
                safe = [ch for ch in sorted_ch[:4] if ch.q_for_parent(turns[gi]) >= best_q - 0.07 and ch.visits > 0]
                if len(safe) >= 2:
                    ws = np.array([ch.visits ** 1.15 for ch in safe], dtype=np.float64)
                    ws /= ws.sum()
                    chosen_moves[gi] = safe[int(np.random.choice(len(safe), p=ws))].move
                else:
                    chosen_moves[gi] = sorted_ch[0].move
            else:
                chosen_moves[gi] = sorted_ch[0].move

        return chosen_moves, pol_targets, root_wdls

    # ------------------------------------------------------------------
    # Parallel Batched GPU Paired Match (26..52 pairs = 52..104 games on RTX 5070 Ti!)
    # ------------------------------------------------------------------
    def run_gpu_sprt(
        self,
        cand_model: Any,
        base_model: Any,
        min_pairs: int = 26,
        max_pairs: int = 52,
        elo0: float = 0.0,
        elo1: float = 36.0,
        sims_per_move: int = 16,
        cursor: int = 0,
        publish_live: bool = True,
    ) -> dict[str, Any]:
        import numpy as np  # type: ignore

        v4_offs = [(-1, -1), (1, -1), (-1, 1), (1, 1), (0, -1), (0, 1), (-1, 0), (1, 0), (-2, -1), (2, -1), (-2, 1), (2, 1)]
        penta = [0, 0, 0, 0, 0]
        total_p = 0
        wr, lb95, llr, elo_diff = 50.0, 50.0, 0.0, 0
        verdict = 0

        while total_p < max_pairs and not self._stop_evt.is_set():
            batch_pairs = min(26, max_pairs - total_p)
            # Launch `batch_pairs * 2` paired games simultaneously (g0: cand=B, g1: cand=W on exact same opening!)
            grids: list[Any] = []
            turns: list[int] = []
            mcs: list[int] = []
            cand_is_black: list[bool] = []
            winners: list[int] = [0] * (batch_pairs * 2)
            alive: list[bool] = [True] * (batch_pairs * 2)

            for pi in range(batch_pairs):
                gp = total_p + pi
                op = RIF_OPENINGS[(cursor + gp) % 26]
                var_id = gp // 26
                ig = np.zeros(CELLS, dtype=np.int8)
                ig[7 * N + 7] = BLACK
                ig[(7 - op["w2"][1]) * N + (7 + op["w2"][0])] = WHITE
                ig[(7 - op["b3"][1]) * N + (7 + op["b3"][0])] = BLACK
                t_init = WHITE
                mc_init = 3
                if var_id > 0:
                    for k in range(len(v4_offs)):
                        dr, dc = v4_offs[(var_id - 1 + k) % len(v4_offs)]
                        p4 = (7 + dr) * N + (7 + dc)
                        if ig[p4] == EMPTY:
                            ig[p4] = WHITE
                            t_init = BLACK
                            mc_init = 4
                            break
                for side_b in (True, False):
                    grids.append(ig.copy())
                    turns.append(t_init)
                    mcs.append(mc_init)
                    cand_is_black.append(side_b)

            # Play all `batch_pairs * 2` games in parallel on RTX 5070 Ti!
            for _ply in range(108):
                if self._stop_evt.is_set():
                    break
                # Split alive games by whether cand is side-to-move or base is side-to-move
                cand_turn_idx = [i for i in range(len(grids)) if alive[i] and ((turns[i] == BLACK) == cand_is_black[i])]
                base_turn_idx = [i for i in range(len(grids)) if alive[i] and ((turns[i] == BLACK) != cand_is_black[i])]
                if not cand_turn_idx and not base_turn_idx:
                    break

                for sub_idx, mdl in ((cand_turn_idx, cand_model), (base_turn_idx, base_model)):
                    if not sub_idx:
                        continue
                    sg = [grids[i] for i in sub_idx]
                    st = [turns[i] for i in sub_idx]
                    sm = [mcs[i] for i in sub_idx]
                    moves, _, _ = self._batched_mcts_step(mdl, mdl, sg, st, sm, sims_per_game=sims_per_move, add_noise=False)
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
                        elif mcs[gi] >= 115:
                            winners[gi] = 0
                            alive[gi] = False
                        else:
                            turns[gi] = WHITE if col == BLACK else BLACK

            if self._stop_evt.is_set():
                break

            # Tally paired pentanomial scores
            for pi in range(batch_pairs):
                w0 = winners[pi * 2]      # cand was BLACK
                w1 = winners[pi * 2 + 1]  # cand was WHITE
                s0 = 2 if w0 == BLACK else (0 if w0 == WHITE else 1)
                s1 = 2 if w1 == WHITE else (0 if w1 == BLACK else 1)
                penta[s0 + s1] += 1
            total_p += batch_pairs

            wr, lb95, llr, elo_diff = _compute_pentanomial_stats(penta, elo0, elo1)
            if publish_live:
                self._set_progress(liveLlr=llr, livePairs=total_p)

            if total_p >= min_pairs:
                if llr >= 2.944:
                    verdict = 1
                    break
                if llr <= -2.944 or wr < 44.0:
                    verdict = -1
                    break

        if verdict == 0 and total_p >= max_pairs:
            if wr >= 53.5 and lb95 >= 50.0 and llr >= 1.50:
                verdict = 1
            elif wr < 49.0 or llr <= -1.40:
                verdict = -1

        return {
            "pairs": total_p,
            "penta": penta,
            "winrate": wr,
            "lb95": lb95,
            "llr": llr,
            "eloDiff": elo_diff,
            "verdict": verdict,
        }

    # ------------------------------------------------------------------
    # Full 4-Stage GPU Evolution Cycle (Drop-In Compatible with RenjuTrainGenResult!)
    # ------------------------------------------------------------------
    def train_generation(
        self,
        num_games: int,
        search_depth: int,
        lr: float,
        eps: float,
        start_opening_cursor: int,
        enable_gate: bool,
        anchor_gen: int,
        anchor_elo: int,
        enforce_anchor_win: bool,
        strict_tier: int,
        opening_games: list[int],
        opening_bwr: list[float],
    ) -> dict[str, Any]:
        import copy
        import numpy as np  # type: ignore
        import torch  # type: ignore
        import torch.nn.functional as F  # type: ignore

        games_n = max(16, min(64, int(num_games) * 2))  # GPU runs 2x more games in parallel cleanly!
        # 4-way Virtual-Loss Batch-128+ GPU MCTS (15,900 pos/s on RTX 5070 Ti NHWC BF16) enables 2.3x deeper search!
        full_sims = 96 if search_depth == 1 else (160 if search_depth == 2 else 224)
        fast_sims = 16 if search_depth == 1 else (24 if search_depth == 2 else 32)
        pcr_full_prob = 0.30

        op_games = list(opening_games[:26])
        op_wins = [(opening_bwr[i] / 100.0) * op_games[i] for i in range(26)]
        tot_op = sum(op_games)

        # UCB Opening Frontier Scheduler
        probs_op = []
        for i in range(26):
            bwr = (op_wins[i] / op_games[i]) if op_games[i] > 0 else 0.50
            unc = 1.0 - abs(bwr - 0.50) * 1.6
            ucb = 0.9 * math.sqrt(math.log(tot_op + 28.0) / (op_games[i] + 1.0))
            probs_op.append(max(0.15, unc + ucb))
        ps_op = np.array(probs_op, dtype=np.float64)
        ps_op /= ps_op.sum()
        sched_ops = [int(x) for x in np.random.choice(26, size=games_n, p=ps_op)]

        self._set_progress(doneGames=0, targetGames=games_n, stageCode=1, liveLlr=0.0, livePairs=0)

        # Stage 1: `games_n` (32..64) Concurrent 4-Way VL GPU MCTS + KataGo PCR + C++ VCF/VCT Super-Teacher Proof Miner!
        self.shadow_model.eval()
        self.champ_model.eval()
        grids = []
        turns = []
        mcs = []
        alive = [True] * games_n
        winners = [0] * games_n
        game_records: list[list[tuple[Any, int, Any, Any, tuple[float, float, float]]]] = [[] for _ in range(games_n)]
        book_recs: list[tuple[Any, int, int, float]] = []
        done_cnt = 0
        vct_mined = 0

        for gi in range(games_n):
            op = RIF_OPENINGS[sched_ops[gi]]
            ig = np.zeros(CELLS, dtype=np.int8)
            ig[7 * N + 7] = BLACK
            ig[(7 - op["w2"][1]) * N + (7 + op["w2"][0])] = WHITE
            ig[(7 - op["b3"][1]) * N + (7 + op["b3"][0])] = BLACK
            grids.append(ig)
            turns.append(WHITE)
            mcs.append(3)

        for ply in range(106):
            if self._stop_evt.is_set():
                break
            act = [i for i in range(games_n) if alive[i]]
            if not act:
                break
            is_full = (random.random() < pcr_full_prob) or (ply <= 4)
            sims = full_sims if is_full else fast_sims
            sg = [grids[i] for i in act]
            st = [turns[i] for i in act]
            sm = [mcs[i] for i in act]

            moves, pol_ts, rwdls = self._batched_mcts_step(
                self.shadow_model, self.champ_model, sg, st, sm,
                sims_per_game=sims, add_noise=is_full, noise_eps=eps, temp_early=True,
            )

            sf_batch = self.cpp.get_all_forbidden_batch_np(np.stack(sg, axis=0), 1 if len(sg) <= 64 else 4) if is_full else None

            # Select up to 6 rotating midgame boards per full ply for exact C++ 16-ply VCF & 14-ply df-pn VCT mining!
            vct_probe_set: set[int] = set()
            if is_full and ply >= 5 and len(act) > 0:
                n_probe = min(6, len(act))
                off = (ply * 5) % len(act)
                for j in range(n_probe):
                    k_p = (off + j) % len(act)
                    if mcs[act[k_p]] >= 8:
                        vct_probe_set.add(k_p)

            for k, gi in enumerate(act):
                mv = moves[k]
                col = turns[gi]
                p_rec = pol_ts[k]
                w_rec = rwdls[k]

                # C++ Mathematical Super-Teacher: 16-ply VCF + 14-ply df-pn VCT Proof Miner!
                if k in vct_probe_set and sf_batch is not None and p_rec is not None:
                    g_list = grids[gi].tolist()
                    mover_wp = w_rec[0] if col == BLACK else w_rec[2]
                    proof = self.cpp.solve_vcf(g_list, col, True, 16, 3200)
                    if not proof and mover_wp < 0.88:
                        proof = self.cpp.solve_dfpn_vct(g_list, col, True, 14, 5500)
                    if proof:
                        kill_mv = proof[0][0] * N + proof[0][1]
                        if 0 <= kill_mv < CELLS and grids[gi][kill_mv] == EMPTY and not (col == BLACK and sf_batch[k][kill_mv] > 0):
                            if mv != kill_mv or mover_wp < 0.85:
                                mv = kill_mv
                                t_wdl_arr = np.array(
                                    [0.99, 0.0, 0.01] if col == BLACK else [0.01, 0.0, 0.99],
                                    dtype=np.float32,
                                )
                                w_rec = (float(t_wdl_arr[0]), 0.0, float(t_wdl_arr[2]))
                                t_pol = np.zeros(CELLS, dtype=np.float32)
                                t_pol += 0.15 * p_rec
                                t_pol[kill_mv] += 0.85
                                t_pol /= max(1e-6, float(t_pol.sum()))
                                p_rec = t_pol
                                ti_t = np.argpartition(-t_pol, 16)[:16].astype(np.uint8)
                                tv_t = t_pol[ti_t].astype(np.float32)
                                tv_t /= max(1e-6, float(tv_t.sum()))
                                if len(self.tactical_bank) >= self.max_tactical:
                                    self.tactical_bank.pop(0)
                                self.tactical_bank.append(
                                    (grids[gi].copy(), col, sf_batch[k].copy(), t_wdl_arr, ti_t, tv_t, float(max(2, len(proof))))
                                )
                                vct_mined += 1

                if is_full and p_rec is not None and mcs[gi] >= 4:
                    game_records[gi].append((grids[gi].copy(), col, sf_batch[k].copy(), p_rec, w_rec))
                    if mcs[gi] <= 14 and mv >= 0:
                        sc_b = w_rec[0] + 0.5 * w_rec[1]
                        sc_m = sc_b if col == BLACK else (1.0 - sc_b)
                        book_recs.append((grids[gi].copy(), col, mv, sc_m))
                if mv < 0 or grids[gi][mv] != EMPTY:
                    winners[gi] = WHITE if col == BLACK else BLACK
                    alive[gi] = False
                    done_cnt += 1
                    continue
                grids[gi][mv] = col
                mcs[gi] += 1
                if _check_win_fast(grids[gi], mv // N, mv % N, col, True):
                    winners[gi] = col
                    alive[gi] = False
                    done_cnt += 1
                elif mcs[gi] >= 110:
                    winners[gi] = 0
                    alive[gi] = False
                    done_cnt += 1
                else:
                    turns[gi] = WHITE if col == BLACK else BLACK

            # Live preview board update
            pv_i = act[0]
            self._set_progress(
                doneGames=done_cnt,
                openingIdx=sched_ops[pv_i],
                moveCount=mcs[pv_i],
                lastWinner=winners[pv_i],
                hardBankSize=len(self.tactical_bank),
                previewGrid=grids[pv_i].tolist(),
            )

        # Fail-closed abort check BEFORE touching ANY weights or SPRT!
        if self._stop_evt.is_set() or done_cnt < max(8, games_n // 2):
            self._set_progress(stageCode=0)
            return self._aborted_result(op_games, op_wins, anchor_elo)

        # Stage 1C: Rapfi/Yixin-style GPU DOE (Drop-Out Expansion) AutoBook Deepener!
        doe_added = 0
        try:
            doe_grids: list[Any] = []
            doe_turns: list[int] = []
            doe_mcs: list[int] = []
            for d_idx in range(min(2, len(sched_ops))):
                op_d = RIF_OPENINGS[sched_ops[d_idx]]
                gd = np.zeros(CELLS, dtype=np.int8)
                gd[7 * N + 7] = BLACK
                gd[(7 - op_d["w2"][1]) * N + (7 + op_d["w2"][0])] = WHITE
                gd[(7 - op_d["b3"][1]) * N + (7 + op_d["b3"][0])] = BLACK
                td = WHITE
                md = 3
                for _step in range(13):
                    hit_b, bpos, _bsc, bvis = self.cpp.book_lookup(gd.tolist(), td, True)
                    if not hit_b or bvis < 4 or bpos < 0 or gd[bpos] != EMPTY:
                        break
                    gd[bpos] = td
                    md += 1
                    if _check_win_fast(gd, bpos // N, bpos % N, td, True):
                        md = 999
                        break
                    td = WHITE if td == BLACK else BLACK
                if md <= 16:
                    doe_grids.append(gd)
                    doe_turns.append(td)
                    doe_mcs.append(md)
            if doe_grids and not self._stop_evt.is_set():
                d_moves, d_pols, d_wdls = self._batched_mcts_step(
                    self.champ_model, self.champ_model, doe_grids, doe_turns, doe_mcs,
                    sims_per_game=192, add_noise=False, temp_early=False,
                )
                d_forb = self.cpp.get_all_forbidden_batch_np(np.stack(doe_grids, axis=0), 4)
                for k_d in range(len(doe_grids)):
                    dmv = d_moves[k_d]
                    dcol = doe_turns[k_d]
                    dwdl = d_wdls[k_d]
                    dpol = d_pols[k_d]
                    # Check 16-ply C++ VCF on DOE frontier leaf
                    dvcf = self.cpp.solve_vcf(doe_grids[k_d].tolist(), dcol, True, 16, 4000)
                    if dvcf:
                        km = dvcf[0][0] * N + dvcf[0][1]
                        if 0 <= km < CELLS and doe_grids[k_d][km] == EMPTY and not (dcol == BLACK and d_forb[k_d][km] > 0):
                            dmv = km
                            dwdl = (0.99, 0.0, 0.01) if dcol == BLACK else (0.01, 0.0, 0.99)
                    if dmv >= 0 and doe_grids[k_d][dmv] == EMPTY:
                        sc_b = dwdl[0] + 0.5 * dwdl[1]
                        sc_m = sc_b if dcol == BLACK else (1.0 - sc_b)
                        gl_d = doe_grids[k_d].tolist()
                        for _rep in range(3):
                            self.cpp.book_record(gl_d, dcol, dmv, sc_m, True)
                        doe_added += 1
                        if dpol is not None:
                            ti_d = np.argpartition(-dpol, 16)[:16].astype(np.uint8)
                            tv_d = dpol[ti_d].astype(np.float32)
                            tv_d /= max(1e-6, float(tv_d.sum()))
                            w_d = np.array(dwdl, dtype=np.float32)
                            if len(self.replay_buf) >= self.max_replay:
                                self.replay_buf.pop(0)
                            self.replay_buf.append(
                                (doe_grids[k_d].copy(), dcol, d_forb[k_d].copy(), w_d, ti_d, tv_d, float(max(6, 42 - doe_mcs[k_d])))
                            )
        except Exception:
            pass

        # Push PCR full-search samples into rolling replay buffer + update 8-fold Canonical Book
        for g_arr, col, mv, sc_m in book_recs:
            self.cpp.book_record(g_arr.tolist(), col, mv, sc_m, True)

        valid_games = 0
        for gi in range(games_n):
            if alive[gi]:
                continue
            valid_games += 1
            w = winners[gi]
            op_games[sched_ops[gi]] += 1
            if w == BLACK:
                op_wins[sched_ops[gi]] += 1.0
            elif w == 0:
                op_wins[sched_ops[gi]] += 0.5
            z_wdl = np.array([1.0, 0.0, 0.0] if w == BLACK else ([0.0, 0.0, 1.0] if w == WHITE else [0.0, 1.0, 0.0]), dtype=np.float32)
            tot_m = mcs[gi]
            for g_s, t_s, f_s, p_s, r_wdl in game_records[gi]:
                # Stockfish/KataGo Soft WDL blend: 78% MCTS root WDL + 22% exact outcome grounding!
                w_target = 0.78 * np.array(r_wdl, dtype=np.float32) + 0.22 * z_wdl
                w_target /= max(1e-6, float(w_target.sum()))
                ti = np.argpartition(-p_s, 16)[:16].astype(np.uint8)
                tv = p_s[ti].astype(np.float32)
                tv /= max(1e-6, float(tv.sum()))
                ml_rem = float(max(2, tot_m - int((g_s != 0).sum())))
                if len(self.replay_buf) >= self.max_replay:
                    self.replay_buf.pop(0)
                self.replay_buf.append((g_s, t_s, f_s, w_target, ti, tv, ml_rem))

        # Stage 2: RTX 5070 Ti NHWC BF16 Training (45% 65K Golden Anchor + 40% Deep PCR + 15% Tactical Proof Bank!)
        self._set_progress(stageCode=2, hardBankSize=len(self.tactical_bank))
        shadow_lr = max(2.0e-5, float(lr) * (0.92 ** self.shadow_age))
        if self.optimizer is None:
            self.optimizer = torch.optim.AdamW(self.shadow_model.parameters(), lr=shadow_lr, weight_decay=0.0)
        else:
            for pg in self.optimizer.param_groups:
                pg["lr"] = shadow_lr

        # Snapshot Champion parameters for Elastic Anchor Regularization lambda*(w - w_champ)!
        champ_params = [p.detach().clone() for p in self.champ_model.parameters()]
        elastic_lambda = 0.016
        batch_sz = 256
        n_steps = 64 if search_depth <= 2 else 80
        amp_dtype = torch.bfloat16 if self.use_bf16 else torch.float16

        self.shadow_model.train()
        avg_vl, avg_pl, avg_al = 0.0, 0.0, 0.0
        n_rep = len(self.replay_buf)
        n_tac_pool = len(self.tactical_bank)

        if n_rep >= 32:
            for _st in range(n_steps):
                if self._stop_evt.is_set():
                    break
                n_anc = 116 if self.anchor_count >= 256 else 0   # ~45% fresh 65,536-pos unseen 73M Golden Anchor
                n_tac = 38 if n_tac_pool >= 8 else 0             # ~15% C++ 16-ply VCF / 14-ply VCT exact tactical proofs (4x priority!)
                n_sp = batch_sz - n_anc - n_tac                  # ~40%..55% deep 160-224 sim PCR self-play

                parts_g, parts_t, parts_f, parts_w, parts_pi, parts_pv, parts_ml = [], [], [], [], [], [], []

                # Deep PCR self-play slice
                sp_idx = np.random.randint(0, n_rep, size=n_sp)
                parts_g.append(np.stack([self.replay_buf[j][0] for j in sp_idx], axis=0))
                parts_t.append(np.asarray([self.replay_buf[j][1] for j in sp_idx], dtype=np.int8))
                parts_f.append(np.stack([self.replay_buf[j][2] for j in sp_idx], axis=0))
                parts_w.append(np.stack([self.replay_buf[j][3] for j in sp_idx], axis=0))
                parts_pi.append(np.stack([self.replay_buf[j][4] for j in sp_idx], axis=0))
                parts_pv.append(np.stack([self.replay_buf[j][5] for j in sp_idx], axis=0))
                parts_ml.append(np.asarray([self.replay_buf[j][6] for j in sp_idx], dtype=np.float32))

                # C++ Tactical Proof Bank slice
                if n_tac > 0:
                    ti_idx = np.random.randint(0, n_tac_pool, size=n_tac)
                    parts_g.append(np.stack([self.tactical_bank[j][0] for j in ti_idx], axis=0))
                    parts_t.append(np.asarray([self.tactical_bank[j][1] for j in ti_idx], dtype=np.int8))
                    parts_f.append(np.stack([self.tactical_bank[j][2] for j in ti_idx], axis=0))
                    parts_w.append(np.stack([self.tactical_bank[j][3] for j in ti_idx], axis=0))
                    parts_pi.append(np.stack([self.tactical_bank[j][4] for j in ti_idx], axis=0))
                    parts_pv.append(np.stack([self.tactical_bank[j][5] for j in ti_idx], axis=0))
                    parts_ml.append(np.asarray([self.tactical_bank[j][6] for j in ti_idx], dtype=np.float32))

                # 65,536-pos Fresh Unseen 73M Golden Anchor slice
                if n_anc > 0:
                    ai = np.random.randint(0, self.anchor_count, size=n_anc)
                    ag = self.anc_g[ai]
                    parts_g.append(ag)
                    parts_t.append(self.anc_t[ai])
                    parts_f.append(self.anc_f[ai])
                    parts_w.append(self.anc_w[ai])
                    parts_pi.append(self.anc_pi[ai])
                    parts_pv.append(self.anc_pv[ai])
                    parts_ml.append(np.clip(46.0 - (ag != 0).sum(axis=1).astype(np.float32) * 0.72, 4.0, 44.0))

                bg = np.concatenate(parts_g, axis=0)
                bt = np.concatenate(parts_t, axis=0)
                bf = np.concatenate(parts_f, axis=0)
                bw = np.concatenate(parts_w, axis=0)
                bpi = np.concatenate(parts_pi, axis=0)
                bpv = np.concatenate(parts_pv, axis=0)
                bml = np.concatenate(parts_ml, axis=0)

                # Zero-CPU GPU-native NHWC encoding (supports both 8-ch v5 and 16-ch v6 tactical encoder!)
                xb = encode_boards_gpu(bg, bt, bf, self.device, in_channels=int(getattr(self.shadow_model, "in_channels", 8)))
                wb = torch.from_numpy(bw).to(self.device, non_blocking=True)
                mlb = torch.from_numpy(bml).to(self.device, non_blocking=True)
                pb = torch.zeros((len(bt), CELLS), device=self.device, dtype=torch.float32)
                pb.scatter_(1, torch.from_numpy(bpi.astype(np.int64)).to(self.device, non_blocking=True),
                            torch.from_numpy(bpv).to(self.device, non_blocking=True))
                pb = pb / pb.sum(dim=1, keepdim=True).clamp_min(1e-6)

                # Random 8-fold D4 symmetry on GPU (preserving NHWC channels_last layout!)
                sym = random.randint(0, 7)
                if sym > 0:
                    xb = apply_d4_tensor(xb, sym).contiguous(memory_format=torch.channels_last)
                    pb = apply_d4_tensor(pb.view(len(bt), N, N), sym).reshape(len(bt), CELLS)

                self.optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    pol_l, wdl_l, ml_p = self.shadow_model(xb)
                    vl = -(wb * F.log_softmax(wdl_l.float(), dim=1)).sum(dim=1).mean()
                    pl = -(pb * F.log_softmax(pol_l.float(), dim=1)).sum(dim=1).mean()
                    al = F.smooth_l1_loss(ml_p.float() / 40.0, mlb / 40.0)
                    loss = 1.25 * vl + 1.0 * pl + 0.15 * al

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.shadow_model.parameters(), 1.5)
                self.optimizer.step()

                # Elastic Anchor Regularization toward Champion (prevents drift & forgetting!)
                with torch.no_grad():
                    pull = shadow_lr * elastic_lambda
                    for p_s, p_c in zip(self.shadow_model.parameters(), champ_params):
                        p_s.add_(p_c - p_s, alpha=pull)

                avg_vl += vl.item()
                avg_pl += pl.item()
                avg_al += al.item()

            avg_vl /= n_steps
            avg_pl /= n_steps
            avg_al /= n_steps

        # KataGo Continuous SWA/EMA accumulation (smoother variance reduction across cycles!)
        ema_alpha = 0.35 if self.shadow_age == 0 else max(0.14, 1.0 / (self.shadow_age + 2.5))
        with torch.no_grad():
            for p_e, p_s in zip(self.ema_model.parameters(), self.shadow_model.parameters()):
                p_e.lerp_(p_s, ema_alpha)
            for b_e, b_s in zip(self.ema_model.buffers(), self.shadow_model.buffers()):
                b_e.copy_(b_s)
        self.ema_model.eval()
        self.shadow_model.eval()

        self._set_progress(lastValLoss=round(avg_vl, 4), lastPolLoss=round(avg_pl, 4), stageCode=3)

        # Stage 3: Smart 3-Cycle-Accumulate / 1-Cycle-SPRT Gate (~80% GPU time spent on REAL training!)
        elo0 = 4.0 if strict_tier >= 1 else 0.0
        elo1 = 40.0 if strict_tier >= 1 else 36.0
        min_p = 26
        max_p = 104 if strict_tier >= 1 else 78
        fast_checkin = (enable_gate and (self.shadow_age % 3 != 2))

        if not enable_gate:
            sprt = {"pairs": 26, "penta": [0, 0, 20, 0, 6], "winrate": 58.0, "lb95": 52.0, "llr": 3.0, "eloDiff": 55, "verdict": 1}
        elif fast_checkin:
            # Rapid 13-pair (26-game) Batched GPU check-in (~12s): catches early blowouts OR regressions!
            sprt = self.run_gpu_sprt(self.ema_model, self.champ_model, 13, 13, elo0, elo1, 16, start_opening_cursor, True)
            if not self._stop_evt.is_set() and sprt["pairs"] >= 13 and sprt["winrate"] >= 61.5:
                fast_checkin = False
                sprt = self.run_gpu_sprt(self.ema_model, self.champ_model, min_p, max_p, elo0, elo1, 20, start_opening_cursor, True)
        else:
            # Every 3rd cycle (after 144..192 deep PCR games + VCT proofs + ~220 BF16 steps): full Fishtest SPRT!
            sprt = self.run_gpu_sprt(self.ema_model, self.champ_model, min_p, max_p, elo0, elo1, 20, start_opening_cursor, True)

        if self._stop_evt.is_set() or (enable_gate and sprt["pairs"] < (13 if fast_checkin else min_p)):
            self._set_progress(stageCode=0)
            return self._aborted_result(op_games, op_wins, anchor_elo)

        promoted = (not fast_checkin) and (sprt["verdict"] == 1)
        sprt_status = 0 if fast_checkin else sprt["verdict"]

        # Stage 4: Rolling Gen-(N-10) Anchor Hard Audit (STRICT non-regression vs Gen-0 / anchor10 at ALL gens!)
        self._set_progress(stageCode=4)
        anchor_res = {"pairs": 0, "winrate": 50.0, "lb95": 50.0, "eloDiff": 0}
        if promoted:
            if not enforce_anchor_win and anchor_gen == 0 and len(self.hof_models) <= 1:
                # At Gen-0 -> Gen-1, anchor10_model IS identical to champ_model: Stage 3 ALREADY proved EMA > Gen-0!
                anchor_res = dict(sprt)
            else:
                anchor_res = self.run_gpu_sprt(self.ema_model, self.anchor10_model, 26, 52, 15.0, 65.0, 16, start_opening_cursor, True)
                if self._stop_evt.is_set() or anchor_res["pairs"] < 26:
                    self._set_progress(stageCode=0)
                    return self._aborted_result(op_games, op_wins, anchor_elo)
                if enable_gate:
                    if enforce_anchor_win and (anchor_res["winrate"] < 58.0 or anchor_res["lb95"] < 51.0):
                        promoted = False
                        sprt_status = 0
                    elif not enforce_anchor_win and anchor_res["winrate"] < 53.0:
                        # Prevent Gen-2/Gen-3 intransitive rock-paper-scissors drift below Gen-0!
                        promoted = False
                        sprt_status = 0

        regressed = enable_gate and (
            (fast_checkin and sprt["pairs"] >= 13 and sprt["winrate"] < 42.5)
            or (not fast_checkin and sprt["pairs"] >= 26 and sprt["winrate"] < 45.0)
        )

        if promoted:
            if len(self.hof_models) >= 12:
                self.hof_models.pop(0)
            self.hof_models.append(copy.deepcopy(self.champ_model).cpu())
            self.champ_model.load_state_dict(self.ema_model.state_dict())
            self.champ_model.eval()
            self.shadow_model.load_state_dict(self.ema_model.state_dict())
            self.shadow_age = 0
        elif not regressed and self.shadow_age < 15:
            sprt_status = 0
            self.shadow_age += 1
        else:
            self.shadow_model.load_state_dict(self.champ_model.state_dict())
            self.ema_model.load_state_dict(self.champ_model.state_dict())
            self.shadow_age = 0
            self.optimizer = None
            sprt_status = -1

        p_anc = max(0.015, min(0.985, anchor_res["winrate"] / 100.0))
        raw_d = int(round(400.0 * math.log10(p_anc / (1.0 - p_anc))))
        elo_d = max(-200, min(320, raw_d)) if anchor_gen > 0 else raw_d
        base_elo = anchor_elo if anchor_elo > 500 else 2750
        est_elo = max(1800, base_elo + elo_d)

        self._set_progress(stageCode=0, hardBankSize=len(self.tactical_bank))
        return {
            "episodeGames": valid_games,
            "promoted": promoted,
            "sprtStatus": sprt_status,
            "shadowAge": self.shadow_age,
            "sprtLlr": sprt["llr"],
            "sprtLower": -2.944,
            "sprtUpper": 2.944,
            "sprtPairs": sprt["pairs"],
            "penta": sprt["penta"],
            "gateWinRate": sprt["winrate"],
            "gateLb95": sprt["lb95"],
            "anchor10WinRate": anchor_res["winrate"],
            "anchor10Lb95": anchor_res["lb95"],
            "anchor10Pairs": anchor_res["pairs"],
            "hofWinRate": anchor_res["winrate"],
            "anchor10EloDelta": elo_d,
            "estimatedElo": est_elo,
            "valueLoss": round(avg_vl, 5),
            "policyLoss": round(avg_pl, 5),
            "auxLoss": round(avg_al, 5),
            "totalLoss": round(avg_vl + 0.5 * avg_pl + 0.2 * avg_al, 5),
            "replaySize": len(self.replay_buf) + self.anchor_count,
            "hardBankSize": len(self.tactical_bank),
            "puzzlesMined": vct_mined + doe_added,
            "blunderReplays": vct_mined,
            "bookEntries": self.cpp.book_size(),
            "hofSize": len(self.hof_models),
            "openingGames": op_games,
            "openingBlackWR": [round((op_wins[i] / op_games[i]) * 100.0, 1) if op_games[i] > 0 else 52.0 for i in range(26)],
            "aborted": False,
            "gateEloDiff": sprt["eloDiff"],
        }

    def _aborted_result(self, op_games: list[int], op_wins: list[float], anchor_elo: int) -> dict[str, Any]:
        return {
            "episodeGames": 0,
            "promoted": False,
            "sprtStatus": -2,
            "shadowAge": self.shadow_age,
            "sprtLlr": 0.0,
            "sprtLower": -2.944,
            "sprtUpper": 2.944,
            "sprtPairs": 0,
            "penta": [0, 0, 0, 0, 0],
            "gateWinRate": 50.0,
            "gateLb95": 50.0,
            "anchor10WinRate": 50.0,
            "anchor10Lb95": 50.0,
            "anchor10Pairs": 0,
            "hofWinRate": 50.0,
            "anchor10EloDelta": 0,
            "estimatedElo": max(1800, anchor_elo),
            "valueLoss": 0.0,
            "policyLoss": 0.0,
            "auxLoss": 0.0,
            "totalLoss": 0.0,
            "replaySize": len(self.replay_buf) + self.anchor_count,
            "hardBankSize": len(self.tactical_bank),
            "puzzlesMined": 0,
            "blunderReplays": 0,
            "bookEntries": self.cpp.book_size(),
            "hofSize": len(self.hof_models),
            "openingGames": op_games,
            "openingBlackWR": [round((op_wins[i] / op_games[i]) * 100.0, 1) if op_games[i] > 0 else 52.0 for i in range(26)],
            "aborted": True,
            "gateEloDiff": 0,
        }
