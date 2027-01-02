"""Main Qt QObject controller connecting Opal QML UI to the C++20 Renju engine and local storage."""
from __future__ import annotations

import ctypes
import json
import os
import random
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from PySide6.QtCore import Property, QObject, QSettings, QTimer, Qt, Signal, Slot
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QFileDialog

from .apple_fonts import apple_ui_font_family
from .audio_fx import AcousticAudioFX
from .constants import (
    AI_PROFILES,
    BLACK,
    CELLS,
    CLASSIFICATION_META,
    EMPTY,
    FORBIDDEN_NAMES,
    N,
    PLAY_STYLE_CODES,
    POLICY_SENS_LABELS,
    RIF_OPENINGS,
    THINK_PACE_MULTIPLIERS,
    V4_WEIGHT_COUNT,
    VALUE_SENS_LABELS,
    WHITE,
    coord_to_str,
)
from .engine_bridge import RenjuEngine
from .gpu_mcts import GpuEvolutionTrainer, HybridGpuRenjuEngine
from .gpu_net import bootstrap_gpu_runtime, load_gpu_checkpoint, load_onnx_model, query_gpu_telemetry, save_gpu_checkpoint
from .storage import ModelStore, RecordLibrary, export_board_poster_png, export_sgf, parse_sgf_or_coords


class TianYuanController(QObject):
    optionsChanged = Signal()
    boardChanged = Signal()
    aiLiveChanged = Signal()
    arenaChanged = Signal()
    telemetryChanged = Signal()
    clockChanged = Signal()
    cricketChanged = Signal()
    labChanged = Signal()
    gpuChanged = Signal()
    libraryChanged = Signal()
    analysisChanged = Signal()
    toast = Signal(str, str)
    gameEnded = Signal(str, str, str)  # title, body, learnSummary
    stonePlacedFx = Signal(int, int, int, int)  # r, c, color, stepNum

    # Internal cross-thread queued signals
    _aiDone = Signal(int, object)
    _trainGenDone = Signal(int, object)
    _benchmarkDone = Signal(float, int, int)
    _rivalMatchDone = Signal(str, float, int)
    _analysisDone = Signal(int, object)
    _anchorLoaded = Signal(int)
    _gpuBootDone = Signal(object)

    def __init__(
        self,
        app_root: Path,
        data_root: Path,
        settings: QSettings,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.app_root = app_root
        self.data_root = data_root
        self._settings = settings

        self.engine = RenjuEngine()
        self.audio = AcousticAudioFX(app_root / "assets" / "audio", self)
        self.model_store = ModelStore(
            data_root / "models",
            factory_fallback=app_root / "models" / "alpharenju_v4_pretrained.json",
        )
        self.library = RecordLibrary(data_root / "data" / "records.db")

        # User preferences (Opal 2.0 macOS defaults)
        self._options: dict[str, Any] = {}
        defaults = {
            "sceneTheme": "opal",     # opal | starsea | sakura | monochrome (HoshiToolbox 4-Theme Gallery)
            "mode": "auto",
            "accent": "blue",
            "boardTheme": "kaya",
            "reduce": False,
            "opaque": False,
            "rail": "full",
            "sidebar": 224,
            "inspectorOpen": True,
            "inspectorWidth": 352,
            "soundEnabled": True,
            "soundVolume": 0.78,
            "showMoveNums": True,
            "showForbidden": True,
            "showHeatmap": True,
            "onlineLearn": True,
            "forbiddenEnforce": "block",
            "clockMinutes": 10,
            "thinkPace": "standard",  # quick | standard | deep (clock-aware autonomous thinking)
            "minMoveIntervalMs": 350, # minimum floor before placing AI move (0..60000ms, never caps thinking!)
            "playStyle": "sharp",     # sharp (proactive aggro) | balanced | solid
            "computeBackend": "auto", # auto (prefer RTX CUDA GPU) | gpu | cpu
            "sprtTier": 0,            # 0=competitive SPRT, 1=tournament
            "threads": min(6, max(1, (os.cpu_count() or 4) - 2)),
            "focusMode": False,
            "eloGate": True,
        }
        for k, d in defaults.items():
            raw = self._settings.value(f"prefs/{k}", d)
            if isinstance(d, bool):
                self._options[k] = str(raw).lower() in ("1", "true", "yes") if isinstance(raw, str) else bool(raw)
            elif isinstance(d, int):
                try:
                    self._options[k] = int(raw)
                except (ValueError, TypeError):
                    self._options[k] = d
            elif isinstance(d, float):
                try:
                    self._options[k] = float(raw)
                except (ValueError, TypeError):
                    self._options[k] = d
            else:
                self._options[k] = str(raw) if raw is not None else d

        self._options["sidebar"] = max(192, min(300, self._options["sidebar"]))
        self._options["inspectorWidth"] = max(300, min(430, self._options["inspectorWidth"]))
        self._options["minMoveIntervalMs"] = max(0, min(60000, int(self._options["minMoveIntervalMs"])))
        self.audio.set_enabled(self._options["soundEnabled"])
        self.audio.set_volume(self._options["soundVolume"])

        # Fast non-blocking startup: paint QML window in <0.8s, attach RTX GPU on background thread!
        self._drifted_warning = False
        self._anchor_ready_evt = threading.Event()
        self._cpu_anchor_started = False
        self._gpu_boot_evt = threading.Event()
        self._gpu_trainer_lock = threading.Lock()
        self._gpu_pro_human_lock = threading.Lock()
        self._gpu_freestyle_lock = threading.Lock()
        self._gpu_warming = False
        self._gpu_champ_model: Any = None
        cached_gpu_name = str(self._settings.value("cache/gpuName", "") or "")
        cached_gpu_elo = int(self._settings.value("cache/gpuElo", 3080) or 3080)
        cached_gpu_anchor = int(self._settings.value("cache/gpuAnchor", 131072) or 131072)
        cached_gpu_params = int(self._settings.value("cache/gpuParams", 29130405) or 29130405)
        self._gpu_anchor_count = cached_gpu_anchor
        self._gpu_param_count = cached_gpu_params
        self._gpu_info: dict[str, Any] = {
            "available": bool(cached_gpu_name),
            "name": cached_gpu_name or "正在检测 CUDA GPU…",
            "vramTotalMb": int(self._settings.value("cache/gpuVramMb", 0) or 0),
            "vramUsedMb": 0, "utilPct": 0, "tempC": 0,
            "precision": "BF16 Tensor Core" if cached_gpu_name else "CPU",
            "cudaVersion": "", "torchVersion": "",
        }
        self._gpu_engine: HybridGpuRenjuEngine | None = None
        self._gpu_pro_human_engine: HybridGpuRenjuEngine | None = None
        self._gpu_freestyle_engine: HybridGpuRenjuEngine | None = None
        self._gpu_trainer: GpuEvolutionTrainer | None = None
        self._gpu_meta: dict[str, Any] = {}
        self._gpu_factory_meta: dict[str, Any] = {}
        self._gpu_latest_path: Path = data_root / "models" / "alpharenju_v5_gpu_latest.pt"
        self._gpu_factory_path: Path | None = self._find_asset_file("alpharenju_v5_gpu_pretrained.pt")
        self._gpu_onnx_path: Path | None = (
            self._find_asset_file("alpharenju_v7_renju_ultra.onnx")
            or self._find_asset_file("alpharenju_v6_gpu.onnx")
        )
        self._gpu_pro_human_onnx_path: Path | None = self._find_asset_file("alpharenju_v6_pro_human.onnx")
        self._gpu_freestyle_onnx_path: Path | None = (
            self._find_asset_file("alpharenju_v7_freestyle_ultra.onnx")
            or self._find_asset_file("alpharenju_v6_freestyle.onnx")
        )
        self._ponder_stop_evt = threading.Event()
        self._ponder_thread: threading.Thread | None = None
        self._cpu_state_cache: dict[str, Any] = {}
        self._load_initial_models(fast_boot=True)
        # Pre-seed cached Elo for zero-flicker Frame 1 when GPU backend is enabled
        if str(self._options.get("computeBackend", "auto")) != "cpu" and (
            self._gpu_onnx_path is not None or self._gpu_factory_path is not None
        ):
            self._snapshot_cpu_view()
            self._latest_elo = cached_gpu_elo
            self._gpu_warming = True

        # Game state
        self._game_mode = "pvai"  # pvai | pvp | aivai
        self._rule_preset = "rif_standard"  # rif_standard | renju_free_open | rif_classic | swap2_gomoku | freestyle
        self._human_color = BLACK
        self._ai_level = "master"
        self._grid: list[int] = [EMPTY] * CELLS
        self._forbidden_map: list[int] = [0] * CELLS
        self._moves: list[dict[str, Any]] = []
        self._phase_history: list[str] = []  # Exact protocol phase before each move (fixes undo!)
        self._search_vals: list[float] = []
        self._view_step = 0
        self._turn = BLACK
        self._game_over = False
        self._winner = 0
        self._win_reason = ""
        self._win_line: list[dict[str, int]] = []
        self._black_win_prob = 0.52
        self._wdl_black = 0.50
        self._wdl_draw = 0.04
        self._wdl_white = 0.46
        self._current_opening: dict[str, Any] | None = None
        self._protocol_phase = "normal"
        self._tentative_black_is_human = True
        self._fifth_candidates: list[dict[str, int]] = []
        self._swapped = False
        self._last_saved_record_id: int | None = None

        # Variation sandbox ("what-if" review branch without destroying main game!)
        self._branch_active = False
        self._branch_base_step = 0
        self._branch_moves: list[dict[str, Any]] = []

        # AI state & telemetry
        self._ai_thinking = False
        self._ai_live_text = ""
        self._ai_live_timer = QTimer(self)
        self._ai_live_timer.setInterval(150)
        self._ai_live_timer.timeout.connect(self._poll_ai_live)
        self._ai_candidates: list[dict[str, Any]] = []
        self._hint_move: dict[str, int] | None = None
        self._ai_req_id = 0
        p_m = f"{self._gpu_param_count / 1e6:.1f}M" if self._gpu_param_count >= 1_000_000 else "29.1M"
        self._telemetry: dict[str, Any] = {
            "depth": "-",
            "nodes": "0",
            "nps": "-",
            "elapsedMs": 0,
            "budgetText": "-",
            "timeExtended": False,
            "pv": "等待落子...",
            "statusText": "待命",
            "statusCode": 0,
            "policyPrior": "-",
            "movesLeft": "-",
            "bookHit": False,
            "learnMsg": (
                f"AlphaRenju 7.0 Apex · {p_m} StarDome-v7 GPU 引擎已就绪 · Elo {self._latest_elo}"
                if (self.is_gpu_active() or self._gpu_warming) else
                f"ApexNNUE 7.0 CPU 引擎已就绪 · Elo {self._latest_elo} · 8重开局书 {self._book_entries} 条"
            ),
        }

        # Clocks
        self._black_time_sec = self._options["clockMinutes"] * 60
        self._white_time_sec = self._options["clockMinutes"] * 60
        self._clock_timer = QTimer(self)
        self._clock_timer.setInterval(1000)
        self._clock_timer.timeout.connect(self._on_clock_tick)
        self._clock_timer.start()

        # AI Cricket (AI vs AI)
        self._cricket_running = False
        self._cricket_speed_ms = int(self._options["minMoveIntervalMs"])
        self._cricket_loop = True
        self._cricket_black = "evolved_master"
        self._cricket_white = "evolved_trap"
        self._cricket_cursor = 3
        self._cricket_stats = {"black": 0, "white": 0, "draw": 0, "learned": 0}
        self._cricket_timer = QTimer(self)
        self._cricket_timer.setSingleShot(True)
        self._cricket_timer.timeout.connect(self._on_cricket_next)
        self._ai_search_started_at = 0.0

        # Evolution Lab 4.5 state (Stockfish Deep Rescoring + 35% 73M Golden Anchor + Elastic Reg + DOE Book + SPRT)
        self._lab_training = False
        self._lab_continuous = False
        self._lab_anti_sleep = False
        self._last_anti_sleep_ping = 0.0
        self._lab_req_id = 0
        self._lab_target_gens = 0
        self._lab_done_gens = 0
        self._lab_games_per_gen = 20
        self._lab_lr = 0.00025
        self._lab_eps = 0.14
        self._lab_depth = 3
        self._lab_opening_cursor = 0
        self._lab_reject_streak = 0
        self._lab_stage_code = 0
        self._lab_stage_text = "就绪"
        self._lab_sprt_status = 0
        self._lab_shadow_age = 0
        self._lab_sprt_llr = 0.0
        self._lab_live_llr = 0.0
        self._lab_sprt_pairs = 0
        self._lab_live_pairs = 0
        self._lab_penta = [0, 0, 0, 0, 0]
        self._lab_gate_wr = 50.0
        self._lab_gate_lb95 = 50.0
        self._lab_anchor_lb95 = 50.0
        self._lab_hard_bank_size = 0
        self._lab_puzzles_mined = 0
        self._lab_blunder_replays = 0
        self._lab_overnight_start = 0.0
        self._lab_overnight_cycles = 0
        self._lab_overnight_promos = 0
        self._lab_status_line = (
            f"AlphaRenju 7.0 Apex ({self._gpu_info.get('name', 'GPU')} · {self._gpu_info.get('precision', 'FP16')}) 就绪 · "
            f"29.1M StarDome-v7 + C++20 原生 DAG-MCTS · Elo {self._latest_elo}。"
            if (self.is_gpu_active() or self._gpu_warming) else
            f"ApexNNUE 7.0 CPU 引擎就绪 · 四向增量 NNUE + 40层 df-pn VCT (Elo {self._latest_elo})。"
        )
        self._lab_progress_pct = 0.0
        self._lab_progress_text = "就绪"
        self._lab_preview_grid = [0] * CELLS
        self._lab_preview_label = "等待训练启动"
        self._lab_poll_timer = QTimer(self)
        self._lab_poll_timer.setInterval(180)
        self._lab_poll_timer.timeout.connect(self._poll_train_progress)
        self._gpu_telem_timer = QTimer(self)
        self._gpu_telem_timer.setInterval(2000)
        self._gpu_telem_timer.timeout.connect(self._poll_gpu_telemetry)
        if self._gpu_info.get("available"):
            self._gpu_telem_timer.start()

        # Library & Post-game analysis state (seeded lazily right after first frame paints!)
        self._records_cache: list[dict[str, Any]] = []
        self._record_query = ""
        self._record_starred_only = False
        self._record_category = "all"
        self._library_seeded = False
        self._analyzing = False
        self._analysis_req_id = 0
        self._current_analysis: list[dict[str, Any]] = []
        self._active_record_id: int | None = None

        # Wire internal queued signals
        self._aiDone.connect(self._handle_ai_result, Qt.ConnectionType.QueuedConnection)
        self._trainGenDone.connect(self._handle_train_gen_done, Qt.ConnectionType.QueuedConnection)
        self._benchmarkDone.connect(self._handle_benchmark_done, Qt.ConnectionType.QueuedConnection)
        self._rivalMatchDone.connect(self._handle_rival_match_done, Qt.ConnectionType.QueuedConnection)
        self._analysisDone.connect(self._handle_analysis_done, Qt.ConnectionType.QueuedConnection)
        self._anchorLoaded.connect(self._handle_anchor_loaded, Qt.ConnectionType.QueuedConnection)
        self._gpuBootDone.connect(self._handle_gpu_boot_done, Qt.ConnectionType.QueuedConnection)

        self.startNewGame("")
        # Schedule non-blocking post-first-frame GPU & Library warmups (zero GIL contention during QML load!)
        QTimer.singleShot(30, self._start_gpu_bootstrap_async)
        QTimer.singleShot(60, self._deferred_library_init)

    # ------------------------------------------------------------------
    # Model Loading & Persistence (AlphaRenju 3.5 MixNet-76K + Gen-10 Anchor + HoF + Book)
    # ------------------------------------------------------------------
    def _deferred_library_init(self) -> None:
        if self._library_seeded:
            return
        self._library_seeded = True
        pro_cls_path = self._find_asset_file("pro_classics_300.json")
        if pro_cls_path is not None:
            self.library.seed_pro_classics(pro_cls_path)
        self.refreshLibrary()

    def _load_initial_models(self, fast_boot: bool = False) -> None:
        latest, factory = self.model_store.load_latest_or_factory()
        self._factory_data = factory
        self._drifted_warning = False

        gen0_b64 = factory.get("gen0WeightsB64")
        if isinstance(gen0_b64, str) and gen0_b64:
            self.engine.set_v4_weights_b64(1, gen0_b64)
        else:
            self.engine.v4_init_gen0(1, 0xA1FA40001234)
        self._apply_model_dict(latest, rebuild_hof=not fast_boot)
        # Load Clean-Room Dual-Rule Incremental ApexNNUE-v7 (~707 KB -> 80K+ NPS pure CPU fallback!)
        nnue_p = self._find_asset_file("apex_nnue_v7.bin")
        if nnue_p is not None:
            try:
                self.engine.nnue_load_file(nnue_p)
            except Exception:
                pass
        doe_bk_p = self._find_asset_file("mobile_opening_book.json")
        if doe_bk_p is not None:
            try:
                bk_entries = json.loads(doe_bk_p.read_text(encoding="utf-8"))
                if isinstance(bk_entries, list) and len(bk_entries) > self.engine.book_size():
                    self.engine.book_import(bk_entries)
                    self._book_entries = self.engine.book_size()
            except Exception:
                pass
        if not fast_boot:
            self._load_golden_anchor()

    def _load_golden_anchor(self) -> None:
        if self._cpu_anchor_started:
            return
        self._cpu_anchor_started = True
        candidates = [
            self.data_root / "models" / "golden_anchor_v4.bin.z",
            self.app_root / "models" / "golden_anchor_v4.bin.z",
        ]
        if getattr(sys, "frozen", False):
            meipass = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
            candidates.append(meipass / "models" / "golden_anchor_v4.bin.z")
        target = next((p for p in candidates if p.is_file()), None)
        if target is None:
            self._anchor_ready_evt.set()
            return
        n_threads = max(2, int(self._options.get("threads", 4)))

        def _bg_load() -> None:
            loaded = 0
            try:
                loaded = self.engine.load_golden_anchor_file(target, num_threads=n_threads)
            except Exception:
                pass
            finally:
                self._anchor_ready_evt.set()
                self._anchorLoaded.emit(loaded)

        threading.Thread(target=_bg_load, name="renju-anchor-loader", daemon=True).start()

    @Slot(int)
    def _handle_anchor_loaded(self, count: int) -> None:
        if count > 0 and not self._lab_training and not self.is_gpu_active():
            self._lab_status_line = (
                f"AlphaRenju 4.5 CPU 深算重标 + 73M 黄金锚点 ({count}局) 就绪 · "
                f"Fishtest 五项式 SPRT + 十代锚点 Gen-{self._anchor_gen} (Elo {self._anchor_elo})。"
            )
            self.labChanged.emit()

    # ------------------------------------------------------------------
    # AlphaRenju 5.0 GPU Engine (RTX 5070 Ti CUDA BF16 + 3.16M ResNet-SE)
    # ------------------------------------------------------------------
    def is_gpu_active(self) -> bool:
        return self._gpu_engine is not None and str(self._options.get("computeBackend", "auto")) != "cpu"

    def _find_asset_file(self, rel_name: str) -> Path | None:
        cands = [
            self.data_root / "models" / rel_name,
            self.app_root / "models" / rel_name,
        ]
        if getattr(sys, "frozen", False):
            meipass = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
            cands.append(meipass / "models" / rel_name)
        return next((p for p in cands if p.is_file()), None)

    def wait_gpu_ready(self, timeout: float = 15.0) -> bool:
        """Wait for background GPU attach (safe for tests or CLI scripts)."""
        if not self._gpu_warming and self._gpu_boot_evt.is_set():
            return self.is_gpu_active()
        if not self._gpu_boot_evt.is_set() and not getattr(self, "_gpu_boot_started", False):
            self._start_gpu_bootstrap_async()
        from PySide6.QtCore import QCoreApplication
        deadline = time.monotonic() + timeout
        while not self._gpu_boot_evt.is_set() and time.monotonic() < deadline:
            QCoreApplication.processEvents()
            time.sleep(0.02)
        QCoreApplication.processEvents()
        return self.is_gpu_active()

    def _start_gpu_bootstrap_async(self) -> None:
        if getattr(self, "_gpu_boot_started", False):
            return
        self._gpu_boot_started = True
        has_any_model = (self._gpu_onnx_path is not None) or (self._gpu_factory_path is not None)
        if str(self._options.get("computeBackend", "auto")) == "cpu" or not has_any_model:
            self._gpu_warming = False
            self._gpu_boot_evt.set()
            self._load_golden_anchor()
            self.gpuChanged.emit()
            return

        self._gpu_warming = True
        self.gpuChanged.emit()

        onnx_main = self._gpu_onnx_path
        factory_pt = self._gpu_factory_path
        latest_pt = self._gpu_latest_path if self._gpu_latest_path.is_file() else factory_pt
        anc_npz = self._find_asset_file("golden_anchor_gpu_v5.npz")
        data_root = self.data_root
        app_root = self.app_root
        cpp_eng = self.engine
        want_active = str(self._options.get("computeBackend", "auto")) != "cpu"

        def _worker() -> None:
            payload: dict[str, Any] = {"ok": False}
            try:
                gpu_info = bootstrap_gpu_runtime(data_root, app_root)
                payload["gpu_info"] = gpu_info
                backend = str(gpu_info.get("backend", "cpu"))
                champ_m = None
                latest_meta: dict[str, Any] = {}
                gpu_eng = None
                loaded_name = ""

                if gpu_info.get("available") and backend == "directml" and onnx_main is not None:
                    champ_m, latest_meta = load_onnx_model(onnx_main, device_id=int(gpu_info.get("dmlDeviceId", 0)))
                    gpu_eng = HybridGpuRenjuEngine(cpp_eng, champ_m, "directml", warm_cudnn=False)
                    loaded_name = onnx_main.name
                elif gpu_info.get("available") and latest_pt is not None and factory_pt is not None:
                    champ_m, latest_meta = load_gpu_checkpoint(latest_pt, "cuda")
                    gpu_eng = HybridGpuRenjuEngine(cpp_eng, champ_m, "cuda", warm_cudnn=True)
                    loaded_name = latest_pt.name

                if champ_m is not None and gpu_eng is not None:
                    anc_cnt = int(latest_meta.get("anchorCount") or (131072 if anc_npz is not None else 131072))
                    params = int(champ_m.param_count())
                    elo = int(latest_meta.get("elo", latest_meta.get("gen0Elo", 2833)))
                    # Import pro-verified opening book right on background thread if present
                    bk_src = latest_meta.get("openingBook")
                    if isinstance(bk_src, list) and len(bk_src) > cpp_eng.book_size():
                        cpp_eng.book_import(bk_src)
                    payload.update({
                        "ok": True,
                        "champ_m": champ_m,
                        "gpu_eng": gpu_eng,
                        "latest_meta": dict(latest_meta),
                        "factory_meta": dict(latest_meta),
                        "anchor_count": anc_cnt,
                        "param_count": params,
                        "latest_name": loaded_name,
                        "book_size": cpp_eng.book_size(),
                    })
                    try:
                        log_p = data_root / "data" / "gpu_bootstrap.log"
                        with log_p.open("a", encoding="utf-8") as lf:
                            lf.write(
                                f"ENGINE_READY: backend={backend} active={want_active} model={loaded_name} "
                                f"params={params} book={cpp_eng.book_size()} elo={elo}\n"
                            )
                    except Exception:
                        pass
            except Exception:
                import traceback
                try:
                    log_p = data_root / "data" / "gpu_bootstrap.log"
                    with log_p.open("a", encoding="utf-8") as lf:
                        lf.write("ENGINE_INIT_EXCEPTION:\n" + traceback.format_exc() + "\n")
                except Exception:
                    pass
            finally:
                self._gpu_boot_evt.set()
                self._gpuBootDone.emit(payload)

        threading.Thread(target=_worker, name="renju-gpu-boot", daemon=True).start()

    @Slot(object)
    def _handle_gpu_boot_done(self, payload: Any) -> None:
        self._gpu_warming = False
        if not isinstance(payload, dict):
            self._load_golden_anchor()
            self.gpuChanged.emit()
            return
        if "gpu_info" in payload:
            self._gpu_info = dict(payload["gpu_info"])
        if payload.get("ok"):
            self._gpu_champ_model = payload["champ_m"]
            self._gpu_engine = payload["gpu_eng"]
            self._gpu_meta = dict(payload["latest_meta"])
            self._gpu_factory_meta = dict(payload.get("factory_meta") or self._gpu_meta)
            self._gpu_anchor_count = int(payload.get("anchor_count", 131072))
            self._gpu_param_count = int(payload.get("param_count", 12587205))
            if int(payload.get("book_size", 0)) > self._book_entries:
                self._book_entries = int(payload["book_size"])
            if not self._cpu_state_cache:
                self._snapshot_cpu_view()
            if self.is_gpu_active():
                self._apply_gpu_view()
                p_m = f"{self._gpu_param_count / 1e6:.1f}M"
                arch_tag = "StarDome-v7 Apex" if self._gpu_param_count > 16_000_000 else "StarDome-v6"
                self._lab_status_line = (
                    f"AlphaRenju 7.0 Apex ({self._gpu_info.get('name', 'GPU')} · {self._gpu_info.get('precision', 'FP16')}) 就绪 · "
                    f"{p_m} {arch_tag} + C++20 原生 DAG-MCTS · Elo {self._latest_elo}。"
                )
                self._telemetry["learnMsg"] = (
                    f"AlphaRenju 7.0 Apex · {p_m} {arch_tag} GPU 引擎已就绪 · Elo {self._latest_elo}"
                )
            # Cache GPU metadata so next startup paints accurate header on Frame 1 (<0.7s)!
            try:
                self._settings.setValue("cache/gpuName", str(self._gpu_info.get("name", "")))
                self._settings.setValue("cache/gpuVramMb", int(self._gpu_info.get("vramTotalMb", 0)))
                self._settings.setValue("cache/gpuElo", int(self._latest_elo))
                self._settings.setValue("cache/gpuAnchor", int(self._gpu_anchor_count))
                self._settings.setValue("cache/gpuParams", int(self._gpu_param_count))
            except Exception:
                pass
            if self._gpu_info.get("available") and not self._gpu_telem_timer.isActive():
                self._gpu_telem_timer.start()
        else:
            self._gpu_engine = None
            self._gpu_trainer = None
            self._load_golden_anchor()
        self.gpuChanged.emit()
        self.labChanged.emit()
        self.arenaChanged.emit()
        self.telemetryChanged.emit()

    def _ensure_gpu_trainer(self) -> GpuEvolutionTrainer | None:
        """Lazy on-demand builder for GpuEvolutionTrainer (saves ~3.5s & ~400MB VRAM at normal app launch!)."""
        if self._gpu_trainer is not None:
            return self._gpu_trainer
        with self._gpu_trainer_lock:
            if self._gpu_trainer is not None:
                return self._gpu_trainer
            if self._gpu_champ_model is None or self._gpu_factory_path is None:
                return None
            try:
                gen0_m, factory_meta = load_gpu_checkpoint(self._gpu_factory_path, "cuda")
                anc_npz = self._find_asset_file("golden_anchor_gpu_v5.npz")
                trainer = GpuEvolutionTrainer(self.engine, self._gpu_champ_model, gen0_m, anc_npz, "cuda")
                self._gpu_factory_meta = dict(factory_meta)
                self._gpu_anchor_count = int(trainer.anchor_count or self._gpu_anchor_count)
                self._gpu_trainer = trainer
                return trainer
            except Exception:
                return None

    def _ensure_gpu_pro_human(self) -> HybridGpuRenjuEngine | None:
        """Lazy on-demand loader for 职业九段·拟人名局流 (supports both DirectML ONNX & PyTorch CUDA!)."""
        if self._gpu_pro_human_engine is not None:
            return self._gpu_pro_human_engine
        with self._gpu_pro_human_lock:
            if self._gpu_pro_human_engine is not None:
                return self._gpu_pro_human_engine
            if not self._gpu_info.get("available"):
                return None
            backend = str(self._gpu_info.get("backend", "cpu"))
            try:
                if backend == "directml" and self._gpu_pro_human_onnx_path is not None:
                    ph_m, _ph_meta = load_onnx_model(
                        self._gpu_pro_human_onnx_path,
                        device_id=int(self._gpu_info.get("dmlDeviceId", 0)),
                    )
                    self._gpu_pro_human_engine = HybridGpuRenjuEngine(self.engine, ph_m, "directml", warm_cudnn=False)
                    return self._gpu_pro_human_engine
                pro_hum_pt = self._find_asset_file("alpharenju_v6_pro_human.pt")
                if pro_hum_pt is not None:
                    ph_m, _ph_meta = load_gpu_checkpoint(pro_hum_pt, "cuda")
                    self._gpu_pro_human_engine = HybridGpuRenjuEngine(self.engine, ph_m, "cuda", warm_cudnn=False)
                    return self._gpu_pro_human_engine
            except Exception:
                return None
            return None

    def _ensure_gpu_freestyle(self) -> HybridGpuRenjuEngine | None:
        """Lazy on-demand loader for Plan B 12.6M Freestyle Pure-STM Specialist (DirectML ONNX or PyTorch CUDA)."""
        if self._gpu_freestyle_engine is not None:
            return self._gpu_freestyle_engine
        with self._gpu_freestyle_lock:
            if self._gpu_freestyle_engine is not None:
                return self._gpu_freestyle_engine
            if not self._gpu_info.get("available"):
                return None
            backend = str(self._gpu_info.get("backend", "cpu"))
            try:
                fs_onnx = (
                    self._gpu_freestyle_onnx_path
                    or self._find_asset_file("alpharenju_v7_freestyle_ultra.onnx")
                    or self._find_asset_file("alpharenju_v6_freestyle.onnx")
                )
                if backend == "directml" and fs_onnx is not None:
                    fs_m, fs_meta = load_onnx_model(
                        fs_onnx,
                        device_id=int(self._gpu_info.get("dmlDeviceId", 0)),
                    )
                    bk_fs = fs_meta.get("openingBook")
                    if isinstance(bk_fs, list) and bk_fs:
                        self.engine.book_merge(bk_fs)
                    self._gpu_freestyle_engine = HybridGpuRenjuEngine(self.engine, fs_m, "directml", warm_cudnn=False)
                    return self._gpu_freestyle_engine
                fs_pt = (
                    self._find_asset_file("alpharenju_v7_freestyle_ultra.pt")
                    or self._find_asset_file("alpharenju_v6_freestyle.pt")
                )
                if fs_pt is not None:
                    fs_m, fs_meta = load_gpu_checkpoint(fs_pt, "cuda")
                    bk_fs = fs_meta.get("openingBook")
                    if isinstance(bk_fs, list) and bk_fs:
                        self.engine.book_merge(bk_fs)
                    self._gpu_freestyle_engine = HybridGpuRenjuEngine(self.engine, fs_m, "cuda", warm_cudnn=False)
                    return self._gpu_freestyle_engine
            except Exception:
                return None
            return None

    def _snapshot_cpu_view(self) -> None:
        self._cpu_state_cache = {
            "generation": self._generation,
            "totalTrainedGames": self._total_trained_games,
            "latestValLoss": self._latest_val_loss,
            "latestPolLoss": self._latest_pol_loss,
            "latestLoss": self._latest_loss,
            "latestWinRate": self._latest_winrate,
            "latestHofWinRate": self._latest_hof_winrate,
            "latestElo": self._latest_elo,
            "anchorGen": self._anchor_gen,
            "anchorElo": self._anchor_elo,
            "anchorDelta": self._anchor_delta,
            "trainingHistory": list(self._training_history),
        }

    def _apply_cpu_view(self) -> None:
        if not self._cpu_state_cache:
            return
        c = self._cpu_state_cache
        self._generation = int(c["generation"])
        self._total_trained_games = int(c["totalTrainedGames"])
        self._latest_val_loss = float(c["latestValLoss"])
        self._latest_pol_loss = float(c["latestPolLoss"])
        self._latest_loss = float(c["latestLoss"])
        self._latest_winrate = float(c["latestWinRate"])
        self._latest_hof_winrate = float(c["latestHofWinRate"])
        self._latest_elo = int(c["latestElo"])
        self._anchor_gen = int(c["anchorGen"])
        self._anchor_elo = int(c["anchorElo"])
        self._anchor_delta = int(c["anchorDelta"])
        self._training_history = list(c["trainingHistory"])

    def _apply_gpu_view(self) -> None:
        m = self._gpu_meta or self._gpu_factory_meta
        if not m:
            return
        g0_elo = int(self._gpu_factory_meta.get("gen0Elo", 2750))
        self._generation = int(m.get("generation", 0))
        self._total_trained_games = int(m.get("totalTrainedGames", 0))
        self._latest_val_loss = float(m.get("valWdlCe", 0.52))
        self._latest_pol_loss = float(m.get("valPolCe", 1.15))
        self._latest_loss = round(self._latest_val_loss + 0.5 * self._latest_pol_loss, 5)
        self._latest_winrate = float(m.get("latestWinRate", 50.0))
        self._latest_hof_winrate = float(m.get("latestHofWinRate", 50.0))
        self._latest_elo = int(m.get("elo", g0_elo))
        self._anchor_gen = int(m.get("anchorGen", 0))
        self._anchor_elo = int(m.get("anchorElo", g0_elo))
        self._anchor_delta = self._latest_elo - self._anchor_elo
        hist = m.get("trainingHistory") or self._gpu_factory_meta.get("trainingHistory") or []
        self._training_history = [dict(h) for h in hist]

    def _save_gpu_state(self, snapshot: bool = False) -> Path | None:
        champ = self._gpu_trainer.champ_model if self._gpu_trainer is not None else self._gpu_champ_model
        if champ is None:
            return None
        meta = dict(self._gpu_meta)
        meta.update({
            "generation": self._generation,
            "elo": self._latest_elo,
            "gen0Elo": int(self._gpu_factory_meta.get("gen0Elo", 2833)),
            "totalTrainedGames": self._total_trained_games,
            "valWdlCe": round(self._latest_val_loss, 5),
            "valPolCe": round(self._latest_pol_loss, 5),
            "latestWinRate": round(self._latest_winrate, 1),
            "latestHofWinRate": round(self._latest_hof_winrate, 1),
            "anchorGen": self._anchor_gen,
            "anchorElo": self._anchor_elo,
            "trainingHistory": self._training_history[-240:],
            "savedAt": datetime.now().isoformat(),
        })
        self._gpu_meta = meta
        save_gpu_checkpoint(self._gpu_latest_path, champ, meta)
        if snapshot:
            cp_dir = self.data_root / "models" / "checkpoints_v5_gpu"
            cp_path = cp_dir / f"v5_gpu_gen{self._generation:04d}_elo{self._latest_elo}.pt"
            save_gpu_checkpoint(cp_path, champ, meta)
            return cp_path
        return self._gpu_latest_path

    def _poll_gpu_telemetry(self) -> None:
        if not self._gpu_info.get("available"):
            return
        self._gpu_info = query_gpu_telemetry(force_smi=False)
        self.gpuChanged.emit()

    def _sync_anchor10_slot(self) -> None:
        ag, aelo, ab64 = self.model_store.find_anchor10_model(self._generation, self._factory_data)
        self._anchor_gen = ag
        self._anchor_elo = aelo
        if ab64:
            self.engine.set_v4_weights_b64(3, ab64)
        else:
            self.engine.set_v4_weights(3, self.engine.get_v4_weights_bytes(1))

    def _apply_model_dict(self, src: dict[str, Any], rebuild_hof: bool = False) -> None:
        if isinstance(src.get("weightsB64"), str) and src["weightsB64"]:
            self.engine.set_v4_weights_b64(0, src["weightsB64"])
        elif isinstance(src.get("weights"), list):
            self.engine.set_v4_weights(0, src["weights"])

        book = src.get("book")
        if isinstance(book, list):
            self.engine.book_import(book)

        if rebuild_hof:
            self.engine.hof_clear()
            fb64 = self._factory_data.get("weightsB64")
            if isinstance(fb64, str) and fb64:
                self.engine.hof_push_b64(fb64)
            for cp in self.model_store.list_checkpoints()[:12]:
                if cp["id"] == "factory_v4":
                    continue
                try:
                    cdata = json.loads(Path(cp["path"]).read_text(encoding="utf-8"))
                    if isinstance(cdata.get("weightsB64"), str) and cdata["weightsB64"]:
                        self.engine.hof_push_b64(cdata["weightsB64"])
                except Exception:
                    pass

        self._generation = int(src.get("generation", 1))
        self._total_trained_games = int(src.get("totalTrainedGames", 0))
        hist = src.get("trainingHistory") or self._factory_data.get("trainingHistory") or []
        self._training_history = [dict(h) for h in hist]
        last_h = self._training_history[-1] if self._training_history else {}
        self._latest_val_loss = float(src.get("latestValLoss", last_h.get("valLoss", 0.72)))
        self._latest_pol_loss = float(src.get("latestPolLoss", last_h.get("polLoss", 1.25)))
        self._latest_loss = float(src.get("latestLoss", self._latest_val_loss + 0.5 * self._latest_pol_loss))
        self._latest_winrate = float(src.get("latestWinRate", last_h.get("winRate", 75.0)))
        self._latest_hof_winrate = float(src.get("latestHofWinRate", last_h.get("hofWinRate", 55.0)))
        self._latest_elo = int(src.get("latestElo", last_h.get("elo", 1900)))
        self._anchor_delta = int(src.get("anchorDelta", last_h.get("anchorDelta", 0)))
        self._sync_anchor10_slot()
        ops = src.get("openingStats") or self._factory_data.get("openingStats") or [
            {"code": o["code"], "name": o["name"], "type": o["type"], "games": 0, "blackWinRate": 52.0}
            for o in RIF_OPENINGS
        ]
        self._opening_stats = [dict(o) for o in ops]
        self._book_entries = self.engine.book_size()
        self._hof_size = self.engine.hof_size()
        self._refresh_sensitivities()
        self._checkpoints = self.model_store.list_checkpoints()

    def _refresh_sensitivities(self) -> None:
        v_cur = self.engine.get_value_sensitivity(0)
        v_base = self.engine.get_value_sensitivity(3)  # Compare directly against Gen-10 Anchor!
        self._value_sens = [
            {"label": VALUE_SENS_LABELS[i], "current": round(v_cur[i], 3), "base": round(v_base[i], 3)}
            for i in range(len(VALUE_SENS_LABELS))
        ]
        p_cur = self.engine.get_policy_sensitivity(0)
        p_base = self.engine.get_policy_sensitivity(3)
        self._policy_sens = [
            {"label": POLICY_SENS_LABELS[i], "current": round(p_cur[i], 3), "base": round(p_base[i], 3)}
            for i in range(len(POLICY_SENS_LABELS))
        ]

    def _build_model_payload(self) -> dict[str, Any]:
        return {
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
            "generation": self._generation,
            "totalTrainedGames": self._total_trained_games,
            "latestValLoss": round(self._latest_val_loss, 5),
            "latestPolLoss": round(self._latest_pol_loss, 5),
            "latestLoss": round(self._latest_loss, 5),
            "latestWinRate": round(self._latest_winrate, 1),
            "anchorGen": self._anchor_gen,
            "anchorElo": self._anchor_elo,
            "anchorDelta": self._anchor_delta,
            "gen0Elo": int(self._factory_data.get("gen0Elo", 2322)),
            "distillSource": str(self._factory_data.get("distillSource", "")),
            "latestHofWinRate": round(self._latest_hof_winrate, 1),
            "latestElo": self._latest_elo,
            "hofCount": self.engine.hof_size(),
            "weightsB64": self.engine.get_v4_weights_b64(0),
            "gen0WeightsB64": self.engine.get_v4_weights_b64(1),
            "book": self.engine.book_export(6000),
            "trainingHistory": self._training_history[-240:],
            "openingStats": self._opening_stats,
        }

    # ------------------------------------------------------------------
    # Properties exposed to QML
    # ------------------------------------------------------------------
    @Property("QVariantMap", notify=optionsChanged)
    def options(self) -> dict[str, Any]:
        return dict(self._options)

    @Property(str, constant=True)
    def uiFont(self) -> str:
        return apple_ui_font_family()

    @Slot(str, result="QVariantList")
    def quickSearchRecords(self, query: str) -> list[dict[str, Any]]:
        q = str(query or "").strip()
        if len(q) < 1:
            return []
        try:
            return self.library.list_records(query=q, starred_only=False, category="all", limit=8)
        except Exception:
            return []

    @Property("QVariantList", constant=True)
    def openingsCatalog(self) -> list[dict[str, Any]]:
        return [
            {
                "index": i,
                "code": op["code"],
                "name": op["name"],
                "type": op["type"],
                "note": op["note"],
                "tendency": op["tendency"],
                "w2x": op["w2"][0],
                "w2y": op["w2"][1],
                "b3x": op["b3"][0],
                "b3y": op["b3"][1],
            }
            for i, op in enumerate(RIF_OPENINGS)
        ]

    @Property("QVariantList", notify=gpuChanged)
    def aiProfilesList(self) -> list[dict[str, Any]]:
        gpu = self.is_gpu_active()
        keys = ["grandmaster", "master", "pro_human", "pro", "fast", "cpu_master", "gen0"] if gpu else ["grandmaster", "master", "pro", "fast", "gen0"]
        out = []
        for k in keys:
            name = AI_PROFILES[k]["name"]
            tag = AI_PROFILES[k].get("tag", "")
            sub = AI_PROFILES[k]["subtitle"]
            if not gpu and k in ("grandmaster", "master", "pro", "fast"):
                tag = "7.0 CPU"
                sub = sub.replace("29.1M StarDome-v7", "ApexNNUE-v7").replace("29.1M 原生 DAG-MCTS", "ApexNNUE-v7 PVS").replace("29.1M ", "ApexNNUE ")
            btn_text = f"{name} · {tag}" if tag and tag not in name else name
            out.append({"id": k, "name": name, "tag": tag, "subtitle": sub, "buttonText": btn_text})
        return out

    @Property("QVariantList", notify=gpuChanged)
    def cricketProfilesList(self) -> list[dict[str, Any]]:
        gpu = self.is_gpu_active()
        keys = ["evolved_master", "pro_human", "evolved_aggro", "evolved_solid", "evolved_trap", "cpu_master", "gen0"] if gpu else ["evolved_master", "evolved_aggro", "evolved_solid", "evolved_trap", "grandmaster", "gen0"]
        out = []
        for k in keys:
            name = AI_PROFILES[k]["name"]
            if not gpu and k == "evolved_master":
                name = "ApexNNUE 7.0 CPU 宗师"
            out.append({"id": k, "name": name, "tag": AI_PROFILES[k].get("tag", ""), "subtitle": AI_PROFILES[k]["subtitle"]})
        return out

    @Property("QVariantMap", notify=boardChanged)
    def boardState(self) -> dict[str, Any]:
        # Reconstruct displayed stones (either main viewStep or variation sandbox)
        if self._branch_active:
            base_moves = self._moves[: self._branch_base_step]
            disp_moves = base_moves + self._branch_moves
            g = [EMPTY] * CELLS
            for m in disp_moves:
                g[m["r"] * N + m["c"]] = m["color"]
            forb = self.engine.get_all_forbidden(g) if self.is_renju_forbidden_active() and len(disp_moves) >= 4 else [0] * CELLS
        elif self._view_step == len(self._moves):
            disp_moves = self._moves
            g = self._grid
            forb = self._forbidden_map
        else:
            disp_moves = self._moves[: self._view_step]
            g = [EMPTY] * CELLS
            for m in disp_moves:
                g[m["r"] * N + m["c"]] = m["color"]
            forb = self.engine.get_all_forbidden(g) if self.is_renju_forbidden_active() and len(disp_moves) >= 4 else [0] * CELLS

        # Merge analysis badges onto displayed moves when available
        an_map = {a["step"]: a for a in self._current_analysis}
        stones = []
        for idx, m in enumerate(disp_moves):
            step_num = idx + 1
            is_branch_stone = self._branch_active and idx >= self._branch_base_step
            an = an_map.get(step_num) if not is_branch_stone else None
            stones.append({
                "r": m["r"],
                "c": m["c"],
                "color": m["color"],
                "step": step_num,
                "coord": coord_to_str(m["r"], m["c"]),
                "isBranch": is_branch_stone,
                "classification": an["classification"] if an else -1,
            })

        return {
            "grid": g,
            "stones": stones,
            "forbiddenMap": forb,
            "winLine": self._win_line if (not self._branch_active and self._view_step == len(self._moves)) else [],
            "fifthCandidates": self._fifth_candidates,
            "aiCandidates": self._ai_candidates if (not self._game_over and self._view_step == len(self._moves)) else [],
            "hintMove": self._hint_move,
            "turn": self._effective_turn(),
            "gameOver": self._game_over and not self._branch_active,
            "viewStep": self._view_step,
            "totalMoves": len(self._moves),
            "branchActive": self._branch_active,
            "branchBaseStep": self._branch_base_step,
            "branchCount": len(self._branch_moves),
            "protocolPhase": self._protocol_phase,
            "renjuForbidden": self.is_renju_forbidden_active(),
            "centerFirstRequired": self.is_center_first_required(),
            "aiThinking": self._ai_thinking,
            "aiLiveText": self._ai_live_text,
            "centerZoneRadius": (1 if len(self._moves) == 1 else (2 if len(self._moves) == 2 else 0)) if self._protocol_phase == "rif_place3" else 0,
        }

    @Property(str, notify=aiLiveChanged)
    def aiLiveText(self) -> str:
        return self._ai_live_text

    @Property("QVariantMap", notify=arenaChanged)
    def arenaInfo(self) -> dict[str, Any]:
        b_name, w_name = self._player_names()
        renju = self.is_renju_forbidden_active()
        center_req = self.is_center_first_required()
        op = self._current_opening
        if op:
            op_label = f"{op['code']} {op['name']}局 ({op['type']})"
        elif len(self._moves) == 0:
            if center_req:
                op_label = "待开局 · 首手天元 H8"
            elif renju:
                op_label = "有禁手自由开局 · 任意起手"
            else:
                op_label = "无禁手自由开局 · 任意落子"
        else:
            op_label = "开局布子中" if len(self._moves) < 3 else "自由定式展开"

        if self._branch_active:
            turn_text = f"试下变化分支 (基于第 {self._branch_base_step} 手 · +{len(self._branch_moves)} 步)"
        elif self._game_over:
            turn_text = self._win_reason
        elif self._view_step < len(self._moves):
            turn_text = f"复盘浏览 ({self._view_step}/{len(self._moves)}) · 点击空点可试下变化"
        elif self._protocol_phase == "swap2_place3" and self._game_mode == "pvai" and self._tentative_black_is_human:
            side_c = "黑" if self._turn == BLACK else "白"
            turn_text = f"Swap2 假先摆第 {len(self._moves) + 1}/3 手 ({side_c})"
        elif self._protocol_phase == "rif_place3" and self._game_mode == "pvai" and self._tentative_black_is_human:
            side_c = "黑" if self._turn == BLACK else "白"
            turn_text = f"RIF 开局摆第 {len(self._moves) + 1}/3 手 ({side_c})"
        elif self._protocol_phase == "swap2_place5" and self._game_mode == "pvai" and not self._tentative_black_is_human:
            side_c = "黑" if self._turn == BLACK else "白"
            turn_text = f"Swap2 追加第 {len(self._moves) + 1}/5 手 ({side_c})"
        else:
            turn_text = "轮到黑方行棋" if self._turn == BLACK else "轮到白方行棋"

        protocol_info = self._protocol_banner_info()
        history_list = []
        an_map = {a["step"]: a for a in self._current_analysis}
        for i, m in enumerate(self._moves):
            step = i + 1
            an = an_map.get(step)
            cls_id = an["classification"] if an else -1
            history_list.append({
                "step": step,
                "color": m["color"],
                "coord": coord_to_str(m["r"], m["c"]),
                "evalBlack": round(float(m.get("evalBlack", 0.52)) * 100.0, 1),
                "classification": cls_id,
                "clsColor": CLASSIFICATION_META[cls_id]["color"] if cls_id in CLASSIFICATION_META else "",
                "clsLabel": CLASSIFICATION_META[cls_id]["label"] if cls_id in CLASSIFICATION_META else "",
            })

        return {
            "gameMode": self._game_mode,
            "rulePreset": self._rule_preset,
            "humanColor": self._human_color,
            "aiLevel": self._ai_level,
            "blackName": b_name,
            "whiteName": w_name,
            "blackSub": ("禁手生效 · 三三 / 四四 / 长连" if center_req else "黑禁手 · 三三/四四/长连 · 任意起手") if renju else "无禁手 · 连五获胜",
            "whiteSub": "无禁手 · 长连算胜 · 可抓禁" if renju else "无禁手 · 连五获胜",
            "activeTurn": self._effective_turn(),
            "gameOver": self._game_over,
            "winner": self._winner,
            "winReason": self._win_reason,
            "openingLabel": op_label,
            "turnText": turn_text,
            "blackWinProb": round(self._black_win_prob * 100.0, 1),
            "wdlBlack": round(self._wdl_black * 100.0, 1),
            "wdlDraw": round(self._wdl_draw * 100.0, 1),
            "wdlWhite": round(self._wdl_white * 100.0, 1),
            "moveCount": len(self._moves),
            "viewStep": self._view_step,
            "aiThinking": self._ai_thinking,
            "renjuActive": renju,
            "centerFirstRequired": center_req,
            "branchActive": self._branch_active,
            "protocol": protocol_info,
            "history": history_list,
            "generation": self._generation,
            "latestElo": self._latest_elo,
            "driftedWarning": self._drifted_warning,
        }

    @Property("QVariantMap", notify=telemetryChanged)
    def telemetry(self) -> dict[str, Any]:
        return dict(self._telemetry)

    @Property("QVariantMap", notify=clockChanged)
    def clockState(self) -> dict[str, Any]:
        lim = self._options["clockMinutes"] * 60
        def fmt(sec: int) -> str:
            if lim <= 0:
                return "∞"
            return f"{sec // 60:02d}:{sec % 60:02d}"
        return {
            "black": fmt(self._black_time_sec),
            "white": fmt(self._white_time_sec),
            "blackLow": lim > 0 and self._black_time_sec <= 60,
            "whiteLow": lim > 0 and self._white_time_sec <= 60,
            "unlimited": lim <= 0,
        }

    @Property("QVariantMap", notify=cricketChanged)
    def cricketState(self) -> dict[str, Any]:
        return {
            "running": self._cricket_running,
            "speedMs": self._cricket_speed_ms,
            "loop": self._cricket_loop,
            "blackProfile": self._cricket_black,
            "whiteProfile": self._cricket_white,
            "stats": dict(self._cricket_stats),
        }

    @Property("QVariantMap", notify=gpuChanged)
    def gpuState(self) -> dict[str, Any]:
        active = self.is_gpu_active()
        meta = self._gpu_meta or self._gpu_factory_meta
        raw_name = str(self._gpu_info.get("name", "未检测到 GPU"))
        short = (
            raw_name.replace("NVIDIA GeForce ", "")
            .replace("AMD ", "")
            .replace("Intel(R) ", "Intel ")
            .replace("(TM)", "")
            .replace("(R)", "")
            .replace(" Laptop GPU", "")
            .strip()
        )
        return {
            "available": bool(self._gpu_info.get("available", False)),
            "active": active,
            "warming": bool(self._gpu_warming),
            "backend": str(self._gpu_info.get("backend", "cpu")),
            "isNvidia": bool(self._gpu_info.get("isNvidia", False)),
            "name": raw_name,
            "shortName": short or "GPU",
            "vramTotalMb": int(self._gpu_info.get("vramTotalMb", 0)),
            "vramUsedMb": int(self._gpu_info.get("vramUsedMb", 0)),
            "utilPct": int(self._gpu_info.get("utilPct", 0)),
            "tempC": int(self._gpu_info.get("tempC", 0)),
            "precision": str(self._gpu_info.get("precision", "CPU")),
            "cudaVersion": str(self._gpu_info.get("cudaVersion", "")),
            "paramCount": int(meta.get("paramCount", self._gpu_param_count)) if (active or self._gpu_warming) else V4_WEIGHT_COUNT,
            "top1Acc": float(meta.get("top1Acc", 0.0)),
            "top3Acc": float(meta.get("top3Acc", 0.0)),
            "anchorCount": int(self._gpu_trainer.anchor_count) if (active and self._gpu_trainer) else (self._gpu_anchor_count if (active or self._gpu_warming) else self.engine.anchor_size()),
            "engineLabel": "AlphaRenju 7.0 Apex" if (active or self._gpu_warming) else "ApexNNUE 7.0 CPU",
        }

    @Property("QVariantMap", notify=labChanged)
    def labState(self) -> dict[str, Any]:
        el_str = "0m"
        if self._lab_overnight_start > 0.0:
            sec = int(max(0.0, time.monotonic() - self._lab_overnight_start))
            el_str = f"{sec // 3600}h {(sec % 3600) // 60:02d}m" if sec >= 3600 else f"{sec // 60}m {sec % 60:02d}s"
        return {
            "generation": self._generation,
            "totalTrainedGames": self._total_trained_games,
            "latestValLoss": round(self._latest_val_loss, 4),
            "latestPolLoss": round(self._latest_pol_loss, 4),
            "latestLoss": round(self._latest_loss, 4),
            "latestWinRate": round(self._latest_winrate, 1),
            "anchorGen": self._anchor_gen,
            "anchorElo": self._anchor_elo,
            "anchorDelta": self._anchor_delta,
            "gen0Elo": int(self._factory_data.get("gen0Elo", 2322)),
            "distillSource": str(self._factory_data.get("distillSource", "")),
            "latestHofWinRate": round(self._latest_hof_winrate, 1),
            "latestElo": self._latest_elo,
            "gpuActive": self.is_gpu_active(),
            "anchorSize": int(self._gpu_trainer.anchor_count) if (self.is_gpu_active() and self._gpu_trainer) else (self._gpu_anchor_count if (self.is_gpu_active() or self._gpu_warming) else self.engine.anchor_size()),
            "replaySize": (len(self._gpu_trainer.replay_buf) + self._gpu_trainer.anchor_count) if (self.is_gpu_active() and self._gpu_trainer) else (self._gpu_anchor_count if (self.is_gpu_active() or self._gpu_warming) else self.engine.learner_buffer_size()),
            "hardBankSize": self._lab_hard_bank_size or self.engine.hard_bank_size(),
            "puzzlesMined": self._lab_puzzles_mined,
            "blunderReplays": self._lab_blunder_replays,
            "hofSize": self._hof_size,
            "bookEntries": self._book_entries,
            "training": self._lab_training,
            "continuous": self._lab_continuous,
            "antiSleepActive": self._lab_anti_sleep,
            "lr": self._lab_lr,
            "eps": self._lab_eps,
            "depth": self._lab_depth,
            "stageCode": self._lab_stage_code,
            "stageText": self._lab_stage_text,
            "sprtStatus": self._lab_sprt_status,
            "shadowAge": self._lab_shadow_age,
            "sprtLlr": round(self._lab_sprt_llr, 2),
            "liveLlr": round(self._lab_live_llr, 2),
            "sprtPairs": self._lab_sprt_pairs,
            "livePairs": self._lab_live_pairs,
            "penta": list(self._lab_penta),
            "gateWinRate": round(self._lab_gate_wr, 1),
            "gateLb95": round(self._lab_gate_lb95, 1),
            "anchorLb95": round(self._lab_anchor_lb95, 1),
            "overnightCycles": self._lab_overnight_cycles,
            "overnightPromos": self._lab_overnight_promos,
            "overnightElapsed": el_str,
            "statusLine": self._lab_status_line,
            "progressPct": self._lab_progress_pct,
            "progressText": self._lab_progress_text,
            "previewGrid": self._lab_preview_grid,
            "previewLabel": self._lab_preview_label,
            "trainingHistory": self._training_history[-100:],
            "openingStats": self._opening_stats,
            "valueSensitivity": self._value_sens,
            "policySensitivity": self._policy_sens,
            "featureSensitivity": self._value_sens,
            "checkpoints": self._checkpoints,
            "driftedWarning": self._drifted_warning,
        }

    @Property("QVariantList", notify=libraryChanged)
    def records(self) -> list[dict[str, Any]]:
        return list(self._records_cache)

    @Property("QVariantMap", notify=analysisChanged)
    def analysisState(self) -> dict[str, Any]:
        counts = {k: 0 for k in range(6)}
        for item in self._current_analysis:
            c = item.get("classification", 2)
            if c in counts:
                counts[c] += 1
        return {
            "analyzing": self._analyzing,
            "items": self._current_analysis,
            "hasData": len(self._current_analysis) > 0,
            "brilliant": counts[1],
            "good": counts[2],
            "inaccuracy": counts[3],
            "mistake": counts[4],
            "blunder": counts[5],
        }

    # ------------------------------------------------------------------
    # Preferences & Settings Slots
    # ------------------------------------------------------------------
    @Slot(str, "QVariant")
    def setOption(self, key: str, value: Any) -> None:
        if key not in self._options:
            return
        if key == "sidebar":
            value = max(192, min(300, int(value)))
        elif key == "inspectorWidth":
            value = max(300, min(430, int(value)))
        elif key == "clockMinutes":
            value = max(0, min(60, int(value)))
        elif key == "threads":
            value = max(1, min(16, int(value)))
        elif key == "sprtTier":
            value = 1 if int(value) >= 1 else 0
        elif key == "sceneTheme":
            value = str(value) if str(value) in ("opal", "starsea", "sakura", "monochrome") else "opal"
        elif key == "accent":
            value = str(value) if str(value) in ("blue", "indigo", "amber", "teal", "rose", "graphite") else "blue"
        elif key == "playStyle":
            value = str(value) if str(value) in PLAY_STYLE_CODES else "sharp"
        elif key == "computeBackend":
            value = str(value) if str(value) in ("auto", "gpu", "cpu") else "auto"
        elif key == "soundVolume":
            value = max(0.0, min(1.0, float(value)))
        elif isinstance(self._options[key], bool):
            value = bool(value)

        if self._options[key] == value:
            return
        self._options[key] = value
        self._settings.setValue(f"prefs/{key}", value)
        self._settings.sync()

        if key == "soundEnabled":
            self.audio.set_enabled(bool(value))
        elif key == "soundVolume":
            self.audio.set_volume(float(value))
        elif key == "minMoveIntervalMs":
            val = max(0, min(60000, int(value)))
            self._options["minMoveIntervalMs"] = val
            self._settings.setValue("prefs/minMoveIntervalMs", val)
            self._cricket_speed_ms = val
            self.cricketChanged.emit()
        elif key == "clockMinutes" and len(self._moves) == 0:
            self._black_time_sec = int(value) * 60
            self._white_time_sec = int(value) * 60
            self.clockChanged.emit()
        elif key == "computeBackend":
            if self._lab_training:
                self.stopTraining()
            if self.is_gpu_active():
                self._apply_gpu_view()
                p_m = f"{self._gpu_param_count / 1e6:.1f}M"
                self._lab_status_line = (
                    f"已切换至 AlphaRenju 7.0 Apex ({self._gpu_info.get('name', 'GPU')} · {p_m} StarDome-v7 + 原生 DAG-MCTS · Elo {self._latest_elo})。"
                )
                self.toast.emit(f"已启用 GPU 加速：{self._gpu_info.get('name', 'GPU')} (AlphaRenju 7.0 Apex)", "good")
            else:
                self._apply_cpu_view()
                self._lab_status_line = (
                    f"已切换至 ApexNNUE 7.0 CPU 引擎 (四向增量 NNUE + 40层 df-pn · Elo {self._latest_elo})。"
                )
                self.toast.emit("已切换至纯 CPU 引擎 (ApexNNUE 7.0)", "info")
            self.gpuChanged.emit()
            self.labChanged.emit()
            self.arenaChanged.emit()

        self.optionsChanged.emit()
        if key in ("showMoveNums", "showForbidden", "showHeatmap", "boardTheme"):
            self.boardChanged.emit()

    @Slot()
    def toggleFocusMode(self) -> None:
        self.setOption("focusMode", not self._options["focusMode"])

    @Slot()
    def toggleInspector(self) -> None:
        self.setOption("inspectorOpen", not self._options["inspectorOpen"])

    # ------------------------------------------------------------------
    # Rules Helpers & Protocol Logic
    # ------------------------------------------------------------------
    def is_renju_forbidden_active(self) -> bool:
        return self._rule_preset in ("rif_standard", "renju_free_open", "rif_classic")

    def is_center_first_required(self) -> bool:
        return self._rule_preset in ("rif_standard", "rif_classic")

    def _effective_turn(self) -> int:
        if self._branch_active:
            total = self._branch_base_step + len(self._branch_moves)
            return BLACK if (total % 2 == 0) else WHITE
        return self._turn

    def _active_control_role(self, for_color: int) -> str:
        if self._game_mode == "pvp":
            return "human"
        if self._game_mode == "aivai":
            return "ai"
        return "human" if self._human_color == for_color else "ai"

    def _player_names(self) -> tuple[str, str]:
        gpu = self.is_gpu_active() or self._gpu_warming
        if self._game_mode == "pvai":
            if self._ai_level in ("gen0", "cpu_master", "pro_human"):
                ai_title = AI_PROFILES[self._ai_level]["name"]
            else:
                ai_title = "天元 · AlphaRenju 7.0 Apex" if gpu else "天元 · ApexNNUE 7.0 CPU"
            return (
                ("玩家 (执黑)", ai_title) if self._human_color == BLACK else (ai_title, "玩家 (执白)")
            )
        if self._game_mode == "pvp":
            return ("棋手 A (执黑)", "棋手 B (执白)")
        def _pname(k: str, fallback: str) -> str:
            if not gpu and k == "evolved_master":
                return "ApexNNUE 7.0 CPU 宗师"
            return AI_PROFILES.get(k, {}).get("name", fallback)
        return (_pname(self._cricket_black, "黑方 AI"), _pname(self._cricket_white, "白方 AI"))

    def _refresh_forbidden_map(self) -> None:
        if self.is_renju_forbidden_active() and len(self._moves) >= 4 and not self._game_over:
            self._forbidden_map = self.engine.get_all_forbidden(self._grid)
        else:
            self._forbidden_map = [0] * CELLS

    def _protocol_banner_info(self) -> dict[str, Any]:
        ph = self._protocol_phase
        if self._game_over or ph == "normal" or self._branch_active:
            return {"visible": False, "text": "", "actions": []}
        if ph == "rif_place3":
            step = len(self._moves) + 1
            zone = "天元 H8" if step == 1 else ("中央 3×3 区域" if step == 2 else "中央 5×5 区域")
            acts = [{"id": "rif_ai_open", "label": "由 AI 摆前 3 手", "primary": False}] if (self._game_mode == "pvai" and self._tentative_black_is_human) else []
            return {"visible": True, "text": f"RIF 指定开局 · 请假黑方为双方摆第 {step}/3 手（须落于{zone}），摆完后决定是否交换", "actions": acts}
        if ph == "rif_swap3":
            op_s = f"{self._current_opening['code']} {self._current_opening['name']}局" if self._current_opening else "前三手"
            return {
                "visible": True,
                "text": f"RIF 三手交换 · 假黑方摆出「{op_s}」，请假白方决策：",
                "actions": [
                    {"id": "rif_keep", "label": "保持执白", "primary": False},
                    {"id": "rif_swap", "label": "黑白交换 (执黑)", "primary": True},
                ],
            }
        if ph == "rif_move4":
            return {"visible": True, "text": "RIF 第 4 手 · 请白方在任意空点落第 4 子，随后黑方进行「五手两打」", "actions": []}
        if ph == "rif_offer5":
            return {"visible": True, "text": f"RIF 五手两打 · 请黑方点选 2 个不对称的第 5 手打点（已选 {len(self._fifth_candidates)}/2）", "actions": []}
        if ph == "rif_pick5":
            return {"visible": True, "text": "RIF 五手择一 · 请白方点击棋盘上的 5A 或 5B 保留其一作为正式第 5 手", "actions": []}
        if ph == "swap2_place3":
            step = len(self._moves) + 1
            side_c = "黑子" if self._turn == BLACK else "白子"
            if self._game_mode == "pvai" and self._tentative_black_is_human:
                return {
                    "visible": True,
                    "text": f"Swap2 锦标赛协议 · 请您先为双方摆出前 3 手（当前第 {step}/3 手 {side_c}），摆完由 AI 选边：",
                    "actions": [
                        {"id": "s2_ai_open", "label": "由 AI 摆前 3 手", "primary": False},
                        {"id": "s2_to_freestyle", "label": "切自由无禁手", "primary": True},
                    ],
                }
            return {"visible": True, "text": f"Swap2 开局 · 假先方任意摆出前 3 手（当前第 {step}/3 手 {side_c}）", "actions": []}
        if ph == "swap2_choice3":
            return {
                "visible": True,
                "text": "Swap2 三手决策 · 请选择执白、交换执黑，或加下第 4、5 手：",
                "actions": [
                    {"id": "s2_white", "label": "执白继续", "primary": False},
                    {"id": "s2_black", "label": "交换执黑", "primary": True},
                    {"id": "s2_two", "label": "加下 4、5 手", "primary": False},
                ],
            }
        if ph == "swap2_place5":
            side_c = "黑子" if self._turn == BLACK else "白子"
            return {"visible": True, "text": f"Swap2 五手追加 · 请继续摆出第 {len(self._moves) + 1}/5 手（{side_c}），完成后由对方选色", "actions": []}
        if ph == "swap2_choice5":
            return {
                "visible": True,
                "text": "Swap2 最终选色 · 请选择本局执黑或执白：",
                "actions": [
                    {"id": "s2_black", "label": "执黑行棋", "primary": True},
                    {"id": "s2_white", "label": "执白行棋", "primary": False},
                ],
            }
        return {"visible": False, "text": "", "actions": []}

    def _apply_preset_3_stones(self, op: dict[str, Any]) -> None:
        pts = [
            (7, 7, BLACK),
            (7 - op["w2"][1], 7 + op["w2"][0], WHITE),
            (7 - op["b3"][1], 7 + op["b3"][0], BLACK),
        ]
        for r, c, col in pts:
            self._phase_history.append(self._protocol_phase)
            self._grid[r * N + c] = col
            self._moves.append({"r": r, "c": c, "color": col, "evalBlack": 0.52})
            self._search_vals.append(0.04)
        self._view_step = 3
        self._turn = WHITE
        self._current_opening = op

    # ------------------------------------------------------------------
    # Game Actions (Called from QML)
    # ------------------------------------------------------------------
    @Slot(str)
    def setGameMode(self, mode: str) -> None:
        if mode not in ("pvai", "pvp", "aivai") or mode == self._game_mode:
            return
        self._game_mode = mode
        self._cricket_running = False
        self._cricket_timer.stop()
        self.cricketChanged.emit()
        self.startNewGame("")

    @Slot(str)
    def setRulePreset(self, preset: str) -> None:
        if preset not in ("rif_standard", "renju_free_open", "rif_classic", "swap2_gomoku", "freestyle"):
            return
        self._rule_preset = preset
        if preset in ("freestyle", "swap2_gomoku") and self.is_gpu_active() and self._gpu_freestyle_engine is None:
            threading.Thread(target=self._ensure_gpu_freestyle, name="renju-fs-preload", daemon=True).start()
        self.startNewGame("")

    @Slot(int)
    def setHumanColor(self, color: int) -> None:
        self._human_color = BLACK if color == BLACK else WHITE
        self.startNewGame("")

    @Slot(str)
    def setAiLevel(self, level: str) -> None:
        if level in AI_PROFILES:
            self._ai_level = level
            self.arenaChanged.emit()

    @Slot(str)
    def startNewGame(self, opening_code: str = "") -> None:
        self._cancel_ai_work()
        self._cricket_timer.stop()
        self.engine.clear_tt()
        self.engine.clear_stop()

        self._grid = [EMPTY] * CELLS
        self._forbidden_map = [0] * CELLS
        self._moves = []
        self._phase_history = []
        self._search_vals = []
        self._view_step = 0
        self._turn = BLACK
        self._game_over = False
        self._winner = 0
        self._win_reason = ""
        self._win_line = []
        self._black_win_prob = 0.52
        self._wdl_black = 0.50
        self._wdl_draw = 0.04
        self._wdl_white = 0.46
        self._current_opening = None
        self._fifth_candidates = []
        self._ai_candidates = []
        self._hint_move = None
        self._swapped = False
        self._branch_active = False
        self._branch_moves = []
        self._current_analysis = []
        self._active_record_id = None
        self._last_saved_record_id = None

        lim = self._options["clockMinutes"] * 60
        self._black_time_sec = lim
        self._white_time_sec = lim

        preset_op = next((o for o in RIF_OPENINGS if o["code"] == opening_code), None) if opening_code else None

        if self._rule_preset == "rif_classic":
            self._tentative_black_is_human = True if self._game_mode == "pvp" else (self._human_color == BLACK)
            if preset_op:
                self._protocol_phase = "rif_place3"
                self._apply_preset_3_stones(preset_op)
                self._protocol_phase = "rif_swap3"
            else:
                self._protocol_phase = "rif_place3"
        elif self._rule_preset == "swap2_gomoku":
            self._tentative_black_is_human = True if self._game_mode == "pvp" else (self._human_color == BLACK)
            self._protocol_phase = "swap2_place3"
        else:
            self._protocol_phase = "normal"
            if preset_op:
                self._apply_preset_3_stones(preset_op)
            elif self._game_mode == "aivai" and self.is_center_first_required():
                self._apply_preset_3_stones(RIF_OPENINGS[self._cricket_cursor % 26])
                self._cricket_cursor += 1

        self._refresh_forbidden_map()
        self.clockChanged.emit()
        self.boardChanged.emit()
        self.arenaChanged.emit()
        self.analysisChanged.emit()
        self._schedule_next_turn_if_needed()

    @Slot(int, int, result="QVariantMap")
    def getForbiddenDetail(self, r: int, c: int) -> dict[str, Any]:
        if not self.is_renju_forbidden_active():
            return {"type": 0, "name": "", "segments": []}
        g = self.boardState["grid"]
        det = self.engine.get_forbidden_detail(g, r, c)
        det["name"] = FORBIDDEN_NAMES.get(det["type"], "")
        det["coord"] = coord_to_str(r, c)
        return det

    @Slot(int, int)
    def clickBoard(self, r: int, c: int) -> None:
        if r < 0 or r >= N or c < 0 or c >= N:
            return

        # Reviewing an earlier move? Enter non-destructive Variation Sandbox!
        if self._view_step < len(self._moves) or self._branch_active:
            self._play_branch_move(r, c)
            return

        if self._game_over or self._ai_thinking:
            return
        if self._game_mode == "aivai":
            self.toast.emit("当前为 AI 斗蛐蛐模式，如需亲自落子请切换至「玩家 vs AI」或「双人轮流下」", "info")
            return
        if not self._is_human_allowed():
            return

        self._place_stone_on_board(r, c, None)

    def _is_human_allowed(self) -> bool:
        if self._game_mode == "pvp":
            return self._protocol_phase not in ("rif_swap3", "swap2_choice3", "swap2_choice5")
        ph = self._protocol_phase
        if ph in ("rif_place3", "swap2_place3"):
            return self._tentative_black_is_human
        if ph == "swap2_place5":
            return not self._tentative_black_is_human
        if ph in ("rif_swap3", "swap2_choice3", "swap2_choice5"):
            return False
        if ph == "rif_offer5":
            return self._human_color == BLACK
        if ph == "rif_pick5":
            return self._human_color == WHITE
        return self._turn == self._human_color

    def _play_branch_move(self, r: int, c: int) -> None:
        if not self._branch_active:
            self._branch_active = True
            self._branch_base_step = self._view_step
            self._branch_moves = []
        cur_grid = self.boardState["grid"]
        if cur_grid[r * N + c] != EMPTY:
            return
        col = self._effective_turn()
        if self.is_renju_forbidden_active() and col == BLACK:
            ft = self.engine.get_forbidden_type(cur_grid, r, c)
            if ft > 0:
                self.toast.emit(f"试下变化禁手提示：{coord_to_str(r, c)} 为【{FORBIDDEN_NAMES[ft]}】", "warn")
                self.audio.play_alert()
                return
        self._branch_moves.append({"r": r, "c": c, "color": col})
        self.audio.play_stone(col == BLACK)
        self.stonePlacedFx.emit(r, c, col, self._branch_base_step + len(self._branch_moves))
        self.boardChanged.emit()
        self.arenaChanged.emit()

    @Slot()
    def exitBranchMode(self) -> None:
        if not self._branch_active:
            return
        self._branch_active = False
        self._branch_moves = []
        self.boardChanged.emit()
        self.arenaChanged.emit()

    @Slot(str)
    def handleProtocolAction(self, action_id: str) -> None:
        if action_id == "rif_keep":
            self._handle_rif_swap(False, False)
        elif action_id == "rif_swap":
            self._handle_rif_swap(True, False)
        elif action_id == "rif_ai_open":
            if self._protocol_phase == "rif_place3" and self._game_mode == "pvai":
                self._human_color = WHITE
                self.startNewGame("")
        elif action_id == "s2_ai_open":
            if self._protocol_phase == "swap2_place3" and self._game_mode == "pvai":
                self._human_color = WHITE
                self.startNewGame("")
        elif action_id == "s2_to_freestyle":
            self.setRulePreset("freestyle")
            self.toast.emit("已切换至「自由无禁手五子棋」，直接与 AI 轮流对弈", "good")
        elif action_id == "s2_white":
            self._handle_swap2("take_white", False)
        elif action_id == "s2_black":
            self._handle_swap2("take_black", False)
        elif action_id == "s2_two":
            self._handle_swap2("place_two", False)

    def _place_stone_on_board(self, r: int, c: int, search_val_black: float | None) -> bool:
        if self._game_over or self._grid[r * N + c] != EMPTY:
            return False

        if len(self._moves) == 0 and self.is_center_first_required() and (r != 7 or c != 7):
            self.toast.emit("根据国际连珠规则，黑棋第 1 手须落于天元 (H8)", "warn")
            self.audio.play_alert()
            return False

        if self._protocol_phase == "rif_place3":
            if len(self._moves) == 1 and max(abs(r - 7), abs(c - 7)) > 1:
                self.toast.emit("RIF 指定开局第 2 手白子须落于中央 3×3 区域内", "warn")
                self.audio.play_alert()
                return False
            if len(self._moves) == 2 and max(abs(r - 7), abs(c - 7)) > 2:
                self.toast.emit("RIF 指定开局第 3 手黑子须落于中央 5×5 区域内", "warn")
                self.audio.play_alert()
                return False

        if self._protocol_phase == "rif_offer5":
            if self.engine.get_forbidden_type(self._grid, r, c) > 0:
                self.toast.emit("五手两打的候选点不能是黑棋禁手点", "error")
                self.audio.play_alert()
                return False
            if any(p["r"] == r and p["c"] == c for p in self._fifth_candidates):
                return False
            if len(self._fifth_candidates) == 1:
                p0 = self._fifth_candidates[0]
                if self.engine.are_fifth_symmetrical(self._grid, p0["r"], p0["c"], r, c):
                    self.toast.emit("违反 RIF 12.7 规则：五手两打的两个打点不得对称", "error")
                    self.audio.play_alert()
                    return False
            self._fifth_candidates.append({"r": r, "c": c})
            self.audio.play_stone(True)
            if len(self._fifth_candidates) == 2:
                self._protocol_phase = "rif_pick5"
                self._turn = WHITE
            self.boardChanged.emit()
            self.arenaChanged.emit()
            self._schedule_next_turn_if_needed()
            return True

        if self._protocol_phase == "rif_pick5":
            picked = next((p for p in self._fifth_candidates if p["r"] == r and p["c"] == c), None)
            if not picked:
                self.toast.emit("请点击棋盘上的 5A 或 5B 保留其一作为正式第 5 手", "warn")
                return False
            self._fifth_candidates = []
            self._protocol_phase = "normal"
            self._turn = BLACK
            return self._commit_regular_move(picked["r"], picked["c"], search_val_black)

        return self._commit_regular_move(r, c, search_val_black)

    def _commit_regular_move(self, r: int, c: int, search_val_black: float | None) -> bool:
        color = self._turn
        renju = self.is_renju_forbidden_active()
        triggered_forb = 0

        if renju and color == BLACK:
            triggered_forb = self.engine.get_forbidden_type(self._grid, r, c)
            if triggered_forb > 0 and self._options["forbiddenEnforce"] == "block" and self._active_control_role(BLACK) == "human":
                self.toast.emit(f"禁手拦截：{coord_to_str(r, c)} 为黑方【{FORBIDDEN_NAMES[triggered_forb]}】", "error")
                self.audio.play_alert()
                return False

        self._phase_history.append(self._protocol_phase)
        self._grid[r * N + c] = color
        sv = search_val_black if search_val_black is not None else (self._black_win_prob * 2.0 - 1.0)
        self._search_vals.append(float(sv))
        self._moves.append({"r": r, "c": c, "color": color, "evalBlack": self._black_win_prob})
        self._view_step = len(self._moves)
        self._hint_move = None
        self.audio.play_stone(color == BLACK)
        self.stonePlacedFx.emit(r, c, color, len(self._moves))

        if len(self._moves) == 3:
            op_idx = self.engine.identify_opening(self._moves)
            if op_idx >= 0:
                self._current_opening = RIF_OPENINGS[op_idx]

        if triggered_forb > 0:
            self._declare_game_over(WHITE, f"黑方于 {coord_to_str(r, c)} 触犯【{FORBIDDEN_NAMES[triggered_forb]}】，白方抓禁获胜")
            return True

        exact_only = (self._rule_preset == "swap2_gomoku") or (renju and color == BLACK)
        win_cells = self.engine.check_win(self._grid, r, c, color, renju, exact_only)
        if win_cells:
            self._win_line = [{"r": wr, "c": wc} for wr, wc in win_cells]
            self._declare_game_over(color, f"{'黑方' if color == BLACK else '白方'}于 {coord_to_str(r, c)} 连成五子获胜")
            return True

        if len(self._moves) >= CELLS:
            self._declare_game_over(0, "满盘无胜负，双方和棋 (Draw)")
            return True

        self._turn = WHITE if color == BLACK else BLACK
        if self._protocol_phase == "rif_place3" and len(self._moves) == 3:
            self._protocol_phase = "rif_swap3"
        elif self._protocol_phase == "rif_move4" and len(self._moves) == 4:
            self._protocol_phase = "rif_offer5"
        elif self._protocol_phase == "swap2_place3" and len(self._moves) == 3:
            self._protocol_phase = "swap2_choice3"
        elif self._protocol_phase == "swap2_place5" and len(self._moves) == 5:
            self._protocol_phase = "swap2_choice5"

        if search_val_black is None:
            if self.is_gpu_active() and self._gpu_engine is not None:
                if renju:
                    wb, wd, ww = self._gpu_engine.eval_wdl(self._grid, self._turn, True)
                elif self._gpu_freestyle_engine is not None:
                    wb, wd, ww = self._gpu_freestyle_engine.eval_wdl(self._grid, self._turn, False)
                else:
                    wb, wd, ww = self.engine.eval_wdl(self._grid, len(self._moves), self._turn, False, 0)
            else:
                wb, wd, ww = self.engine.eval_wdl(self._grid, len(self._moves), self._turn, renju, 0)
            self._wdl_black, self._wdl_draw, self._wdl_white = wb, wd, ww
            self._black_win_prob = max(0.01, min(0.99, wb + 0.5 * wd))
            self._moves[-1]["evalBlack"] = self._black_win_prob

        self._refresh_forbidden_map()
        self.boardChanged.emit()
        self.arenaChanged.emit()
        self._schedule_next_turn_if_needed()
        return True

    def _declare_game_over(self, winner: int, reason: str) -> None:
        self._cancel_ai_work()
        self._game_over = True
        self._winner = winner
        self._win_reason = reason
        self._black_win_prob = 1.0 if winner == BLACK else (0.0 if winner == WHITE else 0.5)
        if winner == BLACK:
            self._wdl_black, self._wdl_draw, self._wdl_white = 1.0, 0.0, 0.0
        elif winner == WHITE:
            self._wdl_black, self._wdl_draw, self._wdl_white = 0.0, 0.0, 1.0
        else:
            self._wdl_black, self._wdl_draw, self._wdl_white = 0.0, 1.0, 0.0
        self._forbidden_map = [0] * CELLS

        if winner != 0:
            self.audio.play_win()
        else:
            self.audio.play_chime()

        # Auto-archive finished PvAI/PvP games (>= 2 moves) and single non-loop AI vs AI games
        if len(self._moves) >= 2 and (self._game_mode != "aivai" or not self._cricket_loop):
            b_name, w_name = self._player_names()
            rec_payload = {
                "mode": self._game_mode,
                "rulePreset": self._rule_preset,
                "openingCode": self._current_opening["code"] if self._current_opening else "",
                "openingName": self._current_opening["name"] if self._current_opening else "",
                "blackName": b_name,
                "whiteName": w_name,
                "winner": winner,
                "winReason": reason,
                "moves": self._moves,
                "analysis": self._current_analysis,
            }
            if self._active_record_id is not None and self.library.update_record(self._active_record_id, rec_payload):
                self._last_saved_record_id = self._active_record_id
            else:
                self._last_saved_record_id = self.library.save_record(rec_payload)
                self._active_record_id = self._last_saved_record_id
            self.refreshLibrary()

        # Keep trained AlphaRenju 6.5 GPU weights immutable (no noisy post-game mutation)
        learn_summary = ""

        self.boardChanged.emit()
        self.arenaChanged.emit()

        if self._game_mode == "aivai":
            if winner == BLACK:
                self._cricket_stats["black"] += 1
            elif winner == WHITE:
                self._cricket_stats["white"] += 1
            else:
                self._cricket_stats["draw"] += 1
            if learn_summary:
                self._cricket_stats["learned"] += 1
            if self._cricket_running and self._cricket_loop:
                self._cricket_timer.start(max(450, self._cricket_speed_ms))
            else:
                self._cricket_running = False
            self.cricketChanged.emit()
            return

        title = "黑方获胜" if winner == BLACK else ("白方获胜" if winner == WHITE else "双方和棋")
        self.gameEnded.emit(title, reason, learn_summary)

    # ------------------------------------------------------------------
    # Undo / Hint / Draw / Resign / Step Review
    # ------------------------------------------------------------------
    @Slot()
    def undoMove(self) -> None:
        if self._branch_active:
            if self._branch_moves:
                self._branch_moves.pop()
                self.boardChanged.emit()
                self.arenaChanged.emit()
            else:
                self.exitBranchMode()
            return

        if len(self._moves) == 0:
            return
        self._cancel_ai_work()
        self._cricket_running = False
        self._cricket_timer.stop()
        self.cricketChanged.emit()

        if self._fifth_candidates:
            self._fifth_candidates.pop()
            self._protocol_phase = "rif_offer5"
            self._turn = BLACK
            self.boardChanged.emit()
            self.arenaChanged.emit()
            return

        steps = 2 if (self._game_mode == "pvai" and len(self._moves) >= 2 and self._turn == self._human_color and self._protocol_phase == "normal") else 1
        for _ in range(steps):
            if not self._moves:
                break
            last = self._moves.pop()
            self._grid[last["r"] * N + last["c"]] = EMPTY
            if self._search_vals:
                self._search_vals.pop()
            restored_phase = self._phase_history.pop() if self._phase_history else "normal"
            self._protocol_phase = restored_phase
            self._turn = last["color"]

        self._game_over = False
        self._winner = 0
        self._win_reason = ""
        self._win_line = []
        self._fifth_candidates = []
        self._hint_move = None
        self._ai_candidates = []
        self._view_step = len(self._moves)
        op_idx = self.engine.identify_opening(self._moves) if len(self._moves) >= 3 else -1
        self._current_opening = RIF_OPENINGS[op_idx] if op_idx >= 0 else None
        self._refresh_forbidden_map()
        self.boardChanged.emit()
        self.arenaChanged.emit()
        if self._game_mode == "pvai" and self._protocol_phase == "normal" and self._turn != self._human_color:
            self._schedule_next_turn_if_needed()

    @Slot()
    def requestHint(self) -> None:
        if self._ai_thinking or (self._game_over and not self._branch_active):
            return
        cur_grid = list(self.boardState["grid"])
        move_cnt = len(self.boardState["stones"])
        turn = self._effective_turn()
        renju = self.is_renju_forbidden_active()
        center_req = self.is_center_first_required()
        prof = dict(AI_PROFILES["master"])
        prof["style"] = PLAY_STYLE_CODES.get(str(self._options.get("playStyle", "sharp")), 1)
        soft_ms, hard_ms = self._compute_clock_aware_budgets(prof, turn, move_cnt)
        prof["soft_time_ms"] = min(2200, soft_ms)
        prof["hard_time_ms"] = min(3800, hard_ms)

        use_gpu = self.is_gpu_active() and self._gpu_engine is not None
        self._ai_req_id += 1
        req_id = self._ai_req_id
        self._ai_thinking = True
        self._ai_live_text = (
            f"AlphaRenju 7.0 Apex ({self._gpu_info.get('name', 'GPU')}) 正在推演支招..."
            if use_gpu else "ApexNNUE 7.0 正在为您推演支招..."
        )
        self.aiLiveChanged.emit()
        self._ai_live_timer.start()
        self.engine.clear_stop()
        if self._gpu_engine is not None:
            self._gpu_engine.clear_stop()
        self.boardChanged.emit()
        self.arenaChanged.emit()

        def worker() -> None:
            exact_five = (self._rule_preset == "swap2_gomoku")
            res = None
            try:
                target_gpu = self._gpu_engine
                if use_gpu and not renju:
                    fs = self._ensure_gpu_freestyle()
                    if fs is not None:
                        fs.clear_stop()
                        target_gpu = fs
                if use_gpu and target_gpu is not None:
                    res = target_gpu.search(
                        cur_grid, move_cnt, turn, renju, center_req,
                        prof["max_depth"], prof["width"], prof["vcf_plies"], prof["vct_plies"],
                        prof["soft_time_ms"], prof["hard_time_ms"], prof["style"], 0, True, exact_five,
                    )
            except Exception:
                res = None
            if res is None:
                res = self.engine.search(cur_grid, move_cnt, turn, renju, center_req, prof)
            res["_isHint"] = True
            self._aiDone.emit(req_id, res)

        threading.Thread(target=worker, name="renju-hint", daemon=True).start()

    @Slot()
    def proposeDraw(self) -> None:
        if self._game_over:
            return
        if self._game_mode == "pvp":
            self._declare_game_over(0, "双方棋手达成协议和棋 (RIF 10.2)")
        elif self._game_mode == "pvai":
            ai_wr = self._black_win_prob if self._human_color == WHITE else (1.0 - self._black_win_prob)
            if ai_wr <= 0.54 and len(self._moves) >= 12:
                self._declare_game_over(0, "AI 评估当前局势胶着，接受了您的提和建议")
            elif len(self._moves) < 12:
                self.toast.emit("开局未满 12 手，AI 婉拒提和", "warn")
            else:
                self.toast.emit(f"AI 评估自身胜率达 {ai_wr * 100:.0f}%，婉拒和棋", "warn")

    @Slot()
    def resignGame(self) -> None:
        if self._game_over:
            return
        loser = self._human_color if self._game_mode == "pvai" else self._turn
        winner = WHITE if loser == BLACK else BLACK
        self._declare_game_over(winner, f"{'黑方' if loser == BLACK else '白方'}投子认输，{'黑方' if winner == BLACK else '白方'}获胜")

    @Slot(int)
    def jumpToStep(self, step: int) -> None:
        self._branch_active = False
        self._branch_moves = []
        self._view_step = max(0, min(len(self._moves), int(step)))
        self.boardChanged.emit()
        self.arenaChanged.emit()

    @Slot(int)
    def stepReview(self, delta: int) -> None:
        self.jumpToStep(self._view_step + delta)

    @Slot()
    def copyRecordText(self) -> None:
        if not self._moves:
            self.toast.emit("当前尚无棋谱可复制", "warn")
            return
        op_s = f"[开局: {self._current_opening['code']} {self._current_opening['name']}] " if self._current_opening else ""
        txt = op_s + " ".join(f"{i + 1}.{coord_to_str(m['r'], m['c'])}" for i, m in enumerate(self._moves))
        QGuiApplication.clipboard().setText(txt)
        self.toast.emit("棋谱坐标序列已复制到剪贴板", "good")

    # ------------------------------------------------------------------
    # AI Asynchronous Scheduling & Protocol AI Decisions
    # ------------------------------------------------------------------
    def _stop_pondering(self) -> None:
        self._ponder_stop_evt.set()
        if self._gpu_engine is not None:
            self._gpu_engine.request_stop()
        if self._gpu_freestyle_engine is not None:
            self._gpu_freestyle_engine.request_stop()
        t = self._ponder_thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=0.15)
        self._ponder_thread = None

    def _start_pondering(self) -> None:
        """Silent Opponent-Turn Pondering: gently pre-warms C++20 MCTS tree while human thinks!"""
        if not self.is_gpu_active() or self._ai_thinking or self._game_over:
            return
        if self._game_mode != "pvai" or self._protocol_phase != "normal" or len(self._moves) < 2:
            return
        if self._turn != self._human_color:
            return
        renju = self.is_renju_forbidden_active()
        exact5 = (self._rule_preset == "swap2_gomoku")
        target = self._gpu_engine if renju else (self._gpu_freestyle_engine or self._gpu_engine)
        if target is None or not getattr(target, "use_native_mcts", False):
            return
        self._stop_pondering()
        self._ponder_stop_evt.clear()
        grid_snap = list(self._grid)
        mc_snap = len(self._moves)
        turn_snap = self._turn
        style_code = PLAY_STYLE_CODES.get(str(self._options.get("playStyle", "sharp")), 1)
        req_snap = self._ai_req_id

        def _ponder_worker() -> None:
            try:
                target.clear_stop()
                for _ in range(18):
                    if self._ponder_stop_evt.is_set() or self._ai_req_id != req_snap or self._ai_thinking:
                        break
                    done = target.ponder_step(grid_snap, mc_snap, turn_snap, renju, exact5, style_code, max_batches=2)
                    if done <= 0:
                        break
                    if self._ponder_stop_evt.wait(0.065):
                        break
            except Exception:
                pass

        self._ponder_thread = threading.Thread(target=_ponder_worker, name="renju-ponder", daemon=True)
        self._ponder_thread.start()

    def _cancel_ai_work(self) -> None:
        self._ai_req_id += 1
        self._ponder_stop_evt.set()
        self.engine.request_stop()
        if self._gpu_engine is not None:
            self._gpu_engine.request_stop()
        if self._gpu_pro_human_engine is not None:
            self._gpu_pro_human_engine.request_stop()
        if self._gpu_freestyle_engine is not None:
            self._gpu_freestyle_engine.request_stop()
        self._ai_live_timer.stop()
        self._ai_live_text = ""
        self.aiLiveChanged.emit()
        if self._ai_thinking:
            self._ai_thinking = False

    def _schedule_next_turn_if_needed(self) -> None:
        if self._game_over or self._view_step != len(self._moves) or self._branch_active:
            return

        ph = self._protocol_phase
        if ph == "rif_place3":
            opener_is_ai = (self._game_mode == "aivai") or (self._game_mode == "pvai" and not self._tentative_black_is_human)
            if opener_is_ai:
                QTimer.singleShot(260, self._ai_do_rif_place3)
            return
        if ph == "rif_swap3":
            chooser_is_ai = (self._game_mode == "aivai") or (self._game_mode == "pvai" and self._tentative_black_is_human)
            if chooser_is_ai:
                QTimer.singleShot(360, self._ai_do_rif_swap3)
            return
        if ph == "rif_offer5":
            if self._active_control_role(BLACK) == "ai":
                QTimer.singleShot(200, self._ai_do_rif_offer5)
            return
        if ph == "rif_pick5":
            if self._active_control_role(WHITE) == "ai":
                QTimer.singleShot(220, self._ai_do_rif_pick5)
            return
        if ph == "swap2_place3":
            opener_is_ai = (self._game_mode == "aivai") or (self._game_mode == "pvai" and not self._tentative_black_is_human)
            if opener_is_ai:
                QTimer.singleShot(260, self._ai_do_swap2_place3)
            return
        if ph in ("swap2_choice3", "swap2_choice5"):
            is_c3 = ph == "swap2_choice3"
            chooser_is_ai = (self._game_mode == "aivai") or (
                self._game_mode == "pvai" and (self._tentative_black_is_human if is_c3 else not self._tentative_black_is_human)
            )
            if chooser_is_ai:
                QTimer.singleShot(340, self._ai_do_swap2_choice)
            return
        if ph == "swap2_place5":
            placer_is_ai = (self._game_mode == "aivai") or (self._game_mode == "pvai" and self._tentative_black_is_human)
            if placer_is_ai:
                self._launch_ai_search(delay_ms=60)
            return

        if self._game_mode == "aivai":
            if self._cricket_running:
                self._launch_ai_search(delay_ms=18)
        elif self._game_mode == "pvai" and self._turn != self._human_color:
            self._stop_pondering()
            self._launch_ai_search(delay_ms=45)
        elif self._game_mode == "pvai" and self._turn == self._human_color:
            QTimer.singleShot(180, self._start_pondering)

    def _ai_do_rif_place3(self) -> None:
        if self._protocol_phase != "rif_place3" or self._game_over:
            return
        balanced_codes = ["D3", "D11", "I11", "D9", "I1", "I5"]
        code = random.choice(balanced_codes)
        op = next((o for o in RIF_OPENINGS if o["code"] == code), RIF_OPENINGS[2])
        self._apply_preset_3_stones(op)
        self.audio.play_stone(True)
        self._protocol_phase = "rif_swap3"
        self.boardChanged.emit()
        self.arenaChanged.emit()
        self._schedule_next_turn_if_needed()

    def _ai_do_rif_swap3(self) -> None:
        if self._protocol_phase != "rif_swap3" or self._game_over:
            return
        exp_bwr = 53.0
        if self._current_opening:
            st = next((o for o in self._opening_stats if o["code"] == self._current_opening["code"]), None)
            if st:
                exp_bwr = float(st["blackWinRate"])
        net_prob = (0.5 + 0.48 * self.engine.eval_position(self._grid, 3, WHITE, True, 0)) * 100.0
        self._handle_rif_swap((0.5 * exp_bwr + 0.5 * net_prob) > 55.0, True)

    def _ai_do_rif_offer5(self) -> None:
        if self._protocol_phase != "rif_offer5" or self._game_over:
            return
        res = self.engine.search(self._grid, 4, BLACK, True, True, AI_PROFILES["pro"])
        cands = res.get("topCandidates") or []
        p1 = cands[0] if cands else {"r": 6, "c": 6}
        p2 = None
        for c_item in cands[1:]:
            if not self.engine.are_fifth_symmetrical(self._grid, p1["r"], p1["c"], c_item["r"], c_item["c"]):
                p2 = c_item
                break
        if p2 is None:
            for dr, dc in [(1, 0), (0, 1), (-1, 1), (2, 1), (-2, 0)]:
                rr, cc = 7 + dr, 7 + dc
                if self._grid[rr * N + cc] == EMPTY and self.engine.get_forbidden_type(self._grid, rr, cc) == 0:
                    if not self.engine.are_fifth_symmetrical(self._grid, p1["r"], p1["c"], rr, cc):
                        p2 = {"r": rr, "c": cc}
                        break
        p2 = p2 or {"r": 8, "c": 6}
        self._fifth_candidates = [{"r": p1["r"], "c": p1["c"]}, {"r": p2["r"], "c": p2["c"]}]
        self.audio.play_stone(True)
        self._protocol_phase = "rif_pick5"
        self._turn = WHITE
        self.toast.emit(f"AI 黑方给出五手两打：5A({coord_to_str(p1['r'], p1['c'])}) 与 5B({coord_to_str(p2['r'], p2['c'])})", "info")
        self.boardChanged.emit()
        self.arenaChanged.emit()
        self._schedule_next_turn_if_needed()

    def _ai_do_rif_pick5(self) -> None:
        if self._protocol_phase != "rif_pick5" or len(self._fifth_candidates) < 2 or self._game_over:
            return
        pA, pB = self._fifth_candidates[0], self._fifth_candidates[1]
        self._grid[pA["r"] * N + pA["c"]] = BLACK
        vA = self.engine.eval_position(self._grid, 5, WHITE, True, 0)
        self._grid[pA["r"] * N + pA["c"]] = EMPTY
        self._grid[pB["r"] * N + pB["c"]] = BLACK
        vB = self.engine.eval_position(self._grid, 5, WHITE, True, 0)
        self._grid[pB["r"] * N + pB["c"]] = EMPTY
        chosen = pA if vA <= vB else pB
        self.toast.emit(f"AI 白方选择保留 {coord_to_str(chosen['r'], chosen['c'])} 作为第 5 手", "info")
        self._place_stone_on_board(chosen["r"], chosen["c"], None)

    def _ai_do_swap2_place3(self) -> None:
        if self._protocol_phase != "swap2_place3" or self._game_over:
            return
        self._apply_preset_3_stones(RIF_OPENINGS[2])
        self._protocol_phase = "swap2_choice3"
        self.boardChanged.emit()
        self.arenaChanged.emit()
        self._schedule_next_turn_if_needed()

    def _ai_do_swap2_choice(self) -> None:
        if self._protocol_phase not in ("swap2_choice3", "swap2_choice5") or self._game_over:
            return
        bv = self.engine.eval_position(self._grid, len(self._moves), self._turn, False, 0)
        if self.is_gpu_active() and self._gpu_freestyle_engine is not None:
            try:
                wb, _wd, ww = self._gpu_freestyle_engine.eval_wdl(self._grid, self._turn, renju_rule=False)
                # Blend freestyle NN signal with structural eval to avoid blind 100% take_black bias
                bv = 0.5 * (wb - ww - 0.65) + 0.5 * bv
            except Exception:
                pass
        self._handle_swap2("take_black" if bv > 0.14 else "take_white", True)

    def _handle_rif_swap(self, do_swap: bool, by_ai: bool) -> None:
        if do_swap:
            self._swapped = True
            if self._game_mode == "pvai":
                self._human_color = WHITE if self._human_color == BLACK else BLACK
            self.toast.emit(f"{'AI ' if by_ai else ''}选择了【黑白交换】，进入白方第 4 手", "warn")
        else:
            self.toast.emit(f"{'AI ' if by_ai else ''}选择【不交换】，进入白方第 4 手", "info")
        self._protocol_phase = "rif_move4"
        self._turn = WHITE
        self.boardChanged.emit()
        self.arenaChanged.emit()
        self._schedule_next_turn_if_needed()

    def _handle_swap2(self, choice: str, by_ai: bool) -> None:
        if choice == "place_two" and self._protocol_phase == "swap2_choice3":
            self._protocol_phase = "swap2_place5"
            self.toast.emit("已选择【加下第 4、5 手】，完成后由对方选定黑白", "warn")
        else:
            took_black = choice == "take_black"
            if self._game_mode == "pvai":
                self._human_color = (WHITE if took_black else BLACK) if by_ai else (BLACK if took_black else WHITE)
            self._protocol_phase = "normal"
            if self._game_mode == "pvai":
                next_who = "轮到您落子" if self._turn == self._human_color else "AI 正在落子"
                self.toast.emit(
                    f"Swap2 选边完成：{'AI ' if by_ai else '您'}选择【{'执黑' if took_black else '执白'}】，现{next_who}",
                    "good",
                )
            else:
                self.toast.emit(f"{'AI ' if by_ai else ''}在 Swap2 阶段选择了【{'执黑' if took_black else '执白'}】", "good")
        self.boardChanged.emit()
        self.arenaChanged.emit()
        self._schedule_next_turn_if_needed()

    def _compute_clock_aware_budgets(self, base_prof: dict[str, Any], color: int, move_count: int) -> tuple[int, int]:
        """Rapfi/Stockfish-style clock-aware time allocator: thinks deeper when clock allows, never flags!"""
        pace_key = str(self._options.get("thinkPace", "standard"))
        pace_mul = THINK_PACE_MULTIPLIERS.get(pace_key, 1.0)
        prof_soft = int(base_prof.get("soft_time_ms", 1200) * pace_mul)
        prof_hard = int(base_prof.get("hard_time_ms", max(prof_soft, int(prof_soft * 1.9))) * pace_mul)

        clock_min = int(self._options.get("clockMinutes", 10))
        if clock_min <= 0:
            # Unlimited clock: let the AI think generously according to profile & pace preference
            return max(80, prof_soft), max(150, prof_hard)

        rem_sec = self._black_time_sec if color == BLACK else self._white_time_sec
        rem_ms = max(500, rem_sec * 1000)

        # Severe time-trouble protection (< 20s left): compress smoothly so AI never flags
        if rem_sec <= 12:
            s_ms = max(90, min(prof_soft, rem_ms // 16))
            h_ms = max(140, min(prof_hard, rem_ms // 9))
            return s_ms, max(s_ms, h_ms)
        if rem_sec <= 35:
            s_ms = max(180, min(prof_soft, rem_ms // 22))
            h_ms = max(320, min(prof_hard, rem_ms // 12))
            return s_ms, max(s_ms, h_ms)

        # Estimate remaining moves-to-go & phase complexity multiplier
        moves_to_go = max(12, 32 - move_count // 2)
        phase_mul = 0.55 if move_count <= 5 else (1.35 if 10 <= move_count <= 42 else 1.0)
        clock_share_ms = int((rem_ms / moves_to_go) * phase_mul * pace_mul)

        # Allow thinking longer than base profile when clock is abundant, up to a comfortable cap!
        max_soft_cap = min(int(prof_hard * 1.05), int(rem_ms * 0.14), 7500)
        soft_ms = max(160, min(max(prof_soft, clock_share_ms), max_soft_cap))
        hard_ms = max(soft_ms + 200, min(int(soft_ms * 1.85), int(rem_ms * 0.24), 11500))
        return soft_ms, hard_ms

    def _poll_ai_live(self) -> None:
        if not self._ai_thinking:
            self._ai_live_timer.stop()
            return
        use_gpu = self.is_gpu_active() and self._gpu_engine is not None
        active_gpu = self._gpu_engine
        if use_gpu:
            if not self.is_renju_forbidden_active() and self._gpu_freestyle_engine is not None:
                active_gpu = self._gpu_freestyle_engine
            elif self._ai_level == "pro_human" and self._gpu_pro_human_engine is not None:
                active_gpu = self._gpu_pro_human_engine
        lv = active_gpu.get_search_live() if (use_gpu and active_gpu is not None) else self.engine.get_search_live()
        if lv["active"]:
            el_s = lv["elapsedMs"] / 1000.0
            sb_s = lv["softBudgetMs"] / 1000.0
            d = lv["depthReached"]
            if use_gpu:
                new_txt = f"Apex 7.0 ({self._gpu_info.get('name', 'GPU').replace('NVIDIA GeForce ', '').replace(' Laptop GPU', '')}) · D{d} · {lv['nodes']} 模拟 · {el_s:.1f}s / {sb_s:.1f}s"
            else:
                k_nodes = lv["nodes"] / 1000.0
                d_txt = f"D{d} · " if d > 0 else ""
                n_txt = f" · {k_nodes:.1f}k" if lv["nodes"] >= 1000 else ""
                new_txt = f"ApexNNUE 7.0 CPU 深算中 · {d_txt}{el_s:.1f}s / {sb_s:.1f}s{n_txt}"
            if new_txt != self._ai_live_text:
                self._ai_live_text = new_txt
                self.aiLiveChanged.emit()

    @Slot()
    def testAudioFx(self) -> None:
        self.audio.set_enabled(True)
        self.audio.play_stone(True)
        QTimer.singleShot(160, lambda: self.audio.play_stone(False))
        self.toast.emit(f"已播放木石落子试听音（底层驱动：{self.audio.backend_name} · 已加载 {self.audio.loaded_count} 组音频）", "good")

    def _launch_ai_search(self, delay_ms: int = 40) -> None:
        use_gpu_now = self.is_gpu_active() and self._gpu_engine is not None
        self._ai_req_id += 1
        req_id = self._ai_req_id
        self._ai_thinking = True
        self._ai_live_text = (
            f"AlphaRenju 7.0 Apex ({self._gpu_info.get('name', 'GPU').replace('NVIDIA GeForce ', '')}) 原生 DAG-MCTS 深算中..."
            if use_gpu_now else "ApexNNUE 7.0 CPU 增量深算中..."
        )
        self.aiLiveChanged.emit()
        self._ai_live_timer.start()
        self.boardChanged.emit()
        self.arenaChanged.emit()

        def trigger() -> None:
            if req_id != self._ai_req_id or self._game_over:
                return
            grid_copy = list(self._grid)
            move_cnt = len(self._moves)
            color = self._turn
            renju = self.is_renju_forbidden_active()
            center_req = self.is_center_first_required()
            prof_key = self._ai_level
            if self._game_mode == "aivai":
                prof_key = self._cricket_black if color == BLACK else self._cricket_white
                prof = dict(AI_PROFILES.get(prof_key, AI_PROFILES["evolved_master"]))
                soft_ms, hard_ms = self._compute_clock_aware_budgets(prof, color, move_cnt)
                prof["soft_time_ms"] = soft_ms
                prof["hard_time_ms"] = hard_ms
            else:
                prof = dict(AI_PROFILES.get(self._ai_level, AI_PROFILES["master"]))
                if self._ai_level != "gen0":
                    prof["style"] = PLAY_STYLE_CODES.get(str(self._options.get("playStyle", "sharp")), 1)
                soft_ms, hard_ms = self._compute_clock_aware_budgets(prof, color, move_cnt)
                prof["soft_time_ms"] = soft_ms
                prof["hard_time_ms"] = hard_ms

            self.engine.clear_stop()
            if self._gpu_engine is not None:
                self._gpu_engine.clear_stop()
            if self._gpu_pro_human_engine is not None:
                self._gpu_pro_human_engine.clear_stop()
            if self._gpu_freestyle_engine is not None:
                self._gpu_freestyle_engine.clear_stop()
            self._ai_search_started_at = time.monotonic()
            # Use GPU engine when active unless user specifically picked a CPU benchmark/rival profile
            want_gpu = str(self._options.get("computeBackend", "auto")) != "cpu" and prof_key not in ("gen0", "anchor10", "cpu_master")
            exact_five = (self._rule_preset == "swap2_gomoku")

            def worker() -> None:
                res = None
                try:
                    if want_gpu and self._gpu_warming and not self._gpu_boot_evt.is_set():
                        self._gpu_boot_evt.wait(timeout=4.5)
                    run_on_gpu = want_gpu and self._gpu_engine is not None
                    target_gpu_eng = self._gpu_engine
                    if run_on_gpu and not renju:
                        # Plan B Dual-Specialist Routing: Freestyle / Swap2 -> Dedicated Pure-STM Freestyle Master!
                        fs = self._ensure_gpu_freestyle()
                        if fs is not None:
                            fs.clear_stop()
                            target_gpu_eng = fs
                    elif run_on_gpu and prof_key == "pro_human":
                        ph = self._ensure_gpu_pro_human()
                        if ph is not None:
                            ph.clear_stop()
                            target_gpu_eng = ph
                    if run_on_gpu and target_gpu_eng is not None:
                        res = target_gpu_eng.search(
                            grid_copy, move_cnt, color, renju, center_req,
                            prof["max_depth"], prof["width"], prof["vcf_plies"], prof["vct_plies"],
                            prof["soft_time_ms"], prof["hard_time_ms"], prof["style"], prof.get("jitter", 0), True, exact_five,
                        )
                except Exception:
                    res = None
                if res is None:
                    res = self.engine.search(grid_copy, move_cnt, color, renju, center_req, prof)
                res["_isHint"] = False
                self._aiDone.emit(req_id, res)

            threading.Thread(target=worker, name="renju-ai", daemon=True).start()

        QTimer.singleShot(max(10, delay_ms), trigger)

    def _commit_ai_move(self, req_id: int, res: dict[str, Any]) -> None:
        if req_id != self._ai_req_id or self._game_over:
            return
        mv = res.get("move")
        if not mv:
            self._declare_game_over(WHITE if self._turn == BLACK else BLACK, f"{'黑方' if self._turn == BLACK else '白方'}已无合法非禁手落点，判负")
            return
        self._black_win_prob = float(res["blackWinProb"])
        self._wdl_black = float(res.get("wdlBlack", self._black_win_prob))
        self._wdl_draw = float(res.get("wdlDraw", 0.04))
        self._wdl_white = float(res.get("wdlWhite", 1.0 - self._black_win_prob))
        self._ai_candidates = res.get("topCandidates") or []
        self._place_stone_on_board(mv["r"], mv["c"], float(res["rawVal"]))

    @Slot(int, object)
    def _handle_ai_result(self, req_id: int, res: dict[str, Any]) -> None:
        if req_id != self._ai_req_id:
            return
        self._ai_thinking = False
        self._ai_live_timer.stop()
        self._ai_live_text = ""
        self.aiLiveChanged.emit()
        nps = res.get("nps", 0)
        nps_str = f"{nps / 1000:.1f} kN/s" if nps >= 1000 else f"{nps} N/s"
        pv_list = res.get("pv") or []
        prior_pct = float(res.get("bestPolicyPrior", 0.0)) * 100.0
        el_ms = int(res.get("elapsedMs", 0))
        sb_ms = int(res.get("softBudgetMs", el_ms))
        ext_tag = " · 复杂延考" if res.get("timeExtended") else ""
        budget_txt = f"{el_ms / 1000:.2f}s / {sb_ms / 1000:.1f}s{ext_tag}" if sb_ms > 0 else f"{el_ms}ms"
        self._telemetry = {
            "depth": f"{res.get('depthReached', 0)} 层",
            "nodes": f"{res.get('nodes', 0):,}",
            "nps": nps_str,
            "elapsedMs": el_ms,
            "budgetText": budget_txt,
            "timeExtended": bool(res.get("timeExtended", False)),
            "pv": " → ".join(pv_list[:8]) if pv_list else "-",
            "statusText": res.get("statusText", "空间卷积深算"),
            "statusCode": res.get("statusCode", 0),
            "policyPrior": f"{prior_pct:.1f}%",
            "movesLeft": f"~{res.get('estMovesLeft', 30):.0f} 手",
            "bookHit": bool(res.get("bookHit", False)),
            "learnMsg": self._telemetry.get("learnMsg", ""),
        }
        self.telemetryChanged.emit()

        if res.get("_isHint"):
            mv = res.get("move")
            if mv:
                self._hint_move = mv
                self._ai_candidates = res.get("topCandidates") or []
                self.toast.emit(
                    f"AI 推荐选点：{coord_to_str(mv['r'], mv['c'])}（黑胜率 {res['blackWinProb'] * 100:.1f}% · 策略直觉 {prior_pct:.0f}%）",
                    "good",
                )
            self.boardChanged.emit()
            self.arenaChanged.emit()
            return

        if self._game_over:
            self.boardChanged.emit()
            self.arenaChanged.emit()
            return

        # Enforce Minimum Move Interval Floor (最快落子间隔) without EVER capping AI thinking time!
        min_floor_ms = int(self._cricket_speed_ms if self._game_mode == "aivai" else self._options.get("minMoveIntervalMs", 350))
        elapsed_ms = int((time.monotonic() - self._ai_search_started_at) * 1000) if self._ai_search_started_at > 0 else min_floor_ms
        rem_wait_ms = max(0, min_floor_ms - elapsed_ms)
        if rem_wait_ms >= 15:
            QTimer.singleShot(rem_wait_ms, lambda r_id=req_id, payload=res: self._commit_ai_move(r_id, payload))
        else:
            self._commit_ai_move(req_id, res)

    # ------------------------------------------------------------------
    # Clocks & AI Cricket
    # ------------------------------------------------------------------
    def _on_clock_tick(self) -> None:
        lim = self._options["clockMinutes"] * 60
        if self._game_over or lim <= 0 or len(self._moves) == 0 or self._branch_active:
            return
        if self._game_mode == "aivai" and not self._cricket_running:
            return
        if self._turn == BLACK:
            self._black_time_sec = max(0, self._black_time_sec - 1)
            if self._black_time_sec == 0:
                self._declare_game_over(WHITE, "黑方超时判负 (RIF 棋钟规则)")
        else:
            self._white_time_sec = max(0, self._white_time_sec - 1)
            if self._white_time_sec == 0:
                self._declare_game_over(BLACK, "白方超时判负 (RIF 棋钟规则)")
        self.clockChanged.emit()

    @Slot(str, "QVariant")
    def setCricketOption(self, key: str, value: Any) -> None:
        if key == "blackProfile":
            self._cricket_black = str(value)
        elif key == "whiteProfile":
            self._cricket_white = str(value)
        elif key == "speedMs":
            val = max(0, min(60000, int(value)))
            self._cricket_speed_ms = val
            self._options["minMoveIntervalMs"] = val
            self._settings.setValue("prefs/minMoveIntervalMs", val)
            self.optionsChanged.emit()
        elif key == "loop":
            self._cricket_loop = bool(value)
        self.cricketChanged.emit()
        self.arenaChanged.emit()

    @Slot()
    def toggleCricket(self) -> None:
        if self._game_mode != "aivai":
            self._game_mode = "aivai"
            self.startNewGame("")
        if self._game_over:
            self._cricket_running = True
            self.cricketChanged.emit()
            self.startNewGame("")
            return
        self._cricket_running = not self._cricket_running
        self.cricketChanged.emit()
        if self._cricket_running:
            self._schedule_next_turn_if_needed()
        else:
            self._cancel_ai_work()
            self._cricket_timer.stop()
            self.boardChanged.emit()
            self.arenaChanged.emit()

    @Slot()
    def stepCricketOnce(self) -> None:
        self._cricket_running = False
        self._cricket_timer.stop()
        self.cricketChanged.emit()
        if self._game_over:
            self.startNewGame("")
            return
        self._launch_ai_search(delay_ms=10)

    @Slot()
    def resetCricketStats(self) -> None:
        self._cricket_stats = {"black": 0, "white": 0, "draw": 0, "learned": 0}
        self.cricketChanged.emit()
        self.toast.emit("斗蛐蛐计分板已清零", "info")

    def _on_cricket_next(self) -> None:
        if self._game_mode == "aivai" and self._cricket_running:
            self.startNewGame("")

    # ------------------------------------------------------------------
    # AI Evolution Lab 4.0 (PUCT+PCR + Blunder Miner + Shadow EMA + SPRT)
    # ------------------------------------------------------------------
    def _set_anti_sleep(self, enable: bool, force_ping: bool = False) -> None:
        if not force_ping and self._lab_anti_sleep == enable:
            return
        self._lab_anti_sleep = enable
        self._last_anti_sleep_ping = time.monotonic() if enable else 0.0
        if sys.platform == "win32":
            try:
                ES_CONTINUOUS = 0x80000000
                ES_SYSTEM_REQUIRED = 0x00000001
                ES_AWAYMODE_REQUIRED = 0x00000040
                flags = (ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_AWAYMODE_REQUIRED) if enable else ES_CONTINUOUS
                ctypes.windll.kernel32.SetThreadExecutionState(flags)
            except Exception:
                pass

    @Slot(str, "QVariant")
    def setLabParam(self, key: str, value: Any) -> None:
        if key == "lr":
            self._lab_lr = max(0.00005, min(0.0020, float(value)))
        elif key == "eps":
            self._lab_eps = max(0.04, min(0.36, float(value)))
        elif key == "depth":
            self._lab_depth = max(1, min(3, int(value)))
        self.labChanged.emit()

    @Slot(int, bool)
    def startTraining(self, num_gens: int, continuous: bool) -> None:
        if continuous and self._lab_continuous:
            self.stopTraining()
            return
        if self._lab_training:
            self._lab_target_gens += max(1, num_gens)
            self.labChanged.emit()
            return
        self._lab_training = True
        self._lab_continuous = continuous
        self._lab_target_gens = max(1, num_gens)
        self._lab_done_gens = 0
        if continuous:
            self._lab_overnight_start = time.monotonic()
            self._lab_overnight_cycles = 0
            self._lab_overnight_promos = 0
            self._set_anti_sleep(True)
        self._lab_req_id += 1
        if self.is_gpu_active():
            self._lab_status_line = (
                f"RTX 显卡整夜满载进化已启动（防休眠已开启）：{self._gpu_info.get('name', 'CUDA')} 12.6M StarDome-v6 16通道 + C++ VCT矿机 + DOE → 45% 131K 73M锚点 BF16 → 严苛防退化 SPRT..."
                if continuous else f"正在启动 AlphaRenju 6.5 GPU ({self._gpu_info.get('name', 'CUDA')}) 职业融合并发批量进化..."
            )
            if self._gpu_trainer is not None:
                self._gpu_trainer.clear_stop()
        else:
            self._load_golden_anchor()
            self._lab_status_line = (
                "整夜挂机主动进化已启动（系统防休眠已开启）：零漏着深算重标 (纯神经PVS+VCT) → 50% 73M黄金锚点 + 弹性正则 → 五项式 SPRT..."
                if continuous else "正在启动 AlphaRenju 4.5 深算重标 + 防遗忘防漂移演化引擎..."
            )
        self._lab_progress_pct = 0.0
        self._lab_progress_text = "准备中"
        self.engine.clear_train_stop()
        self._lab_poll_timer.start()
        self.labChanged.emit()
        self._run_next_train_generation(self._lab_req_id)

    @Slot()
    def stopTraining(self) -> None:
        if not self._lab_training:
            self._set_anti_sleep(False)
            return
        self._lab_continuous = False
        self._lab_training = False
        self._set_anti_sleep(False)
        self._lab_req_id += 1
        self.engine.request_train_stop()
        if self._gpu_trainer is not None:
            self._gpu_trainer.request_stop()
        self._lab_poll_timer.stop()
        if self.is_gpu_active() and self._gpu_trainer is not None:
            self._save_gpu_state(snapshot=False)
        else:
            self.model_store.save_latest(self._build_model_payload(), snapshot_if_promoted=False)
        self._lab_status_line = (
            f"已安全停止演化并保存最新开局记忆，当前冠军 Gen-{self._generation} (滚动 Elo {self._latest_elo})。"
        )
        self._lab_progress_text = "已停止"
        self.labChanged.emit()
        self.toast.emit("后台演化已安全暂停，系统休眠策略已恢复", "info")

    def _run_next_train_generation(self, req_id: int) -> None:
        use_gpu = self.is_gpu_active()
        if not use_gpu:
            self._load_golden_anchor()
            self._sync_anchor10_slot()
            self.engine.clear_train_stop()
        elif self._gpu_trainer is not None:
            self._gpu_trainer.clear_stop()
        games = self._lab_games_per_gen
        depth = self._lab_depth
        lr = self._lab_lr
        eps = self._lab_eps
        threads = self._options["threads"]
        cursor = self._lab_opening_cursor
        gate = bool(self._options["eloGate"])
        anchor_gen = self._anchor_gen
        anchor_elo = self._anchor_elo
        enforce_anchor = self._generation >= 10
        strict_tier = int(self._options.get("sprtTier", 0))
        op_games = [int(o["games"]) for o in self._opening_stats]
        op_bwr = [float(o["blackWinRate"]) for o in self._opening_stats]

        def worker() -> None:
            trainer = self._ensure_gpu_trainer() if use_gpu else None
            if use_gpu and trainer is not None:
                trainer.clear_stop()
                res = trainer.train_generation(
                    games, depth, lr, eps, cursor, gate,
                    anchor_gen, anchor_elo, enforce_anchor, strict_tier,
                    op_games, op_bwr,
                )
            else:
                self._anchor_ready_evt.wait(timeout=6.0)
                res = self.engine.train_generation(
                    games, depth, lr, eps, threads, cursor, gate,
                    anchor_gen, anchor_elo, enforce_anchor, strict_tier,
                    op_games, op_bwr,
                )
            self._trainGenDone.emit(req_id, res)

        threading.Thread(target=worker, name="renju-trainer", daemon=True).start()

    def _poll_train_progress(self) -> None:
        if not self._lab_training:
            return
        # Periodic Anti-Sleep heartbeat every 25s (defeats Windows Modern Standby S0ix idle sleep!)
        if self._lab_continuous and (time.monotonic() - self._last_anti_sleep_ping) >= 25.0:
            self._set_anti_sleep(True, force_ping=True)
        use_gpu = self.is_gpu_active() and self._gpu_trainer is not None
        prog = self._gpu_trainer.get_progress() if use_gpu else self.engine.get_train_progress()
        if use_gpu:
            self._poll_gpu_telemetry()
        done = prog["doneGames"]
        target = max(1, prog["targetGames"])
        op = RIF_OPENINGS[prog["openingIdx"] % 26]
        self._lab_preview_grid = prog["previewGrid"]
        self._lab_preview_label = f"{op['code']} {op['name']}局 · 第 {prog['moveCount']} 手"
        self._lab_stage_code = prog["stageCode"]
        self._lab_stage_text = prog["stageText"]
        self._lab_live_llr = prog["liveLlr"]
        self._lab_live_pairs = prog["livePairs"]
        self._lab_hard_bank_size = prog["hardBankSize"]
        if prog["stageCode"] == 3 and prog["livePairs"] > 0:
            self._lab_progress_pct = min(0.95, 0.55 + 0.40 * (prog["livePairs"] / 104.0))
            llr_s = f"{prog['liveLlr']:+.2f}"
            self._lab_progress_text = f"SPRT 门禁赛 · {prog['livePairs'] * 2} 局 · LLR {llr_s} / +2.94"
        elif prog["stageCode"] == 4:
            self._lab_progress_pct = 0.96
            self._lab_progress_text = f"十代跨度硬验收 vs Gen-{self._anchor_gen}..."
        else:
            self._lab_progress_pct = min(0.55, 0.55 * (done / target))
            self._lab_progress_text = (
                f"整夜持续 · 周期 #{self._lab_overnight_cycles + 1} · {done}/{target} 局"
                if self._lab_continuous
                else f"周期 {self._lab_done_gens + 1}/{self._lab_target_gens} · {done}/{target} 局"
            )
        self.labChanged.emit()

    @Slot(int, object)
    def _handle_train_gen_done(self, req_id: int, res: dict[str, Any]) -> None:
        if req_id != self._lab_req_id:
            return
        # HARD ABORT CIRCUIT-BREAKER: never record, promote, or touch Elo/checkpoints on interrupted/0-game cycles!
        if bool(res.get("aborted")) or int(res.get("episodeGames", 0)) <= 0:
            self._lab_stage_code = 0
            self._lab_stage_text = "已中止"
            self._lab_training = False
            self._lab_continuous = False
            self._set_anti_sleep(False)
            self._lab_poll_timer.stop()
            self._lab_status_line = f"本周期已被安全中止（未改动权重），当前冠军保持 Gen-{self._generation} (Elo {self._latest_elo})。"
            self.labChanged.emit()
            return

        self._lab_done_gens += 1
        self._lab_overnight_cycles += 1
        self._lab_opening_cursor = (self._lab_opening_cursor + res["episodeGames"]) % 26
        self._total_trained_games += res["episodeGames"]
        self._latest_val_loss = res["valueLoss"]
        self._latest_pol_loss = res["policyLoss"]
        self._latest_loss = res["totalLoss"]
        self._book_entries = res["bookEntries"]
        self._hof_size = res["hofSize"]
        self._lab_stage_code = 0
        self._lab_stage_text = "就绪"
        self._lab_sprt_status = int(res["sprtStatus"])
        self._lab_shadow_age = int(res["shadowAge"])
        self._lab_sprt_llr = float(res["sprtLlr"])
        self._lab_live_llr = self._lab_sprt_llr
        self._lab_sprt_pairs = int(res["sprtPairs"])
        self._lab_penta = list(res["penta"])
        self._lab_gate_wr = float(res["gateWinRate"])
        self._lab_gate_lb95 = float(res["gateLb95"])
        self._lab_anchor_lb95 = float(res["anchor10Lb95"])
        self._lab_hard_bank_size = int(res["hardBankSize"])
        self._lab_puzzles_mined = int(res["puzzlesMined"])
        self._lab_blunder_replays = int(res["blunderReplays"])

        for i in range(26):
            self._opening_stats[i]["games"] = res["openingGames"][i]
            self._opening_stats[i]["blackWinRate"] = res["openingBlackWR"][i]

        promoted = bool(res["promoted"])
        # Secondary Python safety assertion: when SPRT gate is enabled, NEVER promote with < 26 paired games!
        if promoted and bool(self._options["eloGate"]) and int(res.get("sprtPairs", 0)) < 26:
            promoted = False

        llr_s = f"{res['sprtLlr']:+.2f}"
        g_games = res["sprtPairs"] * 2
        if promoted:
            self._generation += 1
            self._lab_overnight_promos += 1
            self._lab_reject_streak = 0
            self._latest_winrate = res["anchor10WinRate"]
            self._latest_hof_winrate = res["hofWinRate"]

            # Honest Strictly-Anchored Elo Calculation:
            # Never inflate cumulative Elo when anchor10 win rate stagnates; only use gate_gain when anchor saturates (>=94%)!
            gate_gain = max(10, min(55, int(res.get("gateEloDiff", 0)) or int(round((res["gateWinRate"] - 50.0) * 6.0))))
            if self._anchor_gen == 0 and res["anchor10WinRate"] >= 94.0:
                new_elo = max(self._latest_elo + gate_gain, int(res["estimatedElo"]))
            else:
                new_elo = int(res["estimatedElo"])
            delta = new_elo - self._anchor_elo
            sign = "+" if delta >= 0 else ""
            self._anchor_delta = delta
            self._latest_elo = new_elo
            self._drifted_warning = False
            self._training_history.append({
                "gen": self._generation,
                "games": self._total_trained_games,
                "valLoss": res["valueLoss"],
                "polLoss": res["policyLoss"],
                "loss": res["totalLoss"],
                "winRate": res["anchor10WinRate"],
                "anchorGen": self._anchor_gen,
                "anchorDelta": delta,
                "hofWinRate": res["hofWinRate"],
                "elo": new_elo,
                "sprtLlr": res["sprtLlr"],
                "gateWr": res["gateWinRate"],
                "bookEntries": res["bookEntries"],
                "promoted": True,
            })
            if self.is_gpu_active() and self._gpu_trainer is not None:
                self._save_gpu_state(snapshot=True)
                if self._gpu_engine is not None:
                    self._gpu_engine.set_model(self._gpu_trainer.champ_model)
                ver_tag = "GPU v6.5"
            else:
                self.model_store.save_latest(self._build_model_payload(), snapshot_if_promoted=True)
                self._sync_anchor10_slot()
                ver_tag = "CPU v4.5"
            self._lab_status_line = (
                f"SPRT 硬核晋升！{ver_tag} Gen-{self._generation} | 冠军赛 {res['gateWinRate']:.1f}% ({g_games}局 LLR {llr_s}) | "
                f"vs 十代前(Gen-{self._anchor_gen}) {res['anchor10WinRate']:.1f}% (下界 {res['anchor10Lb95']:.1f}% · {sign}{delta} → Elo {new_elo})"
            )
            self.toast.emit(f"AlphaRenju {ver_tag} 通过 SPRT 晋升至 Gen-{self._generation} · 滚动 Elo {new_elo}", "good")
        elif self._lab_sprt_status == 0 and self._lab_shadow_age > 0:
            # Shadow EMA kept alive to compound gains across cycles!
            if self._lab_overnight_cycles % 3 == 0:
                if self.is_gpu_active() and self._gpu_trainer is not None:
                    self._save_gpu_state(snapshot=False)
                else:
                    self.model_store.save_latest(self._build_model_payload(), snapshot_if_promoted=False)
            max_age = 16 if self.is_gpu_active() else 8
            if g_games <= 26:
                self._lab_status_line = (
                    f"快速安检通过 ({g_games}局 {res['gateWinRate']:.1f}%) · Shadow EMA 蓄力 {self._lab_shadow_age}/{max_age} · "
                    f"战术矿池 {res['hardBankSize']} / 本轮 +{res['puzzlesMined']}，3周期蓄力满后自动发起完整 SPRT"
                )
            else:
                self._lab_status_line = (
                    f"Shadow EMA 蓄力中 (第 {self._lab_shadow_age}/{max_age} 周期) · 冠军赛 {res['gateWinRate']:.1f}% ({g_games}局 LLR {llr_s}) · "
                    f"战术矿池 {res['hardBankSize']} 题 / 本轮 +{res['puzzlesMined']}，继续累积梯度冲击 +2.94 门禁"
                )
        else:
            self._lab_reject_streak += 1
            if self._lab_overnight_cycles % 3 == 0:
                if self.is_gpu_active() and self._gpu_trainer is not None:
                    self._save_gpu_state(snapshot=False)
                else:
                    self.model_store.save_latest(self._build_model_payload(), snapshot_if_promoted=False)
            if self._lab_reject_streak >= 2:
                self._lab_reject_streak = 0
                self._lab_lr = min(0.00045, round(self._lab_lr * 1.15, 5))
                self._lab_eps = min(0.24, round(self._lab_eps + 0.02, 2))
                self._lab_status_line = (
                    f"SPRT 拦截退化 + 余弦热重启：冠军赛 {res['gateWinRate']:.1f}% ({g_games}局 LLR {llr_s})，"
                    f"已保护主权重并微调 LR={self._lab_lr:.5f} / ε={self._lab_eps:.2f} 突破平台期"
                )
            else:
                self._lab_lr = max(0.00010, round(self._lab_lr * 0.90, 5))
                self._lab_status_line = (
                    f"SPRT 严谨门禁拦截：候选对冠军 {res['gateWinRate']:.1f}% ({g_games}局 LLR {llr_s}) 未达 95% 置信度，"
                    f"已重置 Shadow 至冠军并退火 LR={self._lab_lr:.5f}"
                )

        self._refresh_sensitivities()
        self._checkpoints = self.model_store.list_checkpoints()
        self.labChanged.emit()
        self.arenaChanged.emit()

        if self._lab_training and (self._lab_continuous or self._lab_done_gens < self._lab_target_gens):
            self._run_next_train_generation(req_id)
        else:
            self._lab_training = False
            self._lab_continuous = False
            self._set_anti_sleep(False)
            self._lab_poll_timer.stop()
            self._lab_progress_pct = 1.0
            self._lab_progress_text = "完成"
            self.labChanged.emit()
            ver_lbl = "AlphaRenju 7.0 Apex" if self.is_gpu_active() else "ApexNNUE 7.0 CPU"
            self.toast.emit(f"{ver_lbl} 主动特训完成 · Gen-{self._generation} (滚动 Elo {self._latest_elo})", "good")

    @Slot()
    def runBenchmarkVsAnchor10(self) -> None:
        if self._lab_training:
            self.toast.emit("请先暂停后台训练后再运行基准评测", "warn")
            return
        use_gpu = self.is_gpu_active()
        if not use_gpu:
            self._sync_anchor10_slot()
            self.engine.clear_train_stop()
        elif self._gpu_trainer is not None:
            self._gpu_trainer.clear_stop()
        anchor_gen = self._anchor_gen
        anchor_elo = self._anchor_elo
        self._lab_status_line = f"正在执行全 26 开局 52 局配对五项式十代跨度验收：Gen-{self._generation} vs Gen-{anchor_gen}..."
        self.labChanged.emit()

        def worker() -> None:
            trainer = self._ensure_gpu_trainer() if use_gpu else None
            if use_gpu and trainer is not None:
                trainer.clear_stop()
                sr = trainer.run_gpu_sprt(
                    trainer.champ_model, trainer.anchor10_model,
                    26, 26, 0.0, 35.0, 14, 0, False,
                )
                wr = float(sr["winrate"])
                diff = int(sr["eloDiff"])
                elo = max(1800, anchor_elo + diff)
            else:
                wr, elo, diff = self.engine.benchmark_vs_anchor10(26, 2, anchor_elo)
            self._benchmarkDone.emit(wr, elo, diff)

        threading.Thread(target=worker, name="renju-bench", daemon=True).start()

    @Slot()
    def runBenchmarkVsGen0(self) -> None:
        self.runBenchmarkVsAnchor10()

    @Slot(float, int, int)
    def _handle_benchmark_done(self, wr: float, elo: int, diff: int) -> None:
        self._latest_winrate = wr
        self._anchor_delta = diff
        self._latest_elo = elo
        sign = "+" if diff >= 0 else ""
        self._lab_status_line = (
            f"全 26 开局 52 局十代跨度验收完成：Gen-{self._generation} 对战十代前 Gen-{self._anchor_gen} 胜率 {wr:.1f}% "
            f"(进步 {sign}{diff} → 滚动 Elo {elo})"
        )
        self.labChanged.emit()
        self.arenaChanged.emit()
        self.toast.emit(f"vs Gen-{self._anchor_gen} 胜率 {wr:.1f}% ({sign}{diff} Elo)", "good" if wr >= 58.0 else "warn")

    @Slot(str, str)
    def challengeCheckpoint(self, path_str: str, label: str) -> None:
        if self._lab_training:
            self.toast.emit("请先暂停后台训练后再发起检查点擂台赛", "warn")
            return
        p = Path(path_str)
        if not p.is_file():
            self.toast.emit("目标检查点文件不存在", "error")
            return
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            ok, msg = ModelStore.validate_model_json(data)
            if not ok:
                self.toast.emit(msg, "error")
                return
            if isinstance(data.get("weightsB64"), str) and data["weightsB64"]:
                self.engine.set_v4_weights_b64(2, data["weightsB64"])
            else:
                self.engine.set_v4_weights(2, data["weights"])
        except Exception as exc:
            self.toast.emit(f"载入对手模型失败：{exc}", "error")
            return

        self._lab_status_line = f"配对擂台赛进行中：当前 v4.0 Gen-{self._generation} vs 「{label}」(52 局全 26 开局双边对称)..."
        self.labChanged.emit()
        self.engine.clear_train_stop()

        def worker() -> None:
            wr, diff = self.engine.benchmark_slots(0, 2, 26, 2)
            self._rivalMatchDone.emit(label, wr, diff)

        threading.Thread(target=worker, name="renju-rival", daemon=True).start()

    @Slot(str, float, int)
    def _handle_rival_match_done(self, label: str, wr: float, elo_diff: int) -> None:
        sign = "+" if elo_diff >= 0 else ""
        self._lab_status_line = (
            f"52 局配对擂台赛结果：当前 v4.0 Gen-{self._generation} 对战「{label}」胜率 {wr:.1f}% (相对 Elo {sign}{elo_diff})"
        )
        self.labChanged.emit()
        self.toast.emit(f"擂台赛完成：胜率 {wr:.1f}% ({sign}{elo_diff} Elo)", "good" if wr >= 55.0 else "warn")

    @Slot()
    def clearOpeningBook(self) -> None:
        self.engine.book_clear()
        self._book_entries = 0
        self.model_store.save_latest(self._build_model_payload(), snapshot_if_promoted=False)
        self.labChanged.emit()
        self.toast.emit("已清空 8 重对称开局记忆库，后续对弈将重新积累", "info")

    @Slot()
    def saveModelNow(self) -> None:
        if self.is_gpu_active() and (self._gpu_trainer is not None or self._gpu_champ_model is not None):
            p = self._save_gpu_state(snapshot=True)
            self.labChanged.emit()
            if p is not None:
                self.toast.emit(f"已保存 AlphaRenju 7.0 Apex Gen-{self._generation} 至 {p.name}", "good")
            return
        p = self.model_store.save_latest(self._build_model_payload(), snapshot_if_promoted=True)
        self._checkpoints = self.model_store.list_checkpoints()
        self.labChanged.emit()
        self.toast.emit(f"已同步保存 AlphaRenju 4.5 Gen-{self._generation} 至 {p.name}", "good")

    @Slot()
    def restoreFactoryModel(self) -> None:
        self.stopTraining()
        if self.is_gpu_active() and self._gpu_factory_path is not None:
            m, meta = load_gpu_checkpoint(self._gpu_factory_path, "cuda")
            self._gpu_champ_model = m
            if self._gpu_trainer is not None:
                self._gpu_trainer.set_champion(m)
            if self._gpu_engine is not None:
                self._gpu_engine.set_model(m)
            self._gpu_meta = dict(meta)
            self._apply_gpu_view()
            self._save_gpu_state(snapshot=False)
            self.labChanged.emit()
            self.arenaChanged.emit()
            self.gpuChanged.emit()
            self.toast.emit(f"已恢复至 AlphaRenju 7.0 Apex 旗舰基线 (Gen-0 · Elo {self._latest_elo})", "good")
            return
        self.engine.learner_reset()
        self._drifted_warning = False
        self._apply_model_dict(self._factory_data, rebuild_hof=True)
        self.model_store.save_latest(self._build_model_payload(), snapshot_if_promoted=False)
        self.labChanged.emit()
        self.arenaChanged.emit()
        self.toast.emit(f"已恢复至 AlphaRenju 4.5 出厂认证基线 (Gen-{self._generation} · 滚动 Elo {self._latest_elo})", "good")

    @Slot()
    def resetToGen0(self) -> None:
        self.stopTraining()
        if self.is_gpu_active() and self._gpu_factory_path is not None:
            self.restoreFactoryModel()
            return
        self.engine.learner_reset()
        self.engine.hof_clear()
        base = self.engine.get_v4_weights_bytes(1)
        self.engine.set_v4_weights(0, base)
        self.engine.set_v4_weights(3, base)
        self.engine.hof_push(base)
        book = self._factory_data.get("book")
        if isinstance(book, list) and book:
            self.engine.book_import(book)
        else:
            self.engine.book_clear()
        g0_elo = int(self._factory_data.get("gen0Elo", 2322))
        g0_vl = float(self._factory_data.get("latestValLoss", 0.7371))
        g0_pl = float(self._factory_data.get("latestPolLoss", 1.5514))
        self._generation = 0
        self._anchor_gen = 0
        self._anchor_elo = g0_elo
        self._anchor_delta = 0
        self._total_trained_games = 0
        self._latest_val_loss = g0_vl
        self._latest_pol_loss = g0_pl
        self._latest_loss = round(g0_vl + 0.5 * g0_pl, 5)
        self._latest_winrate = 50.0
        self._latest_hof_winrate = 50.0
        self._latest_elo = g0_elo
        self._book_entries = self.engine.book_size()
        self._hof_size = self.engine.hof_size()
        self._lab_shadow_age = 0
        self._lab_sprt_llr = 0.0
        self._lab_hard_bank_size = 0
        self._drifted_warning = False
        self._training_history = [{
            "gen": 0, "games": 0,
            "valLoss": g0_vl, "polLoss": g0_pl, "loss": self._latest_loss,
            "winRate": 50.0, "anchorGen": 0, "anchorDelta": 0,
            "hofWinRate": 50.0, "elo": g0_elo, "bookEntries": self._book_entries, "promoted": True,
        }]
        self.model_store.save_latest(self._build_model_payload(), snapshot_if_promoted=False)
        self._refresh_sensitivities()
        self.labChanged.emit()
        self.arenaChanged.emit()
        self.toast.emit(f"已重置回 73M KataGomo 蒸馏初代基线 (Gen-0 · Elo {g0_elo} · {self._book_entries} 条开局书)", "good")

    @Slot(str)
    def loadCheckpointByPath(self, path_str: str) -> None:
        p = Path(path_str)
        if not p.is_file():
            self.toast.emit("检查点文件不存在", "error")
            return
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            ok, msg = ModelStore.validate_model_json(data)
            if not ok:
                self.toast.emit(msg, "error")
                return
            self.stopTraining()
            self.engine.learner_reset()
            self._drifted_warning = False
            self._apply_model_dict(data, rebuild_hof=True)
            self.model_store.save_latest(self._build_model_payload(), snapshot_if_promoted=False)
            self.labChanged.emit()
            self.arenaChanged.emit()
            self.toast.emit(f"已加载 AlphaRenju 4.0 Gen-{self._generation} (滚动 Elo {self._latest_elo})", "good")
        except Exception as exc:
            self.toast.emit(f"加载模型失败：{exc}", "error")

    @Slot()
    def exportModelDialog(self) -> None:
        default_name = str(self.data_root / "models" / f"alpharenju_v4_gen{self._generation}_elo{self._latest_elo}.json")
        out_path, _ = QFileDialog.getSaveFileName(None, "导出 AlphaRenju 4.0 模型 JSON", default_name, "JSON 模型 (*.json)")
        if not out_path:
            return
        Path(out_path).write_text(json.dumps(self._build_model_payload(), ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        self.toast.emit(f"模型已导出至 {Path(out_path).name}", "good")

    @Slot()
    def importModelDialog(self) -> None:
        in_path, _ = QFileDialog.getOpenFileName(None, "导入进化模型 JSON", str(self.data_root / "models"), "JSON 模型 (*.json)")
        if in_path:
            self.loadCheckpointByPath(in_path)

    # ------------------------------------------------------------------
    # Library, SGF Import/Export, PNG Poster, Post-Game Analysis & Drag-Drop
    # ------------------------------------------------------------------
    @Slot(result=int)
    def saveCurrentGameToLibrary(self) -> int:
        if not self._moves:
            self.toast.emit("当前棋盘尚无落子，请先下棋后再保存至棋谱库", "warn")
            return 0
        b_name, w_name = self._player_names()
        win_reason = self._win_reason if self._game_over and self._win_reason else f"手动保存 · 进行中（第 {len(self._moves)} 手）"
        rec_payload = {
            "mode": self._game_mode,
            "rulePreset": self._rule_preset,
            "openingCode": self._current_opening["code"] if self._current_opening else "",
            "openingName": self._current_opening["name"] if self._current_opening else "",
            "blackName": b_name,
            "whiteName": w_name,
            "winner": self._winner if self._game_over else 0,
            "winReason": win_reason,
            "moves": self._moves,
            "analysis": self._current_analysis,
        }
        if self._active_record_id is not None and self.library.update_record(self._active_record_id, rec_payload):
            rec_id = self._active_record_id
            msg = f"已更新棋谱库存档 #{rec_id}（共 {len(self._moves)} 手）"
        else:
            rec_id = self.library.save_record(rec_payload)
            self._active_record_id = rec_id
            self._last_saved_record_id = rec_id
            msg = f"已手动保存当前对局至棋谱库（#{rec_id} · 共 {len(self._moves)} 手）"
        self.refreshLibrary()
        self.toast.emit(msg, "good")
        return int(rec_id)

    @Slot(int)
    def exportRecordSgfDialog(self, record_id: int) -> None:
        rec = self.library.get_record(record_id)
        if not rec or not rec.get("moves"):
            self.toast.emit("该条棋谱记录为空或不存在", "warn")
            return
        default_name = str(self.data_root / f"tianyuan_rec{record_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.sgf")
        out_path, _ = QFileDialog.getSaveFileName(None, "导出标准 SGF 棋谱", default_name, "SGF 棋谱 (*.sgf)")
        if not out_path:
            return
        op_name = f"{rec['openingCode']} {rec['openingName']}" if rec.get("openingCode") else ""
        sgf = export_sgf(rec["moves"], rec["blackName"], rec["whiteName"], op_name, rec["winner"], rec["rulePreset"])
        Path(out_path).write_text(sgf, encoding="utf-8")
        self.toast.emit(f"已导出棋谱 #{record_id} 至 {Path(out_path).name}", "good")

    @Slot(int)
    def exportRecordPosterDialog(self, record_id: int) -> None:
        rec = self.library.get_record(record_id)
        if not rec or not rec.get("moves"):
            self.toast.emit("该条棋谱记录为空或不存在", "warn")
            return
        default_name = str(self.data_root / f"tianyuan_poster_rec{record_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
        out_path, _ = QFileDialog.getSaveFileName(None, "导出高清棋谱海报 PNG", default_name, "PNG 图片 (*.png)")
        if not out_path:
            return
        op_label = f"{rec['openingCode']} {rec['openingName']}局" if rec.get("openingCode") else "自由开局"
        export_board_poster_png(
            Path(out_path),
            rec["moves"],
            rec["blackName"],
            rec["whiteName"],
            op_label,
            rec.get("winReason") or f"共 {len(rec['moves'])} 手",
            board_theme=self._options["boardTheme"],
            show_nums=self._options["showMoveNums"],
        )
        self.toast.emit(f"高清棋谱海报已保存：{Path(out_path).name}", "good")

    @Slot()
    def refreshLibrary(self) -> None:
        self._records_cache = self.library.list_records(self._record_query, self._record_starred_only, self._record_category)
        self.libraryChanged.emit()

    @Slot(str, bool)
    def filterLibrary(self, query: str, starred_only: bool) -> None:
        self._record_query = query
        self._record_starred_only = bool(starred_only)
        self.refreshLibrary()

    @Slot(str, bool, str)
    def filterLibraryCat(self, query: str, starred_only: bool, category: str) -> None:
        self._record_query = query
        self._record_starred_only = bool(starred_only)
        self._record_category = category if category in ("all", "pro", "mine") else "all"
        self.refreshLibrary()

    @Slot(int)
    def toggleRecordStar(self, record_id: int) -> None:
        self.library.toggle_star(record_id)
        self.refreshLibrary()

    @Slot(int)
    def deleteRecord(self, record_id: int) -> None:
        self.library.delete_record(record_id)
        self.refreshLibrary()
        self.toast.emit("已删除该局棋谱", "info")

    @Slot(int)
    def loadRecordToArena(self, record_id: int) -> None:
        rec = self.library.get_record(record_id)
        if not rec:
            return
        self._load_moves_into_arena(
            rec["moves"],
            rule_preset=rec.get("rulePreset", "rif_standard"),
            analysis=rec.get("analysis", []),
            record_id=rec["id"],
            win_reason=rec.get("winReason", ""),
            winner=rec.get("winner", 0),
        )
        self.toast.emit(f"已载入棋谱 #{rec['id']}（共 {len(rec['moves'])} 手）", "good")

    def _load_moves_into_arena(
        self,
        moves: list[dict[str, Any]],
        rule_preset: str = "rif_standard",
        analysis: list[dict[str, Any]] | None = None,
        record_id: int | None = None,
        win_reason: str = "",
        winner: int = 0,
    ) -> None:
        self._cancel_ai_work()
        self._cricket_running = False
        self._cricket_timer.stop()
        self._rule_preset = rule_preset
        self._game_mode = "pvp"
        self._grid = [EMPTY] * CELLS
        self._moves = []
        self._phase_history = []
        self._search_vals = []
        for m in moves:
            r, c, col = int(m["r"]), int(m["c"]), int(m["color"])
            self._grid[r * N + c] = col
            self._moves.append({"r": r, "c": c, "color": col, "evalBlack": float(m.get("evalBlack", 0.52))})
            self._phase_history.append("normal")
            self._search_vals.append(0.0)
        self._view_step = len(self._moves)
        self._turn = BLACK if len(self._moves) % 2 == 0 else WHITE
        self._protocol_phase = "normal"
        self._branch_active = False
        self._branch_moves = []
        self._current_analysis = list(analysis or [])
        self._active_record_id = record_id
        self._win_line = []
        self._game_over = bool(win_reason)
        self._winner = winner
        self._win_reason = win_reason
        if self._moves:
            last = self._moves[-1]
            wc = self.engine.check_win(self._grid, last["r"], last["c"], last["color"], self.is_renju_forbidden_active(), False)
            if wc:
                self._win_line = [{"r": wr, "c": wc_} for wr, wc_ in wc]
                self._game_over = True
                self._winner = last["color"]
        op_idx = self.engine.identify_opening(self._moves) if len(self._moves) >= 3 else -1
        self._current_opening = RIF_OPENINGS[op_idx] if op_idx >= 0 else None
        self._refresh_forbidden_map()
        self.boardChanged.emit()
        self.arenaChanged.emit()
        self.analysisChanged.emit()

    @Slot()
    def analyzeCurrentGame(self) -> None:
        if self._analyzing:
            self.engine.request_stop()
            return
        if len(self._moves) < 4:
            self.toast.emit("当前棋局不足 4 手，无法进行复盘雷达分析", "warn")
            return
        self._analyzing = True
        self._analysis_req_id += 1
        req_id = self._analysis_req_id
        moves_copy = [dict(m) for m in self._moves]
        renju = self.is_renju_forbidden_active()
        self.engine.clear_stop()
        self.analysisChanged.emit()
        self.toast.emit(f"正在后台逐手分析全盘 {len(moves_copy)} 手...", "info")

        def worker() -> None:
            res = self.engine.analyze_game(moves_copy, renju, depth=3, time_per_move_ms=65)
            self._analysisDone.emit(req_id, res)

        threading.Thread(target=worker, name="renju-analyze", daemon=True).start()

    @Slot(int, object)
    def _handle_analysis_done(self, req_id: int, items: list[dict[str, Any]]) -> None:
        if req_id != self._analysis_req_id:
            return
        self._analyzing = False
        self._current_analysis = items
        for it in items:
            idx = it["step"] - 1
            if 0 <= idx < len(self._moves):
                self._moves[idx]["evalBlack"] = it["blackWinProb"]
        if self._active_record_id is not None:
            self.library.update_analysis(self._active_record_id, items)
            self.refreshLibrary()
        self.analysisChanged.emit()
        self.boardChanged.emit()
        self.arenaChanged.emit()
        self.toast.emit(f"全盘复盘完成（已标注 {len(items)} 手胜率曲线与失误雷达）", "good")

    @Slot()
    def exportSgfDialog(self) -> None:
        if not self._moves:
            self.toast.emit("当前无棋谱可导出", "warn")
            return
        default_name = str(self.data_root / f"tianyuan_{datetime.now().strftime('%Y%m%d_%H%M%S')}.sgf")
        out_path, _ = QFileDialog.getSaveFileName(None, "导出标准 SGF 棋谱", default_name, "SGF 棋谱 (*.sgf)")
        if not out_path:
            return
        b_name, w_name = self._player_names()
        op_name = f"{self._current_opening['code']} {self._current_opening['name']}" if self._current_opening else ""
        sgf = export_sgf(self._moves, b_name, w_name, op_name, self._winner, self._rule_preset)
        Path(out_path).write_text(sgf, encoding="utf-8")
        self.toast.emit(f"SGF 棋谱已导出至 {Path(out_path).name}", "good")

    @Slot()
    def importSgfDialog(self) -> None:
        in_path, _ = QFileDialog.getOpenFileName(None, "导入 SGF 或坐标棋谱", str(self.data_root), "棋谱文件 (*.sgf *.txt *.ren)")
        if in_path:
            self.importFilePath(in_path)

    @Slot()
    def exportPosterDialog(self) -> None:
        if not self._moves:
            self.toast.emit("当前棋盘为空，无需导出海报", "warn")
            return
        default_name = str(self.data_root / f"tianyuan_poster_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
        out_path, _ = QFileDialog.getSaveFileName(None, "导出高清棋谱海报 PNG", default_name, "PNG 图片 (*.png)")
        if not out_path:
            return
        b_name, w_name = self._player_names()
        op_label = f"{self._current_opening['code']} {self._current_opening['name']}局" if self._current_opening else "自由开局"
        export_board_poster_png(
            Path(out_path),
            self._moves[: self._view_step] if self._view_step < len(self._moves) else self._moves,
            b_name, w_name, op_label, self._win_reason or f"共 {len(self._moves)} 手",
            board_theme=self._options["boardTheme"],
            show_nums=self._options["showMoveNums"],
        )
        self.toast.emit(f"高清棋谱海报已保存：{Path(out_path).name}", "good")

    @Slot(str)
    def importFilePath(self, raw_path: str) -> None:
        # Handle file:/// URLs dropped from Windows Explorer
        p_str = raw_path
        if p_str.startswith("file:///"):
            p_str = p_str[8:]
        p = Path(p_str)
        if not p.is_file():
            self.toast.emit("文件不存在或无法读取", "error")
            return
        ext = p.suffix.lower()
        if ext == ".json":
            self.loadCheckpointByPath(str(p))
            return
        if ext in (".sgf", ".txt", ".ren"):
            try:
                text = p.read_text(encoding="utf-8", errors="ignore")
                moves = parse_sgf_or_coords(text)
                if not moves:
                    self.toast.emit("未在该文件中解析出有效落子坐标", "warn")
                    return
                self._load_moves_into_arena(moves, rule_preset="rif_standard")
                # Also persist imported SGF/REN straight into SQLite Library so Page 2 shows it immediately!
                op_code = self._current_opening["code"] if self._current_opening else ""
                op_name = self._current_opening["name"] if self._current_opening else ""
                rec_id = self.library.save_record({
                    "mode": "pvp",
                    "rulePreset": "rif_standard",
                    "openingCode": op_code,
                    "openingName": op_name,
                    "blackName": f"导入黑方 ({p.stem})",
                    "whiteName": "导入白方",
                    "winner": self._winner if self._game_over else 0,
                    "winReason": self._win_reason or f"外部导入棋谱 · {p.name}",
                    "moves": self._moves,
                })
                self._active_record_id = rec_id
                self.refreshLibrary()
                self.toast.emit(f"已导入并归档棋谱 {p.name}（#{rec_id} · 共 {len(moves)} 手）", "good")
            except Exception as exc:
                self.toast.emit(f"导入棋谱失败：{exc}", "error")
            return
        self.toast.emit("暂支持拖入 .sgf / .ren / .txt 棋谱或 .json 模型文件", "warn")

    @Slot(str)
    def loadForbiddenDemo(self, demo_key: str) -> None:
        demos: dict[str, tuple[list[tuple[int, int, int]], str]] = {
            "double3": (
                [(7, 6, BLACK), (2, 2, WHITE), (7, 8, BLACK), (2, 3, WHITE), (6, 7, BLACK), (2, 4, WHITE), (8, 7, BLACK), (12, 12, WHITE)],
                "【三三禁手】中心 H8 标红 ✕，悬停可实时高亮两条真活三棋筋",
            ),
            "double4": (
                [(7, 4, BLACK), (3, 3, WHITE), (7, 6, BLACK), (3, 4, WHITE), (7, 8, BLACK), (3, 5, WHITE), (7, 10, BLACK), (12, 12, WHITE)],
                "【单线四四禁手】H8 落子同时形成左右两个独立冲四，悬停查看双冲四区段",
            ),
            "overline_five": (
                [
                    (7, 5, BLACK), (2, 2, WHITE), (7, 6, BLACK), (2, 3, WHITE), (7, 7, BLACK), (2, 4, WHITE),
                    (7, 9, BLACK), (2, 11, WHITE), (7, 10, BLACK), (13, 2, WHITE),
                    (10, 5, BLACK), (13, 3, WHITE), (10, 6, BLACK), (13, 4, WHITE), (10, 7, BLACK), (13, 11, WHITE),
                    (10, 8, BLACK), (13, 12, WHITE), (9, 9, BLACK), (1, 1, WHITE), (11, 9, BLACK), (1, 2, WHITE),
                ],
                "【长连禁手 vs 五连优先】I8 为 6 子长连禁点，J5 虽兼有三三但精确 5 连合法获胜",
            ),
            "false3": (
                [
                    (7, 6, BLACK), (7, 4, WHITE), (7, 8, BLACK), (2, 2, WHITE),
                    (6, 7, BLACK), (2, 3, WHITE), (8, 7, BLACK), (2, 4, WHITE),
                    (5, 9, BLACK), (12, 2, WHITE), (6, 9, BLACK), (12, 3, WHITE), (8, 9, BLACK), (12, 4, WHITE),
                ],
                "【RIF 9.3 以禁解禁】H8 看似双活三，但横向成活四必经点 J8 本身是四四禁点，故 H8 合法",
            ),
        }
        if demo_key not in demos:
            return
        stones, msg = demos[demo_key]
        moves = [{"r": r, "c": c, "color": col, "evalBlack": 0.5} for r, c, col in stones]
        self._options["showForbidden"] = True
        self.optionsChanged.emit()
        self._load_moves_into_arena(moves, rule_preset="rif_standard")
        self._turn = BLACK
        self.boardChanged.emit()
        self.arenaChanged.emit()
        self.toast.emit(msg, "info")

    @Slot()
    def shutdown(self) -> None:
        self._cancel_ai_work()
        self.stopTraining()
        self._clock_timer.stop()
        self._cricket_timer.stop()
        self._gpu_telem_timer.stop()
        self.audio.shutdown()
        self._settings.sync()
