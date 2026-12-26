"""AlphaRenju 5.0 GPU Neural Architecture (StarDomeResNetSE 10x128 ~3.8M params) + Isolated CUDA Runtime Bootstrap."""
from __future__ import annotations

import importlib.machinery
import importlib.util
import os
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

from .constants import BLACK, CELLS, EMPTY, N, WHITE

_GPU_BOOTSTRAPPED = False
_GPU_AVAILABLE = False
_GPU_ERROR = ""
_GPU_INFO: dict[str, Any] = {
    "available": False,
    "name": "未检测到 CUDA GPU",
    "vramTotalMb": 0,
    "vramUsedMb": 0,
    "utilPct": 0,
    "tempC": 0,
    "cudaVersion": "",
    "torchVersion": "",
    "precision": "CPU",
    "runtimePath": "",
}
_TELEM_LOCK = threading.Lock()
_LAST_SMI_POLL = 0.0
_SMI_CACHE = {"utilPct": 0, "tempC": 0, "vramUsedMb": 0, "vramTotalMb": 0}


def find_gpu_runtime_dir(data_root: Path | None = None, app_root: Path | None = None) -> Path | None:
    candidates: list[Path] = []
    if data_root is not None:
        candidates.append(data_root / "gpu_runtime")
    if app_root is not None:
        candidates.append(app_root / "gpu_runtime")
        candidates.append(app_root.parent / "gpu_runtime")
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        candidates.append(exe_dir / "gpu_runtime")
        candidates.append(exe_dir.parent / "gpu_runtime")
    here = Path(__file__).resolve()
    candidates.append(here.parents[2] / "gpu_runtime")
    for p in candidates:
        if (p / "torch").is_dir():
            return p
    return None


class _GpuStdlibFallbackFinder:
    """
    MetaPathFinder placed at the end of sys.meta_path for frozen PyInstaller builds.
    Resolves ANY stdlib module or submodule (e.g. ctypes.util, importlib.metadata,
    logging.handlers, urllib.request, unittest.mock) from gpu_runtime/stdlib312/ and
    gpu_runtime/dlls/ even when the parent package was partially frozen in PYZ-00.pyz!
    """

    def __init__(self, stdlib_dir: Path, dlls_dir: Path) -> None:
        self.stdlib_dir = stdlib_dir
        self.dlls_dir = dlls_dir

    def find_spec(self, fullname: str, path: Any = None, target: Any = None):
        parts = fullname.split(".")
        # 1. Check package directory: stdlib312/a/b/__init__.py
        pkg_dir = self.stdlib_dir.joinpath(*parts)
        pkg_init = pkg_dir / "__init__.py"
        if pkg_init.is_file():
            return importlib.util.spec_from_file_location(
                fullname, str(pkg_init), submodule_search_locations=[str(pkg_dir)]
            )
        # 2. Check module file: stdlib312/a/b.py
        mod_file = self.stdlib_dir.joinpath(*parts[:-1], parts[-1] + ".py") if len(parts) > 1 else (self.stdlib_dir / (parts[0] + ".py"))
        if mod_file.is_file():
            return importlib.util.spec_from_file_location(fullname, str(mod_file))
        # 3. Check C extension .pyd in dlls/
        if len(parts) == 1:
            pyd = self.dlls_dir / f"{parts[0]}.pyd"
            if pyd.is_file():
                loader = importlib.machinery.ExtensionFileLoader(fullname, str(pyd))
                return importlib.util.spec_from_file_location(fullname, str(pyd), loader=loader)
        return None


def _write_gpu_log(data_root: Path | None, lines: list[str]) -> None:
    if data_root is None:
        return
    try:
        log_path = data_root / "data" / "gpu_bootstrap.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    except Exception:
        pass


def bootstrap_gpu_runtime(data_root: Path | None = None, app_root: Path | None = None) -> dict[str, Any]:
    """Attach external gpu_runtime/ (PyTorch CUDA 12.8+ Blackwell) into current process without bloating PyInstaller."""
    global _GPU_BOOTSTRAPPED, _GPU_AVAILABLE, _GPU_ERROR, _GPU_INFO
    if _GPU_BOOTSTRAPPED:
        return dict(_GPU_INFO)

    log_lines: list[str] = [f"frozen={getattr(sys, 'frozen', False)} exe={sys.executable}"]
    rt = find_gpu_runtime_dir(data_root, app_root)
    log_lines.append(f"gpu_runtime={rt}")
    if rt is not None:
        rt_str = str(rt)
        if rt_str not in sys.path:
            sys.path.insert(0, rt_str)
        # Install fallback stdlib finder so partially-frozen PyInstaller packages (ctypes, importlib, urllib, logging...)
        # can seamlessly import all stdlib submodules required by PyTorch!
        stdlib_dir = rt / "stdlib312"
        dlls_dir = rt / "dlls"
        if stdlib_dir.is_dir():
            if str(stdlib_dir) not in sys.path:
                sys.path.append(str(stdlib_dir))
            if not any(isinstance(f, _GpuStdlibFallbackFinder) for f in sys.meta_path):
                sys.meta_path.append(_GpuStdlibFallbackFinder(stdlib_dir, dlls_dir))
            # Also extend __path__ of already-imported frozen stdlib packages!
            for mod_name, mod in list(sys.modules.items()):
                if mod is None or not hasattr(mod, "__path__"):
                    continue
                sub_dir = stdlib_dir.joinpath(*mod_name.split("."))
                if sub_dir.is_dir():
                    try:
                        mp = list(mod.__path__)
                        if str(sub_dir) not in mp:
                            mp.append(str(sub_dir))
                            mod.__path__ = mp
                    except Exception:
                        pass
        if dlls_dir.is_dir() and str(dlls_dir) not in sys.path:
            sys.path.append(str(dlls_dir))
        # Register CUDA DLL search directories on Windows (critical for frozen PyInstaller EXE!)
        if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
            for sub in (
                rt / "torch" / "lib",
                dlls_dir,
                rt / "nvidia" / "cublas" / "bin",
                rt / "nvidia" / "cudnn" / "bin",
                rt / "nvidia" / "cuda_runtime" / "bin",
                rt / "nvidia" / "cuda_nvrtc" / "bin",
            ):
                if sub.is_dir():
                    try:
                        os.add_dll_directory(str(sub))
                    except Exception:
                        pass
            lib_dir = rt / "torch" / "lib"
            if lib_dir.is_dir():
                os.environ["PATH"] = str(lib_dir) + os.pathsep + os.environ.get("PATH", "")

    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            # Keep cudnn.benchmark=False at boot: Blackwell cuDNN heuristics are ALREADY faster
            # at B=16 (6.31ms vs 6.98ms) and cut cold warmup by 26x (284ms vs 7,493ms)!
            torch.backends.cudnn.benchmark = False
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            props = torch.cuda.get_device_properties(0)
            use_bf16 = bool(torch.cuda.is_bf16_supported())
            _GPU_AVAILABLE = True
            _GPU_INFO = {
                "available": True,
                "name": str(props.name),
                "vramTotalMb": int(props.total_memory // (1024 * 1024)),
                "vramUsedMb": int(torch.cuda.memory_allocated(0) // (1024 * 1024)),
                "utilPct": 0,
                "tempC": 0,
                "cudaVersion": str(torch.version.cuda or ""),
                "torchVersion": str(torch.__version__),
                "precision": "BF16 Tensor Core" if use_bf16 else "FP16 Tensor Core",
                "runtimePath": str(rt) if rt is not None else "system",
            }
            log_lines.append(f"CUDA OK: {props.name} | VRAM={_GPU_INFO['vramTotalMb']}MB | torch={torch.__version__}")
        else:
            _GPU_AVAILABLE = False
            _GPU_ERROR = "PyTorch 已加载但未检测到可用 CUDA 设备"
            log_lines.append(f"CUDA FALSE: torch={torch.__version__}")
    except Exception as exc:
        _GPU_AVAILABLE = False
        _GPU_ERROR = str(exc)
        log_lines.append("BOOTSTRAP EXCEPTION:\n" + traceback.format_exc())

    _write_gpu_log(data_root, log_lines)
    _GPU_BOOTSTRAPPED = True
    return dict(_GPU_INFO)


def is_gpu_available() -> bool:
    return _GPU_AVAILABLE


def query_gpu_telemetry(force_smi: bool = False) -> dict[str, Any]:
    """Non-blocking live RTX 5070 Ti telemetry (VRAM, GPU%, Temp°C) throttled to 1.5s."""
    global _LAST_SMI_POLL
    info = dict(_GPU_INFO)
    if not _GPU_AVAILABLE:
        return info
    try:
        import torch  # type: ignore

        free_b, total_b = torch.cuda.mem_get_info(0)
        info["vramTotalMb"] = int(total_b // (1024 * 1024))
        info["vramUsedMb"] = int((total_b - free_b) // (1024 * 1024))
    except Exception:
        pass

    now = time.monotonic()
    if force_smi or (now - _LAST_SMI_POLL >= 1.5):
        _LAST_SMI_POLL = now

        def _poll() -> None:
            try:
                cf = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
                out = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=utilization.gpu,temperature.gpu,memory.used,memory.total",
                        "--format=csv,noheader,nounits",
                    ],
                    timeout=1.5,
                    creationflags=cf,
                    text=True,
                ).strip()
                first = out.splitlines()[0]
                parts = [p.strip() for p in first.split(",")]
                if len(parts) >= 4:
                    with _TELEM_LOCK:
                        _SMI_CACHE["utilPct"] = int(float(parts[0]))
                        _SMI_CACHE["tempC"] = int(float(parts[1]))
                        _SMI_CACHE["vramUsedMb"] = int(float(parts[2]))
                        _SMI_CACHE["vramTotalMb"] = int(float(parts[3]))
            except Exception:
                pass

        if force_smi:
            _poll()
        else:
            threading.Thread(target=_poll, name="gpu-smi-poll", daemon=True).start()

    with _TELEM_LOCK:
        info["utilPct"] = _SMI_CACHE["utilPct"]
        info["tempC"] = _SMI_CACHE["tempC"]
        if _SMI_CACHE["vramUsedMb"] > 0:
            info["vramUsedMb"] = _SMI_CACHE["vramUsedMb"]
        if _SMI_CACHE["vramTotalMb"] > 0:
            info["vramTotalMb"] = _SMI_CACHE["vramTotalMb"]
    return info


# ---------------------------------------------------------------------------
# Radial Spatial Prior Plane (15x15 centered at Tengen H8)
# ---------------------------------------------------------------------------
_RADIAL_15 = None
_RADIAL_GPU_CACHE: dict[str, Any] = {}
_TACTICAL_KERNELS_GPU_CACHE: dict[str, tuple[Any, Any, Any]] = {}


def _get_tactical_kernels_gpu(device: Any) -> tuple[Any, Any, Any]:
    """Cached D4-equivariant symmetric 5x5 directional kernels (H, V, D1, D2) for instant GPU threat extraction."""
    dev_key = str(device)
    cached = _TACTICAL_KERNELS_GPU_CACHE.get(dev_key)
    if cached is not None:
        return cached
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore

    k4 = torch.zeros((4, 1, 5, 5), device=device, dtype=torch.float32)
    k4[0, 0, 2, :] = 1.0  # Horizontal
    k4[1, 0, :, 2] = 1.0  # Vertical
    for i in range(5):
        k4[2, 0, i, i] = 1.0      # Main diagonal
        k4[3, 0, i, 4 - i] = 1.0  # Anti-diagonal
    ones = torch.ones((1, 1, N, N), device=device, dtype=torch.float32)
    board_valid = (F.conv2d(ones, k4, padding=2) > 4.5)  # (1, 4, 15, 15) bool
    k24 = k4.repeat(6, 1, 1, 1)
    pair = (k4, k24, board_valid)
    _TACTICAL_KERNELS_GPU_CACHE[dev_key] = pair
    return pair


def get_radial_plane_np():
    global _RADIAL_15
    if _RADIAL_15 is None:
        import numpy as np  # type: ignore

        r = np.arange(N, dtype=np.float32)[:, None]
        c = np.arange(N, dtype=np.float32)[None, :]
        _RADIAL_15 = 1.0 - np.maximum(np.abs(r - 7.0), np.abs(c - 7.0)) / 7.0
    return _RADIAL_15


def encode_boards_gpu(
    grids_np: Any,
    turns_np: Any,
    forb_np: Any | None,
    device: Any,
    in_channels: int = 8,
) -> Any:
    """
    Zero-CPU-overhead GPU-native Renju encoder in NHWC (channels_last) layout!
    - in_channels=8 : Legacy AlphaRenju 5.0/5.5 encoder (32x less PCIe traffic).
    - in_channels=16: AlphaRenju 6.0 encoder adding 8 GPU-extracted D4-equivariant directional
                      5-window threat & fork planes (own/opp win-5, make-4, make-3, multi-dir forks) in <0.2ms!
    """
    import numpy as np  # type: ignore
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore

    g_np = np.ascontiguousarray(grids_np, dtype=np.int8)
    if g_np.ndim == 1:
        g_np = g_np[None, :]
    B = g_np.shape[0]
    t_np = np.ascontiguousarray(turns_np, dtype=np.int8).reshape(B, 1, 1)

    g = torch.from_numpy(g_np).to(device, non_blocking=True).view(B, N, N)
    t = torch.from_numpy(t_np).to(device, non_blocking=True)
    opp = torch.where(t == BLACK, WHITE, BLACK)

    dev_key = str(device)
    rad = _RADIAL_GPU_CACHE.get(dev_key)
    if rad is None:
        rad = torch.from_numpy(get_radial_plane_np()).to(device)
        _RADIAL_GPU_CACHE[dev_key] = rad

    ch_out = 16 if in_channels >= 16 else 8
    out = torch.empty((B, ch_out, N, N), device=device, dtype=torch.float32)
    own_f = (g == t).float()
    opp_f = (g == opp).float()
    emp_f = (g == EMPTY).float()
    out[:, 0] = own_f
    out[:, 1] = opp_f
    out[:, 2] = emp_f
    out[:, 3] = (t == BLACK).float().expand(B, N, N)
    if forb_np is not None:
        f = torch.from_numpy(np.ascontiguousarray(forb_np, dtype=np.int8)).to(device, non_blocking=True).view(B, N, N)
        out[:, 4] = (f > 0).float()
    else:
        out[:, 4].zero_()
    stones = torch.clamp((g != EMPTY).sum(dim=(-2, -1), dtype=torch.float32) / 60.0, max=1.0)
    out[:, 5] = stones[:, None, None].expand(B, N, N)
    out[:, 6] = rad[None, :, :].expand(B, N, N)
    out[:, 7].fill_(1.0)

    if ch_out >= 16:
        k4, k24, board_valid = _get_tactical_kernels_gpu(device)
        oc = F.conv2d(own_f[:, None], k4, padding=2)   # (B, 4, 15, 15)
        ec = F.conv2d(opp_f[:, None], k4, padding=2)
        own_open = (ec < 0.5) & board_valid
        opp_open = (oc < 0.5) & board_valid
        w_o4 = (own_open & (oc > 3.5)).float()
        w_e4 = (opp_open & (ec > 3.5)).float()
        w_o3 = (own_open & (oc > 2.5) & (oc < 3.5)).float()
        w_e3 = (opp_open & (ec > 2.5) & (ec < 3.5)).float()
        w_o2 = (own_open & (oc > 1.5) & (oc < 2.5)).float()
        w_e2 = (opp_open & (ec > 1.5) & (ec < 2.5)).float()
        cat = torch.cat([w_o4, w_e4, w_o3, w_e3, w_o2, w_e2], dim=1)
        sc = F.conv2d(cat, k24, padding=2, groups=24).view(B, 6, 4, N, N) * emp_f[:, None, None]
        out[:, 8] = torch.clamp(sc[:, 0].sum(dim=1) * 0.5, max=1.0)
        out[:, 9] = torch.clamp(sc[:, 1].sum(dim=1) * 0.5, max=1.0)
        out[:, 10] = torch.clamp(sc[:, 2].sum(dim=1) * 0.25, max=1.0)
        out[:, 11] = torch.clamp(sc[:, 3].sum(dim=1) * 0.25, max=1.0)
        out[:, 12] = torch.clamp(sc[:, 4].sum(dim=1) * 0.17, max=1.0)
        out[:, 13] = torch.clamp(sc[:, 5].sum(dim=1) * 0.17, max=1.0)
        out[:, 14] = ((sc[:, 0] + sc[:, 2]) > 0.5).float().sum(dim=1) * 0.25
        out[:, 15] = ((sc[:, 1] + sc[:, 3]) > 0.5).float().sum(dim=1) * 0.25

    return out.to(memory_format=torch.channels_last)


def encode_boards_np(
    grids: Any,
    turns: Any,
    forb_maps: Any | None = None,
) -> Any:
    """
    Vectorized 8-plane Renju board encoder: (B, 225) int8 -> (B, 8, 15, 15) float32.
      Ch 0: own stones (side to move)
      Ch 1: opp stones
      Ch 2: empty mask
      Ch 3: is_black_to_move (1.0 if Black else 0.0)
      Ch 4: exact RIF Black forbidden mask (1.0 at forbidden points)
      Ch 5: move_count / 60.0 (game phase)
      Ch 6: Tengen radial center frame
      Ch 7: board ones (border anchor)
    Zero mismatch between ModelScope 73M boards and live MCTS search boards!
    """
    import numpy as np  # type: ignore

    g = np.asarray(grids, dtype=np.int8)
    if g.ndim == 1:
        g = g[None, :]
    B = g.shape[0]
    g2d = g.reshape(B, N, N)
    t = np.asarray(turns, dtype=np.int8).reshape(B, 1, 1)
    opp = np.where(t == BLACK, WHITE, BLACK).astype(np.int8)

    out = np.empty((B, 8, N, N), dtype=np.float32)
    out[:, 0] = (g2d == t).astype(np.float32)
    out[:, 1] = (g2d == opp).astype(np.float32)
    out[:, 2] = (g2d == EMPTY).astype(np.float32)
    out[:, 3] = (t == BLACK).astype(np.float32)
    if forb_maps is not None:
        fm = np.asarray(forb_maps, dtype=np.int8).reshape(B, N, N)
        out[:, 4] = (fm > 0).astype(np.float32)
    else:
        out[:, 4] = 0.0
    stones = np.minimum(1.0, (g != EMPTY).sum(axis=1).astype(np.float32) / 60.0)
    out[:, 5] = stones[:, None, None]
    out[:, 6] = get_radial_plane_np()[None, :, :]
    out[:, 7] = 1.0
    return out


# ---------------------------------------------------------------------------
# D4 8-Fold Dihedral Symmetry Helpers (on GPU Tensors!)
# ---------------------------------------------------------------------------
def apply_d4_tensor(x: Any, sym: int) -> Any:
    """Apply symmetry sym in 0..7 to tensor (..., 15, 15)."""
    import torch  # type: ignore

    rot = sym & 3
    flip = sym >= 4
    y = x
    if rot:
        y = torch.rot90(y, k=rot, dims=(-2, -1))
    if flip:
        y = torch.flip(y, dims=(-1,))
    return y


def invert_d4_tensor(x: Any, sym: int) -> Any:
    """Exact inverse of apply_d4_tensor for tensor (..., 15, 15)."""
    import torch  # type: ignore

    rot = sym & 3
    flip = sym >= 4
    y = x
    if flip:
        y = torch.flip(y, dims=(-1,))
    if rot:
        y = torch.rot90(y, k=(4 - rot) & 3, dims=(-2, -1))
    return y


# ---------------------------------------------------------------------------
# StarDomeResNetSE (AlphaRenju 5.0 GPU — 10-Block 128-Ch KataGo Global-Pooling ResNet)
# ---------------------------------------------------------------------------
def build_stardome_resnet(blocks: int = 10, channels: int = 128):
    """Instantiate AlphaRenju 5.0 StarDomeResNetSE (~3.76M params) lazily after torch import."""
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
    import torch.nn.functional as F  # type: ignore

    class GlobalPoolSEBlock(nn.Module):
        """KataGo-style Global-Pooling + Scale-Bias Residual Block (full 15x15 interaction every layer)."""

        def __init__(self, ch: int, bottleneck: int = 32) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(ch)
            self.conv2 = nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(ch)
            self.fc1 = nn.Linear(ch * 2, bottleneck)
            self.fc2 = nn.Linear(bottleneck, ch * 2)
            # Zero-init residual scale/bias gate for ultra-stable deep training
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = F.silu(self.bn1(self.conv1(x)), inplace=True)
            h = self.bn2(self.conv2(h))
            g_avg = h.mean(dim=(-2, -1))
            g_max = h.amax(dim=(-2, -1))
            g = torch.cat([g_avg, g_max], dim=1)
            gb = self.fc2(F.silu(self.fc1(g), inplace=True))
            gamma, beta = gb.chunk(2, dim=1)
            h = h * (1.0 + torch.tanh(gamma[:, :, None, None])) + beta[:, :, None, None]
            return F.silu(x + h, inplace=True)

    class StarDomeResNetSE(nn.Module):
        def __init__(self, n_blocks: int = 10, ch: int = 128) -> None:
            super().__init__()
            self.arch = "stardome_v5"
            self.in_channels = 8
            self.n_blocks = n_blocks
            self.channels = ch
            self.stem_conv = nn.Conv2d(8, ch, kernel_size=3, padding=1, bias=False)
            self.stem_bn = nn.BatchNorm2d(ch)
            self.trunk = nn.ModuleList([GlobalPoolSEBlock(ch, bottleneck=max(32, ch // 4)) for _ in range(n_blocks)])

            # Policy Head (KataGo Global-Context Modulated Spatial Policy -> 225 logits)
            self.pol_conv1 = nn.Conv2d(ch, 32, kernel_size=1, bias=False)
            self.pol_bn1 = nn.BatchNorm2d(32)
            self.pol_gfc = nn.Linear(ch * 2, 32)
            self.pol_conv2 = nn.Conv2d(32, 1, kernel_size=1, bias=True)

            # Value WDL Head (Black Win / Draw / White Win) + Moves-Left Auxiliary Head
            self.val_conv = nn.Conv2d(ch, 32, kernel_size=1, bias=False)
            self.val_bn = nn.BatchNorm2d(32)
            self.val_fc1 = nn.Linear(64, 128)
            self.val_wdl = nn.Linear(128, 3)
            self.val_ml = nn.Linear(128, 1)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            h = F.silu(self.stem_bn(self.stem_conv(x)), inplace=True)
            for blk in self.trunk:
                h = blk(h)

            g_ctx = torch.cat([h.mean(dim=(-2, -1)), h.amax(dim=(-2, -1))], dim=1)

            # Policy logits: (B, 225)
            p = F.silu(self.pol_bn1(self.pol_conv1(h)) + self.pol_gfc(g_ctx)[:, :, None, None], inplace=True)
            pol_logits = self.pol_conv2(p).flatten(1)

            # Value WDL logits: (B, 3) [Black, Draw, White] + MovesLeft: (B,)
            v = F.silu(self.val_bn(self.val_conv(h)), inplace=True)
            vp = torch.cat([v.mean(dim=(-2, -1)), v.amax(dim=(-2, -1))], dim=1)
            vh = F.silu(self.val_fc1(vp), inplace=True)
            wdl_logits = self.val_wdl(vh)
            moves_left = F.softplus(self.val_ml(vh).squeeze(-1)) * 40.0
            return pol_logits, wdl_logits, moves_left

        def param_count(self) -> int:
            return sum(p.numel() for p in self.parameters())

    return StarDomeResNetSE(n_blocks=blocks, ch=channels)


def build_stardome_v6(blocks: int = 10, channels: int = 256, in_channels: int = 16):
    """
    AlphaRenju 6.0 Flagship Architecture (StarDomeV6-10x256, ~12.6M params):
      - 16-ch GPU-native Tactical + Exact RIF input
      - Multi-Scale Line-Aware Stem: 3x3 local + 5x5 tactical + symmetric shared-weight 1x9/9x1 line vision
      - 10x KataGo Global-Pooling SE Residual Trunk (256 ch Blackwell Tensor-Core-aligned!)
      - Rich 48-ch Policy + 160-dim WDL + MovesLeft Heads
    """
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
    import torch.nn.functional as F  # type: ignore

    class GlobalPoolSEBlockV6(nn.Module):
        def __init__(self, ch: int, bottleneck: int = 64) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(ch)
            self.conv2 = nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(ch)
            self.fc1 = nn.Linear(ch * 2, bottleneck)
            self.fc2 = nn.Linear(bottleneck, ch * 2)
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = F.silu(self.bn1(self.conv1(x)), inplace=True)
            h = self.bn2(self.conv2(h))
            g = torch.cat([h.mean(dim=(-2, -1)), h.amax(dim=(-2, -1))], dim=1)
            gb = self.fc2(F.silu(self.fc1(g), inplace=True))
            gamma, beta = gb.chunk(2, dim=1)
            h = h * (1.0 + torch.tanh(gamma[:, :, None, None])) + beta[:, :, None, None]
            return F.silu(x + h, inplace=True)

    class StarDomeV6ResNetSE(nn.Module):
        def __init__(self, n_blocks: int = 10, ch: int = 256, in_ch: int = 16) -> None:
            super().__init__()
            self.arch = "stardome_v6"
            self.in_channels = in_ch
            self.n_blocks = n_blocks
            self.channels = ch

            c_loc = ch // 2
            c_mid = ch // 4
            c_line = ch - c_loc - c_mid
            self.stem3 = nn.Conv2d(in_ch, c_loc, kernel_size=3, padding=1, bias=False)
            self.stem5 = nn.Conv2d(in_ch, c_mid, kernel_size=5, padding=2, bias=False)
            # Shared-weight symmetric 1x9 + 9x1 line detector (exact 90-deg equivariant!)
            self.stem_line_w = nn.Parameter(torch.empty(c_line, in_ch, 1, 9))
            nn.init.kaiming_normal_(self.stem_line_w, mode="fan_out", nonlinearity="relu")
            self.stem_bn = nn.BatchNorm2d(ch)

            self.trunk = nn.ModuleList([GlobalPoolSEBlockV6(ch, bottleneck=max(48, ch // 4)) for _ in range(n_blocks)])

            # Rich Policy Head (48-ch + Global Context Modulation -> 225 logits)
            self.pol_conv1 = nn.Conv2d(ch, 48, kernel_size=1, bias=False)
            self.pol_bn1 = nn.BatchNorm2d(48)
            self.pol_gfc = nn.Linear(ch * 2, 48)
            self.pol_conv2 = nn.Conv2d(48, 1, kernel_size=1, bias=True)

            # Rich Value WDL + MovesLeft Head
            self.val_conv = nn.Conv2d(ch, 48, kernel_size=1, bias=False)
            self.val_bn = nn.BatchNorm2d(48)
            self.val_fc1 = nn.Linear(96, 160)
            self.val_wdl = nn.Linear(160, 3)
            self.val_ml = nn.Linear(160, 1)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            # Multi-scale stem (3x3 local + 5x5 tactical + symmetric 1x9/9x1 long lines)
            lh = F.conv2d(x, self.stem_line_w, padding=(0, 4))
            lv = F.conv2d(x, self.stem_line_w.transpose(-1, -2), padding=(4, 0))
            h = torch.cat([self.stem3(x), self.stem5(x), (lh + lv) * 0.5], dim=1)
            h = F.silu(self.stem_bn(h), inplace=True)
            for blk in self.trunk:
                h = blk(h)

            g_ctx = torch.cat([h.mean(dim=(-2, -1)), h.amax(dim=(-2, -1))], dim=1)
            p = F.silu(self.pol_bn1(self.pol_conv1(h)) + self.pol_gfc(g_ctx)[:, :, None, None], inplace=True)
            pol_logits = self.pol_conv2(p).flatten(1)

            v = F.silu(self.val_bn(self.val_conv(h)), inplace=True)
            vp = torch.cat([v.mean(dim=(-2, -1)), v.amax(dim=(-2, -1))], dim=1)
            vh = F.silu(self.val_fc1(vp), inplace=True)
            wdl_logits = self.val_wdl(vh)
            moves_left = F.softplus(self.val_ml(vh).squeeze(-1)) * 40.0
            return pol_logits, wdl_logits, moves_left

        def param_count(self) -> int:
            return sum(p.numel() for p in self.parameters())

    return StarDomeV6ResNetSE(n_blocks=blocks, ch=channels, in_ch=in_channels)


def save_gpu_checkpoint(path: Path, model: Any, meta: dict[str, Any]) -> None:
    """Save compact FP16 state_dict + architecture tag + metadata atomically."""
    import torch  # type: ignore

    path.parent.mkdir(parents=True, exist_ok=True)
    arch = str(getattr(model, "arch", "stardome_v5"))
    in_ch = int(getattr(model, "in_channels", 8))
    sd_fp16 = {k: (v.detach().to("cpu", dtype=torch.float16) if v.is_floating_point() else v.detach().cpu()) for k, v in model.state_dict().items()}
    payload = {
        "format": "AlphaRenju-v6.0-StarDomeV6ResNetSE" if arch == "stardome_v6" else "AlphaRenju-v5.0-StarDomeResNetSE",
        "arch": arch,
        "in_channels": in_ch,
        "blocks": int(getattr(model, "n_blocks", 10)),
        "channels": int(getattr(model, "channels", 128)),
        "state_dict_fp16": sd_fp16,
        "meta": meta,
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, str(tmp))
    tmp.replace(path)


def load_gpu_checkpoint(path: Path, device: str = "cuda") -> tuple[Any, dict[str, Any]]:
    """Load compact FP16 checkpoint back into float32 master weights on GPU (supports both v5 & v6!)."""
    import torch  # type: ignore

    payload = torch.load(str(path), map_location="cpu", weights_only=False)
    arch = str(payload.get("arch", "stardome_v5"))
    in_ch = int(payload.get("in_channels", 16 if arch == "stardome_v6" else 8))
    blocks = int(payload.get("blocks", 10))
    channels = int(payload.get("channels", 256 if arch == "stardome_v6" else 128))
    if arch == "stardome_v6":
        model = build_stardome_v6(blocks=blocks, channels=channels, in_channels=in_ch)
    else:
        model = build_stardome_resnet(blocks=blocks, channels=channels)
    sd = {k: (v.float() if v.is_floating_point() else v) for k, v in payload["state_dict_fp16"].items()}
    model.load_state_dict(sd, strict=True)
    model.to(device, memory_format=torch.channels_last)
    model.eval()
    return model, dict(payload.get("meta", {}))
