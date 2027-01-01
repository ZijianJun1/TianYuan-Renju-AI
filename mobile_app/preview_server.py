"""1-Click PC iPhone-Frame Live Preview Launcher for TianYuan Renju Mobile (iOS 26 Liquid Glass).

Serves BOTH:
  1. Flutter Web release bundle (mobile_app/build/web) in a crisp 440x910 standalone Chrome/Edge iPhone window
  2. Real local AI & RIF 9.3 Engine API (/api/renju/*) backed by desktop C++20 renju_engine.dll + 12.6M DirectML GPU
     + authentic WinMM physical wood-stone clack sound effects!
"""
from __future__ import annotations

import functools
import http.server
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
SRC_DIR = PROJECT_ROOT / "src"
WEB_DIR = ROOT / "build" / "web"
PROFILE_DIR = ROOT / ".preview_profile"
LOG_PATH = ROOT / ".preview_last.log"
PREFERRED_PORT = 48288

# Bootstrap desktop dependencies cleanly so DirectML 12.6M GPU + C++20 DLL work out of the box!
for p in (
    PROJECT_ROOT / "_ort_build_deps",
    SRC_DIR,
):
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))


def _log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    try:
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass
    try:
        print(line, flush=True)
    except Exception:
        pass


def _show_error(title: str, message: str) -> None:
    _log(f"ERROR: {title} - {message}")
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.user32.MessageBoxW(0, message, title, 0x10)
        except Exception:
            pass


class _LocalAiBackend:
    """Thread-safe local bridge exposing desktop C++20 + DirectML 12.6M GPU + WinMM SFX to the phone preview."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.cpp = None
        self.gpu_eng = None
        self.pro_human_eng = None
        self.freestyle_eng = None
        self.dml_device_id = 0
        self.audio = None
        self.gpu_ready = False
        self.provider = "天元 C++20 引擎"
        self.elo = 2322
        self.param_count = 130042
        self.book_count = 0
        self._boot_started = False

    def start_boot_async(self) -> None:
        if self._boot_started:
            return
        self._boot_started = True
        threading.Thread(target=self._boot, name="TianYuanPreviewAIBoot", daemon=True).start()

    def _boot(self) -> None:
        try:
            from app.engine_bridge import RenjuEngine
            from app.gpu_mcts import HybridGpuRenjuEngine
            from app.gpu_net import bootstrap_gpu_runtime, load_onnx_model

            cpp = RenjuEngine(SRC_DIR / "engine" / "renju_engine.dll")
            # Load 130K MixNet CPU weights
            v4_json = PROJECT_ROOT / "models" / "alpharenju_v4_pretrained.json"
            if v4_json.is_file():
                d = json.loads(v4_json.read_text(encoding="utf-8"))
                w = d.get("weights")
                if isinstance(w, list) and len(w) >= 130042:
                    cpp.set_v4_weights(0, w)
                    cpp.set_v4_weights(1, w)
                bk = d.get("openingBook")
                if isinstance(bk, list) and bk:
                    cpp.book_import(bk)
            nnue_bin = PROJECT_ROOT / "models" / "apex_nnue_v7.bin"
            if nnue_bin.is_file():
                cpp.nnue_load_file(nnue_bin)

            with self._lock:
                self.cpp = cpp
                self.book_count = cpp.book_size()

            # Attach zero-setup DirectML FP16 GPU (prefer StarDome-v7 Ultra 30M, fallback v6 12.6M)!
            ginfo = bootstrap_gpu_runtime(PROJECT_ROOT, SRC_DIR)
            self.dml_device_id = int(ginfo.get("dmlDeviceId", 0))
            onnx_v7 = PROJECT_ROOT / "models" / "alpharenju_v7_renju_ultra.onnx"
            onnx_main = onnx_v7 if onnx_v7.is_file() else (PROJECT_ROOT / "models" / "alpharenju_v6_gpu.onnx")
            if ginfo.get("available") and ginfo.get("backend") == "directml" and onnx_main.is_file():
                m, meta = load_onnx_model(onnx_main, device_id=self.dml_device_id)
                bk_src = meta.get("openingBook")
                if isinstance(bk_src, list) and len(bk_src) > cpp.book_size():
                    cpp.book_import(bk_src)
                gpu_eng = HybridGpuRenjuEngine(cpp, m, "directml", warm_cudnn=False)
                short = str(ginfo.get("name", "GPU")).replace("NVIDIA GeForce ", "").replace(" Laptop GPU", "")
                with self._lock:
                    self.gpu_eng = gpu_eng
                    self.gpu_ready = True
                    self.provider = "天元 12.6M 神经引擎"
                    self.elo = int(meta.get("elo", 2833))
                    self.param_count = int(m.param_count())
                    self.book_count = cpp.book_size()
                _log(f"Preview AI ready: {self.provider} | book={self.book_count} | Elo={self.elo}")
            else:
                _log(f"Preview AI ready (CPU C++20): book={self.book_count}")
        except Exception as exc:
            _log(f"Preview AI boot warning: {exc}")

    def status_dict(self) -> dict[str, Any]:
        return {
            "ready": self.cpp is not None,
            "gpuReady": self.gpu_ready,
            "provider": self.provider,
            "elo": self.elo,
            "paramCount": self.param_count,
            "bookCount": self.book_count,
        }

    def play_sfx(self, name: str, volume: float = 0.8) -> None:
        if sys.platform != "win32":
            return
        try:
            import winsound
            wav_map = {
                "black": SRC_DIR / "assets" / "audio" / "stone_black_0.wav",
                "white": SRC_DIR / "assets" / "audio" / "stone_white_0.wav",
                "win": SRC_DIR / "assets" / "audio" / "win.wav",
                "chime": SRC_DIR / "assets" / "audio" / "chime.wav",
            }
            p = wav_map.get(name, wav_map["black"])
            if p.is_file():
                winsound.PlaySound(str(p), winsound.SND_FILENAME | winsound.SND_ASYNC)
        except Exception:
            pass

    def handle_post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        if path == "/api/renju/sfx":
            self.play_sfx(str(body.get("name", "black")), float(body.get("volume", 0.8)))
            return {"ok": True}

        cpp = self.cpp
        if cpp is None:
            return {"error": "engine_warming"}

        if path == "/api/renju/forbidden":
            grid = [int(x) for x in body.get("grid", [0] * 225)]
            return {"map": list(cpp.get_all_forbidden(grid))}

        if path == "/api/renju/forbidden_detail":
            grid = [int(x) for x in body.get("grid", [0] * 225)]
            r = int(body.get("r", 0))
            c = int(body.get("c", 0))
            det = cpp.get_forbidden_detail(grid, r, c)
            return {
                "type": int(det.get("type", 0)),
                "segments": det.get("segments", []),
            }

        if path == "/api/renju/win":
            grid = [int(x) for x in body.get("grid", [0] * 225)]
            r = int(body.get("r", 0))
            c = int(body.get("c", 0))
            col = int(body.get("color", 1))
            renju = bool(body.get("renjuRule", True))
            exact = bool(body.get("exactFive", renju and col == 1))
            line = cpp.check_win(grid, r, c, col, renju, exact)
            return {"won": len(line) >= 5, "line": [[int(p[0]), int(p[1])] for p in line]}

        if path == "/api/renju/opening":
            rs = [int(x) for x in body.get("rs", [])]
            cs = [int(x) for x in body.get("cs", [])]
            mv_dicts = [{"r": r, "c": c} for r, c in zip(rs, cs)]
            idx = cpp.identify_opening(mv_dicts)
            return {"index": int(idx)}

        if path == "/api/renju/search":
            grid = [int(x) for x in body.get("grid", [0] * 225)]
            mc = int(body.get("moveCount", 0))
            col = int(body.get("color", 1))
            renju = bool(body.get("renjuRule", True))
            center = bool(body.get("centerFirst", True))
            level = str(body.get("level", "master"))
            style = int(body.get("styleCode", 1))
            budget = int(body.get("budgetMs", 1000))

            use_gpu = self.gpu_eng is not None and level in ("grandmaster", "master", "pro_human")
            if use_gpu:
                eng = self.gpu_eng
                if not renju:
                    if self.freestyle_eng is None:
                        try:
                            from app.gpu_mcts import HybridGpuRenjuEngine
                            from app.gpu_net import load_onnx_model
                            fs_v7 = PROJECT_ROOT / "models" / "alpharenju_v7_freestyle_ultra.onnx"
                            fs_onnx = fs_v7 if fs_v7.is_file() else (PROJECT_ROOT / "models" / "alpharenju_v6_freestyle.onnx")
                            if fs_onnx.is_file():
                                fm, fmeta = load_onnx_model(fs_onnx, device_id=self.dml_device_id)
                                bk_fs = fmeta.get("openingBook")
                                if isinstance(bk_fs, list) and bk_fs:
                                    cpp.book_merge(bk_fs)
                                self.freestyle_eng = HybridGpuRenjuEngine(cpp, fm, "directml", warm_cudnn=False)
                        except Exception:
                            pass
                    if self.freestyle_eng is not None:
                        eng = self.freestyle_eng
                elif level == "pro_human":
                    if self.pro_human_eng is None:
                        try:
                            from app.gpu_mcts import HybridGpuRenjuEngine
                            from app.gpu_net import load_onnx_model
                            ph_onnx = PROJECT_ROOT / "models" / "alpharenju_v6_pro_human.onnx"
                            if ph_onnx.is_file():
                                pm, _ = load_onnx_model(ph_onnx, device_id=self.dml_device_id)
                                self.pro_human_eng = HybridGpuRenjuEngine(cpp, pm, "directml", warm_cudnn=False)
                        except Exception:
                            pass
                    if self.pro_human_eng is not None:
                        eng = self.pro_human_eng
                res = eng.search(
                    grid, mc, col, renju, center,
                    16, 12, 20 if level == "grandmaster" else 16, 14 if level == "grandmaster" else 10,
                    budget, int(budget * 1.6),
                )
                return self._normalize_search(res, self.provider)

            # Fast C++20 MixNet + df-pn VCT
            depth = 3 if level == "casual" else (5 if level == "standard" else 8)
            width = 8 if level == "casual" else (11 if level == "standard" else 14)
            vcf = 8 if level == "casual" else (14 if level == "standard" else 24)
            vct = 0 if level == "casual" else (10 if level == "standard" else 18)
            jitter = 2 if level == "casual" else 0
            res = cpp.search(grid, mc, col, renju, center, depth, width, vcf, vct, budget, int(budget * 1.5), style, 0, jitter)
            return self._normalize_search(res, "天元 C++20 引擎")

        return {"error": "unknown_path"}

    @staticmethod
    def _normalize_search(res: dict[str, Any], backend: str) -> dict[str, Any]:
        cands = []
        for c in (res.get("candidates") or [])[:5]:
            pv_c = []
            for p in (c.get("pv") or []):
                if isinstance(p, (list, tuple)) and len(p) >= 2:
                    pv_c.append([int(p[0]), int(p[1])])
                elif isinstance(p, dict):
                    pv_c.append([int(p.get("r", 0)), int(p.get("c", 0))])
            cands.append({
                "r": int(c.get("r", 0)),
                "c": int(c.get("c", 0)),
                "winProb": float(c.get("winProb", c.get("win_prob", 0.5))),
                "policyPrior": float(c.get("policyPrior", c.get("policy_prior", 0.2))),
                "threatOwn": float(c.get("threatOwn", c.get("threat_own", 0.5))),
                "pv": pv_c,
            })
        pv_main = []
        for p in (res.get("pv") or []):
            if isinstance(p, (list, tuple)) and len(p) >= 2:
                pv_main.append([int(p[0]), int(p[1])])
            elif isinstance(p, dict):
                pv_main.append([int(p.get("r", 0)), int(p.get("c", 0))])
        return {
            "bestR": int(res.get("bestR", res.get("best_r", -1))),
            "bestC": int(res.get("bestC", res.get("best_c", -1))),
            "blackWinProb": float(res.get("blackWinProb", res.get("black_win_prob", 0.5))),
            "wdlBlack": float(res.get("wdlBlack", res.get("wdl_black", 0.48))),
            "wdlDraw": float(res.get("wdlDraw", res.get("wdl_draw", 0.04))),
            "wdlWhite": float(res.get("wdlWhite", res.get("wdl_white", 0.48))),
            "bookHit": bool(res.get("bookHit", res.get("book_hit", False))),
            "depthReached": int(res.get("depthReached", res.get("depth_reached", 1))),
            "nodes": int(res.get("nodes", 1)),
            "elapsedMs": int(res.get("elapsedMs", res.get("elapsed_ms", 1))),
            "statusCode": int(res.get("statusCode", res.get("status_code", 0))),
            "backend": backend,
            "pv": pv_main,
            "candidates": cands,
        }


_AI = _LocalAiBackend()


class _PreviewHandler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".js": "application/javascript; charset=utf-8",
        ".mjs": "application/javascript; charset=utf-8",
        ".json": "application/json; charset=utf-8",
        ".wasm": "application/wasm",
        ".ttf": "font/ttf",
        ".otf": "font/otf",
        ".svg": "image/svg+xml",
        ".png": "image/png",
        ".ico": "image/x-icon",
    }

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        super().end_headers()

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.end_headers()

    def do_GET(self) -> None:
        if self.path.split("?")[0] == "/api/renju/status":
            data = json.dumps(_AI.status_dict(), ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        super().do_GET()

    def do_POST(self) -> None:
        clean_path = self.path.split("?")[0]
        if clean_path.startswith("/api/renju/"):
            try:
                clen = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(clen) if clen > 0 else b"{}"
                body = json.loads(raw.decode("utf-8"))
                out = _AI.handle_post(clean_path, body)
                data = json.dumps(out, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except Exception as exc:
                err = json.dumps({"error": str(exc)}).encode("utf-8")
                self.send_response(500)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
            return
        self.send_response(404)
        self.end_headers()

    def log_message(self, format: str, *args) -> None:
        return


def _already_serving(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/renju/status", timeout=0.6) as resp:
            return resp.status == 200
    except Exception:
        return False


def _find_browser() -> str | None:
    for cand in (
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ):
        if Path(cand).is_file():
            return cand
    return None


def _start_server() -> tuple[http.server.ThreadingHTTPServer | None, int]:
    if _already_serving(PREFERRED_PORT):
        _log(f"Reusing existing TianYuan Mobile preview server on port {PREFERRED_PORT}")
        return None, PREFERRED_PORT
    _AI.start_boot_async()
    handler = functools.partial(_PreviewHandler, directory=str(WEB_DIR))
    for cand_port in (PREFERRED_PORT, 0):
        try:
            srv = http.server.ThreadingHTTPServer(("127.0.0.1", cand_port), handler)
            srv.daemon_threads = True
            actual_port = int(srv.server_address[1])
            threading.Thread(target=srv.serve_forever, name="TianYuanMobilePreviewHTTP", daemon=True).start()
            _log(f"Started TianYuan Mobile Preview HTTP + AI Server at http://127.0.0.1:{actual_port}/")
            return srv, actual_port
        except OSError as exc:
            _log(f"Port {cand_port} unavailable: {exc}")
    raise RuntimeError("无法在本地 127.0.0.1 绑定手机预览服务端口")


def _profile_browser_running() -> bool:
    if sys.platform != "win32":
        return False
    try:
        cmd = [
            "powershell", "-NoProfile", "-Command",
            f"(Get-CimInstance Win32_Process -Filter \"Name='chrome.exe' OR Name='msedge.exe'\" | Where-Object {{ $_.CommandLine -like '*{PROFILE_DIR.name}*' }}).Count",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=4, creationflags=subprocess.CREATE_NO_WINDOW)
        return int((res.stdout or "0").strip() or "0") > 0
    except Exception:
        return False


def main() -> int:
    try:
        LOG_PATH.write_text("", encoding="utf-8")
    except OSError:
        pass

    if not (WEB_DIR / "index.html").is_file():
        _show_error("天元连珠 · 手机预览", f"未找到预览构建文件：{WEB_DIR / 'index.html'}\n请先运行 flutter build web --release。")
        return 1

    try:
        httpd, port = _start_server()
    except Exception as exc:
        _show_error("天元连珠 · 手机预览启动失败", str(exc))
        return 1

    url = f"http://127.0.0.1:{port}/"
    for _ in range(20):
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.25):
                break
        except OSError:
            time.sleep(0.05)

    # Headless server-only flag for automated verification / browser preview
    if "--serve-only" in sys.argv:
        _log(f"Serving in headless mode at {url}")
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            pass
        return 0

    browser = _find_browser()
    if not browser:
        _show_error("天元连珠 · 手机预览", f"未找到 Chrome 或 Edge 浏览器。\n请手动在浏览器打开：{url}")
        if httpd is not None:
            httpd.shutdown()
        return 1

    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    args = [
        browser,
        f"--user-data-dir={PROFILE_DIR}",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-features=BlockInsecurePrivateNetworkRequests",
        f"--app={url}",
        "--window-size=440,910",
        "--window-position=120,40",
    ]
    _log(f"Launching phone preview window: {browser} -> {url}")
    proc = subprocess.Popen(args)

    t0 = time.monotonic()
    try:
        proc.wait()
    except KeyboardInterrupt:
        pass

    elapsed = time.monotonic() - t0
    if httpd is not None:
        if elapsed < 8.0:
            while True:
                time.sleep(1.5)
                if not _profile_browser_running():
                    break
        try:
            httpd.shutdown()
            httpd.server_close()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
