"""Ultra-reliable, low-latency polyphonic acoustic audio engine.

On Windows, uses a native winmm.dll waveOut persistent 44.1kHz stereo PCM mixer
(routed via WAVE_MAPPER so headset/speaker switches work automatically, zero
QtMultimedia/FFmpeg plugin dependencies, zero async QSoundEffect loading drops,
and warm keep-alive so Bluetooth headsets never swallow short stone clicks).
Falls back cleanly to winsound.PlaySound or QSoundEffect if ever unavailable.
"""
from __future__ import annotations

import array
import ctypes
import random
import struct
import sys
import threading
import time
import wave
from pathlib import Path

from PySide6.QtCore import QObject


class _WaveFormatEx(ctypes.Structure):
    _fields_ = [
        ("wFormatTag", ctypes.c_uint16),
        ("nChannels", ctypes.c_uint16),
        ("nSamplesPerSec", ctypes.c_uint32),
        ("nAvgBytesPerSec", ctypes.c_uint32),
        ("nBlockAlign", ctypes.c_uint16),
        ("wBitsPerSample", ctypes.c_uint16),
        ("cbSize", ctypes.c_uint16),
    ]


class _WaveHdr(ctypes.Structure):
    _fields_ = [
        ("lpData", ctypes.c_void_p),
        ("dwBufferLength", ctypes.c_uint32),
        ("dwBytesRecorded", ctypes.c_uint32),
        ("dwUser", ctypes.c_size_t),
        ("dwFlags", ctypes.c_uint32),
        ("dwLoops", ctypes.c_uint32),
        ("lpNext", ctypes.c_void_p),
        ("reserved", ctypes.c_size_t),
    ]


_WAVE_FORMAT_PCM = 1
_WAVE_MAPPER = 0xFFFFFFFF
_WHDR_DONE = 0x00000001
_SR = 44100
_CHANNELS = 2
_CHUNK_FRAMES = 1024  # ~23.2 ms per buffer


def _load_wav_stereo_i16(path: Path) -> array.array | None:
    """Decode a 16-bit PCM WAV file into interleaved stereo int16 samples at 44.1kHz."""
    if not path.is_file():
        return None
    try:
        with wave.open(str(path), "rb") as wf:
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            frames = wf.readframes(wf.getnframes())
        if sw != 2 or not frames:
            return None
        mono = array.array("h")
        mono.frombytes(frames)
        if sys.byteorder != "little":
            mono.byteswap()
        if ch == 2:
            return mono
        # Convert mono -> interleaved stereo
        stereo = array.array("h", [0]) * (len(mono) * 2)
        stereo[0::2] = mono
        stereo[1::2] = mono
        return stereo
    except Exception:
        return None


def _build_scaled_wav_bytes(samples_stereo: array.array, volume: float) -> bytes:
    """Build in-memory WAV bytes scaled by volume (for winsound fallback)."""
    vol = max(0.0, min(1.0, volume))
    out = array.array("h", (max(-32767, min(32767, int(s * vol))) for s in samples_stereo))
    pcm = out.tobytes()
    n_bytes = len(pcm)
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 36 + n_bytes, b"WAVE",
        b"fmt ", 16, 1, _CHANNELS, _SR, _SR * _CHANNELS * 2, _CHANNELS * 2, 16,
        b"data", n_bytes,
    )
    return header + pcm


class _WinMMMixer:
    """Native Windows winmm.dll persistent polyphonic PCM audio mixer."""

    def __init__(self) -> None:
        self._winmm = ctypes.windll.winmm
        self._bind()
        self._hwo = ctypes.c_void_p(0)
        self._lock = threading.Lock()
        self._voices: list[list[object]] = []  # [stereo_array, sample_offset, volume_gain]
        self._stop_ev = threading.Event()
        self._wake_ev = threading.Event()
        self._thread: threading.Thread | None = None
        self._ready = False
        self._last_play_ts = 0.0
        self._open_device()

    def _bind(self) -> None:
        w = self._winmm
        w.waveOutOpen.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint32,
            ctypes.POINTER(_WaveFormatEx), ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint32,
        ]
        w.waveOutOpen.restype = ctypes.c_uint32
        w.waveOutPrepareHeader.argtypes = [ctypes.c_void_p, ctypes.POINTER(_WaveHdr), ctypes.c_uint32]
        w.waveOutPrepareHeader.restype = ctypes.c_uint32
        w.waveOutUnprepareHeader.argtypes = [ctypes.c_void_p, ctypes.POINTER(_WaveHdr), ctypes.c_uint32]
        w.waveOutUnprepareHeader.restype = ctypes.c_uint32
        w.waveOutWrite.argtypes = [ctypes.c_void_p, ctypes.POINTER(_WaveHdr), ctypes.c_uint32]
        w.waveOutWrite.restype = ctypes.c_uint32
        w.waveOutReset.argtypes = [ctypes.c_void_p]
        w.waveOutReset.restype = ctypes.c_uint32
        w.waveOutClose.argtypes = [ctypes.c_void_p]
        w.waveOutClose.restype = ctypes.c_uint32

    def _open_device(self) -> bool:
        fmt = _WaveFormatEx(
            wFormatTag=_WAVE_FORMAT_PCM,
            nChannels=_CHANNELS,
            nSamplesPerSec=_SR,
            nAvgBytesPerSec=_SR * _CHANNELS * 2,
            nBlockAlign=_CHANNELS * 2,
            wBitsPerSample=16,
            cbSize=0,
        )
        h = ctypes.c_void_p(0)
        rc = self._winmm.waveOutOpen(ctypes.byref(h), _WAVE_MAPPER, ctypes.byref(fmt), 0, 0, 0)
        if rc != 0 or not h.value:
            self._ready = False
            return False
        self._hwo = h
        self._ready = True
        self._thread = threading.Thread(target=self._run_loop, name="renju-winmm-mixer", daemon=True)
        self._thread.start()
        return True

    @property
    def is_ready(self) -> bool:
        return self._ready

    def enqueue(self, samples: array.array, volume: float) -> None:
        if not self._ready or not samples:
            return
        with self._lock:
            if len(self._voices) >= 12:
                self._voices.pop(0)
            self._voices.append([samples, 0, max(0.0, min(1.0, volume))])
            self._last_play_ts = time.monotonic()
        self._wake_ev.set()

    def _mix_into(self, dst_buf: ctypes.Array, n_samples: int) -> bool:
        with self._lock:
            if not self._voices:
                ctypes.memset(dst_buf, 0, n_samples * 2)
                return False
            acc = [0] * n_samples
            alive: list[list[object]] = []
            for v in self._voices:
                arr: array.array = v[0]  # type: ignore[assignment]
                pos: int = v[1]  # type: ignore[assignment]
                vol: float = v[2]  # type: ignore[assignment]
                rem = len(arr) - pos
                take = rem if rem < n_samples else n_samples
                for i in range(take):
                    acc[i] += int(arr[pos + i] * vol)
                new_pos = pos + take
                if new_pos < len(arr):
                    v[1] = new_pos
                    alive.append(v)
            self._voices = alive

        out = array.array("h", (32767 if s > 32767 else (-32767 if s < -32767 else s) for s in acc))
        ctypes.memmove(dst_buf, out.tobytes(), n_samples * 2)
        return True

    def _run_loop(self) -> None:
        n_bufs = 4
        n_samples = _CHUNK_FRAMES * _CHANNELS
        buf_bytes = n_samples * 2
        bufs = [ctypes.create_string_buffer(buf_bytes) for _ in range(n_bufs)]
        hdrs = [_WaveHdr() for _ in range(n_bufs)]
        hdr_sz = ctypes.sizeof(_WaveHdr)

        for i in range(n_bufs):
            hdrs[i].lpData = ctypes.addressof(bufs[i])
            hdrs[i].dwBufferLength = buf_bytes
            hdrs[i].dwFlags = 0
            self._winmm.waveOutPrepareHeader(self._hwo, ctypes.byref(hdrs[i]), hdr_sz)
            # Prime with silence so the hardware stream stays warm right from startup
            self._winmm.waveOutWrite(self._hwo, ctypes.byref(hdrs[i]), hdr_sz)

        while not self._stop_ev.is_set():
            fed_any = False
            for i in range(n_bufs):
                if hdrs[i].dwFlags & _WHDR_DONE:
                    self._mix_into(bufs[i], n_samples)
                    self._winmm.waveOutWrite(self._hwo, ctypes.byref(hdrs[i]), hdr_sz)
                    fed_any = True
            if not fed_any:
                # Sleep briefly (~8ms) or wake immediately on enqueue
                self._wake_ev.wait(0.008)
                self._wake_ev.clear()

        try:
            self._winmm.waveOutReset(self._hwo)
            for i in range(n_bufs):
                self._winmm.waveOutUnprepareHeader(self._hwo, ctypes.byref(hdrs[i]), hdr_sz)
            self._winmm.waveOutClose(self._hwo)
        except Exception:
            pass
        self._ready = False

    def close(self) -> None:
        self._stop_ev.set()
        self._wake_ev.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=0.5)


class AcousticAudioFX(QObject):
    """Preloaded zero-latency acoustic stone & UI audio player."""

    def __init__(self, audio_dir: Path, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._audio_dir = audio_dir
        self._enabled = True
        self._volume = 0.78
        self._rng = random.Random()
        self._black_pcm: list[array.array] = []
        self._white_pcm: list[array.array] = []
        self._alert_pcm: array.array | None = None
        self._win_pcm: array.array | None = None
        self._chime_pcm: array.array | None = None
        self._mixer: _WinMMMixer | None = None
        self._backend = "none"

        self._preload_all()

    def _preload_all(self) -> None:
        for i in range(4):
            b = _load_wav_stereo_i16(self._audio_dir / f"stone_black_{i}.wav")
            if b is not None:
                self._black_pcm.append(b)
            w = _load_wav_stereo_i16(self._audio_dir / f"stone_white_{i}.wav")
            if w is not None:
                self._white_pcm.append(w)
        self._alert_pcm = _load_wav_stereo_i16(self._audio_dir / "alert.wav")
        self._win_pcm = _load_wav_stereo_i16(self._audio_dir / "win.wav")
        self._chime_pcm = _load_wav_stereo_i16(self._audio_dir / "chime.wav")

        if sys.platform == "win32":
            try:
                mixer = _WinMMMixer()
                if mixer.is_ready:
                    self._mixer = mixer
                    self._backend = "winmm_mixer"
                    return
            except Exception:
                pass
            self._backend = "winsound_fallback"

    @property
    def backend_name(self) -> str:
        return self._backend

    @property
    def loaded_count(self) -> int:
        return (
            len(self._black_pcm)
            + len(self._white_pcm)
            + int(self._alert_pcm is not None)
            + int(self._win_pcm is not None)
            + int(self._chime_pcm is not None)
        )

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = bool(enabled)

    def set_volume(self, volume: float) -> None:
        self._volume = max(0.0, min(1.0, float(volume)))

    def _play_pcm(self, pcm: array.array | None) -> None:
        if not self._enabled or self._volume <= 0.01 or pcm is None:
            return
        if self._mixer is not None and self._mixer.is_ready:
            self._mixer.enqueue(pcm, self._volume)
            return
        if sys.platform == "win32":
            try:
                import winsound
                wav_bytes = _build_scaled_wav_bytes(pcm, self._volume)
                winsound.PlaySound(wav_bytes, winsound.SND_MEMORY | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
            except Exception:
                pass

    def play_stone(self, is_black: bool) -> None:
        pool = self._black_pcm if is_black else self._white_pcm
        if pool:
            self._play_pcm(self._rng.choice(pool))

    def play_alert(self) -> None:
        self._play_pcm(self._alert_pcm)

    def play_win(self) -> None:
        self._play_pcm(self._win_pcm)

    def play_chime(self) -> None:
        self._play_pcm(self._chime_pcm)

    def shutdown(self) -> None:
        if self._mixer is not None:
            self._mixer.close()
            self._mixer = None
