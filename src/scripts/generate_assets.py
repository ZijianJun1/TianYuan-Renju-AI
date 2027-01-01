"""Generate physical-modeled acoustic stone WAVs, copy icon, and bake glass.frag.qsb."""
from __future__ import annotations

import math
import random
import shutil
import struct
import subprocess
import sys
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parent
AUDIO_DIR = ROOT / "assets" / "audio"
ICON_DIR = ROOT / "assets" / "icons"
OPAL_DIR = ROOT / "qml" / "opal"

SR = 44100


def write_wav(path: Path, samples: list[float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    peak = max((abs(s) for s in samples), default=1.0)
    scale = 0.88 / max(peak, 1e-6)
    pcm = bytearray()
    for s in samples:
        v = max(-1.0, min(1.0, s * scale))
        pcm.extend(struct.pack("<h", int(round(v * 32767.0))))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(bytes(pcm))


def synth_stone(is_black: bool, variant: int) -> list[float]:
    """Physical modal synthesis of clamshell/slate stone hitting a thick Kaya wood board."""
    rng = random.Random(1000 + (0 if is_black else 50) + variant * 17)
    dur = 0.22
    n = int(SR * dur)
    pitch_mul = (0.93 if is_black else 1.08) * (1.0 + (variant - 1.5) * 0.028)

    # Modal resonances: Kaya wood body resonance + plate mode + crisp stone click
    modes = [
        (195.0 * pitch_mul, 24.0, 0.72 if is_black else 0.56),
        (485.0 * pitch_mul, 38.0, 0.54),
        (1240.0 * pitch_mul, 70.0, 0.44 if is_black else 0.50),
        (2580.0 * pitch_mul, 130.0, 0.34 if is_black else 0.44),
        (4050.0 * pitch_mul, 210.0, 0.22 if is_black else 0.30),
    ]
    phases = [rng.uniform(0.0, 0.6) for _ in modes]
    samples = [0.0] * n
    lp_noise = 0.0

    for i in range(n):
        t = i / SR
        # Sharp attack envelope (0.5ms rise)
        attack = min(1.0, t / 0.0005)
        val = 0.0
        for (freq, decay, amp), ph in zip(modes, phases):
            # Subtle impact pitch drop during first 6ms
            f_inst = freq * (1.0 + 0.14 * math.exp(-t * 260.0))
            val += amp * math.exp(-t * decay) * math.sin(2.0 * math.pi * f_inst * t + ph)
        # Filtered wood-surface impact burst (first 14ms)
        raw = rng.uniform(-1.0, 1.0)
        lp_noise = 0.66 * lp_noise + 0.34 * raw
        burst = lp_noise * math.exp(-t * 200.0) * (0.58 if is_black else 0.66)
        # Subtle micro-bounce at ~12ms for tactile realism
        bounce = 0.0
        if t > 0.012:
            tb = t - 0.012
            bounce = 0.14 * math.exp(-tb * 130.0) * math.sin(2.0 * math.pi * 1620.0 * pitch_mul * tb)
        samples[i] = attack * (val + burst + bounce)
    return samples


def synth_alert() -> list[float]:
    """Soft muted wooden double-knock for forbidden move / illegal action (non-harsh)."""
    dur = 0.24
    n = int(SR * dur)
    samples = [0.0] * n
    for knock_t, f0 in [(0.0, 340.0), (0.095, 285.0)]:
        for i in range(n):
            t = i / SR - knock_t
            if t < 0:
                continue
            env = min(1.0, t / 0.001) * math.exp(-t * 48.0)
            s = (
                0.70 * math.sin(2.0 * math.pi * f0 * t)
                + 0.28 * math.sin(2.0 * math.pi * (f0 * 2.32) * t) * math.exp(-t * 45.0)
            )
            samples[i] += env * s
    return samples


def synth_win_chime() -> list[float]:
    """Warm pentatonic singing-bowl / acoustic bell chord (C5 - E5 - G5 - B5 - D6)."""
    dur = 1.25
    n = int(SR * dur)
    samples = [0.0] * n
    notes = [(0.00, 523.25, 0.34), (0.075, 659.25, 0.30), (0.15, 783.99, 0.28), (0.24, 1046.50, 0.25)]
    for start, freq, amp in notes:
        for i in range(n):
            t = i / SR - start
            if t < 0:
                continue
            env = min(1.0, t / 0.008) * math.exp(-t * 3.1)
            tone = (
                0.75 * math.sin(2.0 * math.pi * freq * t)
                + 0.20 * math.sin(2.0 * math.pi * freq * 2.0 * t) * math.exp(-t * 4.5)
                + 0.05 * math.sin(2.0 * math.pi * freq * 3.0 * t) * math.exp(-t * 7.0)
            )
            samples[i] += amp * env * tone
    return samples


def synth_tick() -> list[float]:
    """Subtle UI / protocol notification chime."""
    dur = 0.22
    n = int(SR * dur)
    samples = [0.0] * n
    for i in range(n):
        t = i / SR
        env = min(1.0, t / 0.003) * math.exp(-t * 22.0)
        samples[i] = env * (0.75 * math.sin(2.0 * math.pi * 880.0 * t) + 0.25 * math.sin(2.0 * math.pi * 1318.5 * t))
    return samples


def bake_glass_shader() -> None:
    qsb_exe: Path | None = None
    try:
        import PySide6  # type: ignore

        cand = Path(PySide6.__file__).resolve().parent / ("qsb.exe" if sys.platform == "win32" else "qsb")
        if cand.is_file():
            qsb_exe = cand
    except Exception:
        pass
    if qsb_exe is None:
        which_qsb = shutil.which("qsb")
        if which_qsb:
            qsb_exe = Path(which_qsb)

    for stem in ("glass.frag", "droplet_lens.frag"):
        frag = OPAL_DIR / stem
        qsb_out = OPAL_DIR / f"{stem}.qsb"
        if not frag.is_file():
            continue
        if qsb_exe is not None and qsb_exe.is_file():
            cmd = [str(qsb_exe), "--glsl", "100es,120,150", "--hlsl", "50", "--msl", "12", "-o", str(qsb_out), str(frag)]
            subprocess.run(cmd, check=True)
            print(f"Baked shader: {qsb_out} ({qsb_out.stat().st_size:,} bytes)")
        elif qsb_out.is_file():
            print(f"Using existing prebaked shader: {qsb_out} ({qsb_out.stat().st_size:,} bytes)")
        else:
            raise FileNotFoundError(f"PySide6 qsb tool not found and {qsb_out.name} does not exist.")


def main() -> None:
    for v in range(4):
        write_wav(AUDIO_DIR / f"stone_black_{v}.wav", synth_stone(True, v))
        write_wav(AUDIO_DIR / f"stone_white_{v}.wav", synth_stone(False, v))
    write_wav(AUDIO_DIR / "alert.wav", synth_alert())
    write_wav(AUDIO_DIR / "win.wav", synth_win_chime())
    write_wav(AUDIO_DIR / "chime.wav", synth_tick())
    print(f"Generated 11 acoustic WAV files in {AUDIO_DIR}")

    # Sync bespoke Obsidian & Champagne-Gold Renju emblem icon from mobile app and build crisp multi-res ICO!
    ICON_DIR.mkdir(parents=True, exist_ok=True)
    mob_png = PROJECT_ROOT / "mobile_app" / "assets" / "icon" / "tianyuan_icon.png"
    dst_png = ICON_DIR / "tianyuan_icon.png"
    if mob_png.is_file():
        shutil.copy2(mob_png, dst_png)
    if dst_png.is_file():
        try:
            from PIL import Image  # type: ignore

            im = Image.open(dst_png).convert("RGBA")
            im.save(
                ICON_DIR / "tianyuan.ico",
                format="ICO",
                sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
            )
            print(f"Generated multi-res Obsidian emblem icon: {ICON_DIR / 'tianyuan.ico'}")
        except Exception as exc:
            print(f"WARN: PIL icon build skipped ({exc}); keeping existing tianyuan.ico")

    bake_glass_shader()


if __name__ == "__main__":
    main()
