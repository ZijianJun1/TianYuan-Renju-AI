"""Train Clean-Room AlphaRenju 7.0 ApexNNUE-v7 (Dual-Rule Incremental 4-Direction Line-Pattern NNUE).

Trains TWO dedicated L2-cache-resident incremental NNUE specialists on RTX 5070 Ti BF16:
  - Slot 0 (Renju):     5M+ unique 73M-KataGomo renju15x_label28b boards x 8-fold D4 symmetry
  - Slot 1 (Freestyle): 5M+ unique 73M-KataGomo fs15x_label28b boards x 8-fold D4 + exact color-swap symmetry

Exports compact binary `models/apex_nnue_v7.bin` (~707 KB float32 / ~354 KB fp16) consumed directly by
C++20 `src/engine/apex_nnue.inl` on BOTH Windows Desktop & Android ARM64 NDK (~8-12 us/eval!).
"""
from __future__ import annotations

import concurrent.futures
import struct
import sys
import time
import urllib.request
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = SRC_ROOT.parent
for p in (PROJECT_ROOT / "gpu_runtime", SRC_ROOT):
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # type: ignore
import torch  # type: ignore
import torch.nn as nn  # type: ignore
import torch.nn.functional as F  # type: ignore

N = 15
CELLS = 225
C_DIM = 32
VAL_IN = C_DIM * 3 + 2  # 98: mean32 + max32 + star32 + turn_sign + phase
VAL_H1 = 128
VAL_H2 = 64
POL_H = 16

MS_BASE = "https://modelscope.cn/datasets/sigmoid/katago-gomoku-distill-2025.5/resolve/master"
DIRS = ((0, 1), (1, 0), (1, 1), (1, -1))


def build_window_gather_tables(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute exact 225x4x5 gather indices (0..224, or 225 for WALL) matching C++20 apex_nnue.inl."""
    idx_l = np.full((CELLS, 4, 5), CELLS, dtype=np.int64)
    idx_r = np.full((CELLS, 4, 5), CELLS, dtype=np.int64)
    idx_m = np.full((CELLS, 4, 5), CELLS, dtype=np.int64)
    star_mask = np.zeros((CELLS,), dtype=np.float32)

    for r in range(N):
        for c in range(N):
            p = r * N + c
            if max(abs(r - 7), abs(c - 7)) <= 3:
                star_mask[p] = 1.0
            for d, (dr, dc) in enumerate(DIRS):
                for k, off in enumerate((-4, -3, -2, -1, 0)):
                    nr, nc = r + dr * off, c + dc * off
                    if 0 <= nr < N and 0 <= nc < N:
                        idx_l[p, d, k] = nr * N + nc
                for k, off in enumerate((4, 3, 2, 1, 0)):
                    nr, nc = r + dr * off, c + dc * off
                    if 0 <= nr < N and 0 <= nc < N:
                        idx_r[p, d, k] = nr * N + nc
                for k, off in enumerate((-2, -1, 0, 1, 2)):
                    nr, nc = r + dr * off, c + dc * off
                    if 0 <= nr < N and 0 <= nc < N:
                        idx_m[p, d, k] = nr * N + nc

    return (
        torch.from_numpy(idx_l).to(device),
        torch.from_numpy(idx_r).to(device),
        torch.from_numpy(idx_m).to(device),
        torch.from_numpy(star_mask).to(device),
    )


def build_mid_rev_perm(device: torch.device) -> torch.Tensor:
    """Bit-reversal permutation of 5x2-bit center pattern codes so E_mid is 100% reflection symmetric."""
    perm = np.zeros(1024, dtype=np.int64)
    for code in range(1024):
        s0 = (code >> 0) & 3
        s1 = (code >> 2) & 3
        s2 = (code >> 4) & 3
        s3 = (code >> 6) & 3
        s4 = (code >> 8) & 3
        perm[code] = s4 | (s3 << 2) | (s2 << 4) | (s1 << 6) | (s0 << 8)
    return torch.from_numpy(perm).to(device)


class ApexNNUEv7(nn.Module):
    """Exact GPU counterpart of C++20 `src/engine/apex_nnue.inl` (88,395 params, L2-cache resident)."""

    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.e_half = nn.Parameter(torch.randn(1024, C_DIM) * 0.04)
        self.e_mid = nn.Parameter(torch.randn(1024, C_DIM) * 0.04)
        self.acc_bias = nn.Parameter(torch.zeros(C_DIM))

        self.dw_conv = nn.Conv2d(C_DIM, C_DIM, kernel_size=3, padding=1, groups=C_DIM, bias=True)

        # Turn-conditioned compact Policy MLP (0=Black to move, 1=White to move): 32 -> 16 (CReLU) -> 1
        self.pol_w1 = nn.Parameter(torch.randn(2, POL_H, C_DIM) * (1.0 / (C_DIM ** 0.5)))
        self.pol_b1 = nn.Parameter(torch.zeros(2, POL_H))
        self.pol_w2 = nn.Parameter(torch.randn(2, POL_H) * (1.0 / (POL_H ** 0.5)))
        self.pol_b2 = nn.Parameter(torch.zeros(2))

        # Value WDL Head: 98 -> 128 (CReLU) -> 64 (CReLU) -> 3 + 98->3 skip
        self.val_fc1 = nn.Linear(VAL_IN, VAL_H1)
        self.val_fc2 = nn.Linear(VAL_H1, VAL_H2)
        self.val_out = nn.Linear(VAL_H2, 3)
        self.val_skip = nn.Linear(VAL_IN, 3, bias=False)

        idx_l, idx_r, idx_m, star_mask = build_window_gather_tables(device)
        self.register_buffer("idx_l", idx_l)
        self.register_buffer("idx_r", idx_r)
        self.register_buffer("idx_m", idx_m)
        self.register_buffer("star_mask", star_mask)
        self.register_buffer("mid_rev", build_mid_rev_perm(device))
        self.register_buffer("shifts", torch.tensor([0, 2, 4, 6, 8], dtype=torch.int64, device=device))

    @staticmethod
    def crelu(x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(x, 0.0, 1.0)

    def _compute_codes(self, g_pad: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        # g_pad: (B, 226) int64 with g_pad[:, 225] == 3 (WALL); idx: (225, 4, 5)
        vals = g_pad[:, idx]  # (B, 225, 4, 5)
        return (vals << self.shifts).sum(dim=-1)  # (B, 225, 4) in 0..1023

    def forward(self, grids: torch.Tensor, turns: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # grids: (B, 225) int64 in {0=EMPTY, 1=BLACK, 2=WHITE}; turns: (B,) int64 in {1=BLACK, 2=WHITE}
        B = grids.shape[0]
        wall = torch.full((B, 1), 3, dtype=torch.int64, device=grids.device)
        g_pad = torch.cat([grids, wall], dim=1)  # (B, 226)

        c_l = self._compute_codes(g_pad, self.idx_l)
        c_r = self._compute_codes(g_pad, self.idx_r)
        c_m = self._compute_codes(g_pad, self.idx_m)

        e_m_sym = 0.5 * (self.e_mid + self.e_mid[self.mid_rev])
        acc = (
            F.embedding(c_l, self.e_half).sum(dim=2)
            + F.embedding(c_r, self.e_half).sum(dim=2)
            + F.embedding(c_m, e_m_sym).sum(dim=2)
            + self.acc_bias
        )  # (B, 225, 32)

        h = self.crelu(acc).transpose(1, 2).reshape(B, C_DIM, N, N)
        dw = self.dw_conv(h)
        m = self.crelu(dw + h).reshape(B, C_DIM, CELLS).transpose(1, 2)  # (B, 225, 32)

        # Turn-conditioned Policy Head
        t_idx = (turns == 2).long()  # 0=BLACK, 1=WHITE
        pw1 = self.pol_w1[t_idx]  # (B, 16, 32)
        pb1 = self.pol_b1[t_idx]  # (B, 16)
        pw2 = self.pol_w2[t_idx]  # (B, 16)
        pb2 = self.pol_b2[t_idx]  # (B, 1)
        ph = self.crelu(torch.bmm(m, pw1.transpose(1, 2)) + pb1[:, None, :])  # (B, 225, 16)
        pol_logits = (ph * pw2[:, None, :]).sum(dim=-1) + pb2[:, None]  # (B, 225)

        # Global Value Head (mean32 + max32 + star32 + turn_sign + phase)
        g_mean = m.mean(dim=1)  # (B, 32)
        g_max = m.amax(dim=1)   # (B, 32)
        star_sum = (m * self.star_mask[None, :, None]).sum(dim=1) / 49.0  # (B, 32)
        t_sign = torch.where(turns == 1, 1.0, -1.0).unsqueeze(1).to(m.dtype)
        phase = torch.clamp((grids != 0).sum(dim=1, keepdim=True).to(m.dtype) / 60.0, max=1.0)
        vx = torch.cat([g_mean, g_max, star_sum, t_sign, phase], dim=1)  # (B, 98)

        vh1 = self.crelu(self.val_fc1(vx))
        vh2 = self.crelu(self.val_fc2(vh1))
        wdl_logits = self.val_out(vh2) + self.val_skip(vx)  # (B, 3) = [Black, Draw, White]
        return pol_logits, wdl_logits

    def pack_bytes(self) -> bytes:
        """Pack weights in exact C++20 apex_nnue.inl float32 layout (symmetrizing e_mid on export)."""
        e_m_sym = (0.5 * (self.e_mid.detach() + self.e_mid.detach()[self.mid_rev])).cpu().float().numpy()
        arrs = [
            self.e_half.detach().cpu().float().numpy().reshape(-1),
            e_m_sym.reshape(-1),
            self.acc_bias.detach().cpu().float().numpy().reshape(-1),
            self.dw_conv.weight.detach().cpu().float().numpy().reshape(-1),  # (32, 1, 3, 3) -> 32*9
            self.dw_conv.bias.detach().cpu().float().numpy().reshape(-1),
            self.pol_w1.detach().cpu().float().numpy().reshape(-1),
            self.pol_b1.detach().cpu().float().numpy().reshape(-1),
            self.pol_w2.detach().cpu().float().numpy().reshape(-1),
            self.pol_b2.detach().cpu().float().numpy().reshape(-1),
            self.val_fc1.weight.detach().cpu().float().numpy().reshape(-1),
            self.val_fc1.bias.detach().cpu().float().numpy().reshape(-1),
            self.val_fc2.weight.detach().cpu().float().numpy().reshape(-1),
            self.val_fc2.bias.detach().cpu().float().numpy().reshape(-1),
            self.val_out.weight.detach().cpu().float().numpy().reshape(-1),
            self.val_out.bias.detach().cpu().float().numpy().reshape(-1),
            self.val_skip.weight.detach().cpu().float().numpy().reshape(-1),
        ]
        flat = np.concatenate(arrs).astype(np.float32)
        return flat.tobytes()


def download_shard(rule_dir: str, shard_id: int, out_dir: Path) -> Path | None:
    out_p = out_dir / f"{rule_dir}_data{shard_id}.npz"
    if out_p.is_file() and out_p.stat().st_size > 1_000_000:
        return out_p
    url = f"{MS_BASE}/{rule_dir}/train/data{shard_id}.npz"
    tmp_p = out_p.with_suffix(".tmp")
    for _ in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = resp.read()
            if len(data) > 1_000_000:
                tmp_p.write_bytes(data)
                tmp_p.replace(out_p)
                return out_p
        except Exception:
            time.sleep(0.8)
    return None


def decode_npz_shard(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    z = np.load(path)
    bin_in = np.unpackbits(z["binaryInputNCHWPacked"], axis=2)[:, :3, :CELLS]
    own, opp = bin_in[:, 1, :], bin_in[:, 2, :]
    n = own.shape[0]
    diff = (own > 0).sum(axis=1) - (opp > 0).sum(axis=1)
    is_blk = diff >= 0
    turns = np.where(is_blk, 1, 2).astype(np.int8)
    grids = np.zeros((n, CELLS), dtype=np.int8)
    grids[is_blk[:, None] & (own > 0)] = 1
    grids[is_blk[:, None] & (opp > 0)] = 2
    grids[(~is_blk)[:, None] & (own > 0)] = 2
    grids[(~is_blk)[:, None] & (opp > 0)] = 1

    vr = np.maximum(0.0, z["globalTargetsNC"][:, :3].astype(np.float32))
    wdl_stm = np.stack([vr[:, 0], vr[:, 2], vr[:, 1]], axis=1)
    wdl_stm /= np.maximum(1e-6, wdl_stm.sum(axis=1, keepdims=True))
    wdl_b = np.empty_like(wdl_stm)
    wdl_b[is_blk] = wdl_stm[is_blk]
    wdl_b[~is_blk] = wdl_stm[~is_blk][:, [2, 1, 0]]

    pol = np.maximum(0.0, z["policyTargetsNCMove"][:, 0, :CELLS].astype(np.float32))
    pol[grids != 0] = 0.0
    ps = pol.sum(axis=1, keepdims=True)
    valid = (ps[:, 0] > 1e-6)
    pol[valid] /= ps[valid]
    return grids[valid], turns[valid], wdl_b[valid], pol[valid]


def random_d4_augment_batch(grids: torch.Tensor, pol: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    sym = int(torch.randint(0, 8, (1,)).item())
    if sym == 0:
        return grids, pol
    B = grids.shape[0]
    g2 = grids.view(B, N, N)
    p2 = pol.view(B, N, N)
    rot = sym & 3
    if rot:
        g2 = torch.rot90(g2, k=rot, dims=(1, 2))
        p2 = torch.rot90(p2, k=rot, dims=(1, 2))
    if sym >= 4:
        g2 = torch.flip(g2, dims=(2,))
        p2 = torch.flip(p2, dims=(2,))
    return g2.reshape(B, CELLS), p2.reshape(B, CELLS)


def train_rule_nnue(rule_name: str, rule_dir: str, color_sym: bool, num_chunks: int = 12, shards_per_chunk: int = 12) -> ApexNNUEv7:
    dev = torch.device("cuda")
    model = ApexNNUEv7(dev).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=2e-4)
    tmp_dir = PROJECT_ROOT / "scratch" / f"nnue_tmp_{rule_name}"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Strictly held-out validation shard (data2505.npz)
    val_p = download_shard(rule_dir, 2505, PROJECT_ROOT / "scratch" / "ms_fs15x_val")
    assert val_p is not None, f"Failed to fetch val shard for {rule_dir}"
    vg, vt, vw, vp = decode_npz_shard(val_p)
    vg_t = torch.from_numpy(vg[:8192]).long().to(dev)
    vt_t = torch.from_numpy(vt[:8192]).long().to(dev)
    vw_t = torch.from_numpy(vw[:8192]).float().to(dev)
    vp_t = torch.from_numpy(vp[:8192]).float().to(dev)

    steps_per_chunk = 350
    total_steps = num_chunks * steps_per_chunk
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=8e-5)

    def _eval_val():
        model.eval()
        with torch.no_grad():
            pol_l, wdl_l = model(vg_t, vt_t)
            pol_l = pol_l.masked_fill(vg_t != 0, -1e9)
            wce = float(-(vw_t * F.log_softmax(wdl_l, dim=1)).sum(dim=1).mean().item())
            pce = float(-(vp_t * F.log_softmax(pol_l, dim=1)).sum(dim=1).mean().item())
            gt1 = vp_t.argmax(dim=1)
            t1 = float((pol_l.argmax(dim=1) == gt1).float().mean().item() * 100.0)
            t3 = float((pol_l.topk(3, dim=1).indices == gt1[:, None]).any(dim=1).float().mean().item() * 100.0)
        model.train()
        return wce, pce, t1, t3

    print(f"\n=== Training ApexNNUE-v7 [{rule_name.upper()}] ({sum(p.numel() for p in model.parameters()):,} params) ===", flush=True)
    t_start = time.perf_counter()
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=6)

    def _fetch_chunk(c_idx: int) -> list[Path]:
        s0 = 10 + c_idx * shards_per_chunk
        futs = [pool.submit(download_shard, rule_dir, s0 + k, tmp_dir) for k in range(shards_per_chunk)]
        return [f.result() for f in futs if f.result() is not None]

    next_fut = pool.submit(_fetch_chunk, 0)
    batch_sz = 512

    for ci in range(num_chunks):
        paths = next_fut.result()
        if ci + 1 < num_chunks:
            next_fut = pool.submit(_fetch_chunk, ci + 1)

        gs, ts, ws, ps = [], [], [], []
        for p in paths:
            g, t, w, pol = decode_npz_shard(p)
            gs.append(g); ts.append(t); ws.append(w); ps.append(pol)
            try:
                p.unlink(missing_ok=True)
            except Exception:
                pass
        g_all = torch.from_numpy(np.concatenate(gs, axis=0)).long()
        t_all = torch.from_numpy(np.concatenate(ts, axis=0)).long()
        w_all = torch.from_numpy(np.concatenate(ws, axis=0)).float()
        p_all = torch.from_numpy(np.concatenate(ps, axis=0)).float()
        N_tot = g_all.shape[0]

        model.train()
        for step in range(steps_per_chunk):
            idx = torch.randint(0, N_tot, (batch_sz,))
            gb = g_all[idx].to(dev, non_blocking=True)
            tb = t_all[idx].to(dev, non_blocking=True)
            wb = w_all[idx].to(dev, non_blocking=True)
            pb = p_all[idx].to(dev, non_blocking=True)
            gb, pb = random_d4_augment_batch(gb, pb)

            # Exact Black<->White color-swap augmentation for Freestyle!
            if color_sym:
                sw = torch.rand(batch_sz, device=dev) < 0.5
                if sw.any():
                    g_sw = gb[sw]
                    gb[sw] = torch.where(g_sw == 1, 2, torch.where(g_sw == 2, 1, 0))
                    tb[sw] = 3 - tb[sw]
                    wb[sw] = wb[sw][:, [2, 1, 0]]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pol_l, wdl_l = model(gb, tb)
                pol_l = pol_l.float().masked_fill(gb != 0, -1e9)
                loss_w = -(wb * F.log_softmax(wdl_l.float(), dim=1)).sum(dim=1).mean()
                loss_p = -(pb * F.log_softmax(pol_l, dim=1)).sum(dim=1).mean()
                loss = loss_w + 0.55 * loss_p
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()

        wce, pce, t1, t3 = _eval_val()
        print(
            f"  [{rule_name:9s}] Chunk {ci+1:2d}/{num_chunks} ({N_tot:,} boards) | "
            f"Val WDL_CE={wce:.4f} Pol_CE={pce:.4f} Top1={t1:.2f}% Top3={t3:.2f}% | "
            f"lr={sched.get_last_lr()[0]:.5f} | {time.perf_counter()-t_start:.1f}s",
            flush=True,
        )

    pool.shutdown(wait=False)
    try:
        for f in tmp_dir.glob("*"):
            f.unlink(missing_ok=True)
        tmp_dir.rmdir()
    except Exception:
        pass
    return model


def main() -> int:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    m_ren = train_rule_nnue("renju", "renju15x_label28b", color_sym=False, num_chunks=12, shards_per_chunk=12)
    m_fs = train_rule_nnue("freestyle", "fs15x_label28b", color_sym=True, num_chunks=12, shards_per_chunk=12)

    b_ren = m_ren.pack_bytes()
    b_fs = m_fs.pack_bytes()
    assert len(b_ren) == len(b_fs)
    n_floats = len(b_ren) // 4

    out_path = PROJECT_ROOT / "models" / "apex_nnue_v7.bin"
    header = struct.pack("<4sIIII", b"ANV7", 1, C_DIM, n_floats, 2)
    tmp_out = out_path.with_suffix(".bin.tmp")
    tmp_out.write_bytes(header + b_ren + b_fs)
    tmp_out.replace(out_path)

    # Also sync straight into Android assets!
    and_out = PROJECT_ROOT / "mobile_app" / "android" / "app" / "src" / "main" / "assets" / "models" / "apex_nnue_v7.bin"
    if and_out.parent.is_dir():
        and_out.write_bytes(out_path.read_bytes())

    print(f"\nSaved Dual-Rule ApexNNUE-v7 binary: {out_path} ({out_path.stat().st_size/1024:.1f} KB, {n_floats:,} floats/rule)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
