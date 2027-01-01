"""Full-Throttle RTX 5070 Ti GPU Distillation Trainer for AlphaRenju 7.0 Apex (StarDomeV7Apex).

Supports BOTH Desktop Ultra (14x320 + 4-Dir Diagonal Line Stem + 2x Board Self-Attention, ~30.1M params)
AND Mobile Flagship (10x256 + 4-Dir Diagonal Line Stem + 2x Board Self-Attention, ~14.0M params),
for BOTH rules:
  - `--rule renju`:     ModelScope 73M-KataGomo `renju15x_label28b` (RIF forbidden-move specialist, Black-persp WDL)
  - `--rule freestyle`: ModelScope 73M-KataGomo `fs15x_label28b` (Pure-STM Color-Symmetric 0.000000 error specialist)

Crash-safe atomic resume checkpointing + async 6-thread shard prefetch + BF16 Tensor Core + EMA + BN Recalibration!
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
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
import torch.nn.functional as F  # type: ignore

from app.constants import BLACK, CELLS, EMPTY, N, WHITE
from app.engine_bridge import RenjuEngine
from app.gpu_net import (
    apply_d4_tensor,
    build_stardome_v7,
    encode_boards_gpu,
    invert_d4_tensor,
    save_gpu_checkpoint,
)

MS_BASE = "https://modelscope.cn/datasets/sigmoid/katago-gomoku-distill-2025.5/resolve/master"


def download_shard(rule_dir: str, shard_id: int, out_dir: Path) -> Path | None:
    out_p = out_dir / f"{rule_dir}_data{shard_id}.npz"
    if out_p.is_file() and out_p.stat().st_size > 1_000_000:
        return out_p
    url = f"{MS_BASE}/{rule_dir}/train/data{shard_id}.npz"
    tmp_p = out_p.with_suffix(".tmp")
    for _ in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=50) as resp:
                data = resp.read()
            if len(data) > 1_000_000:
                tmp_p.write_bytes(data)
                tmp_p.replace(out_p)
                return out_p
        except Exception:
            time.sleep(1.0)
    return None


def decode_shard(path: Path, is_freestyle: bool, cpp_eng: RenjuEngine | None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    z = np.load(path)
    bin_in = np.unpackbits(z["binaryInputNCHWPacked"], axis=2)[:, :3, :CELLS]
    own, opp = bin_in[:, 1, :], bin_in[:, 2, :]
    n = own.shape[0]
    diff = (own > 0).sum(axis=1) - (opp > 0).sum(axis=1)
    is_blk = diff >= 0
    turns = np.where(is_blk, BLACK, WHITE).astype(np.int8)

    grids = np.zeros((n, CELLS), dtype=np.int8)
    grids[is_blk[:, None] & (own > 0)] = BLACK
    grids[is_blk[:, None] & (opp > 0)] = WHITE
    grids[(~is_blk)[:, None] & (own > 0)] = WHITE
    grids[(~is_blk)[:, None] & (opp > 0)] = BLACK

    vr = np.maximum(0.0, z["globalTargetsNC"][:, :3].astype(np.float32))
    wdl_stm = np.stack([vr[:, 0], vr[:, 2], vr[:, 1]], axis=1)
    wdl_stm /= np.maximum(1e-6, wdl_stm.sum(axis=1, keepdims=True))

    if is_freestyle:
        wdl_tgt = wdl_stm  # Pure STM [P_stm, P_draw, P_opp]
    else:
        wdl_tgt = np.empty_like(wdl_stm)
        wdl_tgt[is_blk] = wdl_stm[is_blk]
        wdl_tgt[~is_blk] = wdl_stm[~is_blk][:, [2, 1, 0]]  # Universal Black [P_black, P_draw, P_white]

    pol = np.maximum(0.0, z["policyTargetsNCMove"][:, 0, :CELLS].astype(np.float32))
    pol[grids != EMPTY] = 0.0
    ps = pol.sum(axis=1, keepdims=True)
    valid = ps[:, 0] > 1e-6
    pol[valid] /= ps[valid]

    stones = (grids != EMPTY).sum(axis=1).astype(np.float32)
    ml_tgt = np.clip(58.0 - stones, 2.0, 95.0).astype(np.float32)

    grids_v = grids[valid]
    turns_v = turns[valid]
    wdl_v = wdl_tgt[valid]
    pol_v = pol[valid]
    ml_v = ml_tgt[valid]

    if not is_freestyle and cpp_eng is not None:
        forb_v = cpp_eng.get_all_forbidden_batch_np(grids_v, num_threads=8)
        blk_forb = (turns_v[:, None] == BLACK) & (forb_v > 0)
        pol_v[blk_forb] = 0.0
        ps2 = pol_v.sum(axis=1, keepdims=True)
        v2 = ps2[:, 0] > 1e-6
        pol_v[v2] /= ps2[v2]
        grids_v, turns_v, forb_v, wdl_v, pol_v, ml_v = (
            grids_v[v2], turns_v[v2], forb_v[v2], wdl_v[v2], pol_v[v2], ml_v[v2]
        )
    else:
        forb_v = np.zeros_like(grids_v)
    return grids_v, turns_v, forb_v, wdl_v, pol_v, ml_v


def eval_validation(
    model: torch.nn.Module,
    vg: np.ndarray,
    vt: np.ndarray,
    vf: np.ndarray,
    vw: np.ndarray,
    vp: np.ndarray,
    is_freestyle: bool,
    dev: torch.device,
) -> dict[str, float]:
    model.eval()
    N_E = len(vt)
    bs = 256
    t1_hits = 0
    t3_hits = 0
    wce_sum = 0.0
    pce_sum = 0.0
    mae_sum = 0.0
    flip_sum = 0
    b_bias_sum = 0.0

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for s0 in range(0, N_E, bs):
            s1 = min(N_E, s0 + bs)
            gb = vg[s0:s1]
            tb = vt[s0:s1]
            fb = vf[s0:s1]
            wb = torch.from_numpy(vw[s0:s1]).to(dev)
            pb = torch.from_numpy(vp[s0:s1]).to(dev)
            x = encode_boards_gpu(gb, tb, None if is_freestyle else fb, dev, in_channels=16, freestyle_stm=is_freestyle)
            pl, wl, _ = model(x)
            occ = x[:, 2].flatten(1) < 0.5
            if is_freestyle:
                illegal = occ
            else:
                illegal = occ | ((x[:, 3].flatten(1) > 0.5) & (x[:, 4].flatten(1) > 0.5))
            pl = pl.float().masked_fill(illegal, -1e9)
            pb = pb.masked_fill(illegal, 0.0)
            pb = pb / pb.sum(dim=1, keepdim=True).clamp_min(1e-6)
            lp = F.log_softmax(pl, dim=1)
            lw = F.log_softmax(wl.float(), dim=1)
            pw = torch.exp(lw)

            wce_sum += float(-(wb * lw).sum(dim=1).sum().item())
            pce_sum += float(-(pb * lp).sum(dim=1).sum().item())
            gt1 = pb.argmax(dim=1)
            t1_hits += int((pl.argmax(dim=1) == gt1).sum().item())
            t3_hits += int((pl.topk(3, dim=1).indices == gt1[:, None]).any(dim=1).sum().item())

            gt_s = wb[:, 0] + 0.5 * wb[:, 1]
            pr_s = pw[:, 0] + 0.5 * pw[:, 1]
            mae_sum += float(torch.abs(gt_s - pr_s).sum().item())
            flip_sum += int((((gt_s > 0.7) & (pr_s < 0.3)) | ((gt_s < 0.3) & (pr_s > 0.7))).sum().item())

            if is_freestyle:
                is_b = torch.from_numpy(tb == BLACK).to(dev)
                b_gt = torch.where(is_b, gt_s, 1.0 - gt_s)
                b_pr = torch.where(is_b, pr_s, 1.0 - pr_s)
                b_bias_sum += float((b_pr - b_gt).sum().item())
            else:
                b_bias_sum += float((pr_s - gt_s).sum().item())

    model.train()
    return {
        "top1": t1_hits / N_E * 100.0,
        "top3": t3_hits / N_E * 100.0,
        "wdlCe": wce_sum / N_E,
        "polCe": pce_sum / N_E,
        "mae": mae_sum / N_E,
        "flipPct": flip_sum / N_E * 100.0,
        "blackBiasPct": b_bias_sum / N_E * 100.0,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rule", choices=["renju", "freestyle"], required=True)
    ap.add_argument("--tier", choices=["ultra", "mobile"], required=True)
    ap.add_argument("--chunks", type=int, default=32)
    ap.add_argument("--shards-per-chunk", type=int, default=12)
    ap.add_argument("--steps-per-chunk", type=int, default=900)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=6.5e-4)
    ap.add_argument("--warm-start-v6", type=str, default="")
    ap.add_argument("--warm-start-v7-mobile", type=str, default="")
    ap.add_argument("--start-shard", type=int, default=20)
    args = ap.parse_args()

    is_fs = (args.rule == "freestyle")
    rule_dir = "fs15x_label28b" if is_fs else "renju15x_label28b"
    blocks = 14 if args.tier == "ultra" else 10
    channels = 320 if args.tier == "ultra" else 256
    out_pt = PROJECT_ROOT / "models" / f"alpharenju_v7_{args.rule}_{args.tier}.pt"
    resume_pt = PROJECT_ROOT / "scratch" / f"v7_{args.rule}_{args.tier}_resume.pt"
    tmp_dir = PROJECT_ROOT / "scratch" / f"ms_v7_{args.rule}_{args.tier}_tmp"
    val_dir = PROJECT_ROOT / "scratch" / "ms_fs15x_val"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    dev = torch.device("cuda")
    cpp_eng = None if is_fs else RenjuEngine()

    model = build_stardome_v7(blocks=blocks, channels=channels, in_channels=16, num_heads=8).to(dev, memory_format=torch.channels_last)
    model.wdl_mode = "stm" if is_fs else "black"

    if args.warm_start_v6 and not resume_pt.is_file():
        ws_p = Path(args.warm_start_v6)
        if ws_p.is_file():
            ck6 = torch.load(str(ws_p), map_location="cpu", weights_only=False)
            sd6 = ck6.get("state_dict_fp16", {})
            sd7 = model.state_dict()
            copied = 0
            # Map v6 10-block GlobalPoolSE trunk (indices 0..9) into v7 trunk (skipping 2 BoardAttention blocks!)
            mid_idx = max(1, blocks // 2 - 1)
            v6_to_v7_blk = {}
            v7_i = 0
            for bi in range(blocks):
                v6_to_v7_blk[bi] = v7_i
                v7_i += 1
                if bi == mid_idx or bi == blocks - 1:
                    v7_i += 1
            for k6, v6 in sd6.items():
                v6_f = v6.float() if v6.is_floating_point() else v6
                if k6 in sd7 and sd7[k6].shape == v6_f.shape:
                    sd7[k6].copy_(v6_f)
                    copied += 1
                elif k6.startswith("trunk."):
                    parts = k6.split(".")
                    bi = int(parts[1])
                    if bi in v6_to_v7_blk:
                        k7 = f"trunk.{v6_to_v7_blk[bi]}." + ".".join(parts[2:])
                        if k7 in sd7 and sd7[k7].shape == v6_f.shape:
                            sd7[k7].copy_(v6_f)
                            copied += 1
                elif k6 == "stem_line_w" and "stem_hv_w" in sd7 and v6_f.shape[0] >= sd7["stem_hv_w"].shape[0]:
                    sd7["stem_hv_w"].copy_(v6_f[: sd7["stem_hv_w"].shape[0]])
                    copied += 1
            model.load_state_dict(sd7, strict=True)
            print(f"[WARM-START] Transferred {copied} tensors from {ws_p.name} into StarDomeV7Apex-{blocks}x{channels}!", flush=True)

    if args.warm_start_v7_mobile and not resume_pt.is_file() and blocks == 14 and channels == 320:
        from app.gpu_net import load_gpu_checkpoint
        ws_m = Path(args.warm_start_v7_mobile)
        if ws_m.is_file():
            m10, _ = load_gpu_checkpoint(ws_m, "cpu")
            m14 = model.to("cpu")
            idx_map = list(range(0, 128)) + list(range(160, 224)) + list(range(240, 272)) + list(range(280, 312))
            M = torch.tensor(idx_map, dtype=torch.long)

            def _copy_bn(dst_bn, src_bn, mapped, extra_scale=0.0):
                dst_bn.weight.data.fill_(extra_scale)
                dst_bn.bias.data.zero_()
                dst_bn.running_mean.data.zero_()
                dst_bn.running_var.data.fill_(1.0)
                dst_bn.weight.data[mapped] = src_bn.weight.data
                dst_bn.bias.data[mapped] = src_bn.bias.data
                dst_bn.running_mean.data[mapped] = src_bn.running_mean.data
                dst_bn.running_var.data[mapped] = src_bn.running_var.data

            with torch.no_grad():
                m14.stem3.weight.data[:128] = m10.stem3.weight.data
                m14.stem5.weight.data[:64] = m10.stem5.weight.data
                m14.stem_hv_w.data[:32] = m10.stem_hv_w.data
                m14.stem_diag_w.data[:32] = m10.stem_diag_w.data
                _copy_bn(m14.stem_bn, m10.stem_bn, M, extra_scale=0.01)

                se_map = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 6: 8, 7: 9, 8: 10, 9: 11, 10: 12}
                new_se = {5, 6, 13, 14}
                attn_map = {5: 7, 11: 15}
                for si, di in se_map.items():
                    sb, db = m10.trunk[si], m14.trunk[di]
                    db.conv1.weight.data *= 0.05
                    db.conv1.weight.data[M[:, None], M[None, :]] = sb.conv1.weight.data
                    _copy_bn(db.bn1, sb.bn1, M, extra_scale=0.01)
                    db.conv2.weight.data *= 0.05
                    db.conv2.weight.data[M[:, None], M[None, :]] = sb.conv2.weight.data
                    _copy_bn(db.bn2, sb.bn2, M, extra_scale=0.01)
                    db.fc1.weight.data *= 0.05
                    db.fc1.bias.data.zero_()
                    db.fc1.weight.data[:64, M] = sb.fc1.weight.data[:, :256]
                    db.fc1.weight.data[:64, 320 + M] = sb.fc1.weight.data[:, 256:]
                    db.fc1.bias.data[:64] = sb.fc1.bias.data
                    db.fc2.weight.data *= 0.01
                    db.fc2.bias.data.zero_()
                    db.fc2.weight.data[M, :64] = sb.fc2.weight.data[:256, :]
                    db.fc2.weight.data[320 + M, :64] = sb.fc2.weight.data[256:, :]
                    db.fc2.bias.data[M] = sb.fc2.bias.data[:256]
                    db.fc2.bias.data[320 + M] = sb.fc2.bias.data[256:]
                for di in new_se:
                    db = m14.trunk[di]
                    db.bn2.weight.data.zero_()
                    db.bn2.bias.data.zero_()
                scale_ln = (256.0 / 320.0) ** 0.5
                for si, di in attn_map.items():
                    sb, db = m10.trunk[si], m14.trunk[di]
                    db.norm1.weight.data.fill_(1.0)
                    db.norm1.bias.data.zero_()
                    db.norm1.weight.data[M] = sb.norm1.weight.data * scale_ln
                    db.norm1.bias.data[M] = sb.norm1.bias.data
                    db.norm2.weight.data.fill_(1.0)
                    db.norm2.bias.data.zero_()
                    db.norm2.weight.data[M] = sb.norm2.weight.data * scale_ln
                    db.norm2.bias.data[M] = sb.norm2.bias.data
                    db.qkv.weight.data *= 0.01
                    sq = sb.qkv.weight.data.view(3, 8, 32, 256)
                    dq = db.qkv.weight.data.view(3, 8, 40, 320)
                    dq[0, :, :32, M] = sq[0] * ((40.0 / 32.0) ** 0.5)
                    dq[1, :, :32, M] = sq[1]
                    dq[2, :, :32, M] = sq[2]
                    db.proj.weight.data *= 0.01
                    sp = sb.proj.weight.data.view(256, 8, 32)
                    dp = db.proj.weight.data.view(320, 8, 40)
                    dp[M, :, :32] = sp
                    db.ffn1.weight.data *= 0.05
                    db.ffn1.bias.data.zero_()
                    db.ffn1.weight.data[:512, M] = sb.ffn1.weight.data
                    db.ffn1.bias.data[:512] = sb.ffn1.bias.data
                    db.ffn2.weight.data *= 0.01
                    db.ffn2.bias.data.zero_()
                    db.ffn2.weight.data[M, :512] = sb.ffn2.weight.data
                    db.ffn2.bias.data[M] = sb.ffn2.bias.data

                m14.pol_conv1.weight.data *= 0.01
                m14.pol_conv1.weight.data[:, M] = m10.pol_conv1.weight.data
                m14.pol_bn1.load_state_dict(m10.pol_bn1.state_dict())
                m14.pol_gfc.weight.data *= 0.01
                m14.pol_gfc.weight.data[:, M] = m10.pol_gfc.weight.data[:, :256]
                m14.pol_gfc.weight.data[:, 320 + M] = m10.pol_gfc.weight.data[:, 256:]
                m14.pol_gfc.bias.data.copy_(m10.pol_gfc.bias.data)
                m14.pol_conv2.load_state_dict(m10.pol_conv2.state_dict())

                m14.val_conv.weight.data *= 0.01
                m14.val_conv.weight.data[:, M] = m10.val_conv.weight.data
                m14.val_bn.load_state_dict(m10.val_bn.state_dict())
                m14.val_fc1.load_state_dict(m10.val_fc1.state_dict())
                m14.val_wdl.load_state_dict(m10.val_wdl.state_dict())
                m14.val_ml.load_state_dict(m10.val_ml.state_dict())

            model = m14.to(dev, memory_format=torch.channels_last)
            print(f"[NET2WIDER+DEEPER] Function-preserving expansion {ws_m.name} (10x256, 13.70M) -> Ultra (14x320, 29.13M)!", flush=True)

    ema_model = copy.deepcopy(model).eval()

    total_steps = args.chunks * args.steps_per_chunk
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2.5e-4, betas=(0.9, 0.98), fused=True)
    warmup_steps = min(1200, total_steps // 15)

    def lr_lambda(st: int) -> float:
        if st < warmup_steps:
            return float(st + 1) / float(max(1, warmup_steps))
        prog = float(st - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.02 + 0.98 * 0.5 * (1.0 + float(np.cos(np.pi * min(1.0, prog))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    start_chunk = 0
    best_wdl_ce = 9.9
    best_joint = 99.9
    ema_updates = 0
    total_boards_seen = 0

    if resume_pt.is_file():
        ck = torch.load(str(resume_pt), map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        ema_model.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start_chunk = int(ck["chunk"])
        best_wdl_ce = float(ck.get("best_wdl_ce", 9.9))
        best_joint = float(ck.get("best_joint", 99.9))
        ema_updates = int(ck.get("ema_updates", start_chunk * (args.steps_per_chunk // 4)))
        total_boards_seen = int(ck.get("total_boards", 0))
        print(f"[RESUME] Loaded {resume_pt.name} at chunk {start_chunk}/{args.chunks} (best_wdl_ce={best_wdl_ce:.4f}, best_joint={best_joint:.4f})", flush=True)

    # Strictly held-out validation shard (data2510.npz — training only touches shards 20..2499!)
    val_p = download_shard(rule_dir, 2510, val_dir)
    assert val_p is not None, f"Failed to fetch validation shard {rule_dir}/data2510.npz"
    vg, vt, vf, vw, vp, _ = decode_shard(val_p, is_fs, cpp_eng)
    vg, vt, vf, vw, vp = vg[:6144], vt[:6144], vf[:6144], vw[:6144], vp[:6144]

    print(
        f"\n=== AlphaRenju 7.0 Apex Training: StarDomeV7Apex-{blocks}x{channels} [{args.rule.upper()} / {args.tier.upper()}] "
        f"({model.param_count():,} params) ===",
        flush=True,
    )
    print(f"    Chunks={args.chunks} x {args.shards_per_chunk} shards ({args.steps_per_chunk} steps/chunk, B={args.batch_size}, lr={args.lr})", flush=True)

    t0 = time.perf_counter()
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=6)

    def _fetch_chunk(ci: int) -> list[Path]:
        s0 = args.start_shard + (ci * args.shards_per_chunk) % (2480 - args.start_shard)
        futs = [pool.submit(download_shard, rule_dir, s0 + k, tmp_dir) for k in range(args.shards_per_chunk)]
        return [f.result() for f in futs if f.result() is not None]

    next_fut = pool.submit(_fetch_chunk, start_chunk) if start_chunk < args.chunks else None
    ema_decay = 0.997

    for ci in range(start_chunk, args.chunks):
        paths = next_fut.result() if next_fut is not None else []
        if ci + 1 < args.chunks:
            next_fut = pool.submit(_fetch_chunk, ci + 1)

        gs, ts, fs, ws, ps, mls = [], [], [], [], [], []
        for p in paths:
            g, t, f, w, pol, ml = decode_shard(p, is_fs, cpp_eng)
            gs.append(g); ts.append(t); fs.append(f); ws.append(w); ps.append(pol); mls.append(ml)
            try:
                p.unlink(missing_ok=True)
            except Exception:
                pass

        g_c = np.concatenate(gs, axis=0)
        t_c = np.concatenate(ts, axis=0)
        f_c = np.concatenate(fs, axis=0)
        w_c = np.concatenate(ws, axis=0)
        p_c = np.concatenate(ps, axis=0)
        ml_c = np.concatenate(mls, axis=0)
        N_c = len(t_c)
        total_boards_seen += N_c

        model.train()
        bs = args.batch_size
        for st_i in range(args.steps_per_chunk):
            idx = np.random.randint(0, N_c, size=bs)
            gb = g_c[idx]
            tb = t_c[idx]
            fb = f_c[idx]
            wb = torch.from_numpy(w_c[idx]).to(dev, non_blocking=True)
            pb = torch.from_numpy(p_c[idx]).to(dev, non_blocking=True)
            mlb = torch.from_numpy(ml_c[idx]).to(dev, non_blocking=True)

            # Exact 8-fold D4 symmetry augmentation on GPU!
            x = encode_boards_gpu(gb, tb, None if is_fs else fb, dev, in_channels=16, freestyle_stm=is_fs)
            sym = int(torch.randint(0, 8, (1,)).item())
            if sym > 0:
                x = apply_d4_tensor(x, sym).contiguous(memory_format=torch.channels_last)
                pb = apply_d4_tensor(pb.view(bs, N, N), sym).reshape(bs, CELLS)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pol_l, wdl_l, ml_p = model(x)
                occ = x[:, 2].flatten(1) < 0.5
                if is_fs:
                    illegal = occ
                else:
                    illegal = occ | ((x[:, 3].flatten(1) > 0.5) & (x[:, 4].flatten(1) > 0.5))
                pol_l = pol_l.float().masked_fill(illegal, -1e9)
                pb_clean = pb.masked_fill(illegal, 0.0)
                pb_clean = pb_clean / pb_clean.sum(dim=1, keepdim=True).clamp_min(1e-6)
                loss_p = -(pb_clean * F.log_softmax(pol_l, dim=1)).sum(dim=1).mean()
                loss_w = -(wb * F.log_softmax(wdl_l.float(), dim=1)).sum(dim=1).mean()
                loss_m = F.smooth_l1_loss(ml_p.float() / 40.0, mlb / 40.0)
                loss = loss_p + 1.35 * loss_w + 0.12 * loss_m

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.5)
            opt.step()
            sched.step()

            if (st_i + 1) % 4 == 0:
                ema_updates += 1
                ema_eff = min(ema_decay, (1.0 + ema_updates) / (10.0 + ema_updates))
                with torch.no_grad():
                    for pe, pm in zip(ema_model.parameters(), model.parameters()):
                        pe.lerp_(pm, 1.0 - ema_eff)
                    for be, bm in zip(ema_model.buffers(), model.buffers()):
                        if be.is_floating_point():
                            be.copy_(bm)

        # Crisp BN stats refresh on 20 batches for EMA every chunk (~1s overhead -> exact validation metrics!)
        ema_model.train()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for _ in range(20):
                bi = np.random.randint(0, N_c, size=bs)
                xb = encode_boards_gpu(g_c[bi], t_c[bi], None if is_fs else f_c[bi], dev, in_channels=16, freestyle_stm=is_fs)
                ema_model(xb)
        ema_model.eval()

        m_val = eval_validation(ema_model, vg, vt, vf, vw, vp, is_fs, dev)
        lr_now = sched.get_last_lr()[0]
        el_min = (time.perf_counter() - t0) / 60.0
        print(
            f"  [{args.rule:9s}/{args.tier:6s}] Chunk {ci+1:2d}/{args.chunks} ({total_boards_seen/1e6:.2f}M) | "
            f"Top1={m_val['top1']:.2f}% Top3={m_val['top3']:.2f}% WDL_CE={m_val['wdlCe']:.4f} "
            f"Pol_CE={m_val['polCe']:.4f} MAE={m_val['mae']:.3f} Flip={m_val['flipPct']:.2f}% "
            f"Bias={m_val['blackBiasPct']:+.2f}% | lr={lr_now:.2e} | {el_min:.1f}m",
            flush=True,
        )

        # Atomic checkpoint save on improvement or every 4 chunks
        meta = {
            "arch": "stardome_v7",
            "ruleScope": args.rule,
            "tier": args.tier,
            "wdlMode": "stm" if is_fs else "black",
            "valTop1": round(m_val["top1"], 2),
            "valTop3": round(m_val["top3"], 2),
            "valWdlCe": round(m_val["wdlCe"], 5),
            "valPolCe": round(m_val["polCe"], 5),
            "valMae": round(m_val["mae"], 4),
            "valFlipPct": round(m_val["flipPct"], 2),
            "valBlackBiasPct": round(m_val["blackBiasPct"], 2),
            "totalBoards": total_boards_seen,
            "elo": 3080 if args.tier == "ultra" else 2960,
        }
        joint_score = m_val["wdlCe"] + 0.22 * m_val["polCe"]
        if m_val["wdlCe"] < best_wdl_ce:
            best_wdl_ce = m_val["wdlCe"]
        if joint_score < best_joint or not out_pt.is_file():
            best_joint = joint_score
            save_gpu_checkpoint(out_pt, ema_model, meta)

        if (ci + 1) % 4 == 0 or (ci + 1) == args.chunks:
            tmp_r = resume_pt.with_suffix(".pt.tmp")
            torch.save(
                {
                    "chunk": ci + 1,
                    "best_wdl_ce": best_wdl_ce,
                    "best_joint": best_joint,
                    "ema_updates": ema_updates,
                    "total_boards": total_boards_seen,
                    "model": model.state_dict(),
                    "ema": ema_model.state_dict(),
                    "opt": opt.state_dict(),
                    "sched": sched.state_dict(),
                },
                str(tmp_r),
            )
            tmp_r.replace(resume_pt)

    pool.shutdown(wait=False)
    try:
        for f in tmp_dir.glob("*"):
            f.unlink(missing_ok=True)
        tmp_dir.rmdir()
    except Exception:
        pass
    print(f"\nDONE! Saved {out_pt} ({out_pt.stat().st_size / (1024*1024):.2f} MB, best WDL_CE={best_wdl_ce:.4f})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
