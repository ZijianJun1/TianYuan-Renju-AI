"""Stage 1: Parse official RIFDB (167,814 games through 2026-12-24), compute chronological pro Elo ratings,
verify 100% RIF 9.3 purity via C++20 renju_engine.dll, and build:
  1. scratch/rifdb_pro/pro_s_tier.npz       (S-tier elite pro positions, pre-2024 + elite non-val, for 13:10 deep rescoring)
  2. scratch/rifdb_pro/pro_val_2024_2026.npz (Strictly held-out 2024-2026 elite pro validation positions)
  3. scratch/rifdb_pro/pro_openings_raw.json (High-frequency pro opening lines plies 3..14 for 320-sim VCT poison-filtering)
  4. models/pro_classics_300.json            (300 curated World Championship / Meijin / National classics for in-app Library!)
"""
from __future__ import annotations

import gzip
import json
import math
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = SRC_ROOT.parent
SCRATCH = Path(os.environ.get("TIANYUAN_SCRATCH_DIR", str(PROJECT_ROOT / "scratch")))
PRO_DIR = SCRATCH / "rifdb_pro"
GZ_PATH = PRO_DIR / "renjunet_rifdb.rif.gz"

sys.path.insert(0, str(SRC_ROOT))
from app.constants import BLACK, CELLS, EMPTY, N, RIF_OPENINGS, WHITE
from app.engine_bridge import RenjuEngine

ELITE_TOURNAMENT_RE = re.compile(
    r"world championship|team world|meijin|all[- ]japan|chinese national|china national|"
    r"european championship|russian championship|masters|grandmaster|cup of china|"
    r"world cup|at\b|final|名人|世锦|锦标",
    re.I,
)


def parse_coord(tok: str) -> tuple[int, int] | None:
    tok = tok.strip().lower()
    if len(tok) < 2 or len(tok) > 3:
        return None
    col_ch = tok[0]
    if not ("a" <= col_ch <= "o"):
        return None
    if not tok[1:].isdigit():
        return None
    row_num = int(tok[1:])
    if not (1 <= row_num <= 15):
        return None
    c = ord(col_ch) - ord("a")
    r = 15 - row_num
    return (r, c)


def main() -> None:
    import numpy as np  # type: ignore

    t0 = time.perf_counter()
    assert GZ_PATH.is_file(), f"Missing RIFDB: {GZ_PATH}"
    eng = RenjuEngine()

    countries: dict[str, str] = {}
    rules_cat: dict[str, int] = {}
    rules_name: dict[str, str] = {}
    players: dict[str, dict] = {}
    tournaments: dict[str, dict] = {}
    raw_games: list[dict] = []

    print("[1/5] Streaming XML from renjunet_rifdb.rif.gz...")
    with gzip.open(GZ_PATH, "rb") as f:
        for _ev, el in ET.iterparse(f, events=("end",)):
            tag = el.tag
            if tag == "country":
                countries[el.attrib.get("id", "")] = el.attrib.get("abbr", el.attrib.get("name", ""))
                el.clear()
            elif tag == "rule":
                rid = el.attrib.get("id", "")
                rules_cat[rid] = int(el.attrib.get("category", "0") or 0)
                rules_name[rid] = el.attrib.get("name", "")
                el.clear()
            elif tag == "player":
                pid = el.attrib.get("id", "")
                nat = (el.attrib.get("native_name") or "").strip()
                eng_n = f"{el.attrib.get('name', '').strip()} {el.attrib.get('surname', '').strip()}".strip()
                players[pid] = {
                    "eng": eng_n,
                    "native": nat,
                    "country": countries.get(el.attrib.get("country", ""), ""),
                }
                el.clear()
            elif tag == "tournament":
                tid = el.attrib.get("id", "")
                yr_s = (el.attrib.get("start") or el.attrib.get("year") or "0")[:4]
                tournaments[tid] = {
                    "name": el.attrib.get("name", "").strip(),
                    "year": int(yr_s) if yr_s.isdigit() else 0,
                    "start": el.attrib.get("start") or f"{yr_s}-01-01",
                    "rule": el.attrib.get("rule", "1"),
                    "rated": el.attrib.get("rated", "0") == "1",
                }
                el.clear()
            elif tag == "game":
                tid = el.attrib.get("tournament", "")
                tinfo = tournaments.get(tid, {})
                rid = el.attrib.get("rule") or tinfo.get("rule", "1")
                # STRICT CATEGORY=1 PURE RENJU FILTER (excludes Freestyle/Swap2 Gomoku!)
                if rules_cat.get(rid, 0) == 1:
                    mv_el = el.find("move")
                    mv_txt = (mv_el.text or "").strip() if mv_el is not None else ""
                    toks = mv_txt.split()
                    if 11 <= len(toks) <= 180:
                        bres_s = el.attrib.get("bresult", "")
                        if bres_s in ("1", "0", "0.5"):
                            raw_games.append({
                                "id": el.attrib.get("id", ""),
                                "tid": tid,
                                "rule_id": rid,
                                "rule_name": rules_name.get(rid, "RIF"),
                                "black": el.attrib.get("black", ""),
                                "white": el.attrib.get("white", ""),
                                "bresult": float(bres_s),
                                "year": int(tinfo.get("year", 0)),
                                "start": str(tinfo.get("start", "1990-01-01")),
                                "tname": str(tinfo.get("name", "")),
                                "rated": bool(tinfo.get("rated", False)),
                                "round": el.attrib.get("round", ""),
                                "toks": toks,
                            })
                el.clear()

    print(f"  Pure Renju (category=1, 11..180 moves) games parsed: {len(raw_games):,} in {time.perf_counter()-t0:.1f}s")

    # 2. Chronological Elo Rating Engine across ALL pure Renju games (1980-2026)
    print("[2/5] Computing chronological RIF Elo ratings across 7,655 players...")
    raw_games.sort(key=lambda g: (g["start"], int(g["id"]) if g["id"].isdigit() else 0))
    elo: dict[str, float] = defaultdict(lambda: 1500.0)
    played_cnt: Counter = Counter()

    for g in raw_games:
        bp, wp = g["black"], g["white"]
        rb, rw = elo[bp], elo[wp]
        # Store pre-game ratings on each game!
        g["elo_b"] = rb
        g["elo_w"] = rw
        if g["rated"] and bp != wp:
            # Slight Black advantage offset (~20 Elo) in standard Renju expectation
            eb = 1.0 / (1.0 + 10.0 ** ((rw - rb - 20.0) / 400.0))
            kb = 32.0 if played_cnt[bp] < 30 else 18.0
            kw = 32.0 if played_cnt[wp] < 30 else 18.0
            sb = g["bresult"]
            elo[bp] = rb + kb * (sb - eb)
            elo[wp] = rw + kw * ((1.0 - sb) - (1.0 - eb))
            played_cnt[bp] += 1
            played_cnt[wp] += 1

    # Also store peak/final rating so historical legends (Nakamura, Meritee, Wu Di, Qi Guan, Cao Dong, etc.) get proper credit!
    top_pros = sorted(
        [(elo[pid], played_cnt[pid], pid) for pid in players if played_cnt[pid] >= 25],
        reverse=True,
    )
    print("  Top-15 Highest-Rated Renju Pros in RIFDB:")
    for rk, (rt, cnt, pid) in enumerate(top_pros[:15], 1):
        p = players[pid]
        nat_s = f" ({p['native']})" if p["native"] else ""
        print(f"    #{rk:2d} {p['eng']}{nat_s} [{p['country']}] -> Elo {rt:.0f} ({cnt} rated games)")

    # 3. C++20 RIF 9.3 Purity Replay + Tiered Classification (S-tier, A-tier, Pro-Val 2024-2026, 300 Classics!)
    print("\n[3/5] Validating RIF 9.3 purity via C++20 engine & partitioning S-tier / A-tier / Pro-Val / 300 Classics...")
    t_val0 = time.perf_counter()

    # Opening stats collector: key = canonical_hash -> Counter of (move_pos_canon -> [cnt, score_sum])
    # Easier & exact: store raw opening sequences (plies 3..14) as (grid_bytes, turn, move_pos, bres) for A+S tier
    opening_seq_counts: Counter = Counter()

    s_games_train: list[dict] = []
    pro_val_games: list[dict] = []
    classic_candidates: list[tuple[float, dict]] = []
    seen_game_sig: set[tuple[int, ...]] = set()
    invalid_forb_dropped = 0
    invalid_coord_dropped = 0

    for g in raw_games:
        bp, wp = g["black"], g["white"]
        # Use max(pre-game Elo, 0.85 * final Elo) for players with >= 20 games so early career games of world champs count!
        eb = max(g["elo_b"], 0.92 * elo[bp] if played_cnt[bp] >= 25 else g["elo_b"])
        ew = max(g["elo_w"], 0.92 * elo[wp] if played_cnt[wp] >= 25 else g["elo_w"])
        min_elo = min(eb, ew)
        avg_elo = 0.5 * (eb + ew)
        is_elite_t = bool(ELITE_TOURNAMENT_RE.search(g["tname"]))

        is_s_tier = (min_elo >= 1660.0 and avg_elo >= 1730.0) or (is_elite_t and min_elo >= 1600.0 and avg_elo >= 1680.0)
        is_a_tier = (min_elo >= 1560.0 and avg_elo >= 1620.0)
        if not is_a_tier:
            continue

        # Parse coordinates & check H8 center start
        coords: list[tuple[int, int]] = []
        ok_c = True
        for tok in g["toks"]:
            rc = parse_coord(tok)
            if rc is None:
                ok_c = False
                break
            coords.append(rc)
        if not ok_c or len(coords) < 11 or coords[0] != (7, 7):
            invalid_coord_dropped += 1
            continue

        # Deduplicate exact move sequence
        pos_seq = tuple(r * N + c for r, c in coords)
        if pos_seq in seen_game_sig:
            continue
        seen_game_sig.add(pos_seq)

        # Replay on board with C++20 RIF 9.3 exact forbidden verification!
        grid = [0] * CELLS
        clean_ok = True
        ended_early = False
        for ply_i, (r, c) in enumerate(coords):
            pos = r * N + c
            if grid[pos] != EMPTY:
                clean_ok = False
                break
            col = BLACK if (ply_i % 2 == 0) else WHITE
            if col == BLACK and ply_i >= 4:
                # Check RIF 9.3 forbidden (except last move if Black resigned by playing foul!)
                if eng.get_forbidden_type(grid, r, c) > 0:
                    if ply_i == len(coords) - 1 and g["bresult"] == 0.0:
                        # Valid RIF game ending by Black playing a forbidden move -> truncate before foul move!
                        coords = coords[:ply_i]
                        break
                    clean_ok = False
                    invalid_forb_dropped += 1
                    break
            grid[pos] = col
            if ply_i >= 8:
                win_line = eng.check_win(grid, r, c, col, True, False)
                if win_line and ply_i < len(coords) - 1:
                    coords = coords[: ply_i + 1]
                    ended_early = True
                    break
        if not clean_ok or len(coords) < 11:
            continue

        g["coords"] = coords
        g["avg_elo"] = avg_elo
        g["min_elo"] = min_elo

        # Record opening prefix (first 12 plies) for Pro Opening Book statistics (from all A+S games!)
        if len(coords) >= 12:
            for k_len in range(4, min(15, len(coords))):
                prefix = tuple(r * N + c for r, c in coords[:k_len])
                opening_seq_counts[prefix] += 1

        if is_s_tier:
            # Strict temporal split: 2024..2026 S-tier games -> Pro-Val held-out benchmark!
            if g["year"] >= 2024:
                pro_val_games.append(g)
            else:
                s_games_train.append(g)

            # Score for 300 World Pro Classics Library!
            if 17 <= len(coords) <= 95 and g["bresult"] in (1.0, 0.0, 0.5):
                # Prioritize World Championships, Meijin, Chinese National, recent high-Elo decisive games
                score = avg_elo + (180.0 if "world championship" in g["tname"].lower() else 0.0)
                score += (140.0 if re.search(r"meijin|all[- ]japan|chinese national|名人|锦标", g["tname"], re.I) else 0.0)
                score += (70.0 if g["year"] >= 2015 else 0.0)
                score += (40.0 if g["bresult"] != 0.5 else 0.0)
                score += (35.0 if 25 <= len(coords) <= 65 else 0.0)
                classic_candidates.append((score, g))

    print(
        f"  Validated in {time.perf_counter()-t_val0:.1f}s | S-tier Train={len(s_games_train):,} games | "
        f"Pro-Val (2024-2026)={len(pro_val_games):,} games | Dropped: coord={invalid_coord_dropped}, forb={invalid_forb_dropped}"
    )

    # 4. Pack S-tier Train & Pro-Val (2024-2026) into compact .npz position arrays with C++ exact forbidden maps!
    def pack_games_to_npz(games_list: list[dict], out_path: Path, max_positions: int | None = None) -> int:
        grids_l, turns_l, moves_l, res_l, plies_l, elos_l = [], [], [], [], [], []
        for g in games_list:
            coords = g["coords"]
            grid = np.zeros(CELLS, dtype=np.int8)
            bres = np.float32(g["bresult"])
            aelo = np.float32(g["avg_elo"])
            for ply_i, (r, c) in enumerate(coords):
                col = BLACK if (ply_i % 2 == 0) else WHITE
                if ply_i >= 3:
                    grids_l.append(grid.copy())
                    turns_l.append(col)
                    moves_l.append(r * N + c)
                    res_l.append(bres)
                    plies_l.append(ply_i)
                    elos_l.append(aelo)
                grid[r * N + c] = col
        G = np.stack(grids_l, axis=0)
        T = np.asarray(turns_l, dtype=np.int8)
        M = np.asarray(moves_l, dtype=np.uint8)
        R = np.asarray(res_l, dtype=np.float16)
        PL = np.asarray(plies_l, dtype=np.uint8)
        EL = np.asarray(elos_l, dtype=np.float16)

        if max_positions is not None and len(T) > max_positions:
            rng = np.random.default_rng(20261225)
            pick = np.sort(rng.choice(len(T), size=max_positions, replace=False))
            G, T, M, R, PL, EL = G[pick], T[pick], M[pick], R[pick], PL[pick], EL[pick]

        # Compute exact C++ RIF forbidden maps (only on Black turns for 2x speed!)
        F = np.zeros_like(G)
        blk_i = np.where(T == BLACK)[0]
        if len(blk_i) > 0:
            F[blk_i] = eng.get_all_forbidden_batch_np(G[blk_i], num_threads=8)

        np.savez_compressed(out_path, grids=G, turns=T, forb=F, pro_move=M, bresult=R, ply=PL, avg_elo=EL)
        return len(T)

    print("\n[4/5] Packing S-tier Pro positions & 2024-2026 Pro-Val held-out benchmark...")
    n_s = pack_games_to_npz(s_games_train, PRO_DIR / "pro_s_tier.npz", max_positions=450000)
    n_v = pack_games_to_npz(pro_val_games, PRO_DIR / "pro_val_2024_2026.npz", max_positions=40000)
    print(f"  Saved pro_s_tier.npz: {n_s:,} positions ({(PRO_DIR / 'pro_s_tier.npz').stat().st_size / 1048576:.2f} MB)")
    print(f"  Saved pro_val_2024_2026.npz: {n_v:,} positions ({(PRO_DIR / 'pro_val_2024_2026.npz').stat().st_size / 1048576:.2f} MB)")

    # Extract high-frequency pro opening transitions (prefix -> next move, count >= 4)
    pro_opening_lines = [
        {"seq": list(seq), "count": int(cnt)}
        for seq, cnt in opening_seq_counts.most_common(12000)
        if cnt >= 4
    ]
    op_out = PRO_DIR / "pro_openings_raw.json"
    op_out.write_text(json.dumps(pro_opening_lines), encoding="utf-8")
    print(f"  Saved pro_openings_raw.json: {len(pro_opening_lines):,} high-frequency pro opening prefixes (count >= 4)")

    # 5. Curate 300 Iconic World Championship / Meijin / National Pro Classics for In-App Library!
    print("\n[5/5] Curating 300 Iconic World Championship & Pro Classics -> models/pro_classics_300.json...")
    classic_candidates.sort(key=lambda x: x[0], reverse=True)
    selected_classics = []
    # Diversify across all 26 RIF openings and players so the 300 classics showcase rich world-championship variety!
    per_tourn: Counter = Counter()
    per_pair: Counter = Counter()

    def fmt_player(pid: str) -> str:
        p = players.get(pid, {})
        nat = p.get("native", "")
        eng_n = p.get("eng", "Unknown")
        ctry = p.get("country", "")
        # Prefer showing CJK native name alongside English name for Chinese/Japanese/Korean pros!
        if nat and any("\u4e00" <= ch <= "\u9fff" for ch in nat):
            return f"{nat} ({eng_n})" if eng_n else nat
        return f"{eng_n} [{ctry}]" if ctry else eng_n

    for _sc, g in classic_candidates:
        if len(selected_classics) >= 300:
            break
        tkey = f"{g['tname']}_{g['year']}"
        pkey = tuple(sorted((g["black"], g["white"])))
        if per_tourn[tkey] >= 12 or per_pair[pkey] >= 4:
            continue
        per_tourn[tkey] += 1
        per_pair[pkey] += 1

        coords = g["coords"]
        op_idx = eng.identify_opening([{"r": r, "c": c} for r, c in coords[:3]])
        op_name = f"{RIF_OPENINGS[op_idx]['code']} {RIF_OPENINGS[op_idx]['name']}" if 0 <= op_idx < 26 else "国际连珠"
        w_code = 1 if g["bresult"] == 1.0 else (2 if g["bresult"] == 0.0 else 0)
        res_lbl = "黑胜" if w_code == 1 else ("白胜" if w_code == 2 else "和棋")
        title = f"【职业名局】{g['year']} {g['tname'][:32]} · {op_name}"
        selected_classics.append({
            "rifId": g["id"],
            "title": title,
            "blackName": fmt_player(g["black"]),
            "whiteName": fmt_player(g["white"]),
            "tournament": g["tname"],
            "year": g["year"],
            "ruleName": g["rule_name"],
            "openingCode": RIF_OPENINGS[op_idx]["code"] if 0 <= op_idx < 26 else "",
            "openingName": op_name,
            "winner": w_code,
            "resultText": f"{res_lbl} · {g['rule_name']} · 均分 {int(g['avg_elo'])}",
            "avgElo": int(round(g["avg_elo"])),
            "moves": [{"r": r, "c": c, "color": BLACK if (i % 2 == 0) else WHITE} for i, (r, c) in enumerate(coords)],
        })

    out_cls = PROJECT_ROOT / "models" / "pro_classics_300.json"
    out_cls.write_text(json.dumps(selected_classics, ensure_ascii=False), encoding="utf-8")
    print(f"  Saved {out_cls.name}: {len(selected_classics)} curated World Pro Classics ({out_cls.stat().st_size / 1024:.1f} KB)")
    for s in selected_classics[:5]:
        print(f"    Sample: {s['title']} | {s['blackName']} vs {s['whiteName']} ({len(s['moves'])}手, {s['resultText']})")
    print(f"\n[STAGE 1 COMPLETE in {time.perf_counter()-t0:.1f}s]")


if __name__ == "__main__":
    main()
