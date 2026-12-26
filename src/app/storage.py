"""Local persistence: atomic model checkpoints, SQLite game library, SGF I/O, and PNG poster export."""
from __future__ import annotations

import json
import re
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from .constants import BLACK, COL_CHARS, N, RIF_OPENINGS, V4_WEIGHT_COUNT, WHITE, coord_to_str, str_to_coord
from .engine_bridge import decode_weights_b64


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


class ModelStore:
    """Manages AlphaRenju 4.0 MixNet-dwconv3x3 pretrained baseline, active champion, Gen-10 anchor archive & book."""

    def __init__(self, models_dir: Path, factory_fallback: Path | None = None) -> None:
        self.models_dir = models_dir
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir = self.models_dir / "checkpoints_v4"
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.factory_path = self.models_dir / "alpharenju_v4_pretrained.json"
        self.latest_path = self.models_dir / "alpharenju_v4_latest.json"
        if not self.factory_path.is_file() and factory_fallback and factory_fallback.is_file():
            self.factory_path.write_text(factory_fallback.read_text(encoding="utf-8"), encoding="utf-8")

    def load_factory(self) -> dict[str, Any]:
        with self.factory_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def load_latest_or_factory(self) -> tuple[dict[str, Any], dict[str, Any]]:
        factory = self.load_factory()
        if self.latest_path.is_file():
            try:
                with self.latest_path.open("r", encoding="utf-8") as f:
                    latest = json.load(f)
                ok, _ = self.validate_model_json(latest)
                if ok:
                    return latest, factory
            except Exception:
                pass
        return factory, factory

    def save_latest(self, payload: dict[str, Any], snapshot_if_promoted: bool = False) -> Path:
        text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        _atomic_write_text(self.latest_path, text)
        if snapshot_if_promoted:
            gen = int(payload.get("generation", 0))
            elo = int(payload.get("latestElo", 1500))
            if gen > 0 and (gen == 1 or elo >= 1300):
                snap = self.checkpoints_dir / f"v4_gen{gen:04d}_elo{elo}.json"
                _atomic_write_text(snap, text)
                self._prune_checkpoints(keep=40)
        return self.latest_path

    def _prune_checkpoints(self, keep: int = 40) -> None:
        snaps = sorted(self.checkpoints_dir.glob("v4_gen*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        if len(snaps) <= keep:
            return
        # Always protect the highest-Elo peak & every 5th-generation milestone from pruning!
        protected: set[Path] = set(snaps[:keep])
        best_elo = -1
        best_path: Path | None = None
        for p in snaps:
            m = re.search(r"v4_gen(\d+)_elo(\d+)", p.stem)
            if not m:
                continue
            g, e = int(m.group(1)), int(m.group(2))
            if g > 0 and g % 5 == 0:
                protected.add(p)
            if e > best_elo:
                best_elo = e
                best_path = p
        if best_path is not None:
            protected.add(best_path)
        for old in snaps:
            if old in protected:
                continue
            try:
                old.unlink()
            except OSError:
                pass

    def find_anchor10_model(self, current_gen: int, fallback_data: dict[str, Any]) -> tuple[int, int, str]:
        """Resolve the exact Gen-(max(0, current_gen - 10)) anchor (gen, elo, weightsB64)."""
        target_gen = max(0, current_gen - 10)
        if target_gen == 0:
            gen0_b64 = str(fallback_data.get("gen0WeightsB64", ""))
            gen0_elo = int(fallback_data.get("gen0Elo", fallback_data.get("latestElo", 2322)))
            return 0, gen0_elo, gen0_b64

        best_match: tuple[int, int, str] | None = None
        candidates: list[Path] = list(self.checkpoints_dir.glob("v4_gen*.json"))
        if self.factory_path.is_file():
            candidates.append(self.factory_path)

        for p in candidates:
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                g = int(data.get("generation", -1))
                w_b64 = data.get("weightsB64", "")
                if not w_b64 or g < 0:
                    continue
                if g == target_gen:
                    return g, int(data.get("latestElo", 1500)), str(w_b64)
                if g < target_gen:
                    if best_match is None or g > best_match[0]:
                        best_match = (g, int(data.get("latestElo", 1500)), str(w_b64))
            except Exception:
                continue

        # Also check embedded rolling history snapshots inside fallback_data
        embedded = fallback_data.get("genSnapshots") or []
        for item in embedded:
            try:
                g = int(item.get("gen", -1))
                w_b64 = str(item.get("weightsB64", ""))
                if not w_b64:
                    continue
                if g == target_gen:
                    return g, int(item.get("elo", 1500)), w_b64
                if g <= target_gen and (best_match is None or g > best_match[0]):
                    best_match = (g, int(item.get("elo", 1500)), w_b64)
            except Exception:
                continue

        if best_match is not None:
            return best_match
        return 0, 1500, str(fallback_data.get("gen0WeightsB64", ""))

    def list_checkpoints(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        if self.factory_path.is_file():
            try:
                fdata = json.loads(self.factory_path.read_text(encoding="utf-8"))
                fgen = int(fdata.get("generation", 1))
                felo = int(fdata.get("latestElo", 1900))
                fgames = int(fdata.get("totalTrainedGames", 0))
                items.append({
                    "id": "factory_v4",
                    "name": f"73M 蒸馏初代基线 (Gen-{fgen} · Elo {felo})",
                    "path": str(self.factory_path),
                    "generation": fgen,
                    "elo": felo,
                    "games": fgames,
                })
            except Exception:
                pass
        for p in sorted(self.checkpoints_dir.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                gen = int(data.get("generation", 0))
                elo = int(data.get("latestElo", 1500))
                games = int(data.get("totalTrainedGames", 0))
                items.append({
                    "id": p.stem,
                    "name": f"v4.0 Gen-{gen} · Elo {elo} ({games}局)",
                    "path": str(p),
                    "generation": gen,
                    "elo": elo,
                    "games": games,
                })
            except Exception:
                continue
        return items

    @staticmethod
    def validate_model_json(data: dict[str, Any]) -> tuple[bool, str]:
        if not isinstance(data, dict):
            return False, "模型格式无效：JSON 顶层必须是对象"
        w_b64 = data.get("weightsB64")
        if isinstance(w_b64, str) and w_b64:
            try:
                raw = decode_weights_b64(w_b64)
                if len(raw) == V4_WEIGHT_COUNT * 4:
                    return True, ""
            except Exception as exc:
                return False, f"v4.0 权重解码失败：{exc}"
        weights = data.get("weights")
        if isinstance(weights, list) and len(weights) == V4_WEIGHT_COUNT:
            return True, ""
        if "trainedNet" in data or "wLin" in data or (isinstance(weights, list) and len(weights) in (10088, 76792)):
            return False, "检测到旧版 AlphaRenju (v1/v3/v3.5) 存档，当前引擎已升级为 AlphaRenju 4.0 MixNet-dwconv3x3 (130,042 参数)，无法直接载入旧版权重"
        return False, f"模型格式无效：期望 AlphaRenju 4.0 ({V4_WEIGHT_COUNT} 参数) 权重"


class RecordLibrary:
    """SQLite local archive for finished games, post-game analysis, SGF I/O, and PNG posters."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    rule_preset TEXT NOT NULL,
                    opening_code TEXT NOT NULL DEFAULT '',
                    opening_name TEXT NOT NULL DEFAULT '',
                    black_name TEXT NOT NULL,
                    white_name TEXT NOT NULL,
                    winner INTEGER NOT NULL,
                    win_reason TEXT NOT NULL,
                    move_count INTEGER NOT NULL,
                    moves_json TEXT NOT NULL,
                    analysis_json TEXT NOT NULL DEFAULT '[]',
                    starred INTEGER NOT NULL DEFAULT 0,
                    notes TEXT NOT NULL DEFAULT ''
                )
            """)
            conn.commit()

    def save_record(self, rec: dict[str, Any]) -> int:
        now = rec.get("createdAt") or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO records (
                    created_at, mode, rule_preset, opening_code, opening_name,
                    black_name, white_name, winner, win_reason, move_count,
                    moves_json, analysis_json, starred, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    str(rec.get("mode", "pvai")),
                    str(rec.get("rulePreset", "rif_standard")),
                    str(rec.get("openingCode", "")),
                    str(rec.get("openingName", "")),
                    str(rec.get("blackName", "黑方")),
                    str(rec.get("whiteName", "白方")),
                    int(rec.get("winner", 0)),
                    str(rec.get("winReason", "")),
                    int(len(rec.get("moves", []))),
                    json.dumps(rec.get("moves", []), ensure_ascii=False),
                    json.dumps(rec.get("analysis", []), ensure_ascii=False),
                    1 if rec.get("starred") else 0,
                    str(rec.get("notes", "")),
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def update_record(self, record_id: int, rec: dict[str, Any]) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE records
                SET created_at = ?, mode = ?, rule_preset = ?, opening_code = ?, opening_name = ?,
                    black_name = ?, white_name = ?, winner = ?, win_reason = ?, move_count = ?,
                    moves_json = ?, analysis_json = ?
                WHERE id = ?
                """,
                (
                    rec.get("createdAt") or datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    str(rec.get("mode", "pvai")),
                    str(rec.get("rulePreset", "rif_standard")),
                    str(rec.get("openingCode", "")),
                    str(rec.get("openingName", "")),
                    str(rec.get("blackName", "黑方")),
                    str(rec.get("whiteName", "白方")),
                    int(rec.get("winner", 0)),
                    str(rec.get("winReason", "")),
                    int(len(rec.get("moves", []))),
                    json.dumps(rec.get("moves", []), ensure_ascii=False),
                    json.dumps(rec.get("analysis", []), ensure_ascii=False),
                    int(record_id),
                ),
            )
            conn.commit()
            return cur.rowcount > 0

    def update_analysis(self, record_id: int, analysis: list[dict[str, Any]]) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE records SET analysis_json = ? WHERE id = ?",
                (json.dumps(analysis, ensure_ascii=False), int(record_id)),
            )
            conn.commit()

    def toggle_star(self, record_id: int) -> bool:
        with self._connect() as conn:
            row = conn.execute("SELECT starred FROM records WHERE id = ?", (int(record_id),)).fetchone()
            if not row:
                return False
            new_val = 0 if row["starred"] else 1
            conn.execute("UPDATE records SET starred = ? WHERE id = ?", (new_val, int(record_id)))
            conn.commit()
            return bool(new_val)

    def delete_record(self, record_id: int) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM records WHERE id = ?", (int(record_id),))
            conn.commit()

    def list_records(self, query: str = "", starred_only: bool = False, category: str = "all", limit: int = 350) -> list[dict[str, Any]]:
        sql = "SELECT * FROM records WHERE 1=1"
        params: list[Any] = []
        if starred_only:
            sql += " AND starred = 1"
        if category == "pro":
            sql += " AND mode = 'pro_classic'"
        elif category == "mine":
            sql += " AND mode != 'pro_classic'"
        if query.strip():
            q = f"%{query.strip()}%"
            sql += " AND (opening_name LIKE ? OR opening_code LIKE ? OR black_name LIKE ? OR white_name LIKE ? OR win_reason LIKE ?)"
            params.extend([q, q, q, q, q])
        sql += " ORDER BY CASE WHEN mode = 'pro_classic' THEN 1 ELSE 0 END ASC, id DESC LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        result = []
        for r in rows:
            try:
                moves = json.loads(r["moves_json"])
            except Exception:
                moves = []
            try:
                analysis = json.loads(r["analysis_json"])
            except Exception:
                analysis = []
            result.append({
                "id": int(r["id"]),
                "createdAt": r["created_at"],
                "mode": r["mode"],
                "rulePreset": r["rule_preset"],
                "openingCode": r["opening_code"],
                "openingName": r["opening_name"],
                "blackName": r["black_name"],
                "whiteName": r["white_name"],
                "winner": int(r["winner"]),
                "winReason": r["win_reason"],
                "moveCount": int(r["move_count"]),
                "moves": moves,
                "analysis": analysis,
                "hasAnalysis": len(analysis) > 0,
                "starred": bool(r["starred"]),
            })
        return result

    def seed_pro_classics(self, classics_path: Path) -> int:
        """Idempotently seed curated 300 World Championship & Pro Renju Classics into SQLite (<20ms)."""
        if not classics_path.is_file():
            return 0
        with self._connect() as conn:
            existing = int(conn.execute("SELECT COUNT(*) FROM records WHERE mode = 'pro_classic'").fetchone()[0])
            if existing > 0:
                return 0
            try:
                items = json.loads(classics_path.read_text(encoding="utf-8"))
            except Exception:
                return 0
            if not isinstance(items, list) or not items:
                return 0
            rows = []
            for it in items:
                moves = it.get("moves") or []
                if len(moves) < 10:
                    continue
                yr = int(it.get("year", 2020) or 2020)
                tourn = str(it.get("tournament", "国际连珠职业赛"))
                rtxt = str(it.get("resultText", ""))
                op_name = str(it.get("openingName", ""))
                # Strip duplicate opening code prefix if present in openingName
                op_code = str(it.get("openingCode", ""))
                if op_code and op_name.startswith(op_code):
                    op_name = op_name[len(op_code):].strip()
                rows.append((
                    f"{yr}-01-01 00:00:00",
                    "pro_classic",
                    "rif_standard",
                    op_code,
                    op_name,
                    str(it.get("blackName", "职业黑方")),
                    str(it.get("whiteName", "职业白方")),
                    int(it.get("winner", 0)),
                    f"【职业名局】{yr} {tourn} · {rtxt}",
                    len(moves),
                    json.dumps(moves, ensure_ascii=False),
                    "[]",
                    0,
                    f"RIF#{it.get('rifId', '')}",
                ))
            conn.executemany(
                """
                INSERT INTO records(
                    created_at, mode, rule_preset, opening_code, opening_name,
                    black_name, white_name, winner, win_reason, move_count,
                    moves_json, analysis_json, starred, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            conn.commit()
            return len(rows)

    def get_record(self, record_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            r = conn.execute("SELECT * FROM records WHERE id = ?", (int(record_id),)).fetchone()
        if not r:
            return None
        return {
            "id": int(r["id"]),
            "createdAt": r["created_at"],
            "mode": r["mode"],
            "rulePreset": r["rule_preset"],
            "openingCode": r["opening_code"],
            "openingName": r["opening_name"],
            "blackName": r["black_name"],
            "whiteName": r["white_name"],
            "winner": int(r["winner"]),
            "winReason": r["win_reason"],
            "moveCount": int(r["move_count"]),
            "moves": json.loads(r["moves_json"]),
            "analysis": json.loads(r["analysis_json"]),
            "starred": bool(r["starred"]),
        }


def export_sgf(
    moves: list[dict[str, Any]],
    black_name: str = "黑方",
    white_name: str = "白方",
    opening_name: str = "",
    winner: int = 0,
    rule_preset: str = "rif_standard",
) -> str:
    """Export moves to standard SGF format (SZ[15])."""
    re_tag = "B+R" if winner == BLACK else ("W+R" if winner == WHITE else "0")
    dt = datetime.now().strftime("%Y-%m-%d")
    header = (
        f"(;FF[4]GM[1]SZ[15]AP[TianYuan-Opal:2.0]DT[{dt}]"
        f"RU[{rule_preset}]PB[{black_name}]PW[{white_name}]RE[{re_tag}]"
    )
    if opening_name:
        header += f"ON[{opening_name}]"
    nodes = []
    for m in moves:
        r, c, col = int(m["r"]), int(m["c"]), int(m["color"])
        sgf_c = chr(ord("a") + c)
        sgf_r = chr(ord("a") + r)
        tag = "B" if col == BLACK else "W"
        nodes.append(f";{tag}[{sgf_c}{sgf_r}]")
    return header + "".join(nodes) + ")"


def parse_sgf_or_coords(text: str) -> list[dict[str, Any]]:
    """Parse either SGF (;B[hh];W[hg]...) or algebraic Renju record (1.H8 2.H9 3.I9)."""
    moves: list[dict[str, Any]] = []
    sgf_matches = re.findall(r";\s*([BW])\[([a-o])([a-o])\]", text, flags=re.IGNORECASE)
    if sgf_matches:
        for tag, sc, sr in sgf_matches:
            c = ord(sc.lower()) - ord("a")
            r = ord(sr.lower()) - ord("a")
            if 0 <= r < N and 0 <= c < N:
                moves.append({"r": r, "c": c, "color": BLACK if tag.upper() == "B" else WHITE, "evalBlack": 0.52})
        return moves

    # Fallback: algebraic notation like H8 I9 G7 or 1.H8 2.I9
    tokens = re.findall(r"\b([A-Oa-o](?:1[0-5]|[1-9]))\b", text)
    color = BLACK
    for tok in tokens:
        pt = str_to_coord(tok)
        if pt is not None:
            moves.append({"r": pt[0], "c": pt[1], "color": color, "evalBlack": 0.52})
            color = WHITE if color == BLACK else BLACK
    return moves


def export_board_poster_png(
    out_path: Path,
    moves: list[dict[str, Any]],
    black_name: str,
    white_name: str,
    opening_label: str,
    result_label: str,
    board_theme: str = "kaya",
    show_nums: bool = True,
) -> Path:
    """Render a crisp macOS-styled 1280x1480 high-DPI board poster PNG using Pillow."""
    from PIL import Image, ImageDraw, ImageFont

    palettes = {
        "kaya":     {"bg": (246, 247, 250), "board": (222, 179, 98), "line": (62, 41, 14), "text": (29, 29, 31), "sub": (99, 99, 108)},
        "walnut":   {"bg": (24, 24, 27),    "board": (122, 86, 56),  "line": (42, 26, 16), "text": (245, 245, 247), "sub": (168, 168, 179)},
        "jade":     {"bg": (242, 248, 246), "board": (186, 213, 203),"line": (36, 62, 54), "text": (24, 38, 34), "sub": (82, 108, 99)},
        "graphite": {"bg": (24, 24, 27),    "board": (46, 48, 56),   "line": (148, 154, 170), "text": (245, 245, 247), "sub": (168, 168, 179)},
    }
    pal = palettes.get(board_theme, palettes["kaya"])

    W, H = 1280, 1480
    img = Image.new("RGB", (W, H), pal["bg"])
    draw = ImageDraw.Draw(img)

    def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        for fname in ("C:/Windows/Fonts/msyhbd.ttc", "C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/segoeui.ttf"):
            if Path(fname).is_file():
                try:
                    return ImageFont.truetype(fname, size)
                except Exception:
                    pass
        return ImageFont.load_default()

    f_title = load_font(34)
    f_sub = load_font(22)
    f_coord = load_font(18)
    f_num = load_font(20)

    # Header
    draw.text((70, 48), "天元 · 国际连珠 AI 对局棋谱", fill=pal["text"], font=f_title)
    draw.text((70, 96), f"{black_name} (黑)  vs  {white_name} (白)  ·  {opening_label or '自由开局'}", fill=pal["sub"], font=f_sub)

    # Board box
    bx, by, bs = 70, 160, 1140
    draw.rounded_rectangle([bx, by, bx + bs, by + bs], radius=28, fill=pal["board"], outline=pal["line"], width=3)

    pad = 78
    cell = (bs - pad * 2) / (N - 1)
    for i in range(N):
        p = int(round(pad + i * cell))
        draw.line([(bx + pad, by + p), (bx + bs - pad, by + p)], fill=pal["line"], width=2)
        draw.line([(bx + p, by + pad), (bx + p, by + bs - pad)], fill=pal["line"], width=2)
        draw.text((bx + p, by + 34), COL_CHARS[i], fill=pal["line"], font=f_coord, anchor="mm")
        draw.text((bx + p, by + bs - 34), COL_CHARS[i], fill=pal["line"], font=f_coord, anchor="mm")
        draw.text((bx + 34, by + p), str(15 - i), fill=pal["line"], font=f_coord, anchor="mm")
        draw.text((bx + bs - 34, by + p), str(15 - i), fill=pal["line"], font=f_coord, anchor="mm")

    for sr, sc in [(7, 7), (3, 3), (3, 11), (11, 3), (11, 11)]:
        cx = bx + pad + sc * cell
        cy = by + pad + sr * cell
        draw.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], fill=pal["line"])

    stone_r = cell * 0.44
    for idx, m in enumerate(moves):
        r, c, col = int(m["r"]), int(m["c"]), int(m["color"])
        cx = bx + pad + c * cell
        cy = by + pad + r * cell
        # Shadow
        draw.ellipse([cx - stone_r + 3, cy - stone_r + 5, cx + stone_r + 3, cy + stone_r + 5], fill=(30, 24, 16))
        if col == BLACK:
            draw.ellipse([cx - stone_r, cy - stone_r, cx + stone_r, cy + stone_r], fill=(22, 24, 30), outline=(88, 94, 108), width=2)
            txt_col = (245, 245, 247)
        else:
            draw.ellipse([cx - stone_r, cy - stone_r, cx + stone_r, cy + stone_r], fill=(248, 248, 244), outline=(170, 174, 182), width=2)
            txt_col = (24, 26, 32)
        if show_nums:
            draw.text((cx, cy), str(idx + 1), fill=txt_col, font=f_num, anchor="mm")
        if idx == len(moves) - 1:
            ring_col = (245, 158, 11) if col == BLACK else (225, 29, 72)
            draw.ellipse([cx - stone_r * 0.78, cy - stone_r * 0.78, cx + stone_r * 0.78, cy + stone_r * 0.78], outline=ring_col, width=3)

    # Footer
    draw.text((70, 1340), f"结果：{result_label or f'共 {len(moves)} 手'}", fill=pal["text"], font=f_sub)
    draw.text((70, 1384), f"导出时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}  ·  TianYuan Renju Opal 2.0", fill=pal["sub"], font=f_coord)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(out_path), format="PNG")
    return out_path
