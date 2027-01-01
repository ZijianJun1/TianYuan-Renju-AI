#include "renju_engine.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <random>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

constexpr int N = 15;
constexpr int CELLS = N * N;
constexpr int EMPTY = 0;
constexpr int BLACK = 1;
constexpr int WHITE = 2;
constexpr int NUM_LINES = 72;

constexpr int CB_BUCKETS   = RENJU_V4_CB_BUCKETS;   // 256
constexpr int CB_DIM       = RENJU_V4_CB_DIM;       // 32
constexpr int VAL_RAW_IN   = RENJU_V4_VAL_RAW_IN;   // 128
constexpr int VAL_IN       = RENJU_V4_VAL_IN;       // 320 (128 exact + 4*32 quad + 32 gmax + 32 star)
constexpr int VAL_H1       = RENJU_V4_VAL_H1;       // 224
constexpr int VAL_H2       = RENJU_V4_VAL_H2;       // 128
constexpr int VAL_O        = RENJU_V4_VAL_OUT;      // 3 (BlackWin, Draw, WhiteWin)
constexpr int POL_LOCAL_IN = RENJU_V4_POL_LOCAL_IN; // 36
constexpr int POL_SPAT_IN  = RENJU_V4_POL_SPAT_IN;  // 32 (dwconv3x3 cell tensor)
constexpr int POL_CTX_IN   = RENJU_V4_POL_CTX_IN;   // 16
constexpr int POL_IN       = RENJU_V4_POL_IN;       // 84
constexpr int POL_H1       = RENJU_V4_POL_H1;       // 128
constexpr int POL_H2       = RENJU_V4_POL_H2;       // 64

constexpr int MAX_VAL_REPLAY = 48000;
constexpr int MAX_POL_REPLAY = 28000;
constexpr int MAX_HARD_BANK  = 4096;
constexpr int MAX_HOF_SIZE   = 12;
constexpr int MAX_BOOK_SIZE  = 96000;
constexpr int BOOK_MAX_PLY   = 24;

constexpr int DR[4] = {0, 1, 1, 1};
constexpr int DC[4] = {1, 0, 1, -1};
constexpr int KNIGHT_DR[8] = {-2, -2, -1, -1,  1,  1,  2,  2};
constexpr int KNIGHT_DC[8] = {-1,  1, -2,  2, -2,  2, -1,  1};

struct OpeningDef {
    int w2x, w2y;
    int b3x, b3y;
};

constexpr OpeningDef RIF_OPENINGS[26] = {
    {0, 1,  0,  2}, {0, 1,  1,  2}, {0, 1,  2,  2}, {0, 1,  1,  1},
    {0, 1,  2,  1}, {0, 1,  1,  0}, {0, 1,  2,  0}, {0, 1,  0, -1},
    {0, 1,  1, -1}, {0, 1,  2, -1}, {0, 1,  0, -2}, {0, 1,  1, -2},
    {0, 1,  2, -2},
    {1, 1,  2,  2}, {1, 1,  2,  1}, {1, 1,  2,  0}, {1, 1,  2, -1},
    {1, 1,  2, -2}, {1, 1,  1,  0}, {1, 1,  1, -1}, {1, 1,  1, -2},
    {1, 1,  0, -1}, {1, 1,  0, -2}, {1, 1, -1, -1}, {1, 1, -1, -2},
    {1, 1, -2, -2}
};

// Inverse symmetry table for D4 group (0..7)
constexpr int INV_SYM[8] = {0, 3, 2, 1, 4, 5, 6, 7};

inline bool in_bounds(int r, int c) { return r >= 0 && r < N && c >= 0 && c < N; }
inline int opp_color(int c) { return c == BLACK ? WHITE : BLACK; }
inline float crelu_f(float x) { return x <= 0.0f ? 0.0f : (x >= 1.0f ? 1.0f : x); }
inline float d_crelu_f(float y) { return (y > 0.0f && y < 1.0f) ? 1.0f : 0.0f; }

inline void transform_delta(int dx, int dy, int sym, int& ox, int& oy) {
    switch (sym) {
        case 0: ox =  dx; oy =  dy; break;
        case 1: ox = -dy; oy =  dx; break;
        case 2: ox = -dx; oy = -dy; break;
        case 3: ox =  dy; oy = -dx; break;
        case 4: ox = -dx; oy =  dy; break;
        case 5: ox =  dx; oy = -dy; break;
        case 6: ox =  dy; oy =  dx; break;
        case 7: ox = -dy; oy = -dx; break;
        default: ox = dx; oy = dy; break;
    }
}

inline int transform_pos(int pos, int sym) {
    int r = pos / N, c = pos % N;
    int tx, ty;
    transform_delta(c - 7, 7 - r, sym, tx, ty);
    int tr = 7 - ty, tc = 7 + tx;
    return tr * N + tc;
}

// ============================================================================
// Zobrist 64-bit Hashing & 72-Line Precomputation
// ============================================================================
uint64_t g_zobrist[CELLS][3];
uint64_t g_zobrist_turn = 0;
uint64_t g_zobrist_renju = 0;
std::atomic<bool> g_initialized{false};
std::atomic<bool> g_stop_flag{false};

struct LineMeta {
    int r0, c0, dr, dc, len;
    int cells[N];
};
LineMeta g_lines[NUM_LINES];
struct CellLines { int count; int ids[4]; };
CellLines g_cell_lines[CELLS];

uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

uint64_t compute_board_hash_full(const int8_t* grid, int turn, bool renju_rule) {
    uint64_t h = (turn == WHITE ? g_zobrist_turn : 0ULL) ^ (renju_rule ? g_zobrist_renju : 0ULL);
    for (int i = 0; i < CELLS; ++i) {
        int v = grid[i];
        if (v == BLACK || v == WHITE) h ^= g_zobrist[i][v];
    }
    return h;
}

uint64_t compute_canonical_hash_impl(const int8_t* grid, int turn, bool renju_rule, int* out_sym) {
    uint64_t best_h = UINT64_MAX;
    int best_sym = 0;
    uint64_t base_flags = (turn == WHITE ? g_zobrist_turn : 0ULL) ^ (renju_rule ? g_zobrist_renju : 0ULL);
    for (int sym = 0; sym < 8; ++sym) {
        uint64_t h = base_flags;
        for (int i = 0; i < CELLS; ++i) {
            int v = grid[i];
            if (v == BLACK || v == WHITE) {
                int tp = transform_pos(i, sym);
                h ^= g_zobrist[tp][v];
            }
        }
        if (h < best_h) {
            best_h = h;
            best_sym = sym;
        }
    }
    if (out_sym) *out_sym = best_sym;
    return best_h;
}

// ============================================================================
// Exact RIF Rules & Forbidden Move Engine (100% RIF 9.3 Faithful)
// ============================================================================
int check_line_len(const int8_t* grid, int r, int c, int color, int dir,
                   int* rs = nullptr, int* cs = nullptr, int* re = nullptr, int* ce = nullptr) {
    int dr = DR[dir], dc = DC[dir];
    int neg = 0, pos = 0;
    while (neg < 14 && in_bounds(r - dr * (neg + 1), c - dc * (neg + 1)) &&
           grid[(r - dr * (neg + 1)) * N + (c - dc * (neg + 1))] == color) neg++;
    while (pos < 14 && in_bounds(r + dr * (pos + 1), c + dc * (pos + 1)) &&
           grid[(r + dr * (pos + 1)) * N + (c + dc * (pos + 1))] == color) pos++;
    if (rs) { *rs = r - dr * neg; *cs = c - dc * neg; }
    if (re) { *re = r + dr * pos; *ce = c + dc * pos; }
    return 1 + neg + pos;
}

bool is_winning_move_placed(const int8_t* grid, int r, int c, int color, bool renju_rule, bool exact_five_only = false) {
    bool exact = (renju_rule && color == BLACK) || exact_five_only;
    for (int d = 0; d < 4; ++d) {
        int len = check_line_len(grid, r, c, color, d);
        if (exact ? (len == 5) : (len >= 5)) return true;
    }
    return false;
}

struct DirFoursResult {
    int total;
    int live4;
    int seg_count;
    RenjuLineSegment segs[2];
};

DirFoursResult count_black_fours_on_dir(const int8_t* grid, int r, int c, int d, bool want_segs = false) {
    DirFoursResult res{0, 0, 0, {}};
    int dr = DR[d], dc = DC[d];
    int distinct_masks[6], empty_masks[6], start_offs[6];
    int count = 0;

    for (int start = -4; start <= 0; ++start) {
        int pr = r + dr * (start - 1), pc = c + dc * (start - 1);
        int nr_end = r + dr * (start + 5), nc_end = c + dc * (start + 5);
        if (in_bounds(pr, pc) && grid[pr * N + pc] == BLACK) continue;
        if (in_bounds(nr_end, nc_end) && grid[nr_end * N + nc_end] == BLACK) continue;

        int b_cnt = 0, e_cnt = 0, e_off = 0, mask = 0;
        bool valid = true;
        for (int k = 0; k < 5; ++k) {
            int off = start + k;
            int nr = r + dr * off, nc = c + dc * off;
            if (!in_bounds(nr, nc)) { valid = false; break; }
            int cell = grid[nr * N + nc];
            if (cell == BLACK) { b_cnt++; mask |= (1 << (off + 4)); }
            else if (cell == EMPTY) { e_cnt++; e_off = off + 4; }
            else { valid = false; break; }
        }
        if (valid && b_cnt == 4 && e_cnt == 1) {
            int idx = -1;
            for (int i = 0; i < count; ++i) if (distinct_masks[i] == mask) { idx = i; break; }
            if (idx == -1) {
                distinct_masks[count] = mask;
                empty_masks[count] = (1 << e_off);
                start_offs[count] = start;
                count++;
            } else {
                empty_masks[idx] |= (1 << e_off);
            }
        }
    }

    res.total = count;
    for (int i = 0; i < count; ++i) {
        if ((empty_masks[i] & (empty_masks[i] - 1)) != 0) res.live4++;
        if (want_segs && res.seg_count < 2) {
            int st = start_offs[i];
            res.segs[res.seg_count++] = {r + dr * st, c + dc * st, r + dr * (st + 4), c + dc * (st + 4), 2};
        }
    }
    return res;
}

int get_forbidden_type_impl(int8_t* grid, int r, int c, int depth, RenjuForbiddenDetail* detail = nullptr) {
    const int pos = r * N + c;
    if (grid[pos] != EMPTY) {
        if (detail) { detail->forbidden_type = 0; detail->segment_count = 0; }
        return 0;
    }

    grid[pos] = BLACK;

    // 1. Five wins over forbidden
    for (int d = 0; d < 4; ++d) {
        if (check_line_len(grid, r, c, BLACK, d) == 5) {
            grid[pos] = EMPTY;
            if (detail) { detail->forbidden_type = 0; detail->segment_count = 0; }
            return 0;
        }
    }
    // 2. Overline
    for (int d = 0; d < 4; ++d) {
        int rs, cs, re, ce;
        if (check_line_len(grid, r, c, BLACK, d, &rs, &cs, &re, &ce) >= 6) {
            grid[pos] = EMPTY;
            if (detail) {
                detail->forbidden_type = 1; detail->segment_count = 1;
                detail->segments[0] = {rs, cs, re, ce, 1};
            }
            return 1;
        }
    }
    // 3. Double-Four
    int total_fours = 0, fours_per_dir[4] = {0, 0, 0, 0};
    RenjuLineSegment four_segs[8];
    int four_seg_cnt = 0;
    for (int d = 0; d < 4; ++d) {
        DirFoursResult f = count_black_fours_on_dir(grid, r, c, d, detail != nullptr);
        fours_per_dir[d] = f.total;
        total_fours += f.total;
        if (detail) {
            for (int k = 0; k < f.seg_count && four_seg_cnt < 8; ++k) four_segs[four_seg_cnt++] = f.segs[k];
        }
    }
    if (total_fours >= 2) {
        grid[pos] = EMPTY;
        if (detail) {
            detail->forbidden_type = 2; detail->segment_count = four_seg_cnt;
            for (int i = 0; i < four_seg_cnt; ++i) detail->segments[i] = four_segs[i];
        }
        return 2;
    }
    // 4. Double-Three (RIF 9.3 recursive false-3 check)
    if (depth < 5) {
        int live_threes = 0;
        RenjuLineSegment three_segs[8];
        int three_seg_cnt = 0;
        for (int d = 0; d < 4; ++d) {
            if (fours_per_dir[d] > 0) continue;
            int dr = DR[d], dc = DC[d];
            bool is_true_three = false;
            RenjuLineSegment found_seg{};
            for (int ds = -1; ds <= 1 && !is_true_three; ds += 2) {
                for (int step = 1; step <= 4; ++step) {
                    int qr = r + dr * ds * step, qc = c + dc * ds * step;
                    if (!in_bounds(qr, qc)) break;
                    int qv = grid[qr * N + qc];
                    if (qv == WHITE) break;
                    if (qv == BLACK) continue;

                    grid[qr * N + qc] = BLACK;
                    int ls = 0, rs = 0;
                    while (ls < 5 && in_bounds(r - dr * (ls + 1), c - dc * (ls + 1)) &&
                           grid[(r - dr * (ls + 1)) * N + (c - dc * (ls + 1))] == BLACK) ls++;
                    while (rs < 5 && in_bounds(r + dr * (rs + 1), c + dc * (rs + 1)) &&
                           grid[(r + dr * (rs + 1)) * N + (c + dc * (rs + 1))] == BLACK) rs++;
                    int run_len = 1 + ls + rs;
                    int q_rel = ds * step;
                    bool makes_live4 = false;
                    if (run_len == 4 && q_rel >= -ls && q_rel <= rs) {
                        int e1r = r - dr * (ls + 1), e1c = c - dc * (ls + 1);
                        int e2r = r + dr * (rs + 1), e2c = c + dc * (rs + 1);
                        int b1r = r - dr * (ls + 2), b1c = c - dc * (ls + 2);
                        int b2r = r + dr * (rs + 2), b2c = c + dc * (rs + 2);
                        if (in_bounds(e1r, e1c) && grid[e1r * N + e1c] == EMPTY &&
                            in_bounds(e2r, e2c) && grid[e2r * N + e2c] == EMPTY &&
                            (!in_bounds(b1r, b1c) || grid[b1r * N + b1c] != BLACK) &&
                            (!in_bounds(b2r, b2c) || grid[b2r * N + b2c] != BLACK)) {
                            makes_live4 = true;
                            found_seg = {r - dr * ls, c - dc * ls, r + dr * rs, c + dc * rs, 3};
                        }
                    }
                    grid[qr * N + qc] = EMPTY;
                    if (makes_live4 && get_forbidden_type_impl(grid, qr, qc, depth + 1, nullptr) == 0) {
                        is_true_three = true;
                        break;
                    }
                }
            }
            if (is_true_three) {
                live_threes++;
                if (detail && three_seg_cnt < 8) three_segs[three_seg_cnt++] = found_seg;
            }
        }
        if (live_threes >= 2) {
            grid[pos] = EMPTY;
            if (detail) {
                detail->forbidden_type = 3; detail->segment_count = three_seg_cnt;
                for (int i = 0; i < three_seg_cnt; ++i) detail->segments[i] = three_segs[i];
            }
            return 3;
        }
    }

    grid[pos] = EMPTY;
    if (detail) { detail->forbidden_type = 0; detail->segment_count = 0; }
    return 0;
}

// ============================================================================
// Incremental Board State (72-Line Pattern Cache + Spatial Zone Counters)
// ============================================================================
struct SidePatterns {
    int five = 0, live4 = 0, rush4 = 0, live3 = 0, sleep3 = 0, live2 = 0, sleep2 = 0;
    void add(const SidePatterns& o) {
        five += o.five; live4 += o.live4; rush4 += o.rush4;
        live3 += o.live3; sleep3 += o.sleep3; live2 += o.live2; sleep2 += o.sleep2;
    }
    void sub(const SidePatterns& o) {
        five -= o.five; live4 -= o.live4; rush4 -= o.rush4;
        live3 -= o.live3; sleep3 -= o.sleep3; live2 -= o.live2; sleep2 -= o.sleep2;
    }
};

void scan_strip_for(const int8_t* line, int len, int color, bool renju_black, SidePatterns& sc) {
    sc = {};
    if (len < 5) return;
    uint8_t used4[15] = {0}, used3[15] = {0};

    for (int i = 0; i <= len - 5; ++i) {
        int c_cnt = 0, o_cnt = 0;
        for (int k = 0; k < 5; ++k) {
            int v = line[i + k];
            if (v == color) c_cnt++; else if (v != EMPTY) { o_cnt = 1; break; }
        }
        if (o_cnt || c_cnt < 2) continue;
        if (renju_black && ((i > 0 && line[i - 1] == color) || (i + 5 < len && line[i + 5] == color))) continue;
        if (c_cnt == 5) sc.five++;
        else if (c_cnt == 4) {
            if (i <= len - 6 && line[i] == EMPTY && line[i + 5] == EMPTY &&
                line[i + 1] == color && line[i + 2] == color && line[i + 3] == color && line[i + 4] == color) {
                bool bL = (i > 0 && line[i - 1] == color);
                bool bR = (i + 6 < len && line[i + 6] == color);
                if (!renju_black || (!bL && !bR)) { sc.live4++; used4[i] = used4[i + 1] = 1; continue; }
            }
            if (!used4[i]) { sc.rush4++; used4[i] = 1; }
        }
    }
    for (int i = 0; i <= len - 6; ++i) {
        if (used4[i] || used4[i + 1]) continue;
        if (line[i] == EMPTY && line[i + 5] == EMPTY) {
            int c_cnt = 0, o_cnt = 0;
            for (int k = 1; k <= 4; ++k) {
                int v = line[i + k];
                if (v == color) c_cnt++; else if (v != EMPTY) { o_cnt = 1; break; }
            }
            if (!o_cnt && c_cnt == 3) {
                bool bL = (i > 0 && line[i - 1] == color);
                bool bR = (i + 6 < len && line[i + 6] == color);
                if (!renju_black || (!bL && !bR)) { sc.live3++; used3[i] = used3[i + 1] = 1; }
            }
        }
    }
    for (int i = 0; i <= len - 5; ++i) {
        if (used4[i] || used3[i]) continue;
        int c_cnt = 0, o_cnt = 0;
        for (int k = 0; k < 5; ++k) {
            int v = line[i + k];
            if (v == color) c_cnt++; else if (v != EMPTY) { o_cnt = 1; break; }
        }
        if (o_cnt || c_cnt < 2) continue;
        if (c_cnt == 3) sc.sleep3++;
        else if (c_cnt == 2) {
            if (line[i] == EMPTY && line[i + 4] == EMPTY) sc.live2++; else sc.sleep2++;
        }
    }
}

struct SquareLocalSummary {
    bool is_five = false;
    bool is_live4 = false;
    int rush4 = 0, live3 = 0, jump3 = 0, sleep3 = 0, live2 = 0, jump2 = 0, sleep2 = 0;
    int dirs_active = 0;
    bool makes_43 = false;
    bool makes_double_high = false;
    bool makes_32_or_22 = false;
    bool white_forces_forb = false;
    int open_liberties = 0;
};

// Fast per-square tactical & geometric classifier for `color` assuming grid[pos] == EMPTY
SquareLocalSummary analyze_square_for_color(int8_t* grid, int r, int c, int color, bool renju_rule) {
    SquareLocalSummary s{};
    int pos = r * N + c;
    grid[pos] = static_cast<int8_t>(color);

    if (is_winning_move_placed(grid, r, c, color, renju_rule)) {
        s.is_five = true;
        grid[pos] = EMPTY;
        return s;
    }

    int live4_cnt = 0;
    for (int d = 0; d < 4; ++d) {
        int dr = DR[d], dc = DC[d];
        bool dir_threat = false;
        if (color == BLACK && renju_rule) {
            DirFoursResult f = count_black_fours_on_dir(grid, r, c, d, false);
            live4_cnt += f.live4;
            s.rush4 += (f.total - f.live4);
            if (f.total > 0) dir_threat = true;
        }
        int s1 = 1, s2 = 1;
        while (in_bounds(r + dr * s1, c + dc * s1) && grid[(r + dr * s1) * N + (c + dc * s1)] == color) s1++;
        while (in_bounds(r - dr * s2, c - dc * s2) && grid[(r - dr * s2) * N + (c - dc * s2)] == color) s2++;
        int len = 1 + (s1 - 1) + (s2 - 1);
        bool o1 = in_bounds(r + dr * s1, c + dc * s1) && grid[(r + dr * s1) * N + (c + dc * s1)] == EMPTY;
        bool o2 = in_bounds(r - dr * s2, c - dc * s2) && grid[(r - dr * s2) * N + (c - dc * s2)] == EMPTY;
        if (o1) s.open_liberties++;
        if (o2) s.open_liberties++;

        if (!(color == BLACK && renju_rule)) {
            if (len == 4 && o1 && o2) { live4_cnt++; dir_threat = true; }
            else if (len == 4 && (o1 || o2)) { s.rush4++; dir_threat = true; }
        }
        if (len == 3 && o1 && o2) { s.live3++; dir_threat = true; }
        else if (len == 3 && (o1 || o2)) s.sleep3++;
        else if (len == 2 && o1 && o2) { s.live2++; dir_threat = true; }
        else if (len == 2 && (o1 || o2)) s.sleep2++;

        // Jump extensions (X _ X X or X _ X)
        if (o1) {
            int jr = r + dr * (s1 + 1), jc = c + dc * (s1 + 1);
            if (in_bounds(jr, jc) && grid[jr * N + jc] == color) {
                if (len == 3) { s.rush4++; dir_threat = true; }
                else if (len == 2 && o2) { s.jump3++; s.live3++; dir_threat = true; }
                else if (len == 1 && o2) { s.jump2++; s.live2++; }
            }
        }
        if (o2) {
            int jr = r - dr * (s2 + 1), jc = c - dc * (s2 + 1);
            if (in_bounds(jr, jc) && grid[jr * N + jc] == color) {
                if (len == 3) { s.rush4++; dir_threat = true; }
                else if (len == 2 && o1) { s.jump3++; s.live3++; dir_threat = true; }
                else if (len == 1 && o1) { s.jump2++; s.live2++; }
            }
        }
        if (dir_threat) s.dirs_active++;
    }

    if (renju_rule && color == WHITE && s.rush4 > 0) {
        for (int d = 0; d < 4 && !s.white_forces_forb; ++d) {
            int dr = DR[d], dc = DC[d];
            for (int start = -4; start <= 0; ++start) {
                int w_cnt = 0, e_cnt = 0, er = -1, ec = -1;
                for (int k = 0; k < 5; ++k) {
                    int nr = r + dr * (start + k), nc = c + dc * (start + k);
                    if (!in_bounds(nr, nc)) { w_cnt = -9; break; }
                    int v = grid[nr * N + nc];
                    if (v == WHITE) w_cnt++; else if (v == EMPTY) { e_cnt++; er = nr; ec = nc; } else { w_cnt = -9; break; }
                }
                if (w_cnt == 4 && e_cnt == 1 && er >= 0 && get_forbidden_type_impl(grid, er, ec, 0) > 0) {
                    s.white_forces_forb = true;
                    break;
                }
            }
        }
    }

    grid[pos] = EMPTY;

    s.is_live4 = (live4_cnt > 0);
    int total4 = live4_cnt + s.rush4;
    s.makes_43 = (total4 >= 1 && s.live3 >= 1);
    s.makes_double_high = (live4_cnt > 0 || s.rush4 >= 2 || ((!renju_rule || color == WHITE) && s.live3 >= 2));
    s.makes_32_or_22 = (s.live3 >= 1 && s.live2 >= 1) || (s.live2 >= 2);
    return s;
}

struct BoardState {
    int8_t grid[CELLS]{};
    bool renju_rule = true;
    int move_count = 0;
    int last_pos = -1;
    uint64_t hash = 0;
    SidePatterns line_b[NUM_LINES]{};
    SidePatterns line_w[NUM_LINES]{};
    SidePatterns tot_b{};
    SidePatterns tot_w{};
    int zone_b[3]{}; // 0=center 5x5, 1=mid 9x9, 2=outer
    int zone_w[3]{};
    int center_b = 0, center_w = 0;
    int conn_b = 0, conn_w = 0;
    int knight_b = 0, knight_w = 0;
    uint8_t near_cnt[CELLS]{};

    static inline int zone_of(int r, int c) {
        int d = std::max(std::abs(r - 7), std::abs(c - 7));
        return d <= 2 ? 0 : (d <= 4 ? 1 : 2);
    }

    void update_line(int lid) {
        tot_b.sub(line_b[lid]);
        tot_w.sub(line_w[lid]);
        const LineMeta& lm = g_lines[lid];
        int8_t buf[N];
        bool has_any = false;
        for (int k = 0; k < lm.len; ++k) {
            int8_t v = grid[lm.cells[k]];
            buf[k] = v;
            if (v != EMPTY) has_any = true;
        }
        if (has_any) {
            scan_strip_for(buf, lm.len, BLACK, renju_rule, line_b[lid]);
            scan_strip_for(buf, lm.len, WHITE, false, line_w[lid]);
        } else {
            line_b[lid] = {};
            line_w[lid] = {};
        }
        tot_b.add(line_b[lid]);
        tot_w.add(line_w[lid]);
    }

    void init_from(const int8_t* src_grid, int turn, bool renju, int last_m = -1) {
        std::memcpy(grid, src_grid, CELLS);
        renju_rule = renju;
        move_count = 0;
        last_pos = last_m;
        std::memset(near_cnt, 0, CELLS);
        tot_b = {}; tot_w = {};
        zone_b[0] = zone_b[1] = zone_b[2] = 0;
        zone_w[0] = zone_w[1] = zone_w[2] = 0;
        center_b = center_w = conn_b = conn_w = knight_b = knight_w = 0;

        for (int r = 0; r < N; ++r) {
            for (int c = 0; c < N; ++c) {
                int v = grid[r * N + c];
                if (v == EMPTY) continue;
                move_count++;
                int z = zone_of(r, c);
                int cs = 7 - std::max(std::abs(r - 7), std::abs(c - 7));
                if (v == BLACK) { center_b += cs; zone_b[z]++; }
                else            { center_w += cs; zone_w[z]++; }
                for (int d = 0; d < 4; ++d) {
                    int nr = r + DR[d], nc = c + DC[d];
                    if (in_bounds(nr, nc) && grid[nr * N + nc] == v) {
                        if (v == BLACK) conn_b += 2; else conn_w += 2;
                    }
                    int nr2 = r + 2 * DR[d], nc2 = c + 2 * DC[d];
                    if (in_bounds(nr2, nc2) && grid[nr2 * N + nc2] == v && grid[nr * N + nc] == EMPTY) {
                        if (v == BLACK) conn_b += 1; else conn_w += 1;
                    }
                }
                for (int k = 0; k < 4; ++k) { // half of knight moves to avoid double count
                    int kr = r + KNIGHT_DR[k], kc = c + KNIGHT_DC[k];
                    if (in_bounds(kr, kc) && grid[kr * N + kc] == v) {
                        if (v == BLACK) knight_b++; else knight_w++;
                    }
                }
                for (int dr = -2; dr <= 2; ++dr) {
                    int nr = r + dr; if (nr < 0 || nr >= N) continue;
                    for (int dc = -2; dc <= 2; ++dc) {
                        int nc = c + dc; if (nc < 0 || nc >= N) continue;
                        near_cnt[nr * N + nc]++;
                    }
                }
            }
        }
        for (int lid = 0; lid < NUM_LINES; ++lid) {
            line_b[lid] = {}; line_w[lid] = {};
            update_line(lid);
        }
        hash = compute_board_hash_full(grid, turn, renju_rule);
    }

    inline void adjust_shapes(int r, int c, int color, int sign) {
        for (int d = 0; d < 4; ++d) {
            int dr = DR[d], dc = DC[d];
            int r1 = r - dr, c1 = c - dc, r2 = r + dr, c2 = c + dc;
            if (in_bounds(r1, c1) && in_bounds(r2, c2)) {
                int v1 = grid[r1 * N + c1];
                if (v1 != EMPTY && v1 == grid[r2 * N + c2]) {
                    if (v1 == BLACK) conn_b -= sign; else conn_w -= sign;
                }
            }
            for (int s = -1; s <= 1; s += 2) {
                int nr1 = r + s * dr, nc1 = c + s * dc;
                if (!in_bounds(nr1, nc1)) continue;
                int nv1 = grid[nr1 * N + nc1];
                if (nv1 == color) {
                    if (color == BLACK) conn_b += 2 * sign; else conn_w += 2 * sign;
                } else if (nv1 == EMPTY) {
                    int nr2 = r + 2 * s * dr, nc2 = c + 2 * s * dc;
                    if (in_bounds(nr2, nc2) && grid[nr2 * N + nc2] == color) {
                        if (color == BLACK) conn_b += sign; else conn_w += sign;
                    }
                }
            }
        }
        for (int k = 0; k < 8; ++k) {
            int kr = r + KNIGHT_DR[k], kc = c + KNIGHT_DC[k];
            if (in_bounds(kr, kc) && grid[kr * N + kc] == color) {
                if (color == BLACK) knight_b += sign; else knight_w += sign;
            }
        }
    }

    void place(int pos, int color) {
        int r = pos / N, c = pos % N;
        adjust_shapes(r, c, color, +1);
        grid[pos] = static_cast<int8_t>(color);
        move_count++;
        int z = zone_of(r, c);
        int cs = 7 - std::max(std::abs(r - 7), std::abs(c - 7));
        if (color == BLACK) { center_b += cs; zone_b[z]++; }
        else                { center_w += cs; zone_w[z]++; }
        hash ^= g_zobrist[pos][color] ^ g_zobrist_turn;
        for (int dr = -2; dr <= 2; ++dr) {
            int nr = r + dr; if (nr < 0 || nr >= N) continue;
            for (int dc = -2; dc <= 2; ++dc) {
                int nc = c + dc; if (nc < 0 || nc >= N) continue;
                near_cnt[nr * N + nc]++;
            }
        }
        const CellLines& cl = g_cell_lines[pos];
        for (int i = 0; i < cl.count; ++i) update_line(cl.ids[i]);
    }

    void unplace(int pos, int color) {
        int r = pos / N, c = pos % N;
        grid[pos] = EMPTY;
        adjust_shapes(r, c, color, -1);
        move_count--;
        int z = zone_of(r, c);
        int cs = 7 - std::max(std::abs(r - 7), std::abs(c - 7));
        if (color == BLACK) { center_b -= cs; zone_b[z]--; }
        else                { center_w -= cs; zone_w[z]--; }
        hash ^= g_zobrist[pos][color] ^ g_zobrist_turn;
        for (int dr = -2; dr <= 2; ++dr) {
            int nr = r + dr; if (nr < 0 || nr >= N) continue;
            for (int dc = -2; dc <= 2; ++dc) {
                int nc = c + dc; if (nc < 0 || nc >= N) continue;
                near_cnt[nr * N + nc]--;
            }
        }
        const CellLines& cl = g_cell_lines[pos];
        for (int i = 0; i < cl.count; ++i) update_line(cl.ids[i]);
    }
};
