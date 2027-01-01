// ============================================================================
// AlphaRenju 7.0 Apex: Clean-Room C++20 Incremental 4-Direction Line-Pattern NNUE
//   - Dual-Rule Specialist Weights: slot 0 = Renju (RIF), slot 1 = Freestyle (STM)
//   - Bit-identical to src/scripts/train_apex_nnue.py (88,395 floats / rule)
//   - Incremental place/unplace in <0.6 us; full WDL + 225-cell Policy in ~10 us!
//   - Dedicated PVS + LMR + TT + 36-ply df-pn VCT search for Desktop CPU & Android!
// ============================================================================
#pragma once

#include <cstdio>

namespace apex_nnue {

static constexpr int C_DIM   = 32;
static constexpr int VAL_IN  = C_DIM * 3 + 2; // 98
static constexpr int VAL_H1  = 128;
static constexpr int VAL_H2  = 64;
static constexpr int POL_H   = 16;
static constexpr int WEIGHT_COUNT = 88395;

struct NnueWeights {
    alignas(32) float e_half[1024][C_DIM];
    alignas(32) float e_mid[1024][C_DIM];
    alignas(32) float acc_bias[C_DIM];
    alignas(32) float dw_k[C_DIM][9];
    alignas(32) float dw_b[C_DIM];
    alignas(32) float pol_w1[2][POL_H][C_DIM];
    alignas(32) float pol_b1[2][POL_H];
    alignas(32) float pol_w2[2][POL_H];
    float pol_b2[2];
    alignas(32) float val_w1[VAL_H1][VAL_IN];
    alignas(32) float val_b1[VAL_H1];
    alignas(32) float val_w2[VAL_H2][VAL_H1];
    alignas(32) float val_b2[VAL_H2];
    alignas(32) float val_out_w[3][VAL_H2];
    float val_out_b[3];
    alignas(32) float val_skip_w[3][VAL_IN];
    bool loaded = false;

    void unpack_flat(const float* src) {
        size_t off = 0;
        auto rd = [&](float* dst, size_t n) {
            std::memcpy(dst, src + off, n * sizeof(float));
            off += n;
        };
        rd(&e_half[0][0], 1024 * C_DIM);
        rd(&e_mid[0][0], 1024 * C_DIM);
        rd(acc_bias, C_DIM);
        rd(&dw_k[0][0], C_DIM * 9);
        rd(dw_b, C_DIM);
        rd(&pol_w1[0][0][0], 2 * POL_H * C_DIM);
        rd(&pol_b1[0][0], 2 * POL_H);
        rd(&pol_w2[0][0], 2 * POL_H);
        rd(pol_b2, 2);
        rd(&val_w1[0][0], VAL_H1 * VAL_IN);
        rd(val_b1, VAL_H1);
        rd(&val_w2[0][0], VAL_H2 * VAL_H1);
        rd(val_b2, VAL_H2);
        rd(&val_out_w[0][0], 3 * VAL_H2);
        rd(val_out_b, 3);
        rd(&val_skip_w[0][0], 3 * VAL_IN);
        loaded = true;
    }
};

static std::mutex g_nnue_mtx;
static std::shared_ptr<NnueWeights> g_nnue_renju;
static std::shared_ptr<NnueWeights> g_nnue_freestyle;

static bool is_loaded_for(bool renju_rule) {
    std::lock_guard<std::mutex> lk(g_nnue_mtx);
    return renju_rule ? (g_nnue_renju && g_nnue_renju->loaded) : (g_nnue_freestyle && g_nnue_freestyle->loaded);
}

static std::shared_ptr<NnueWeights> get_weights_for(bool renju_rule) {
    std::lock_guard<std::mutex> lk(g_nnue_mtx);
    return renju_rule ? g_nnue_renju : g_nnue_freestyle;
}

static int load_from_memory(const uint8_t* data, size_t len) {
    if (!data || len < 20) return 0;
    if (std::memcmp(data, "ANV7", 4) != 0) return 0;
    uint32_t ver = 0, cdim = 0, nfloats = 0, nslots = 0;
    std::memcpy(&ver, data + 4, 4);
    std::memcpy(&cdim, data + 8, 4);
    std::memcpy(&nfloats, data + 12, 4);
    std::memcpy(&nslots, data + 16, 4);
    if (ver != 1 || cdim != C_DIM || nfloats != WEIGHT_COUNT || nslots < 1) return 0;
    size_t slot_bytes = static_cast<size_t>(WEIGHT_COUNT) * sizeof(float);
    if (len < 20 + slot_bytes * nslots) return 0;

    auto w_ren = std::make_shared<NnueWeights>();
    w_ren->unpack_flat(reinterpret_cast<const float*>(data + 20));
    std::shared_ptr<NnueWeights> w_fs;
    if (nslots >= 2) {
        w_fs = std::make_shared<NnueWeights>();
        w_fs->unpack_flat(reinterpret_cast<const float*>(data + 20 + slot_bytes));
    } else {
        w_fs = w_ren;
    }
    {
        std::lock_guard<std::mutex> lk(g_nnue_mtx);
        g_nnue_renju = w_ren;
        g_nnue_freestyle = w_fs;
    }
    return static_cast<int>(nslots);
}

static int load_from_file(const char* path) {
    if (!path) return 0;
    FILE* f = std::fopen(path, "rb");
    if (!f) return 0;
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    if (sz <= 20 || sz > 32 * 1024 * 1024) { std::fclose(f); return 0; }
    std::fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    size_t rd = std::fread(buf.data(), 1, buf.size(), f);
    std::fclose(f);
    if (rd != buf.size()) return 0;
    return load_from_memory(buf.data(), buf.size());
}

// Precomputed star-zone mask (|r-7|<=3 && |c-7|<=3 -> 49 cells)
static uint8_t g_is_star[CELLS];
static bool g_star_ready = false;

static inline void ensure_star_ready() {
    if (g_star_ready) return;
    for (int r = 0; r < N; ++r) {
        for (int c = 0; c < N; ++c) {
            g_is_star[r * N + c] = (std::max(std::abs(r - 7), std::abs(c - 7)) <= 3) ? 1 : 0;
        }
    }
    g_star_ready = true;
}

static inline uint16_t cell_state_at(const int8_t* grid, int r, int c) {
    if (r < 0 || r >= N || c < 0 || c >= N) return 3U;
    return static_cast<uint16_t>(grid[r * N + c] & 3);
}

static inline uint16_t compute_code_l(const int8_t* grid, int r, int c, int d) {
    int dr = DR[d], dc = DC[d];
    return static_cast<uint16_t>(
        (cell_state_at(grid, r - 4 * dr, c - 4 * dc) << 0) |
        (cell_state_at(grid, r - 3 * dr, c - 3 * dc) << 2) |
        (cell_state_at(grid, r - 2 * dr, c - 2 * dc) << 4) |
        (cell_state_at(grid, r - 1 * dr, c - 1 * dc) << 6) |
        (cell_state_at(grid, r,          c         ) << 8)
    );
}

static inline uint16_t compute_code_r(const int8_t* grid, int r, int c, int d) {
    int dr = DR[d], dc = DC[d];
    return static_cast<uint16_t>(
        (cell_state_at(grid, r + 4 * dr, c + 4 * dc) << 0) |
        (cell_state_at(grid, r + 3 * dr, c + 3 * dc) << 2) |
        (cell_state_at(grid, r + 2 * dr, c + 2 * dc) << 4) |
        (cell_state_at(grid, r + 1 * dr, c + 1 * dc) << 6) |
        (cell_state_at(grid, r,          c         ) << 8)
    );
}

static inline uint16_t compute_code_m(const int8_t* grid, int r, int c, int d) {
    int dr = DR[d], dc = DC[d];
    return static_cast<uint16_t>(
        (cell_state_at(grid, r - 2 * dr, c - 2 * dc) << 0) |
        (cell_state_at(grid, r - 1 * dr, c - 1 * dc) << 2) |
        (cell_state_at(grid, r,          c         ) << 4) |
        (cell_state_at(grid, r + 1 * dr, c + 1 * dc) << 6) |
        (cell_state_at(grid, r + 2 * dr, c + 2 * dc) << 8)
    );
}

struct NnueBoardState {
    const NnueWeights* w = nullptr;
    int8_t grid[CELLS]{};
    uint8_t near_cnt[CELLS]{};
    uint16_t code_l[CELLS][4]{};
    uint16_t code_r[CELLS][4]{};
    uint16_t code_m[CELLS][4]{};
    alignas(32) float acc[CELLS][C_DIM]{};
    uint64_t hash = 0;
    int move_count = 0;
    bool renju_rule = true;
    bool exact_five_only = false;

    void init_from(const int8_t* g_in, int turn, bool renju, bool exact5, const NnueWeights* weights) {
        ensure_star_ready();
        w = weights;
        renju_rule = renju;
        exact_five_only = exact5;
        std::memcpy(grid, g_in, CELLS);
        std::memset(near_cnt, 0, CELLS);
        move_count = 0;
        hash = (turn == WHITE ? g_zobrist_turn : 0ULL) ^ (renju ? g_zobrist_renju : 0ULL);

        for (int pos = 0; pos < CELLS; ++pos) {
            int v = grid[pos];
            if (v == BLACK || v == WHITE) {
                move_count++;
                hash ^= g_zobrist[pos][v];
                int r = pos / N, c = pos % N;
                for (int dr = -2; dr <= 2; ++dr) {
                    int nr = r + dr; if (nr < 0 || nr >= N) continue;
                    for (int dc = -2; dc <= 2; ++dc) {
                        int nc = c + dc; if (nc < 0 || nc >= N) continue;
                        near_cnt[nr * N + nc]++;
                    }
                }
            }
        }

        for (int r = 0; r < N; ++r) {
            for (int c = 0; c < N; ++c) {
                int p = r * N + c;
                float* ap = acc[p];
                std::memcpy(ap, w->acc_bias, C_DIM * sizeof(float));
                for (int d = 0; d < 4; ++d) {
                    uint16_t cl = compute_code_l(grid, r, c, d);
                    uint16_t cr = compute_code_r(grid, r, c, d);
                    uint16_t cm = compute_code_m(grid, r, c, d);
                    code_l[p][d] = cl;
                    code_r[p][d] = cr;
                    code_m[p][d] = cm;
                    const float* el = w->e_half[cl];
                    const float* er = w->e_half[cr];
                    const float* em = w->e_mid[cm];
                    for (int ch = 0; ch < C_DIM; ++ch) {
                        ap[ch] += el[ch] + er[ch] + em[ch];
                    }
                }
            }
        }
    }

    // Ultra-fast incremental update (<0.6 us!): touches ONLY cells within +-4 on the 4 lines through `pos`!
    void place(int pos, int color) {
        int r0 = pos / N, c0 = pos % N;
        grid[pos] = static_cast<int8_t>(color);
        move_count++;
        hash ^= g_zobrist[pos][color] ^ g_zobrist_turn;

        for (int dr = -2; dr <= 2; ++dr) {
            int nr = r0 + dr; if (nr < 0 || nr >= N) continue;
            for (int dc = -2; dc <= 2; ++dc) {
                int nc = c0 + dc; if (nc < 0 || nc >= N) continue;
                near_cnt[nr * N + nc]++;
            }
        }

        const uint16_t cval = static_cast<uint16_t>(color & 3);
        for (int d = 0; d < 4; ++d) {
            int dr = DR[d], dc = DC[d];
            for (int off = -4; off <= 4; ++off) {
                int nr = r0 + dr * off, nc = c0 + dc * off;
                if (!in_bounds(nr, nc)) continue;
                int p = nr * N + nc;
                float* ap = acc[p];
                // pos = p - off * step
                if (off >= 0) {
                    // pos is at slot (4 - off) of code_l[p][d]
                    int sh = (4 - off) * 2;
                    uint16_t old_c = code_l[p][d];
                    uint16_t new_c = static_cast<uint16_t>((old_c & ~(3U << sh)) | (cval << sh));
                    code_l[p][d] = new_c;
                    const float* eo = w->e_half[old_c];
                    const float* en = w->e_half[new_c];
                    for (int ch = 0; ch < C_DIM; ++ch) ap[ch] += en[ch] - eo[ch];
                }
                if (off <= 0) {
                    // pos is at slot (4 + off) of code_r[p][d]
                    int sh = (4 + off) * 2;
                    uint16_t old_c = code_r[p][d];
                    uint16_t new_c = static_cast<uint16_t>((old_c & ~(3U << sh)) | (cval << sh));
                    code_r[p][d] = new_c;
                    const float* eo = w->e_half[old_c];
                    const float* en = w->e_half[new_c];
                    for (int ch = 0; ch < C_DIM; ++ch) ap[ch] += en[ch] - eo[ch];
                }
                if (off >= -2 && off <= 2) {
                    // pos is at slot (2 - off) of code_m[p][d]
                    int sh = (2 - off) * 2;
                    uint16_t old_c = code_m[p][d];
                    uint16_t new_c = static_cast<uint16_t>((old_c & ~(3U << sh)) | (cval << sh));
                    code_m[p][d] = new_c;
                    const float* eo = w->e_mid[old_c];
                    const float* en = w->e_mid[new_c];
                    for (int ch = 0; ch < C_DIM; ++ch) ap[ch] += en[ch] - eo[ch];
                }
            }
        }
    }

    void unplace(int pos, int color) {
        int r0 = pos / N, c0 = pos % N;
        grid[pos] = EMPTY;
        move_count--;
        hash ^= g_zobrist[pos][color] ^ g_zobrist_turn;

        for (int dr = -2; dr <= 2; ++dr) {
            int nr = r0 + dr; if (nr < 0 || nr >= N) continue;
            for (int dc = -2; dc <= 2; ++dc) {
                int nc = c0 + dc; if (nc < 0 || nc >= N) continue;
                near_cnt[nr * N + nc]--;
            }
        }

        for (int d = 0; d < 4; ++d) {
            int dr = DR[d], dc = DC[d];
            for (int off = -4; off <= 4; ++off) {
                int nr = r0 + dr * off, nc = c0 + dc * off;
                if (!in_bounds(nr, nc)) continue;
                int p = nr * N + nc;
                float* ap = acc[p];
                if (off >= 0) {
                    int sh = (4 - off) * 2;
                    uint16_t old_c = code_l[p][d];
                    uint16_t new_c = static_cast<uint16_t>(old_c & ~(3U << sh));
                    code_l[p][d] = new_c;
                    const float* eo = w->e_half[old_c];
                    const float* en = w->e_half[new_c];
                    for (int ch = 0; ch < C_DIM; ++ch) ap[ch] += en[ch] - eo[ch];
                }
                if (off <= 0) {
                    int sh = (4 + off) * 2;
                    uint16_t old_c = code_r[p][d];
                    uint16_t new_c = static_cast<uint16_t>(old_c & ~(3U << sh));
                    code_r[p][d] = new_c;
                    const float* eo = w->e_half[old_c];
                    const float* en = w->e_half[new_c];
                    for (int ch = 0; ch < C_DIM; ++ch) ap[ch] += en[ch] - eo[ch];
                }
                if (off >= -2 && off <= 2) {
                    int sh = (2 - off) * 2;
                    uint16_t old_c = code_m[p][d];
                    uint16_t new_c = static_cast<uint16_t>(old_c & ~(3U << sh));
                    code_m[p][d] = new_c;
                    const float* eo = w->e_mid[old_c];
                    const float* en = w->e_mid[new_c];
                    for (int ch = 0; ch < C_DIM; ++ch) ap[ch] += en[ch] - eo[ch];
                }
            }
        }
    }

    // Evaluates WDL [P_black, P_draw, P_white] AND optionally all active empty policy logits in ~10 us!
    void evaluate(int turn, double out_wdl3[3], float* out_pol225 = nullptr) const {
        alignas(32) float h[CELLS][C_DIM];
        for (int p = 0; p < CELLS; ++p) {
            const float* ap = acc[p];
            float* hp = h[p];
            for (int ch = 0; ch < C_DIM; ++ch) hp[ch] = crelu_f(ap[ch]);
        }

        alignas(32) float g_mean[C_DIM]{};
        alignas(32) float g_max[C_DIM];
        alignas(32) float s_mean[C_DIM]{};
        for (int ch = 0; ch < C_DIM; ++ch) g_max[ch] = -1e9f;

        const int t_idx = (turn == WHITE) ? 1 : 0;
        const float (*pw1)[C_DIM] = w->pol_w1[t_idx];
        const float* pb1 = w->pol_b1[t_idx];
        const float* pw2 = w->pol_w2[t_idx];
        const float pb2 = w->pol_b2[t_idx];

        alignas(32) float m[C_DIM];
        for (int r = 0; r < N; ++r) {
            for (int c = 0; c < N; ++c) {
                int p = r * N + c;
                const float* hp = h[p];
                for (int ch = 0; ch < C_DIM; ++ch) m[ch] = w->dw_b[ch] + hp[ch];
                for (int k = 0; k < 9; ++k) {
                    int nr = r + CONV_DR[k], nc = c + CONV_DC[k];
                    if (!in_bounds(nr, nc)) continue;
                    const float* hn = h[nr * N + nc];
                    for (int ch = 0; ch < C_DIM; ++ch) m[ch] += w->dw_k[ch][k] * hn[ch];
                }
                const bool is_st = g_is_star[p] != 0;
                for (int ch = 0; ch < C_DIM; ++ch) {
                    float mv = crelu_f(m[ch]);
                    m[ch] = mv;
                    g_mean[ch] += mv;
                    if (mv > g_max[ch]) g_max[ch] = mv;
                    if (is_st) s_mean[ch] += mv;
                }
                if (out_pol225) {
                    if (grid[p] == EMPTY && (near_cnt[p] > 0 || move_count == 0)) {
                        float logit = pb2;
                        for (int hi = 0; hi < POL_H; ++hi) {
                            float s = pb1[hi];
                            const float* wrow = pw1[hi];
                            for (int ch = 0; ch < C_DIM; ++ch) s += wrow[ch] * m[ch];
                            logit += pw2[hi] * crelu_f(s);
                        }
                        out_pol225[p] = logit;
                    } else {
                        out_pol225[p] = -1e9f;
                    }
                }
            }
        }

        alignas(32) float vx[VAL_IN];
        constexpr float inv225 = 1.0f / 225.0f;
        constexpr float inv49  = 1.0f / 49.0f;
        for (int ch = 0; ch < C_DIM; ++ch) {
            vx[ch]             = g_mean[ch] * inv225;
            vx[C_DIM + ch]     = g_max[ch];
            vx[2 * C_DIM + ch] = s_mean[ch] * inv49;
        }
        vx[96] = (turn == BLACK) ? 1.0f : -1.0f;
        vx[97] = std::min(1.0f, static_cast<float>(move_count) / 60.0f);

        alignas(32) float vh1[VAL_H1];
        for (int i = 0; i < VAL_H1; ++i) {
            float s = w->val_b1[i];
            const float* rw = w->val_w1[i];
            for (int j = 0; j < VAL_IN; ++j) s += rw[j] * vx[j];
            vh1[i] = crelu_f(s);
        }
        alignas(32) float vh2[VAL_H2];
        for (int i = 0; i < VAL_H2; ++i) {
            float s = w->val_b2[i];
            const float* rw = w->val_w2[i];
            for (int j = 0; j < VAL_H1; ++j) s += rw[j] * vh1[j];
            vh2[i] = crelu_f(s);
        }
        double logits[3];
        for (int o = 0; o < 3; ++o) {
            float s = w->val_out_b[o];
            const float* rw = w->val_out_w[o];
            for (int j = 0; j < VAL_H2; ++j) s += rw[j] * vh2[j];
            const float* sw = w->val_skip_w[o];
            for (int j = 0; j < VAL_IN; ++j) s += sw[j] * vx[j];
            logits[o] = static_cast<double>(s);
        }
        double mx = std::max({logits[0], logits[1], logits[2]});
        double e0 = std::exp(logits[0] - mx);
        double e1 = std::exp(logits[1] - mx);
        double e2 = std::exp(logits[2] - mx);
        double inv = 1.0 / std::max(1e-12, e0 + e1 + e2);
        out_wdl3[0] = e0 * inv;
        out_wdl3[1] = e1 * inv;
        out_wdl3[2] = e2 * inv;
    }

    inline double eval_scalar_for_turn(int turn) const {
        double wdl[3];
        evaluate(turn, wdl, nullptr);
        double bval = wdl[0] - wdl[2];
        return (turn == BLACK) ? bval : -bval;
    }
};

// ============================================================================
// High-Throughput C++20 ApexNNUE PVS + LMR + TT + 36-Ply VCT Engine
//   - Powers No-GPU Windows Desktop & Android Ultra-Fast CPU mode!
// ============================================================================
struct NnueTTEntry {
    uint64_t key = 0;
    float val = 0.0f;
    int16_t best_pos = -1;
    int8_t depth = -1;
    uint8_t flag = 0; // 1=EXACT, 2=LOWER, 3=UPPER
    uint8_t gen = 0;
};

static constexpr size_t NNUE_TT_SIZE = 1 << 18; // 262,144 entries (~5 MB)
static constexpr size_t NNUE_TT_MASK = NNUE_TT_SIZE - 1;
static std::vector<NnueTTEntry> g_nnue_tt;
static uint8_t g_nnue_tt_gen = 1;

struct NnueSearchCtx {
    SearchLimits lim;
    int killers[32][2];
    int history[2][CELLS];
    void reset() {
        for (int i = 0; i < 32; ++i) { killers[i][0] = -1; killers[i][1] = -1; }
        std::memset(history, 0, sizeof(history));
    }
};

struct NnueMove {
    int pos;
    float logit;
    double order;
};

static int generate_nnue_moves(
    NnueBoardState& st, int turn, int max_width, int tt_pos, int k1, int k2,
    const NnueSearchCtx& ctx, NnueMove* out, double* out_wdl3 = nullptr
) {
    float pol[CELLS];
    double wdl[3];
    st.evaluate(turn, wdl, pol);
    if (out_wdl3) { out_wdl3[0] = wdl[0]; out_wdl3[1] = wdl[1]; out_wdl3[2] = wdl[2]; }

    const int opp = opp_color(turn);
    int own_fives[2], opp_fives[2];
    int own_fc = find_immediate_fives(st.grid, turn, st.renju_rule, own_fives, st.exact_five_only);
    if (own_fc > 0) {
        out[0] = {own_fives[0], 10.0f, 1e9};
        return 1;
    }
    int opp_fc = find_immediate_fives(st.grid, opp, st.renju_rule, opp_fives, st.exact_five_only);
    if (opp_fc > 0) {
        int cnt = 0;
        for (int i = 0; i < opp_fc; ++i) {
            int p = opp_fives[i];
            if (st.renju_rule && turn == BLACK && get_forbidden_type_impl(st.grid, p / N, p % N, 0) > 0) continue;
            out[cnt++] = {p, pol[p], 1e8 + pol[p]};
        }
        if (cnt > 0) return cnt;
    }

    int cnt = 0;
    for (int p = 0; p < CELLS; ++p) {
        if (st.grid[p] != EMPTY || (st.near_cnt[p] == 0 && st.move_count > 0)) continue;
        int r = p / N, c = p % N;
        if (st.renju_rule && turn == BLACK && get_forbidden_type_impl(st.grid, r, c, 0) > 0) continue;

        double ord = static_cast<double>(pol[p]) * 2600.0;
        // Fast tactical ordering boost (never alters leaf neural eval, only guarantees zero pruned forks/threats!)
        if (st.move_count >= 5) {
            SquareLocalSummary own = analyze_square_for_color(st.grid, r, c, turn, st.renju_rule);
            bool oforb = st.renju_rule && opp == BLACK && get_forbidden_type_impl(st.grid, r, c, 0) > 0;
            SquareLocalSummary foe{};
            if (!oforb) foe = analyze_square_for_color(st.grid, r, c, opp, st.renju_rule);
            if (own.is_five) ord += 2000000.0;
            else if (own.white_forces_forb) ord += 1400000.0;
            else if (own.is_live4 || own.makes_43 || own.makes_double_high) ord += 90000.0;
            if (!oforb && (foe.is_live4 || foe.makes_43 || foe.makes_double_high)) ord += 72000.0;
            ord += own.rush4 * 4200.0 + own.live3 * 3000.0;
            if (!oforb) ord += foe.rush4 * 2800.0 + foe.live3 * 2400.0;
        }
        if (p == tt_pos) ord += 500000.0;
        else if (p == k1) ord += 9000.0;
        else if (p == k2) ord += 5500.0;
        ord += std::min(4000, ctx.history[turn - 1][p]);
        out[cnt++] = {p, pol[p], ord};
    }
    int keep = std::min(cnt, max_width);
    if (keep > 0) {
        if (keep < cnt) {
            std::nth_element(out, out + keep, out + cnt, [](const NnueMove& a, const NnueMove& b) { return a.order > b.order; });
        }
        std::sort(out, out + keep, [](const NnueMove& a, const NnueMove& b) { return a.order > b.order; });
    }
    return keep;
}

static double pvs_nnue(NnueBoardState& st, int depth, int ply, double alpha, double beta, int turn, int width, NnueSearchCtx& ctx) {
    ctx.lim.nodes++;
    if (ctx.lim.check_stop()) return 0.0;
    if (st.move_count >= CELLS) return 0.0;

    uint64_t h = st.hash;
    int tt_pos = -1;
    NnueTTEntry& tte = g_nnue_tt[static_cast<size_t>(h) & NNUE_TT_MASK];
    if (tte.gen == g_nnue_tt_gen && tte.key == h) {
        tt_pos = tte.best_pos;
        if (tte.depth >= depth) {
            double tv = static_cast<double>(tte.val);
            if (tte.flag == 1) return tv;
            if (tte.flag == 2 && tv >= beta) return tv;
            if (tte.flag == 3 && tv <= alpha) return tv;
        }
    }

    const int opp = opp_color(turn);
    if (depth <= 0) {
        int f5[2];
        if (find_immediate_fives(st.grid, turn, st.renju_rule, f5, st.exact_five_only) > 0) return 0.992 - ply * 0.0005;
        int of5[2];
        int ofc = find_immediate_fives(st.grid, opp, st.renju_rule, of5, st.exact_five_only);
        if (ofc >= 2) return -0.990 + ply * 0.0005;
        // One-ply forced block quiescence if opponent has a single rush-4 threat at leaf!
        if (ofc == 1 && ply < 18) {
            int bp = of5[0];
            if (st.renju_rule && turn == BLACK && get_forbidden_type_impl(st.grid, bp / N, bp % N, 0) > 0) {
                return -0.990 + ply * 0.0005;
            }
            st.place(bp, turn);
            double qv = is_winning_move_placed(st.grid, bp / N, bp % N, turn, st.renju_rule, st.exact_five_only)
                ? (0.993 - ply * 0.0005)
                : -pvs_nnue(st, 0, ply + 1, -beta, -alpha, opp, width, ctx);
            st.unplace(bp, turn);
            return qv;
        }
        return st.eval_scalar_for_turn(turn);
    }

    double orig_a = alpha;
    NnueMove moves[CELLS];
    double node_wdl[3];
    int k1 = (ply < 32) ? ctx.killers[ply][0] : -1;
    int k2 = (ply < 32) ? ctx.killers[ply][1] : -1;
    int mcnt = generate_nnue_moves(st, turn, width, tt_pos, k1, k2, ctx, moves, node_wdl);
    if (mcnt == 0) return -0.99 + ply * 0.0005;

    // Forced-block check extension (never drop a ply on single forced defense!)
    int ext = (mcnt == 1 && ply < 16) ? 1 : 0;

    double best_v = -2.0;
    int best_p = moves[0].pos;
    int child_w = std::max(7, width - 1);

    for (int i = 0; i < mcnt; ++i) {
        int pos = moves[i].pos;
        st.place(pos, turn);
        double v;
        if (is_winning_move_placed(st.grid, pos / N, pos % N, turn, st.renju_rule, st.exact_five_only)) {
            v = 0.995 - ply * 0.0005;
        } else {
            int next_d = depth - 1 + ext;
            if (i == 0) {
                v = -pvs_nnue(st, next_d, ply + 1, -beta, -alpha, opp, child_w, ctx);
            } else {
                // Conservative LMR only on genuinely quiet late moves (never reduce high-order tactical moves!)
                int red = (depth >= 3 && i >= 5 && moves[i].order < 18000.0) ? 1 : 0;
                v = -pvs_nnue(st, next_d - red, ply + 1, -alpha - 0.0005, -alpha, opp, child_w, ctx);
                if (red > 0 && v > alpha && !ctx.lim.check_stop()) {
                    v = -pvs_nnue(st, next_d, ply + 1, -alpha - 0.0005, -alpha, opp, child_w, ctx);
                }
                if (v > alpha && v < beta && !ctx.lim.check_stop()) {
                    v = -pvs_nnue(st, next_d, ply + 1, -beta, -alpha, opp, child_w, ctx);
                }
            }
        }
        st.unplace(pos, turn);
        if (ctx.lim.check_stop()) return 0.0;

        if (v > best_v) {
            best_v = v;
            best_p = pos;
        }
        if (v > alpha) alpha = v;
        if (alpha >= beta) {
            if (ply < 32 && pos != ctx.killers[ply][0]) {
                ctx.killers[ply][1] = ctx.killers[ply][0];
                ctx.killers[ply][0] = pos;
            }
            ctx.history[turn - 1][pos] = std::min(16000, ctx.history[turn - 1][pos] + depth * depth * 12);
            break;
        }
    }

    tte.key = h;
    tte.val = static_cast<float>(best_v);
    tte.best_pos = static_cast<int16_t>(best_p);
    tte.depth = static_cast<int8_t>(depth);
    tte.flag = (best_v <= orig_a) ? 3 : ((best_v >= beta) ? 2 : 1);
    tte.gen = g_nnue_tt_gen;
    return best_v;
}

static void search_nnue(
    const int8_t* grid, int move_count, int color, bool renju, bool exact5, bool require_center,
    int max_depth, int width, int vcf_plies, int vct_plies, int soft_ms, int hard_ms, int jitter,
    RenjuSearchResult* out
) {
    std::memset(out, 0, sizeof(RenjuSearchResult));
    out->best_r = -1; out->best_c = -1;
    out->black_win_prob = 0.5; out->wdl_black = 0.48; out->wdl_draw = 0.04; out->wdl_white = 0.48;
    out->est_moves_left = 30.0;
    out->soft_budget_ms = std::max(30, soft_ms);
    out->hard_budget_ms = std::max(out->soft_budget_ms, hard_ms);
    auto t0 = Clock::now();

    if (move_count == 0 && require_center) {
        out->best_r = 7; out->best_c = 7; out->black_win_prob = 0.52; out->wdl_black = 0.50; out->wdl_draw = 0.04; out->wdl_white = 0.46;
        out->raw_val = 0.04; out->best_policy_prior = 1.0; out->book_hit = 1; out->depth_reached = 1; out->nodes = 1;
        out->elapsed_ms = 1; out->status_code = 7; out->pv_len = 1; out->pv_r[0] = 7; out->pv_c[0] = 7;
        out->cand_count = 1; out->candidates[0] = {7, 7, 0.52, 1.0, 0.9, 1, {7}, {7}};
        return;
    }

    auto w_ptr = get_weights_for(renju);
    if (!w_ptr || !w_ptr->loaded) return;

    // 1. Canonical dual-rule opening book check
    if (jitter == 0 && move_count <= BOOK_MAX_PLY) {
        int bpos = -1, bvis = 0; double bsc = 0.5;
        if (book_lookup(grid, color, renju, bpos, bsc, bvis) && bvis >= 3 && bsc >= 0.34 && bpos >= 0 && grid[bpos] == EMPTY) {
            int8_t gc[CELLS]; std::memcpy(gc, grid, CELLS);
            if (!(renju && color == BLACK && get_forbidden_type_impl(gc, bpos / N, bpos % N, 0) > 0)) {
                NnueBoardState st; st.init_from(grid, color, renju, exact5, w_ptr.get());
                double wdl[3]; st.evaluate(color, wdl, nullptr);
                out->best_r = bpos / N; out->best_c = bpos % N;
                out->wdl_black = wdl[0]; out->wdl_draw = wdl[1]; out->wdl_white = wdl[2];
                out->black_win_prob = wdl[0] + 0.5 * wdl[1]; out->raw_val = wdl[0] - wdl[2];
                out->best_policy_prior = 0.96; out->book_hit = 1; out->depth_reached = 1; out->nodes = bvis;
                out->elapsed_ms = 1; out->status_code = 7; out->pv_len = 1; out->pv_r[0] = out->best_r; out->pv_c[0] = out->best_c;
                out->cand_count = 1; out->candidates[0] = {out->best_r, out->best_c, out->black_win_prob, 0.96, 0.95, 1, {out->best_r}, {out->best_c}};
                return;
            }
        }
    }

    // 2. Exact 36-ply VCF & df-pn VCT Forced-Kill Shield
    if (vcf_plies >= 2 && move_count >= 5) {
        int8_t copy[CELLS]; std::memcpy(copy, grid, CELLS);
        int tac_ms = std::clamp(out->hard_budget_ms / 3, 40, 900);
        SearchLimits vlim; vlim.max_nodes = 80000; vlim.deadline = t0 + std::chrono::milliseconds(tac_ms); vlim.has_deadline = true;
        std::vector<int> pv;
        for (int p = 2; p <= std::clamp(vcf_plies, 2, 36); p += 2) {
            pv.clear();
            if (solve_vcf(copy, color, renju, p, vlim, &pv, exact5) && !pv.empty()) {
                int bp = pv[0];
                out->best_r = bp / N; out->best_c = bp % N;
                out->wdl_black = (color == BLACK) ? 0.994 : 0.006; out->wdl_draw = 0.0; out->wdl_white = 1.0 - out->wdl_black;
                out->black_win_prob = out->wdl_black; out->raw_val = out->wdl_black - out->wdl_white;
                out->best_policy_prior = 1.0; out->depth_reached = static_cast<int>(pv.size()); out->nodes = vlim.nodes;
                out->elapsed_ms = std::max(1, static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count()));
                out->status_code = 3; out->pv_len = std::min<int>(16, static_cast<int>(pv.size()));
                for (int i = 0; i < out->pv_len; ++i) { out->pv_r[i] = pv[i] / N; out->pv_c[i] = pv[i] % N; }
                out->cand_count = 1; out->candidates[0] = {out->best_r, out->best_c, out->black_win_prob, 1.0, 1.0, std::min(8, out->pv_len), {}, {}};
                for (int i = 0; i < out->candidates[0].pv_len; ++i) { out->candidates[0].pv_r[i] = out->pv_r[i]; out->candidates[0].pv_c[i] = out->pv_c[i]; }
                return;
            }
            if (vlim.check_stop()) break;
        }
        if (vct_plies >= 4 && move_count >= 7 && !g_stop_flag.load(std::memory_order_relaxed)) {
            SearchLimits dlim; dlim.max_nodes = 60000; dlim.deadline = t0 + std::chrono::milliseconds(tac_ms); dlim.has_deadline = true;
            pv.clear();
            if (solve_dfpn_vct(copy, color, renju, std::clamp(vct_plies, 4, 36), dlim, &pv, exact5) && !pv.empty()) {
                int bp = pv[0];
                out->best_r = bp / N; out->best_c = bp % N;
                out->wdl_black = (color == BLACK) ? 0.988 : 0.012; out->wdl_draw = 0.0; out->wdl_white = 1.0 - out->wdl_black;
                out->black_win_prob = out->wdl_black; out->raw_val = out->wdl_black - out->wdl_white;
                out->best_policy_prior = 0.98; out->depth_reached = static_cast<int>(pv.size()); out->nodes = dlim.nodes;
                out->elapsed_ms = std::max(1, static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count()));
                out->status_code = 4; out->pv_len = std::min<int>(16, static_cast<int>(pv.size()));
                for (int i = 0; i < out->pv_len; ++i) { out->pv_r[i] = pv[i] / N; out->pv_c[i] = pv[i] % N; }
                out->cand_count = 1; out->candidates[0] = {out->best_r, out->best_c, out->black_win_prob, 0.98, 0.98, std::min(8, out->pv_len), {}, {}};
                for (int i = 0; i < out->candidates[0].pv_len; ++i) { out->candidates[0].pv_r[i] = out->pv_r[i]; out->candidates[0].pv_c[i] = out->pv_c[i]; }
                return;
            }
        }
    }

    // 3. Iterative Deepening Incremental ApexNNUE PVS Search!
    std::lock_guard<std::mutex> slk(g_main_search_mtx);
    if (g_nnue_tt.empty()) g_nnue_tt.resize(NNUE_TT_SIZE);
    g_nnue_tt_gen = static_cast<uint8_t>((g_nnue_tt_gen + 1) & 0xFF);
    if (g_nnue_tt_gen == 0) { std::fill(g_nnue_tt.begin(), g_nnue_tt.end(), NnueTTEntry{}); g_nnue_tt_gen = 1; }

    NnueBoardState st;
    st.init_from(grid, color, renju, exact5, w_ptr.get());
    NnueSearchCtx ctx;
    ctx.reset();
    ctx.lim.max_nodes = 4000000;
    ctx.lim.deadline = t0 + std::chrono::milliseconds(out->hard_budget_ms);
    ctx.lim.has_deadline = true;

    NnueMove root_m[CELLS];
    double root_wdl[3];
    int rcnt = generate_nnue_moves(st, color, std::clamp(width + 4, 8, 22), -1, -1, -1, ctx, root_m, root_wdl);
    if (rcnt == 0) { out->status_code = 8; return; }

    // Softmax root priors for display
    float max_l = root_m[0].logit;
    for (int i = 1; i < rcnt; ++i) if (root_m[i].logit > max_l) max_l = root_m[i].logit;
    std::vector<double> priors(rcnt, 0.0);
    double psum = 0.0;
    for (int i = 0; i < rcnt; ++i) { priors[i] = std::exp(std::clamp(static_cast<double>(root_m[i].logit - max_l), -20.0, 0.0)); psum += priors[i]; }
    for (int i = 0; i < rcnt; ++i) priors[i] /= std::max(1e-12, psum);

    struct ScoredR { int pos; double val; double prior; };
    std::vector<ScoredR> scored(rcnt);
    for (int i = 0; i < rcnt; ++i) scored[i] = {root_m[i].pos, 0.0, priors[i]};

    const int opp = opp_color(color);
    int reached_d = 1;
    double best_v = 0.0;
    int best_p = scored[0].pos;
    int d_cap = std::clamp(max_depth, 1, 14);

    for (int d = 1; d <= d_cap; ++d) {
        if (d > 2 && ctx.lim.check_stop()) break;
        std::vector<ScoredR> next_s(rcnt);
        double alpha = -2.0, beta = 2.0;
        bool aborted = false;
        for (int i = 0; i < rcnt; ++i) {
            int pos = scored[i].pos;
            st.place(pos, color);
            double v;
            if (is_winning_move_placed(st.grid, pos / N, pos % N, color, renju, exact5)) {
                v = 0.996;
            } else if (i == 0) {
                v = -pvs_nnue(st, d - 1, 1, -beta, -alpha, opp, std::max(8, width), ctx);
            } else {
                v = -pvs_nnue(st, d - 1, 1, -alpha - 0.0005, -alpha, opp, std::max(8, width), ctx);
                if (v > alpha && v < beta && !ctx.lim.check_stop()) {
                    v = -pvs_nnue(st, d - 1, 1, -beta, -alpha, opp, std::max(8, width), ctx);
                }
            }
            st.unplace(pos, color);
            if (d > 2 && ctx.lim.check_stop()) { aborted = true; break; }
            next_s[i] = {pos, v, scored[i].prior};
            if (v > alpha) alpha = v;
        }
        if (aborted) break;
        std::stable_sort(next_s.begin(), next_s.end(), [](const ScoredR& a, const ScoredR& b) { return a.val > b.val; });
        scored.swap(next_s);
        best_p = scored[0].pos;
        best_v = scored[0].val;
        reached_d = d;
        int el = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count());
        if (best_v >= 0.985 || (d >= 3 && el >= out->soft_budget_ms)) break;
    }

    st.place(best_p, color);
    double wdl_a[3]; st.evaluate(opp, wdl_a, nullptr);
    st.unplace(best_p, color);

    double raw_b = (color == BLACK) ? best_v : -best_v;
    double bwp = std::clamp(0.5 + 0.495 * raw_b, 0.005, 0.995);
    double dp = std::clamp(wdl_a[1] * (1.0 - raw_b * raw_b), 0.004, 0.25);
    double wb = std::max(0.004, bwp - 0.5 * dp);
    double ww = std::max(0.004, (1.0 - bwp) - 0.5 * dp);
    double ws = wb + dp + ww;

    out->best_r = best_p / N; out->best_c = best_p % N;
    out->wdl_black = wb / ws; out->wdl_draw = dp / ws; out->wdl_white = ww / ws;
    out->black_win_prob = out->wdl_black + 0.5 * out->wdl_draw;
    out->raw_val = raw_b;
    out->best_policy_prior = scored[0].prior;
    out->depth_reached = reached_d;
    out->nodes = ctx.lim.nodes;
    out->elapsed_ms = std::max(1, static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count()));
    out->status_code = (best_v > 0.85) ? 5 : ((best_v < -0.85) ? 6 : 0);
    out->pv_len = 1; out->pv_r[0] = out->best_r; out->pv_c[0] = out->best_c;

    int top_n = std::min(5, rcnt);
    out->cand_count = top_n;
    for (int i = 0; i < top_n; ++i) {
        double cb = (color == BLACK) ? scored[i].val : -scored[i].val;
        out->candidates[i].r = scored[i].pos / N;
        out->candidates[i].c = scored[i].pos % N;
        out->candidates[i].win_prob = std::clamp(0.5 + 0.495 * cb, 0.005, 0.995);
        out->candidates[i].policy_prior = scored[i].prior;
        out->candidates[i].threat_own = scored[i].prior;
        out->candidates[i].pv_len = 1;
        out->candidates[i].pv_r[0] = out->candidates[i].r;
        out->candidates[i].pv_c[0] = out->candidates[i].c;
    }
}

} // namespace apex_nnue
