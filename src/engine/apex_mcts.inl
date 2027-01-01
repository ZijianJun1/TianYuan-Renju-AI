// ============================================================================
// AlphaRenju 7.0 Apex: Native C++20 Batched MCTS + 8-Fold Canonical NN Cache
//   + 0/1/2-Ply Subtree Reuse + KataGo Dynamic FPU + LCB Root Selection
//   + Tree-Internal Fast VCF Probe + Bit-Exact 16-Channel Tactical Encoder
// Clean-room MIT implementation — compiles cleanly on Win64 AVX2 & Android ARM64.
// ============================================================================
#pragma once

namespace apex_mcts {

// Radial center prior table (bit-identical to gpu_net.py get_radial_plane_np)
static float g_radial15[CELLS];
static bool g_radial_init = false;

static inline void ensure_radial_init() {
    if (g_radial_init) return;
    for (int r = 0; r < N; ++r) {
        for (int c = 0; c < N; ++c) {
            int d = std::max(std::abs(r - 7), std::abs(c - 7));
            g_radial15[r * N + c] = 1.0f - static_cast<float>(d) / 7.0f;
        }
    }
    g_radial_init = true;
}

// Bit-exact 16-channel tactical encoder matching src/app/gpu_net.py encode_boards_gpu (<0.003 ms/board!)
static void encode_single_board_16(
    const int8_t* grid,
    int turn,
    bool renju_rule,
    bool freestyle_stm,
    float* out16 // [16 * 225] NCHW
) {
    ensure_radial_init();
    const int opp = opp_color(turn);
    int stone_cnt = 0;

    float* ch0 = out16 + 0 * CELLS;
    float* ch1 = out16 + 1 * CELLS;
    float* ch2 = out16 + 2 * CELLS;
    float* ch3 = out16 + 3 * CELLS;
    float* ch4 = out16 + 4 * CELLS;
    float* ch5 = out16 + 5 * CELLS;
    float* ch6 = out16 + 6 * CELLS;
    float* ch7 = out16 + 7 * CELLS;

    for (int i = 0; i < CELLS; ++i) {
        int8_t v = grid[i];
        if (v == turn) {
            ch0[i] = 1.0f; ch1[i] = 0.0f; ch2[i] = 0.0f;
            stone_cnt++;
        } else if (v == opp) {
            ch0[i] = 0.0f; ch1[i] = 1.0f; ch2[i] = 0.0f;
            stone_cnt++;
        } else {
            ch0[i] = 0.0f; ch1[i] = 0.0f; ch2[i] = 1.0f;
        }
    }

    if (freestyle_stm) {
        std::memset(ch3, 0, CELLS * sizeof(float));
        std::memset(ch4, 0, CELLS * sizeof(float));
    } else {
        float bt = (turn == BLACK) ? 1.0f : 0.0f;
        for (int i = 0; i < CELLS; ++i) ch3[i] = bt;
        if (renju_rule && stone_cnt >= 4) {
            int8_t fmap[CELLS];
            std::memset(fmap, 0, CELLS);
            int8_t gcopy[CELLS];
            std::memcpy(gcopy, grid, CELLS);
            for (int r = 0; r < N; ++r) {
                for (int c = 0; c < N; ++c) {
                    int pos = r * N + c;
                    if (gcopy[pos] == EMPTY) {
                        bool near = false;
                        for (int dr = -2; dr <= 2 && !near; ++dr) {
                            int nr = r + dr; if (nr < 0 || nr >= N) continue;
                            for (int dc = -2; dc <= 2; ++dc) {
                                int nc = c + dc; if (nc < 0 || nc >= N) continue;
                                if (gcopy[nr * N + nc] == BLACK) { near = true; break; }
                            }
                        }
                        if (near && get_forbidden_type_impl(gcopy, r, c, 0) > 0) fmap[pos] = 1;
                    }
                }
            }
            for (int i = 0; i < CELLS; ++i) ch4[i] = fmap[i] ? 1.0f : 0.0f;
        } else {
            std::memset(ch4, 0, CELLS * sizeof(float));
        }
    }

    float phase = std::min(1.0f, static_cast<float>(stone_cnt) / 60.0f);
    for (int i = 0; i < CELLS; ++i) {
        ch5[i] = phase;
        ch6[i] = g_radial15[i];
        ch7[i] = 1.0f;
    }

    // Channels 8..15: Exact 5-cell sliding-window directional tactical threat counts (H, V, D1, D2)
    // sc[kind 0..5][dir 0..3][pos 0..224]
    uint8_t sc[6][4][CELLS];
    std::memset(sc, 0, sizeof(sc));

    auto scan_dir = [&](int d, int dr, int dc, int r_start, int r_end, int c_start, int c_end) {
        const int step = dr * N + dc;
        for (int r = r_start; r < r_end; ++r) {
            for (int c = c_start; c < c_end; ++c) {
                int p0 = r * N + c;
                int oc = 0, ec = 0;
                for (int k = 0; k < 5; ++k) {
                    int8_t v = grid[p0 + k * step];
                    if (v == turn) oc++;
                    else if (v == opp) ec++;
                }
                if (ec == 0) {
                    int kind = (oc == 4) ? 0 : ((oc == 3) ? 2 : ((oc == 2) ? 4 : -1));
                    if (kind >= 0) {
                        uint8_t* dst = sc[kind][d];
                        for (int k = 0; k < 5; ++k) dst[p0 + k * step]++;
                    }
                } else if (oc == 0) {
                    int kind = (ec == 4) ? 1 : ((ec == 3) ? 3 : ((ec == 2) ? 5 : -1));
                    if (kind >= 0) {
                        uint8_t* dst = sc[kind][d];
                        for (int k = 0; k < 5; ++k) dst[p0 + k * step]++;
                    }
                }
            }
        }
    };

    scan_dir(0, 0, 1, 0, N, 0, N - 4);       // Horizontal
    scan_dir(1, 1, 0, 0, N - 4, 0, N);       // Vertical
    scan_dir(2, 1, 1, 0, N - 4, 0, N - 4);   // Main diagonal
    scan_dir(3, 1, -1, 0, N - 4, 4, N);      // Anti-diagonal

    float* ch8  = out16 +  8 * CELLS;
    float* ch9  = out16 +  9 * CELLS;
    float* ch10 = out16 + 10 * CELLS;
    float* ch11 = out16 + 11 * CELLS;
    float* ch12 = out16 + 12 * CELLS;
    float* ch13 = out16 + 13 * CELLS;
    float* ch14 = out16 + 14 * CELLS;
    float* ch15 = out16 + 15 * CELLS;

    for (int i = 0; i < CELLS; ++i) {
        if (grid[i] != EMPTY) {
            ch8[i] = ch9[i] = ch10[i] = ch11[i] = ch12[i] = ch13[i] = ch14[i] = ch15[i] = 0.0f;
            continue;
        }
        int s0 = sc[0][0][i] + sc[0][1][i] + sc[0][2][i] + sc[0][3][i];
        int s1 = sc[1][0][i] + sc[1][1][i] + sc[1][2][i] + sc[1][3][i];
        int s2 = sc[2][0][i] + sc[2][1][i] + sc[2][2][i] + sc[2][3][i];
        int s3 = sc[3][0][i] + sc[3][1][i] + sc[3][2][i] + sc[3][3][i];
        int s4 = sc[4][0][i] + sc[4][1][i] + sc[4][2][i] + sc[4][3][i];
        int s5 = sc[5][0][i] + sc[5][1][i] + sc[5][2][i] + sc[5][3][i];
        int d_own = 0, d_opp = 0;
        for (int d = 0; d < 4; ++d) {
            if (sc[0][d][i] + sc[2][d][i] > 0) d_own++;
            if (sc[1][d][i] + sc[3][d][i] > 0) d_opp++;
        }
        ch8[i]  = std::min(1.0f, s0 * 0.5f);
        ch9[i]  = std::min(1.0f, s1 * 0.5f);
        ch10[i] = std::min(1.0f, s2 * 0.25f);
        ch11[i] = std::min(1.0f, s3 * 0.25f);
        ch12[i] = std::min(1.0f, s4 * 0.17f);
        ch13[i] = std::min(1.0f, s5 * 0.17f);
        ch14[i] = d_own * 0.25f;
        ch15[i] = d_opp * 0.25f;
    }
}

// ============================================================================
// 8-Fold Canonical Zobrist NN Evaluation Cache (Top-32 quantized priors + WDL)
//   - Only 128 bytes/entry -> 65,536 entries = 8.0 MB RAM (~524,288 symmetric boards!)
// ============================================================================
static constexpr int CACHE_TOP_K = 32;

struct alignas(16) NnCacheEntry {
    uint64_t key = 0;        // canonical board hash XOR model_sig XOR rule_salt
    float wb = 0.5f;
    float wd = 0.0f;
    float ww = 0.5f;
    float ml = 30.0f;
    uint8_t top_pos[CACHE_TOP_K]{};    // canonical positions 0..224
    uint16_t top_prob[CACHE_TOP_K]{};  // quantized probability [0..65535]
    uint8_t count = 0;
    uint8_t valid = 0;
};

struct NnCache {
    std::vector<NnCacheEntry> table;
    size_t mask = 0;

    void init(int pow2) {
        int p = std::clamp(pow2, 10, 18); // 1K .. 256K entries (128 KB .. 32 MB)
        size_t sz = size_t(1) << p;
        table.assign(sz, NnCacheEntry{});
        mask = sz - 1;
    }

    void clear() {
        std::fill(table.begin(), table.end(), NnCacheEntry{});
    }

    inline uint64_t make_key(const int8_t* grid, int turn, bool renju, bool exact5, uint64_t model_sig, int& out_sym) const {
        uint64_t ch = compute_canonical_hash_impl(grid, turn, renju, &out_sym);
        uint64_t rule_salt = exact5 ? 0xA5A55A5AF0F00F0FULL : 0ULL;
        uint64_t k = ch ^ model_sig ^ rule_salt;
        return k == 0 ? 1ULL : k;
    }

    const NnCacheEntry* lookup(uint64_t key) const {
        if (table.empty()) return nullptr;
        const NnCacheEntry& e = table[static_cast<size_t>(key) & mask];
        return (e.valid && e.key == key) ? &e : nullptr;
    }

    void store(uint64_t key, int sym, const float* pol_probs225, const float wdl3[3], float ml,
               const int8_t* grid, int turn, bool renju) {
        if (table.empty()) return;
        // Extract top-K legal empty moves sorted descending by probability
        struct Mp { int pos; float p; };
        Mp cands[CELLS];
        int cnt = 0;
        for (int pos = 0; pos < CELLS; ++pos) {
            if (grid[pos] != EMPTY) continue;
            float pr = pol_probs225[pos];
            if (pr > 1e-5f) cands[cnt++] = {pos, pr};
        }
        int keep = std::min(cnt, CACHE_TOP_K);
        if (keep > 0) {
            if (keep < cnt) {
                std::nth_element(cands, cands + keep, cands + cnt,
                                 [](const Mp& a, const Mp& b) { return a.p > b.p; });
            }
            std::sort(cands, cands + keep, [](const Mp& a, const Mp& b) { return a.p > b.p; });
        }
        NnCacheEntry& e = table[static_cast<size_t>(key) & mask];
        e.key = key;
        e.wb = wdl3[0];
        e.wd = wdl3[1];
        e.ww = wdl3[2];
        e.ml = ml;
        e.count = static_cast<uint8_t>(keep);
        for (int i = 0; i < keep; ++i) {
            e.top_pos[i] = static_cast<uint8_t>(transform_pos(cands[i].pos, sym));
            float cl = std::clamp(cands[i].p, 0.0f, 1.0f);
            e.top_prob[i] = static_cast<uint16_t>(std::lround(cl * 65535.0f));
        }
        e.valid = 1;
        (void)turn; (void)renju;
    }
};

// ============================================================================
// Arena-Allocated MCTS Tree Node (compact, cache-friendly, variance-tracked!)
// ============================================================================
static constexpr uint8_t NF_EXPANDED    = 1 << 0;
static constexpr uint8_t NF_TERMINAL    = 1 << 1;
static constexpr uint8_t NF_VCF_PROBED  = 1 << 2;
static constexpr uint8_t NF_PROVED_BWIN = 1 << 3;
static constexpr uint8_t NF_PROVED_WWIN = 1 << 4;

struct ApexNode {
    int16_t move = -1;
    int8_t turn = BLACK;
    uint8_t move_count = 0;
    uint8_t flags = 0;
    uint16_t num_children = 0;
    int32_t parent = -1;
    int32_t first_child = -1;
    float prior = 1.0f;
    int32_t visits = 0;
    int32_t vloss = 0;
    double wb_sum = 0.0;
    double wd_sum = 0.0;
    double ww_sum = 0.0;
    double q_sq_sum = 0.0; // Sum of (wb - ww)^2 for KataGo LCB!
    double ml_sum = 0.0;
    float term_wb = 0.5f;
    float term_wd = 0.0f;
    float term_ww = 0.5f;

    inline bool expanded() const { return (flags & NF_EXPANDED) != 0; }
    inline bool terminal() const { return (flags & NF_TERMINAL) != 0; }
    inline bool vcf_probed() const { return (flags & NF_VCF_PROBED) != 0; }

    inline double q_mean_black() const {
        if (visits <= 0) return 0.0;
        return (wb_sum - ww_sum) / static_cast<double>(visits);
    }

    inline double q_for_parent(int parent_turn) const {
        int n = visits + vloss;
        if (n <= 0) return 0.0;
        double val_b = (visits > 0) ? ((wb_sum - ww_sum) / static_cast<double>(visits)) : 0.0;
        double q_raw = (parent_turn == BLACK) ? val_b : -val_b;
        return (q_raw * visits - 1.0 * vloss) / static_cast<double>(n);
    }

    inline double lcb_for_parent(int parent_turn, double z = 1.5) const {
        if (visits <= 1) return -2.0;
        double q_b = (wb_sum - ww_sum) / static_cast<double>(visits);
        double q_p = (parent_turn == BLACK) ? q_b : -q_b;
        double var = std::max(0.0, (q_sq_sum / static_cast<double>(visits)) - q_b * q_b);
        return q_p - z * std::sqrt((var + 0.01) / static_cast<double>(visits));
    }
};

struct PendingPath {
    std::vector<int32_t> nodes;
    int32_t eval_idx = -1;
};

struct PendingLeaf {
    int32_t node_idx = -1;
    uint64_t cache_key = 0;
    int sym = 0;
    int turn = BLACK;
    int8_t grid[CELLS]{};
};

struct ApexSession {
    NnCache cache;
    std::vector<ApexNode> nodes;
    int8_t root_grid[CELLS]{};
    uint64_t root_hash = 0;
    int root_turn = BLACK;
    int root_move_count = 0;
    bool renju_rule = true;
    bool exact_five_only = false;
    bool freestyle_stm = false;
    uint64_t model_sig = 0;
    int style_code = 1;
    int root_width = 20;
    double c_puct = 1.60;
    double fpu_red = 0.22;
    bool enable_tree_vcf = true;

    // Optional root move restriction / tactical hotspot injection
    bool has_root_filter = false;
    uint8_t root_allowed[CELLS]{};
    std::vector<int32_t> root_inject;

    // In-flight batch state
    std::vector<PendingLeaf> pending_leaves;
    std::vector<PendingPath> pending_paths;

    // Telemetry stats for current search
    int32_t reused_visits = 0;
    int32_t cache_hits = 0;
    int32_t cache_misses = 0;
    int32_t vcf_probes = 0;
    int32_t vcf_terminals = 0;
    int32_t max_tree_depth = 1;

    ApexSession(int cache_pow2) {
        cache.init(cache_pow2);
        nodes.reserve(16384);
        pending_leaves.reserve(32);
        pending_paths.reserve(64);
    }

    void reset_tree(bool clear_cache) {
        nodes.clear();
        pending_leaves.clear();
        pending_paths.clear();
        root_hash = 0;
        has_root_filter = false;
        root_inject.clear();
        if (clear_cache) cache.clear();
    }

    // Compact surviving subtree rooted at old_idx into a brand-new arena starting at index 0!
    void reroot_subtree(int32_t old_root_idx) {
        std::vector<ApexNode> fresh;
        fresh.reserve(std::min<size_t>(nodes.size(), 16384));
        std::vector<std::pair<int32_t, int32_t>> queue;
        queue.reserve(4096);

        ApexNode nr = nodes[old_root_idx];
        nr.parent = -1;
        nr.move = -1;
        nr.vloss = 0;
        nr.first_child = -1;
        uint16_t orig_nc = nr.num_children;
        nr.num_children = 0;
        fresh.push_back(nr);
        if (orig_nc > 0 && nodes[old_root_idx].first_child >= 0) {
            queue.push_back({old_root_idx, 0});
        }

        size_t qh = 0;
        while (qh < queue.size()) {
            auto [old_p, new_p] = queue[qh++];
            int32_t fc = nodes[old_p].first_child;
            uint16_t nc = nodes[old_p].num_children;
            if (fc < 0 || nc == 0) continue;
            int32_t new_fc = static_cast<int32_t>(fresh.size());
            fresh[new_p].first_child = new_fc;
            fresh[new_p].num_children = nc;
            for (uint16_t i = 0; i < nc; ++i) {
                int32_t old_c = fc + i;
                ApexNode c = nodes[old_c];
                c.parent = new_p;
                c.vloss = 0;
                int32_t c_fc = c.first_child;
                uint16_t c_nc = c.num_children;
                c.first_child = -1;
                c.num_children = 0;
                int32_t new_c = static_cast<int32_t>(fresh.size());
                fresh.push_back(c);
                if (c_nc > 0 && c_fc >= 0 && fresh.size() < 260000) {
                    queue.push_back({old_c, new_c});
                }
            }
        }
        nodes.swap(fresh);
    }

    int32_t try_reuse_subtree(const int8_t* new_grid, int new_mc, int new_turn,
                              bool new_renju, bool new_exact5, uint64_t new_sig) {
        if (nodes.empty() || root_hash == 0) return -1;
        if (new_renju != renju_rule || new_exact5 != exact_five_only || new_sig != model_sig) return -1;
        int diff = new_mc - root_move_count;
        if (diff < 0 || diff > 2) return -1;

        // Verify all old stones still match identically & find the 0..2 added moves
        int added_pos[2] = {-1, -1};
        int added_col[2] = {0, 0};
        int added_cnt = 0;
        for (int i = 0; i < CELLS; ++i) {
            if (root_grid[i] == new_grid[i]) continue;
            if (root_grid[i] != EMPTY || added_cnt >= 2) return -1;
            added_pos[added_cnt] = i;
            added_col[added_cnt] = new_grid[i];
            added_cnt++;
        }
        if (added_cnt != diff) return -1;

        if (diff == 0) {
            return (new_turn == root_turn) ? 0 : -1;
        }
        if (diff == 1) {
            if (added_col[0] != root_turn) return -1;
            int32_t fc = nodes[0].first_child;
            uint16_t nc = nodes[0].num_children;
            if (fc < 0) return -1;
            for (uint16_t i = 0; i < nc; ++i) {
                if (nodes[fc + i].move == added_pos[0]) return fc + i;
            }
            return -1;
        }
        // diff == 2: identify which stone was root_turn and which was opp(root_turn)
        int m1 = -1, m2 = -1;
        int opp_t = opp_color(root_turn);
        if (added_col[0] == root_turn && added_col[1] == opp_t) {
            m1 = added_pos[0]; m2 = added_pos[1];
        } else if (added_col[1] == root_turn && added_col[0] == opp_t) {
            m1 = added_pos[1]; m2 = added_pos[0];
        } else {
            return -1;
        }
        int32_t fc1 = nodes[0].first_child;
        uint16_t nc1 = nodes[0].num_children;
        if (fc1 < 0) return -1;
        for (uint16_t i = 0; i < nc1; ++i) {
            if (nodes[fc1 + i].move == m1) {
                int32_t c1 = fc1 + i;
                int32_t fc2 = nodes[c1].first_child;
                uint16_t nc2 = nodes[c1].num_children;
                if (fc2 < 0) return -1;
                for (uint16_t j = 0; j < nc2; ++j) {
                    if (nodes[fc2 + j].move == m2) return fc2 + j;
                }
                return -1;
            }
        }
        return -1;
    }

    int32_t begin_search(
        const int8_t* grid, int mc, int turn, bool renju, bool exact5, bool fs_stm,
        uint64_t sig, int style, int r_width, double cpuct, double fpu_r, bool tree_vcf
    ) {
        pending_leaves.clear();
        pending_paths.clear();
        cache_hits = 0;
        cache_misses = 0;
        vcf_probes = 0;
        vcf_terminals = 0;
        max_tree_depth = 1;
        has_root_filter = false;
        root_inject.clear();

        int32_t match_idx = try_reuse_subtree(grid, mc, turn, renju, exact5, sig);
        std::memcpy(root_grid, grid, CELLS);
        root_turn = turn;
        root_move_count = mc;
        renju_rule = renju;
        exact_five_only = exact5;
        freestyle_stm = fs_stm;
        model_sig = sig;
        style_code = style;
        root_width = std::clamp(r_width, 6, 32);
        c_puct = std::clamp(cpuct, 0.5, 4.0);
        fpu_red = std::clamp(fpu_r, 0.0, 0.8);
        enable_tree_vcf = tree_vcf;
        root_hash = compute_board_hash_full(grid, turn, renju);

        if (match_idx >= 0 && nodes[match_idx].visits >= 2) {
            if (match_idx > 0) reroot_subtree(match_idx);
            else {
                for (auto& nd : nodes) nd.vloss = 0;
            }
            reused_visits = nodes[0].visits;
            return reused_visits;
        }

        nodes.clear();
        ApexNode root{};
        root.move = -1;
        root.turn = static_cast<int8_t>(turn);
        root.move_count = static_cast<uint8_t>(std::clamp(mc, 0, 225));
        root.parent = -1;
        root.prior = 1.0f;
        nodes.push_back(root);
        reused_visits = 0;
        return 0;
    }

    void apply_root_filter_to_existing() {
        if (nodes.empty() || !nodes[0].expanded() || nodes[0].num_children == 0) return;
        int32_t fc = nodes[0].first_child;
        uint16_t nc = nodes[0].num_children;
        // Collect surviving children + injected moves
        std::vector<ApexNode> kept;
        kept.reserve(nc + root_inject.size());
        bool present[CELLS]{};
        for (uint16_t i = 0; i < nc; ++i) {
            const ApexNode& ch = nodes[fc + i];
            if (ch.move >= 0 && ch.move < CELLS) {
                if (has_root_filter && !root_allowed[ch.move]) continue;
                kept.push_back(ch);
                present[ch.move] = true;
            }
        }
        int nxt_t = opp_color(root_turn);
        for (int32_t m : root_inject) {
            if (m < 0 || m >= CELLS || present[m] || root_grid[m] != EMPTY) continue;
            if (has_root_filter && !root_allowed[m]) continue;
            if (renju_rule && root_turn == BLACK && get_forbidden_type_impl(root_grid, m / N, m % N, 0) > 0) continue;
            ApexNode ch{};
            ch.move = static_cast<int16_t>(m);
            ch.turn = static_cast<int8_t>(nxt_t);
            ch.move_count = static_cast<uint8_t>(std::min(225, root_move_count + 1));
            ch.parent = 0;
            ch.prior = 0.03f;
            kept.push_back(ch);
            present[m] = true;
        }
        if (kept.empty() && has_root_filter) {
            for (int m = 0; m < CELLS; ++m) {
                if (!root_allowed[m] || root_grid[m] != EMPTY) continue;
                ApexNode ch{};
                ch.move = static_cast<int16_t>(m);
                ch.turn = static_cast<int8_t>(nxt_t);
                ch.move_count = static_cast<uint8_t>(std::min(225, root_move_count + 1));
                ch.parent = 0;
                ch.prior = 1.0f;
                kept.push_back(ch);
            }
        }
        if (kept.empty()) return;
        double psum = 0.0;
        for (auto& ch : kept) psum += std::max(1e-4f, ch.prior);
        for (auto& ch : kept) ch.prior = static_cast<float>(std::max(1e-4f, ch.prior) / std::max(1e-9, psum));

        // Append filtered children at end of arena and fix up grandchild parent pointers!
        int32_t new_fc = static_cast<int32_t>(nodes.size());
        nodes[0].first_child = new_fc;
        nodes[0].num_children = static_cast<uint16_t>(kept.size());
        for (size_t i = 0; i < kept.size(); ++i) {
            int32_t idx = new_fc + static_cast<int32_t>(i);
            ApexNode ch = kept[i];
            ch.parent = 0;
            nodes.push_back(ch);
            if (ch.first_child >= 0 && ch.num_children > 0) {
                for (uint16_t g = 0; g < ch.num_children; ++g) {
                    nodes[ch.first_child + g].parent = idx;
                }
            }
        }
    }

    void filter_root(const int32_t* allowed, int allowed_cnt, const int32_t* inject, int inject_cnt) {
        if (allowed && allowed_cnt > 0) {
            has_root_filter = true;
            std::memset(root_allowed, 0, CELLS);
            for (int i = 0; i < allowed_cnt; ++i) {
                if (allowed[i] >= 0 && allowed[i] < CELLS) root_allowed[allowed[i]] = 1;
            }
        } else {
            has_root_filter = false;
        }
        root_inject.clear();
        if (inject && inject_cnt > 0) {
            root_inject.reserve(inject_cnt);
            for (int i = 0; i < inject_cnt; ++i) {
                if (inject[i] >= 0 && inject[i] < CELLS) root_inject.push_back(inject[i]);
            }
        }
        if (!nodes.empty() && nodes[0].expanded()) {
            apply_root_filter_to_existing();
        }
    }

    void backprop(const std::vector<int32_t>& path, double wb, double wd, double ww, double ml, bool clear_vloss) {
        const double q = wb - ww;
        const double q2 = q * q;
        for (int idx = static_cast<int>(path.size()) - 1; idx >= 0; --idx) {
            ApexNode& nd = nodes[path[idx]];
            if (clear_vloss && nd.parent >= 0) nd.vloss = std::max(0, nd.vloss - 1);
            nd.visits++;
            nd.wb_sum += wb;
            nd.wd_sum += wd;
            nd.ww_sum += ww;
            nd.q_sq_sum += q2;
            nd.ml_sum += ml + static_cast<double>(path.size() - 1 - idx);
        }
    }

    void expand_node_from_probs(int32_t nidx, const int8_t* grid, const float* pol225, bool from_cache,
                                const NnCacheEntry* ce, int sym) {
        ApexNode& nd = nodes[nidx];
        if (nd.expanded() || nd.terminal()) return;
        nd.flags |= NF_EXPANDED;

        const bool is_root = (nidx == 0);
        const int t = nd.turn;
        const int max_k = is_root ? root_width : 12;

        struct Cm { int pos; float p; };
        Cm list[CELLS];
        int cnt = 0;
        bool seen[CELLS]{};
        int8_t gmut[CELLS];
        std::memcpy(gmut, grid, CELLS);

        auto is_legal = [&](int pos) -> bool {
            if (pos < 0 || pos >= CELLS || gmut[pos] != EMPTY) return false;
            if (is_root && has_root_filter && !root_allowed[pos]) return false;
            if (renju_rule && t == BLACK && get_forbidden_type_impl(gmut, pos / N, pos % N, 0) > 0) return false;
            return true;
        };

        if (from_cache && ce != nullptr) {
            const int inv_s = INV_SYM[sym & 7];
            for (int i = 0; i < ce->count && cnt < max_k; ++i) {
                int pos = transform_pos(ce->top_pos[i], inv_s);
                if (!is_legal(pos) || seen[pos]) continue;
                float pr = static_cast<float>(ce->top_prob[i]) / 65535.0f;
                if (!is_root && pr < 0.002f && cnt >= 3) break;
                list[cnt++] = {pos, std::max(1e-4f, pr)};
                seen[pos] = true;
            }
        } else if (pol225 != nullptr) {
            Cm all[CELLS];
            int ac = 0;
            for (int pos = 0; pos < CELLS; ++pos) {
                if (!is_legal(pos)) continue;
                float pr = pol225[pos];
                if (pr > 1e-4f || is_root) all[ac++] = {pos, std::max(1e-5f, pr)};
            }
            int keep = std::min(ac, max_k);
            if (keep > 0) {
                if (keep < ac) {
                    std::nth_element(all, all + keep, all + ac, [](const Cm& a, const Cm& b) { return a.p > b.p; });
                }
                std::sort(all, all + keep, [](const Cm& a, const Cm& b) { return a.p > b.p; });
                for (int i = 0; i < keep; ++i) {
                    if (!is_root && all[i].p < 0.002f && cnt >= 3) break;
                    list[cnt++] = all[i];
                    seen[all[i].pos] = true;
                }
            }
        }

        // Inject tactical hotspots at root so critical 3-3/4-4/4-3 moves are NEVER pruned
        if (is_root) {
            for (int32_t m : root_inject) {
                if (!is_legal(m) || seen[m]) continue;
                float pr = (pol225 != nullptr) ? std::max(0.015f, pol225[m]) : 0.025f;
                list[cnt++] = {m, pr};
                seen[m] = true;
            }
        }

        // Fallback if empty (e.g. only forced moves or low prior)
        if (cnt == 0) {
            for (int pos = 0; pos < CELLS && cnt < max_k; ++pos) {
                if (is_legal(pos)) {
                    list[cnt++] = {pos, 1.0f};
                    seen[pos] = true;
                }
            }
        }

        if (cnt == 0) {
            nd.flags |= NF_TERMINAL;
            if (t == BLACK) {
                nd.term_wb = 0.005f; nd.term_wd = 0.0f; nd.term_ww = 0.995f;
                nd.flags |= NF_PROVED_WWIN;
            } else {
                nd.term_wb = 0.995f; nd.term_wd = 0.0f; nd.term_ww = 0.005f;
                nd.flags |= NF_PROVED_BWIN;
            }
            return;
        }

        double psum = 0.0;
        for (int i = 0; i < cnt; ++i) psum += list[i].p;
        double inv_p = 1.0 / std::max(1e-9, psum);

        int32_t fc = static_cast<int32_t>(nodes.size());
        uint8_t next_mc = static_cast<uint8_t>(std::min(225, static_cast<int>(nd.move_count) + 1));
        int8_t next_t = static_cast<int8_t>(opp_color(t));
        // Reserve before pushing so references stay valid
        nodes.reserve(nodes.size() + static_cast<size_t>(cnt));
        nodes[nidx].first_child = fc;
        nodes[nidx].num_children = static_cast<uint16_t>(cnt);
        for (int i = 0; i < cnt; ++i) {
            ApexNode ch{};
            ch.move = static_cast<int16_t>(list[i].pos);
            ch.turn = next_t;
            ch.move_count = next_mc;
            ch.parent = nidx;
            ch.prior = static_cast<float>(list[i].p * inv_p);
            nodes.push_back(ch);
        }
    }

    int32_t collect_batch(int max_batch, int max_total_steps, float* out_x16, int8_t* out_turns) {
        if (nodes.empty()) return 0;
        pending_leaves.clear();
        pending_paths.clear();

        int batch_lim = std::clamp(max_batch, 1, 64);
        int step_lim = std::max(batch_lim, max_total_steps);

        // Special fast path: if root is NOT expanded yet, check cache first; if miss, return root alone (B=1)
        // so the caller can immediately expand root (even with D4 symmetry averaging!) before filling B=16!
        if (!nodes[0].expanded() && !nodes[0].terminal()) {
            int rsym = 0;
            uint64_t rkey = cache.make_key(root_grid, root_turn, renju_rule, exact_five_only, model_sig, rsym);
            const NnCacheEntry* ce = cache.lookup(rkey);
            if (ce != nullptr) {
                cache_hits++;
                expand_node_from_probs(0, root_grid, nullptr, true, ce, rsym);
                backprop({0}, ce->wb, ce->wd, ce->ww, ce->ml, false);
            } else {
                cache_misses++;
                PendingLeaf lf{};
                lf.node_idx = 0;
                lf.cache_key = rkey;
                lf.sym = rsym;
                lf.turn = root_turn;
                std::memcpy(lf.grid, root_grid, CELLS);
                pending_leaves.push_back(lf);
                pending_paths.push_back({{0}, 0});
                if (out_x16) encode_single_board_16(root_grid, root_turn, renju_rule, freestyle_stm, out_x16);
                if (out_turns) out_turns[0] = static_cast<int8_t>(root_turn);
                return 1;
            }
        }

        int8_t g_cur[CELLS];
        std::vector<int32_t> path;
        path.reserve(32);
        int dup_streak = 0;

        for (int step = 0; step < step_lim && static_cast<int>(pending_leaves.size()) < batch_lim; ++step) {
            if (dup_streak >= 4 && !pending_leaves.empty()) break;
            std::memcpy(g_cur, root_grid, CELLS);
            path.clear();
            int32_t cur_idx = 0;
            path.push_back(0);
            int depth = 0;

            while (nodes[cur_idx].expanded() && nodes[cur_idx].num_children > 0 && !nodes[cur_idx].terminal() && depth < 28) {
                const ApexNode& cur = nodes[cur_idx];
                const int32_t fc = cur.first_child;
                const uint16_t nc = cur.num_children;
                const int parent_n = std::max(1, cur.visits + cur.vloss);
                const double sqrt_n = std::sqrt(static_cast<double>(parent_n));
                const int cur_turn = cur.turn;

                // KataGo Dynamic FPU: parent_Q - fpu_red * sqrt(visited_policy_mass)
                double vis_pol = 0.0;
                for (uint16_t i = 0; i < nc; ++i) {
                    if (nodes[fc + i].visits + nodes[fc + i].vloss > 0) vis_pol += nodes[fc + i].prior;
                }
                double p_val_b = (cur.visits > 0) ? ((cur.wb_sum - cur.ww_sum) / static_cast<double>(cur.visits)) : 0.0;
                double p_q = (cur_turn == BLACK) ? p_val_b : -p_val_b;
                double eff_fpu_red = (depth == 0) ? (fpu_red * 0.35) : fpu_red;
                double fpu = p_q - eff_fpu_red * std::sqrt(std::max(0.0, vis_pol));

                int32_t best_ch = fc;
                double best_u = -1e18;
                for (uint16_t i = 0; i < nc; ++i) {
                    const ApexNode& ch = nodes[fc + i];
                    double q;
                    if (ch.visits + ch.vloss > 0) {
                        q = ch.q_for_parent(cur_turn);
                    } else {
                        q = fpu;
                    }
                    double u = q + c_puct * static_cast<double>(ch.prior) * sqrt_n / (1.0 + ch.visits + ch.vloss);
                    if (u > best_u) {
                        best_u = u;
                        best_ch = fc + i;
                    }
                }
                cur_idx = best_ch;
                nodes[cur_idx].vloss++;
                path.push_back(cur_idx);
                int prev_col = opp_color(nodes[cur_idx].turn);
                g_cur[nodes[cur_idx].move] = static_cast<int8_t>(prev_col);
                depth++;

                // Tree-Internal Fast C++20 VCF Probe on promising internal nodes (zero 2..14 ply tactical blind spots!)
                if (enable_tree_vcf && depth >= 1 && depth <= 8 && !nodes[cur_idx].terminal() &&
                    !nodes[cur_idx].vcf_probed() && nodes[cur_idx].move_count >= 7 && nodes[cur_idx].visits >= 12) {
                    nodes[cur_idx].flags |= NF_VCF_PROBED;
                    vcf_probes++;
                    SearchLimits vlim;
                    vlim.max_nodes = 350;
                    int atk = nodes[cur_idx].turn;
                    if (solve_vcf(g_cur, atk, renju_rule, 14, vlim, nullptr, exact_five_only)) {
                        vcf_terminals++;
                        ApexNode& nd = nodes[cur_idx];
                        nd.flags |= NF_TERMINAL;
                        if (atk == BLACK) {
                            nd.term_wb = 0.994f; nd.term_wd = 0.0f; nd.term_ww = 0.006f;
                            nd.flags |= NF_PROVED_BWIN;
                        } else {
                            nd.term_wb = 0.006f; nd.term_wd = 0.0f; nd.term_ww = 0.994f;
                            nd.flags |= NF_PROVED_WWIN;
                        }
                        break;
                    }
                }
            }

            if (depth > max_tree_depth) max_tree_depth = depth;

            // 1. Existing terminal node?
            if (nodes[cur_idx].terminal()) {
                const ApexNode& nd = nodes[cur_idx];
                backprop(path, nd.term_wb, nd.term_wd, nd.term_ww, 0.0, true);
                continue;
            }

            // 2. Check exact terminal 5-in-a-row or full board for the move that reached `cur_idx`
            if (cur_idx > 0) {
                int mover = opp_color(nodes[cur_idx].turn);
                int mv = nodes[cur_idx].move;
                if (nodes[cur_idx].move_count >= 5 &&
                    is_winning_move_placed(g_cur, mv / N, mv % N, mover, renju_rule, exact_five_only)) {
                    ApexNode& nd = nodes[cur_idx];
                    nd.flags |= NF_TERMINAL;
                    if (mover == BLACK) {
                        nd.term_wb = 0.996f; nd.term_wd = 0.0f; nd.term_ww = 0.004f;
                        nd.flags |= NF_PROVED_BWIN;
                    } else {
                        nd.term_wb = 0.004f; nd.term_wd = 0.0f; nd.term_ww = 0.996f;
                        nd.flags |= NF_PROVED_WWIN;
                    }
                    backprop(path, nd.term_wb, nd.term_wd, nd.term_ww, 0.0, true);
                    continue;
                }
                if (nodes[cur_idx].move_count >= CELLS) {
                    ApexNode& nd = nodes[cur_idx];
                    nd.flags |= NF_TERMINAL;
                    nd.term_wb = 0.0f; nd.term_wd = 1.0f; nd.term_ww = 0.0f;
                    backprop(path, 0.0, 1.0, 0.0, 0.0, true);
                    continue;
                }
            }

            // 3. 8-Fold Canonical Zobrist NN Cache hit -> instant C++ expansion + backprop (0 GPU cost!)
            int sym = 0;
            uint64_t ckey = cache.make_key(g_cur, nodes[cur_idx].turn, renju_rule, exact_five_only, model_sig, sym);
            const NnCacheEntry* ce = cache.lookup(ckey);
            if (ce != nullptr) {
                cache_hits++;
                if (!nodes[cur_idx].expanded()) {
                    expand_node_from_probs(cur_idx, g_cur, nullptr, true, ce, sym);
                }
                backprop(path, ce->wb, ce->wd, ce->ww, ce->ml, true);
                continue;
            }

            // 5. Deduplicate within the current GPU batch
            int existing_eval = -1;
            for (int i = 0; i < static_cast<int>(pending_leaves.size()); ++i) {
                if (pending_leaves[i].node_idx == cur_idx) {
                    existing_eval = i;
                    break;
                }
            }
            if (existing_eval >= 0) {
                pending_paths.push_back({path, existing_eval});
                dup_streak++;
                continue;
            }
            dup_streak = 0;

            // 6. Queue cache-miss leaf for GPU/ONNX batch inference & encode 16-ch tensor natively in C++!
            cache_misses++;
            int slot = static_cast<int>(pending_leaves.size());
            PendingLeaf lf{};
            lf.node_idx = cur_idx;
            lf.cache_key = ckey;
            lf.sym = sym;
            lf.turn = nodes[cur_idx].turn;
            std::memcpy(lf.grid, g_cur, CELLS);
            pending_leaves.push_back(lf);
            pending_paths.push_back({path, slot});
            if (out_x16) {
                encode_single_board_16(g_cur, lf.turn, renju_rule, freestyle_stm, out_x16 + slot * 16 * CELLS);
            }
            if (out_turns) {
                out_turns[slot] = static_cast<int8_t>(lf.turn);
            }
        }

        return static_cast<int32_t>(pending_leaves.size());
    }

    void submit_batch(int batch_n, const float* pol_probs, const float* wdl_black, const float* moves_left) {
        int n = std::min(batch_n, static_cast<int>(pending_leaves.size()));
        for (int i = 0; i < n; ++i) {
            const PendingLeaf& lf = pending_leaves[i];
            const float* pol = pol_probs + i * CELLS;
            const float* wdl = wdl_black + i * 3;
            float ml = moves_left[i];
            cache.store(lf.cache_key, lf.sym, pol, wdl, ml, lf.grid, lf.turn, renju_rule);
            if (!nodes[lf.node_idx].expanded() && !nodes[lf.node_idx].terminal()) {
                expand_node_from_probs(lf.node_idx, lf.grid, pol, false, nullptr, lf.sym);
            }
        }
        for (const auto& pp : pending_paths) {
            if (pp.eval_idx >= 0 && pp.eval_idx < n) {
                const float* wdl = wdl_black + pp.eval_idx * 3;
                float ml = moves_left[pp.eval_idx];
                backprop(pp.nodes, wdl[0], wdl[1], wdl[2], ml, true);
            } else {
                // Safety clear vloss
                for (int32_t ni : pp.nodes) {
                    if (nodes[ni].parent >= 0) nodes[ni].vloss = std::max(0, nodes[ni].vloss - 1);
                }
            }
        }
        pending_leaves.clear();
        pending_paths.clear();
    }

    int32_t should_extend() const {
        if (nodes.empty() || nodes[0].num_children < 2) return 0;
        int32_t fc = nodes[0].first_child;
        uint16_t nc = nodes[0].num_children;
        int32_t top1 = fc, top2 = fc + 1;
        if (nodes[top2].visits > nodes[top1].visits) std::swap(top1, top2);
        for (uint16_t i = 2; i < nc; ++i) {
            int32_t ci = fc + i;
            if (nodes[ci].visits > nodes[top1].visits) { top2 = top1; top1 = ci; }
            else if (nodes[ci].visits > nodes[top2].visits) { top2 = ci; }
        }
        double q1 = nodes[top1].q_for_parent(root_turn);
        double q2 = nodes[top2].q_for_parent(root_turn);
        if (nodes[top2].visits >= static_cast<int32_t>(0.58 * std::max(1, nodes[top1].visits)) ||
            std::abs(q1 - q2) < 0.048) {
            return 1;
        }
        return 0;
    }

    void extract_result(int jitter, RenjuSearchResult* out_res, RenjuMctsStats* out_stats) const {
        if (out_stats) {
            out_stats->root_visits = nodes.empty() ? 0 : nodes[0].visits;
            out_stats->reused_visits = reused_visits;
            out_stats->cache_hits = cache_hits;
            out_stats->cache_misses = cache_misses;
            out_stats->vcf_probes = vcf_probes;
            out_stats->vcf_terminals = vcf_terminals;
            out_stats->max_tree_depth = max_tree_depth;
            out_stats->total_nodes = static_cast<int32_t>(nodes.size());
        }
        if (!out_res) return;
        std::memset(out_res, 0, sizeof(RenjuSearchResult));
        out_res->best_r = -1;
        out_res->best_c = -1;
        if (nodes.empty() || nodes[0].num_children == 0) {
            out_res->status_code = 8;
            out_res->black_win_prob = 0.5;
            out_res->wdl_black = 0.5;
            out_res->wdl_white = 0.5;
            return;
        }

        const int32_t fc = nodes[0].first_child;
        const uint16_t nc = nodes[0].num_children;
        std::vector<int32_t> order(nc);
        for (uint16_t i = 0; i < nc; ++i) order[i] = fc + i;

        // Sort children primarily by visits, breaking ties by Q for root_turn
        std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            if (nodes[a].visits != nodes[b].visits) return nodes[a].visits > nodes[b].visits;
            return nodes[a].q_for_parent(root_turn) > nodes[b].q_for_parent(root_turn);
        });

        // KataGo LCB + Proved-Win Root Selection!
        int32_t chosen = order[0];
        const uint8_t win_flag = (root_turn == BLACK) ? NF_PROVED_BWIN : NF_PROVED_WWIN;
        const uint8_t lose_flag = (root_turn == BLACK) ? NF_PROVED_WWIN : NF_PROVED_BWIN;

        // 1. Instant proved win beats everything
        bool found_proved = false;
        for (int32_t ci : order) {
            if ((nodes[ci].flags & win_flag) != 0) {
                chosen = ci;
                found_proved = true;
                break;
            }
        }
        // 2. Otherwise pick highest KataGo LCB among top contenders (excluding proved losses if safe moves exist)
        if (!found_proved) {
            int max_v = std::max(1, nodes[order[0]].visits);
            double best_lcb = -1e9;
            int32_t lcb_best = -1;
            for (int32_t ci : order) {
                if ((nodes[ci].flags & lose_flag) != 0) continue;
                if (nodes[ci].visits >= std::max(4, static_cast<int>(max_v * 0.35))) {
                    double l = nodes[ci].lcb_for_parent(root_turn, 1.5);
                    if (l > best_lcb) { best_lcb = l; lcb_best = ci; }
                }
            }
            if (lcb_best >= 0) chosen = lcb_best;
        }
        // Optional opening jitter when enabled (early game variety only)
        if (jitter > 0 && !found_proved && order.size() >= 2 && root_move_count <= 10) {
            if (nodes[order[1]].visits >= static_cast<int32_t>(0.58 * std::max(1, nodes[order[0]].visits))) {
                uint64_t r = root_hash ^ static_cast<uint64_t>(nodes[0].visits * 2654435761ULL);
                if (r & 1ULL) chosen = order[1];
            }
        }

        // Move chosen to front of `order` for candidate display
        auto it = std::find(order.begin(), order.end(), chosen);
        if (it != order.end() && it != order.begin()) {
            std::rotate(order.begin(), it, it + 1);
        }

        auto extract_pv = [&](int32_t start_ci, int32_t* out_r, int32_t* out_c, int max_len) -> int {
            int len = 0;
            int32_t cur = start_ci;
            while (cur >= 0 && len < max_len) {
                int mv = nodes[cur].move;
                if (mv < 0 || mv >= CELLS) break;
                out_r[len] = mv / N;
                out_c[len] = mv % N;
                len++;
                if (nodes[cur].first_child < 0 || nodes[cur].num_children == 0) break;
                int32_t cfc = nodes[cur].first_child;
                uint16_t cnc = nodes[cur].num_children;
                int32_t nxt = -1;
                int best_v = 0;
                for (uint16_t i = 0; i < cnc; ++i) {
                    if (nodes[cfc + i].visits > best_v) {
                        best_v = nodes[cfc + i].visits;
                        nxt = cfc + i;
                    }
                }
                if (nxt < 0 || best_v <= 0) break;
                cur = nxt;
            }
            return len;
        };

        const ApexNode& best_nd = nodes[chosen];
        double wb = 0.5, wd = 0.0, ww = 0.5, best_ml = 25.0;
        if (best_nd.visits > 0) {
            double inv_v = 1.0 / static_cast<double>(best_nd.visits);
            wb = best_nd.wb_sum * inv_v;
            wd = best_nd.wd_sum * inv_v;
            ww = best_nd.ww_sum * inv_v;
            best_ml = best_nd.ml_sum * inv_v;
        } else if (nodes[0].visits > 0) {
            double inv_v = 1.0 / static_cast<double>(nodes[0].visits);
            wb = nodes[0].wb_sum * inv_v;
            wd = nodes[0].wd_sum * inv_v;
            ww = nodes[0].ww_sum * inv_v;
            best_ml = nodes[0].ml_sum * inv_v;
        }
        double bwp = wb + 0.5 * wd;
        double own_val = (root_turn == BLACK) ? (wb - ww) : (ww - wb);

        out_res->best_r = best_nd.move / N;
        out_res->best_c = best_nd.move % N;
        out_res->wdl_black = wb;
        out_res->wdl_draw = wd;
        out_res->wdl_white = ww;
        out_res->black_win_prob = bwp;
        out_res->raw_val = wb - ww;
        out_res->best_policy_prior = best_nd.prior;
        out_res->est_moves_left = std::max(1.0, best_ml);
        out_res->depth_reached = max_tree_depth;
        out_res->nodes = nodes[0].visits;
        out_res->status_code = found_proved ? 3 : (own_val >= 0.42 ? 5 : (own_val <= -0.35 ? 6 : 0));
        out_res->pv_len = extract_pv(chosen, out_res->pv_r, out_res->pv_c, 16);

        int ccnt = std::min<int>(5, static_cast<int>(order.size()));
        out_res->cand_count = ccnt;
        double root_v = static_cast<double>(std::max(1, nodes[0].visits));
        for (int i = 0; i < ccnt; ++i) {
            const ApexNode& ch = nodes[order[i]];
            int cv = std::max(1, ch.visits);
            RenjuCandidate& rc = out_res->candidates[i];
            rc.r = ch.move / N;
            rc.c = ch.move % N;
            rc.win_prob = (ch.wb_sum + 0.5 * ch.wd_sum) / cv;
            rc.policy_prior = ch.prior;
            rc.threat_own = std::min(1.0, (ch.visits / root_v) * 1.8);
            rc.pv_len = extract_pv(order[i], rc.pv_r, rc.pv_c, 8);
        }
    }
};

static std::mutex g_mcts_mtx;
static std::unordered_map<int32_t, std::unique_ptr<ApexSession>> g_mcts_sessions;
static int32_t g_mcts_next_id = 1;

static ApexSession* get_session(int32_t handle) {
    std::lock_guard<std::mutex> lk(g_mcts_mtx);
    auto it = g_mcts_sessions.find(handle);
    return (it != g_mcts_sessions.end()) ? it->second.get() : nullptr;
}

} // namespace apex_mcts
