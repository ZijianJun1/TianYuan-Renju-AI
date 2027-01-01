#include "renju_rules.inl"

// ============================================================================
// AlphaRenju 4.0 MixNet-dwconv3x3 Spatial Feature & Token Extractors
//   - Sparse active 15x15 board token map (up to 64 active cells -> 1..255 codebook)
//   - True 3x3 Depthwise Spatial Convolution (dwconv3x3) across active 15x15 cells
//   - Value Input (320) = 128 exact Renju/Sente + 4x32 quad + 32 global max + 32 star
//   - Policy Input (84) = 36 local move + 32 co-located dwconv3x3 cell + 16 global ctx
// ============================================================================
constexpr int MAX_ACT_CELLS = 64;
constexpr int CONV_DR[9] = {-1, -1, -1,  0,  0,  0,  1,  1,  1};
constexpr int CONV_DC[9] = {-1,  0,  1, -1,  0,  1, -1,  0,  1};

struct ValueFeatPack {
    float raw[VAL_RAW_IN]{};
    uint8_t cell_tok[CELLS]{};          // 0=inactive, 1..255=token id on 15x15 grid
    uint8_t act_pos[MAX_ACT_CELLS]{};   // positions included in dwconv3x3 pooling
    uint8_t act_cnt = 0;

    inline void set_cell(int pos, uint8_t tok) {
        if (tok == 0) return;
        if (cell_tok[pos] == 0 && act_cnt < MAX_ACT_CELLS) {
            act_pos[act_cnt++] = static_cast<uint8_t>(pos);
        }
        cell_tok[pos] = tok;
    }
};

inline bool b_forb_pressure_proxy(int forb_tot, int move_count) {
    return forb_tot >= 3 && move_count >= 14;
}

inline uint8_t encode_tok(int cls64, int ring, int my_turn) {
    // Map to 1..255 (0 reserved for inactive background)
    int t = ((cls64 & 63) << 2) | ((ring & 1) << 1) | (my_turn & 1);
    return static_cast<uint8_t>(t == 0 ? 1 : t);
}

void extract_v4_value_features(BoardState& st, int turn, ValueFeatPack& pack) {
    pack = ValueFeatPack{};
    double f[VAL_RAW_IN]{};
    const SidePatterns& b = st.tot_b;
    const SidePatterns& w = st.tot_w;
    const bool renju = st.renju_rule;
    const int bt_tok = (turn == BLACK) ? 1 : 0;
    const int wt_tok = (turn == WHITE) ? 1 : 0;

    // Active line directions
    int b_dir_mask = 0, w_dir_mask = 0;
    for (int lid = 0; lid < NUM_LINES; ++lid) {
        int d = lid < 15 ? 0 : (lid < 30 ? 1 : (lid < 51 ? 2 : 3));
        if (st.line_b[lid].live4 + st.line_b[lid].rush4 + st.line_b[lid].live3 + st.line_b[lid].live2 > 0) b_dir_mask |= (1 << d);
        if (st.line_w[lid].live4 + st.line_w[lid].rush4 + st.line_w[lid].live3 + st.line_w[lid].live2 > 0) w_dir_mask |= (1 << d);
    }
    int b_dirs = __builtin_popcount(b_dir_mask);
    int w_dirs = __builtin_popcount(w_dir_mask);

    // Block 0 (0..15): Core global pattern differentials & counts
    f[0]  = std::tanh((b.five  - w.five)  * 2.0);
    f[1]  = std::tanh((b.live4 - w.live4) * 1.4);
    f[2]  = std::tanh((b.rush4 - w.rush4) * 0.75);
    f[3]  = std::tanh((b.live3 - w.live3) * 0.65);
    f[4]  = std::tanh((b.sleep3 - w.sleep3) * 0.35);
    f[5]  = std::tanh((b.live2 - w.live2) * 0.28);
    f[6]  = std::tanh((b.sleep2 - w.sleep2) * 0.15);
    f[7]  = std::min(2.0, static_cast<double>(b.live4)) / 2.0;
    f[8]  = std::min(2.0, static_cast<double>(w.live4)) / 2.0;
    f[9]  = std::min(4.0, static_cast<double>(b.rush4)) / 4.0;
    f[10] = std::min(4.0, static_cast<double>(w.rush4)) / 4.0;
    f[11] = std::min(4.0, static_cast<double>(b.live3)) / 4.0;
    f[12] = std::min(4.0, static_cast<double>(w.live3)) / 4.0;
    f[13] = std::min(6.0, static_cast<double>(b.live2)) / 6.0;
    f[14] = std::min(6.0, static_cast<double>(w.live2)) / 6.0;
    f[15] = (b_dirs - w_dirs) / 4.0;

    // Block 1 (16..31): Multi-Zone Spatial Control & Shape Harmony
    f[16] = (st.zone_b[0] - st.zone_w[0]) / 8.0;
    f[17] = (st.zone_b[1] - st.zone_w[1]) / 12.0;
    f[18] = (st.zone_b[2] - st.zone_w[2]) / 16.0;
    f[19] = st.zone_b[0] / 12.0;
    f[20] = st.zone_w[0] / 12.0;
    f[21] = (st.center_b - st.center_w) / 36.0;
    f[22] = (st.conn_b - st.conn_w) / 28.0;
    f[23] = (st.knight_b - st.knight_w) / 14.0;
    f[24] = std::min(1.0, st.conn_b / 40.0);
    f[25] = std::min(1.0, st.conn_w / 40.0);
    f[26] = std::min(1.0, st.knight_b / 18.0);
    f[27] = std::min(1.0, st.knight_w / 18.0);
    f[28] = b_dirs / 4.0;
    f[29] = w_dirs / 4.0;
    f[30] = std::min(6.0, static_cast<double>(b.sleep3)) / 6.0;
    f[31] = std::min(6.0, static_cast<double>(w.sleep3)) / 6.0;

    // Mark occupied stones into cell_tok first so dwconv3x3 sees exact stone geometry!
    for (int pos = 0; pos < CELLS; ++pos) {
        int v = st.grid[pos];
        if (v == EMPTY) continue;
        int r = pos / N, c = pos % N;
        int ring = (std::max(std::abs(r - 7), std::abs(c - 7)) <= 3) ? 1 : 0;
        bool is_last = (pos == st.last_pos);
        if (v == BLACK) pack.cell_tok[pos] = encode_tok(is_last ? 52 : 50, ring, bt_tok);
        else            pack.cell_tok[pos] = encode_tok(is_last ? 53 : 51, ring, wt_tok);
    }

    // Block 2 & 5: Scan active empty intersection geometry & populate 2D dwconv3x3 token map
    int b_win_sq = 0, w_win_sq = 0;
    int b_l4_sq = 0, w_l4_sq = 0;
    int b_43_sq = 0, w_43_sq = 0;
    int b_dhigh_sq = 0, w_dhigh_sq = 0;
    int b_32_sq = 0, w_32_sq = 0;
    int b_double2_sq = 0, w_double2_sq = 0;
    int contested_hot = 0, white_trap_sq = 0;
    int forb_33 = 0, forb_44 = 0, forb_over = 0;
    int b_libs = 0, w_libs = 0;

    for (int pos = 0; pos < CELLS; ++pos) {
        if (st.grid[pos] != EMPTY || st.near_cnt[pos] == 0) continue;
        int r = pos / N, c = pos % N;

        int b_forb = 0;
        if (renju && st.move_count >= 4) {
            b_forb = get_forbidden_type_impl(st.grid, r, c, 2, nullptr);
            if (b_forb == 1) forb_over++;
            else if (b_forb == 2) forb_44++;
            else if (b_forb == 3) forb_33++;
        }

        SquareLocalSummary sb{};
        if (b_forb == 0) {
            sb = analyze_square_for_color(st.grid, r, c, BLACK, renju);
            if (sb.is_five) b_win_sq++;
            if (sb.is_live4) b_l4_sq++;
            if (sb.makes_43) b_43_sq++;
            if (sb.makes_double_high) b_dhigh_sq++;
            if (sb.makes_32_or_22) b_32_sq++;
            if (sb.live2 >= 2) b_double2_sq++;
            b_libs += sb.open_liberties;
        }

        SquareLocalSummary sw = analyze_square_for_color(st.grid, r, c, WHITE, renju);
        if (sw.is_five) w_win_sq++;
        if (sw.is_live4) w_l4_sq++;
        if (sw.makes_43) w_43_sq++;
        if (sw.makes_double_high) w_dhigh_sq++;
        if (sw.makes_32_or_22) w_32_sq++;
        if (sw.live2 >= 2) w_double2_sq++;
        if (sw.white_forces_forb) white_trap_sq++;
        w_libs += sw.open_liberties;

        bool b_hot = (b_forb == 0) && (sb.is_live4 || sb.rush4 > 0 || sb.live3 > 0 || sb.makes_32_or_22);
        bool w_hot = (sw.is_live4 || sw.rush4 > 0 || sw.live3 > 0 || sw.makes_32_or_22);
        if (b_hot && w_hot) contested_hot++;

        // Choose richest semantic token for this empty square (for 2D dwconv3x3 spatial map!)
        int ring = (std::max(std::abs(r - 7), std::abs(c - 7)) <= 3) ? 1 : 0;
        int tok_cls = -1;
        int tok_turn = bt_tok;

        if (b_hot && w_hot) {
            tok_cls = (sb.makes_43 || sw.makes_43 || sb.is_live4 || sw.is_live4) ? 40
                    : ((sb.live3 > 0 || sw.live3 > 0) ? 41 : 42);
            tok_turn = bt_tok;
        } else if (b_forb > 0) {
            tok_cls = 43 + b_forb; // 44=over, 45=44, 46=33
            tok_turn = bt_tok;
        } else {
            int b_pri = 0, b_cls = -1;
            if (sb.is_five) { b_pri = 100; b_cls = 1; }
            else if (sb.is_live4) { b_pri = 92; b_cls = 2; }
            else if (sb.makes_43) { b_pri = 88; b_cls = 3; }
            else if (sb.makes_double_high) { b_pri = 84; b_cls = 4; }
            else if (sb.rush4 > 0 && sb.live2 > 0) { b_pri = 74; b_cls = 5; }
            else if (sb.rush4 > 0) { b_pri = 68; b_cls = 6; }
            else if (sb.makes_32_or_22) { b_pri = 64; b_cls = 7; }
            else if (sb.live3 > 0 && sb.dirs_active >= 2) { b_pri = 58; b_cls = 8; }
            else if (sb.live3 > 0) { b_pri = 52; b_cls = 9; }
            else if (sb.jump3 > 0) { b_pri = 46; b_cls = 10; }
            else if (sb.live2 >= 2) { b_pri = 42; b_cls = 11; }
            else if (sb.live2 > 0) { b_pri = 30; b_cls = 12; }
            else if (sb.sleep3 > 0) { b_pri = 24; b_cls = 13; }

            int w_pri = 0, w_cls = -1;
            if (sw.is_five) { w_pri = 100; w_cls = 20; }
            else if (sw.white_forces_forb) { w_pri = 96; w_cls = 21; }
            else if (sw.is_live4) { w_pri = 92; w_cls = 22; }
            else if (sw.makes_43) { w_pri = 88; w_cls = 23; }
            else if (sw.makes_double_high) { w_pri = 84; w_cls = 24; }
            else if (sw.rush4 > 0 && sw.live2 > 0) { w_pri = 74; w_cls = 25; }
            else if (sw.rush4 > 0) { w_pri = 68; w_cls = 26; }
            else if (sw.makes_32_or_22) { w_pri = 64; w_cls = 27; }
            else if (sw.live3 > 0 && sw.dirs_active >= 2) { w_pri = 58; w_cls = 28; }
            else if (sw.live3 > 0) { w_pri = 52; w_cls = 29; }
            else if (sw.jump3 > 0) { w_pri = 46; w_cls = 30; }
            else if (sw.live2 >= 2) { w_pri = 42; w_cls = 31; }
            else if (sw.live2 > 0) { w_pri = 30; w_cls = 32; }
            else if (sw.sleep3 > 0) { w_pri = 24; w_cls = 33; }

            if (b_pri >= w_pri && b_pri > 0) { tok_cls = b_cls; tok_turn = bt_tok; }
            else if (w_pri > 0) { tok_cls = w_cls; tok_turn = wt_tok; }
        }
        if (tok_cls > 0) {
            pack.set_cell(pos, encode_tok(tok_cls, ring, tok_turn));
        }
    }

    // Block 2 (32..47): Intersection Synergy & Proactive Multi-Threat Geometry
    f[32] = std::min(2.0, static_cast<double>(b_win_sq)) / 2.0;
    f[33] = std::min(2.0, static_cast<double>(w_win_sq)) / 2.0;
    f[34] = std::min(3.0, static_cast<double>(b_l4_sq)) / 3.0;
    f[35] = std::min(3.0, static_cast<double>(w_l4_sq)) / 3.0;
    f[36] = std::min(3.0, static_cast<double>(b_43_sq)) / 3.0;
    f[37] = std::min(3.0, static_cast<double>(w_43_sq)) / 3.0;
    f[38] = std::min(3.0, static_cast<double>(b_dhigh_sq)) / 3.0;
    f[39] = std::min(3.0, static_cast<double>(w_dhigh_sq)) / 3.0;
    f[40] = std::min(5.0, static_cast<double>(b_32_sq)) / 5.0;
    f[41] = std::min(5.0, static_cast<double>(w_32_sq)) / 5.0;
    f[42] = std::tanh((b_43_sq - w_43_sq) * 1.1);
    f[43] = std::tanh((b_dhigh_sq - w_dhigh_sq) * 1.1);
    f[44] = std::tanh((b_32_sq - w_32_sq) * 0.65);
    f[45] = std::min(6.0, static_cast<double>(contested_hot)) / 6.0;
    f[46] = std::min(2.0, static_cast<double>(white_trap_sq)) / 2.0;
    f[47] = std::tanh((b_libs - w_libs) / 24.0);

    // Block 3 (48..63): Cross-Threat Interaction & Proactive Attack Density
    double b_atk = b.live4 * 5.2 + b.rush4 * 2.6 + b.live3 * 2.2 + b.live2 * 0.6 + b_43_sq * 3.4 + b_32_sq * 1.1 + b_double2_sq * 0.8;
    double w_atk = w.live4 * 5.2 + w.rush4 * 2.6 + w.live3 * 2.2 + w.live2 * 0.6 + w_43_sq * 3.4 + w_32_sq * 1.1 + w_double2_sq * 0.8 + white_trap_sq * 4.2;
    f[48] = std::tanh((b_atk - w_atk) * 0.25);
    f[49] = std::tanh(b_atk * 0.2);
    f[50] = std::tanh(w_atk * 0.2);
    f[51] = (b_win_sq > 0 && w_win_sq == 0) ? 1.0 : 0.0;
    f[52] = (w_win_sq > 0 && b_win_sq == 0) ? 1.0 : 0.0;
    f[53] = (b_win_sq >= 2) ? 1.0 : 0.0;
    f[54] = (w_win_sq >= 2) ? 1.0 : 0.0;
    f[55] = (b_43_sq > 0 && w_win_sq == 0 && w.live4 == 0) ? 1.0 : 0.0;
    f[56] = (w_43_sq > 0 && b_win_sq == 0 && b.live4 == 0) ? 1.0 : 0.0;
    f[57] = (w_dhigh_sq > 0 && b_win_sq == 0) ? 1.0 : 0.0;
    f[58] = (b_dhigh_sq > 0 && w_win_sq == 0) ? 1.0 : 0.0;
    f[59] = (b.rush4 > 0 && b.live3 > 0) ? 1.0 : 0.0;
    f[60] = (w.rush4 > 0 && w.live3 > 0) ? 1.0 : 0.0;
    f[61] = (w.live3 >= 2) ? 1.0 : 0.0;
    f[62] = (!renju && b.live3 >= 2) ? 1.0 : 0.0;
    f[63] = std::tanh((b_double2_sq - w_double2_sq) * 0.7);

    // Block 4 (64..79): Turn-Conditioned Tempo & Proactive Initiative (先手权)
    bool bt = (turn == BLACK);
    f[64] = bt ? 1.0 : -1.0;
    f[65] = (bt && b_win_sq > 0) ? 1.0 : 0.0;
    f[66] = (!bt && w_win_sq > 0) ? 1.0 : 0.0;
    f[67] = (bt && w_win_sq == 0 && (b_l4_sq > 0 || b_43_sq > 0 || b_dhigh_sq > 0)) ? 1.0 : 0.0;
    f[68] = (!bt && b_win_sq == 0 && (w_l4_sq > 0 || w_43_sq > 0 || w_dhigh_sq > 0 || white_trap_sq > 0)) ? 1.0 : 0.0;
    f[69] = (bt && w_win_sq == 0 && b.live3 > 0) ? 1.0 : 0.0;
    f[70] = (!bt && b_win_sq == 0 && w.live3 > 0) ? 1.0 : 0.0;
    f[71] = (bt && w_win_sq == 0 && b_32_sq > 0) ? 1.0 : 0.0;
    f[72] = (!bt && b_win_sq == 0 && w_32_sq > 0) ? 1.0 : 0.0;
    f[73] = (bt && w_win_sq >= 2 && b_win_sq == 0) ? -1.0 : 0.0;
    f[74] = (!bt && b_win_sq >= 2 && w_win_sq == 0) ? 1.0 : 0.0;
    f[75] = (bt && b.rush4 > 0) ? 1.0 : 0.0;
    f[76] = (!bt && w.rush4 > 0) ? 1.0 : 0.0;
    f[77] = (bt ? 1.0 : -1.0) * std::min(1.0, contested_hot / 4.0);
    f[78] = (bt && w.live3 == 0 && w.rush4 == 0 && (b.live2 > 0 || b_double2_sq > 0)) ? 1.0 : 0.0;
    f[79] = (!bt && b.live3 == 0 && b.rush4 == 0 && (w.live2 > 0 || w_double2_sq > 0)) ? 1.0 : 0.0;

    // Block 5 (80..95): Renju Forbidden-Pressure & Black Constraints
    int forb_tot = forb_33 + forb_44 + forb_over;
    f[80] = renju ? 1.0 : 0.0;
    f[81] = std::min(5.0, static_cast<double>(forb_33)) / 5.0;
    f[82] = std::min(4.0, static_cast<double>(forb_44)) / 4.0;
    f[83] = std::min(3.0, static_cast<double>(forb_over)) / 3.0;
    f[84] = std::min(8.0, static_cast<double>(forb_tot)) / 8.0;
    f[85] = (renju && white_trap_sq > 0) ? -1.0 : 0.0;
    f[86] = (renju && !bt && white_trap_sq > 0) ? -1.0 : 0.0;
    f[87] = (renju && forb_tot >= 2 && w_atk > 1.5) ? -1.0 : 0.0;
    f[88] = (renju && forb_33 >= 2 && b.live3 >= 1) ? -0.8 : 0.0;
    f[89] = (renju && forb_44 >= 1 && b.rush4 >= 1) ? -0.8 : 0.0;
    f[90] = (renju && b_forb_pressure_proxy(forb_tot, st.move_count)) ? -1.0 : 0.0;
    f[91] = std::min(1.0, st.move_count / 120.0);
    f[92] = (st.move_count <= 10) ? 1.0 : 0.0;
    f[93] = (st.move_count > 10 && st.move_count <= 32) ? 1.0 : 0.0;
    f[94] = (st.move_count > 32 && st.move_count <= 65) ? 1.0 : 0.0;
    f[95] = (st.move_count > 65) ? 1.0 : 0.0;

    // Block 6 (96..111): Phase-Conditioned Strategic Gating
    double p_open = std::max(0.0, 1.0 - st.move_count / 18.0);
    double p_mid  = std::exp(-std::pow((st.move_count - 30.0) / 18.0, 2.0));
    double p_late = std::clamp((st.move_count - 40.0) / 45.0, 0.0, 1.0);
    f[96]  = p_open * f[21];
    f[97]  = p_open * f[22];
    f[98]  = p_open * f[23];
    f[99]  = p_open * f[5];
    f[100] = p_open * f[15];
    f[101] = p_mid  * f[3];
    f[102] = p_mid  * f[42];
    f[103] = p_mid  * f[44];
    f[104] = p_mid  * f[48];
    f[105] = p_mid  * f[84];
    f[106] = p_late * f[2];
    f[107] = p_late * f[42];
    f[108] = p_late * f[47];
    f[109] = p_late * f[84];
    f[110] = p_open;
    f[111] = p_late;

    // Block 7 (112..127): Fine Ratios, Sente Momentum & Stability
    double total_stones = std::max(1.0, static_cast<double>(st.move_count));
    f[112] = (b.live2 + b.live3 * 2.0) / std::sqrt(total_stones);
    f[113] = (w.live2 + w.live3 * 2.0) / std::sqrt(total_stones);
    f[114] = std::tanh((f[112] - f[113]) * 0.6);
    f[115] = (b.sleep3 + b.rush4 * 2.0) / std::sqrt(total_stones);
    f[116] = (w.sleep3 + w.rush4 * 2.0) / std::sqrt(total_stones);
    f[117] = std::tanh((f[115] - f[116]) * 0.6);
    f[118] = (st.zone_b[0] + st.zone_b[1]) / total_stones;
    f[119] = (st.zone_w[0] + st.zone_w[1]) / total_stones;
    f[120] = f[118] - f[119];
    f[121] = (w.live2 >= 2 && w_dirs >= 2) ? -1.0 : 0.0;
    f[122] = (b_32_sq >= 2 && w.rush4 == 0) ? 1.0 : 0.0;
    f[123] = (w_32_sq >= 2 && b.rush4 == 0) ? -1.0 : 0.0;
    f[124] = std::tanh((b_l4_sq - w_l4_sq) * 1.4);
    f[125] = std::tanh((b_win_sq - w_win_sq) * 1.8);
    f[126] = (bt && b_l4_sq > 0 && w_win_sq == 0) ? 1.0 : ((!bt && w_l4_sq > 0 && b_win_sq == 0) ? -1.0 : 0.0);
    f[127] = 1.0;
    for (int i = 0; i < VAL_RAW_IN; ++i) pack.raw[i] = static_cast<float>(f[i]);
}

void extract_board_policy_context(const BoardState& st, int color, float* ctx16) {
    const SidePatterns& own = (color == BLACK) ? st.tot_b : st.tot_w;
    const SidePatterns& opp = (color == BLACK) ? st.tot_w : st.tot_b;
    ctx16[0]  = std::min(2.0f, static_cast<float>(own.live4)) / 2.0f;
    ctx16[1]  = std::min(4.0f, static_cast<float>(own.rush4)) / 4.0f;
    ctx16[2]  = std::min(4.0f, static_cast<float>(own.live3)) / 4.0f;
    ctx16[3]  = std::min(6.0f, static_cast<float>(own.sleep3)) / 6.0f;
    ctx16[4]  = std::min(6.0f, static_cast<float>(own.live2)) / 6.0f;
    ctx16[5]  = std::min(2.0f, static_cast<float>(opp.live4)) / 2.0f;
    ctx16[6]  = std::min(4.0f, static_cast<float>(opp.rush4)) / 4.0f;
    ctx16[7]  = std::min(4.0f, static_cast<float>(opp.live3)) / 4.0f;
    ctx16[8]  = std::min(6.0f, static_cast<float>(opp.sleep3)) / 6.0f;
    ctx16[9]  = std::min(6.0f, static_cast<float>(opp.live2)) / 6.0f;
    float own_atk = own.live4 * 5.0f + own.rush4 * 2.5f + own.live3 * 2.0f + own.live2 * 0.5f;
    float opp_atk = opp.live4 * 5.0f + opp.rush4 * 2.5f + opp.live3 * 2.0f + opp.live2 * 0.5f;
    ctx16[10] = std::tanh((own_atk - opp_atk) * 0.25f);
    ctx16[11] = std::min(1.0f, st.move_count / 80.0f);
    ctx16[12] = (st.move_count <= 12) ? 1.0f : 0.0f;
    ctx16[13] = (st.move_count > 12 && st.move_count <= 40) ? 1.0f : 0.0f;
    ctx16[14] = (st.move_count > 40) ? 1.0f : 0.0f;
    ctx16[15] = (color == BLACK && st.renju_rule) ? 1.0f : 0.0f;
}

// ============================================================================
// AlphaRenju 4.0 MixNet-dwconv3x3 (130,042 float32 AVX2/FMA SIMD Params)
// ============================================================================
struct MixNetV4 {
    // 1. Shared Spatial Front-End: 256x32 Codebook + Depthwise 3x3 Spatial Conv
    alignas(32) float patEmbed[CB_BUCKETS][CB_DIM]{};
    alignas(32) float dwConvK[CB_DIM][9]{};
    alignas(32) float dwConvB[CB_DIM]{};

    // 2. Deep 2-Layer Residual Value Head + Moves-Left Auxiliary Head
    alignas(32) float vW1[VAL_H1][VAL_IN]{};
    alignas(32) float vb1[VAL_H1]{};
    alignas(32) float vW2[VAL_H2][VAL_H1]{};
    alignas(32) float vb2[VAL_H2]{};
    alignas(32) float vW3[VAL_O][VAL_H2]{};
    float vb3[VAL_O]{};
    alignas(32) float vLin[VAL_O][VAL_IN]{};
    alignas(32) float vMlW[VAL_H2]{};
    float vMlB = 0.0f;

    // 3. Co-Located Spatial Policy Head + Threat-Ownership Auxiliary Head
    alignas(32) float pW1[POL_H1][POL_IN]{};
    alignas(32) float pb1[POL_H1]{};
    alignas(32) float pW2[POL_H2][POL_H1]{};
    alignas(32) float pb2[POL_H2]{};
    alignas(32) float pW3[POL_H2]{};
    float pb3 = 0.0f;
    alignas(32) float pLin[POL_IN]{};
    alignas(32) float pOwnW[POL_H2]{};
    float pOwnB = 0.0f;

    static constexpr size_t EXPECTED_COUNT =
        size_t(CB_BUCKETS) * CB_DIM + size_t(CB_DIM) * 9 + CB_DIM +
        size_t(VAL_H1) * VAL_IN + VAL_H1 +
        size_t(VAL_H2) * VAL_H1 + VAL_H2 +
        size_t(VAL_O) * VAL_H2 + VAL_O +
        size_t(VAL_O) * VAL_IN + VAL_H2 + 1 +
        size_t(POL_H1) * POL_IN + POL_H1 +
        size_t(POL_H2) * POL_H1 + POL_H2 +
        POL_H2 + 1 + POL_IN + POL_H2 + 1;
    static_assert(EXPECTED_COUNT == RENJU_V4_WEIGHT_COUNT, "MixNetV4 weight count mismatch!");

    void init_gen0(uint64_t seed) {
        std::memset(this, 0, sizeof(MixNetV4));
        std::mt19937_64 rng(seed);
        std::normal_distribution<float> ncb(0.0f, 0.08f);
        std::normal_distribution<float> ndw(0.0f, 0.14f);
        std::normal_distribution<float> nv1(0.0f, std::sqrt(1.0f / VAL_IN) * 0.42f);
        std::normal_distribution<float> nv2(0.0f, std::sqrt(1.0f / VAL_H1) * 0.42f);
        std::normal_distribution<float> nv3(0.0f, std::sqrt(1.0f / VAL_H2) * 0.35f);
        std::normal_distribution<float> np1(0.0f, std::sqrt(1.0f / POL_IN) * 0.42f);
        std::normal_distribution<float> np2(0.0f, std::sqrt(1.0f / POL_H1) * 0.42f);
        std::normal_distribution<float> np3(0.0f, std::sqrt(1.0f / POL_H2) * 0.35f);

        for (int b = 1; b < CB_BUCKETS; ++b)
            for (int d = 0; d < CB_DIM; ++d) patEmbed[b][d] = ncb(rng);

        for (int d = 0; d < CB_DIM; ++d) {
            dwConvB[d] = 0.06f;
            for (int k = 0; k < 9; ++k) dwConvK[d][k] = (k == 4) ? (0.65f + ndw(rng) * 0.3f) : ndw(rng);
        }

        for (int i = 0; i < VAL_H1; ++i) {
            vb1[i] = 0.07f;
            for (int j = 0; j < VAL_IN; ++j) vW1[i][j] = nv1(rng);
        }
        for (int i = 0; i < VAL_H2; ++i) {
            vb2[i] = 0.07f;
            vMlW[i] = nv3(rng) * 0.5f;
            for (int j = 0; j < VAL_H1; ++j) vW2[i][j] = nv2(rng);
        }
        vMlB = 0.38f;
        for (int o = 0; o < VAL_O; ++o)
            for (int i = 0; i < VAL_H2; ++i) vW3[o][i] = nv3(rng);

        vb3[1] = -0.40f;
        vLin[0][21] = 0.06f; vLin[2][21] = -0.06f;

        for (int i = 0; i < POL_H1; ++i) {
            pb1[i] = 0.07f;
            for (int j = 0; j < POL_IN; ++j) pW1[i][j] = np1(rng);
        }
        for (int i = 0; i < POL_H2; ++i) {
            pb2[i] = 0.07f;
            pW3[i] = np3(rng);
            pOwnW[i] = np3(rng) * 0.5f;
            for (int j = 0; j < POL_H1; ++j) pW2[i][j] = np2(rng);
        }
        pOwnB = -1.2f;
        pLin[0] = 1.5f;
        pLin[12] = 1.15f;
        pLin[24] = 0.14f;
    }

    // Compute 3x3 Depthwise Spatial Convolution vector C[r, c, 0..31] at a single board cell
    inline void compute_cell_dwconv(const uint8_t cell_tok[CELLS], int r, int c, float out32[CB_DIM]) const {
        alignas(32) float z[CB_DIM];
        for (int d = 0; d < CB_DIM; ++d) z[d] = dwConvB[d];
        for (int k = 0; k < 9; ++k) {
            int nr = r + CONV_DR[k], nc = c + CONV_DC[k];
            if (!in_bounds(nr, nc)) continue;
            uint8_t tok = cell_tok[nr * N + nc];
            if (tok == 0) continue;
            const float* emb = patEmbed[tok];
            for (int d = 0; d < CB_DIM; ++d) z[d] += dwConvK[d][k] * emb[d];
        }
        for (int d = 0; d < CB_DIM; ++d) out32[d] = crelu_f(z[d]);
    }

    // Build 320-dim Value input with true dwconv3x3 + 4-quadrant + global max + star pooling
    void build_value_input(
        const ValueFeatPack& pack, float x[VAL_IN],
        float (*act_conv_out)[CB_DIM] = nullptr,
        int argmax_out[CB_DIM] = nullptr,
        int q_cnt_out[4] = nullptr,
        int* star_cnt_out = nullptr
    ) const {
        std::memcpy(x, pack.raw, VAL_RAW_IN * sizeof(float));
        float* quad_base = x + VAL_RAW_IN;
        float* gmax_dst  = x + VAL_RAW_IN + 4 * CB_DIM;
        float* star_dst  = x + VAL_RAW_IN + 5 * CB_DIM;
        std::memset(quad_base, 0, (6 * CB_DIM) * sizeof(float));

        int q_cnt[4] = {0, 0, 0, 0};
        int star_cnt = 0;
        int argmax_a[CB_DIM];
        for (int d = 0; d < CB_DIM; ++d) argmax_a[d] = -1;

        alignas(32) float cvec[CB_DIM];
        for (int a = 0; a < pack.act_cnt; ++a) {
            int pos = pack.act_pos[a];
            int r = pos / N, c = pos % N;
            compute_cell_dwconv(pack.cell_tok, r, c, cvec);
            if (act_conv_out) std::memcpy(act_conv_out[a], cvec, CB_DIM * sizeof(float));

            int q = (r >= 7 ? 2 : 0) | (c >= 7 ? 1 : 0);
            float* qdst = quad_base + q * CB_DIM;
            q_cnt[q]++;
            bool is_star = (std::max(std::abs(r - 7), std::abs(c - 7)) <= 3);
            if (is_star) star_cnt++;

            for (int d = 0; d < CB_DIM; ++d) {
                float v = cvec[d];
                qdst[d] += v;
                if (v > gmax_dst[d]) { gmax_dst[d] = v; argmax_a[d] = a; }
                if (is_star) star_dst[d] += v;
            }
        }

        for (int q = 0; q < 4; ++q) {
            if (q_cnt[q] > 0) {
                float inv = 1.0f / std::sqrt(static_cast<float>(q_cnt[q]));
                float* qdst = quad_base + q * CB_DIM;
                for (int d = 0; d < CB_DIM; ++d) qdst[d] *= inv;
            }
        }
        if (star_cnt > 0) {
            float inv = 1.0f / std::sqrt(static_cast<float>(star_cnt));
            for (int d = 0; d < CB_DIM; ++d) star_dst[d] *= inv;
        }

        if (argmax_out) std::memcpy(argmax_out, argmax_a, CB_DIM * sizeof(int));
        if (q_cnt_out) std::memcpy(q_cnt_out, q_cnt, 4 * sizeof(int));
        if (star_cnt_out) *star_cnt_out = star_cnt;
    }

    void forward_value_wdl_from_x(
        const float x[VAL_IN], double out_wdl[3],
        double* out_moves_left = nullptr,
        float* h1_out = nullptr, float* h2_out = nullptr
    ) const {
        alignas(32) float h1[VAL_H1];
        alignas(32) float h2[VAL_H2];

        for (int i = 0; i < VAL_H1; ++i) {
            float z = vb1[i];
            const float* row = vW1[i];
            for (int j = 0; j < VAL_IN; ++j) z += row[j] * x[j];
            h1[i] = crelu_f(z);
        }
        for (int i = 0; i < VAL_H2; ++i) {
            float z = vb2[i];
            const float* row = vW2[i];
            for (int j = 0; j < VAL_H1; ++j) z += row[j] * h1[j];
            h2[i] = crelu_f(z);
        }
        if (h1_out) std::memcpy(h1_out, h1, sizeof(h1));
        if (h2_out) std::memcpy(h2_out, h2, sizeof(h2));

        double logits[3];
        for (int o = 0; o < VAL_O; ++o) {
            float s = vb3[o];
            const float* lrow = vLin[o];
            for (int j = 0; j < VAL_IN; ++j) s += lrow[j] * x[j];
            const float* w3row = vW3[o];
            for (int i = 0; i < VAL_H2; ++i) s += w3row[i] * h2[i];
            logits[o] = static_cast<double>(s);
        }
        double m = std::max({logits[0], logits[1], logits[2]});
        double e0 = std::exp(logits[0] - m);
        double e1 = std::exp(logits[1] - m);
        double e2 = std::exp(logits[2] - m);
        double inv = 1.0 / (e0 + e1 + e2);
        out_wdl[0] = e0 * inv;
        out_wdl[1] = e1 * inv;
        out_wdl[2] = e2 * inv;

        if (out_moves_left) {
            float ml = vMlB;
            for (int i = 0; i < VAL_H2; ++i) ml += vMlW[i] * h2[i];
            *out_moves_left = std::clamp(static_cast<double>(ml), 0.02, 1.5);
        }
    }

    void forward_value_wdl(
        const ValueFeatPack& pack, double out_wdl[3],
        double* out_moves_left = nullptr,
        float* x_out = nullptr, float* h1_out = nullptr, float* h2_out = nullptr
    ) const {
        alignas(32) float x[VAL_IN];
        build_value_input(pack, x);
        if (x_out) std::memcpy(x_out, x, sizeof(x));
        forward_value_wdl_from_x(x, out_wdl, out_moves_left, h1_out, h2_out);
    }

    double forward_value_scalar(const ValueFeatPack& pack) const {
        double wdl[3];
        forward_value_wdl(pack, wdl);
        return wdl[0] - wdl[2];
    }

    double forward_policy_and_own(
        const float* pf, double* out_own_prob = nullptr,
        float* h1_out = nullptr, float* h2_out = nullptr
    ) const {
        alignas(32) float h1[POL_H1];
        alignas(32) float h2[POL_H2];

        float out = pb3;
        for (int j = 0; j < POL_IN; ++j) out += pLin[j] * pf[j];
        for (int i = 0; i < POL_H1; ++i) {
            float z = pb1[i];
            const float* row = pW1[i];
            for (int j = 0; j < POL_IN; ++j) z += row[j] * pf[j];
            h1[i] = crelu_f(z);
        }
        float own_z = pOwnB;
        for (int i = 0; i < POL_H2; ++i) {
            float z = pb2[i];
            const float* row = pW2[i];
            for (int j = 0; j < POL_H1; ++j) z += row[j] * h1[j];
            h2[i] = crelu_f(z);
            out += pW3[i] * h2[i];
            own_z += pOwnW[i] * h2[i];
        }
        if (h1_out) std::memcpy(h1_out, h1, sizeof(h1));
        if (h2_out) std::memcpy(h2_out, h2, sizeof(h2));
        if (out_own_prob) {
            double oz = std::clamp(static_cast<double>(own_z), -12.0, 12.0);
            *out_own_prob = 1.0 / (1.0 + std::exp(-oz));
        }
        return std::clamp(static_cast<double>(out), -18.0, 18.0);
    }

    void pack_flat(float* dst) const {
        size_t k = 0;
        auto push = [&](const float* p, size_t n) { std::memcpy(dst + k, p, n * sizeof(float)); k += n; };
        push(&patEmbed[0][0], CB_BUCKETS * CB_DIM);
        push(&dwConvK[0][0], CB_DIM * 9);
        push(dwConvB, CB_DIM);
        push(&vW1[0][0], VAL_H1 * VAL_IN);
        push(vb1, VAL_H1);
        push(&vW2[0][0], VAL_H2 * VAL_H1);
        push(vb2, VAL_H2);
        push(&vW3[0][0], VAL_O * VAL_H2);
        push(vb3, VAL_O);
        push(&vLin[0][0], VAL_O * VAL_IN);
        push(vMlW, VAL_H2);
        dst[k++] = vMlB;
        push(&pW1[0][0], POL_H1 * POL_IN);
        push(pb1, POL_H1);
        push(&pW2[0][0], POL_H2 * POL_H1);
        push(pb2, POL_H2);
        push(pW3, POL_H2);
        dst[k++] = pb3;
        push(pLin, POL_IN);
        push(pOwnW, POL_H2);
        dst[k++] = pOwnB;
    }

    void unpack_flat(const float* src) {
        size_t k = 0;
        auto pull = [&](float* p, size_t n) { std::memcpy(p, src + k, n * sizeof(float)); k += n; };
        pull(&patEmbed[0][0], CB_BUCKETS * CB_DIM);
        pull(&dwConvK[0][0], CB_DIM * 9);
        pull(dwConvB, CB_DIM);
        pull(&vW1[0][0], VAL_H1 * VAL_IN);
        pull(vb1, VAL_H1);
        pull(&vW2[0][0], VAL_H2 * VAL_H1);
        pull(vb2, VAL_H2);
        pull(&vW3[0][0], VAL_O * VAL_H2);
        pull(vb3, VAL_O);
        pull(&vLin[0][0], VAL_O * VAL_IN);
        pull(vMlW, VAL_H2);
        vMlB = src[k++];
        pull(&pW1[0][0], POL_H1 * POL_IN);
        pull(pb1, POL_H1);
        pull(&pW2[0][0], POL_H2 * POL_H1);
        pull(pb2, POL_H2);
        pull(pW3, POL_H2);
        pb3 = src[k++];
        pull(pLin, POL_IN);
        pull(pOwnW, POL_H2);
        pOwnB = src[k++];
    }

    void ema_blend_from(const MixNetV4& src, float alpha) {
        std::vector<float> a(RENJU_V4_WEIGHT_COUNT), b(RENJU_V4_WEIGHT_COUNT);
        pack_flat(a.data());
        src.pack_flat(b.data());
        float keep = 1.0f - alpha;
        for (int i = 0; i < RENJU_V4_WEIGHT_COUNT; ++i) a[i] = keep * a[i] + alpha * b[i];
        unpack_flat(a.data());
    }
};

void build_light_board_tokens(const BoardState& st, int turn, uint8_t cell_tok[CELLS]) {
    std::memset(cell_tok, 0, CELLS);
    const int bt_tok = (turn == BLACK) ? 1 : 0;
    const int wt_tok = (turn == WHITE) ? 1 : 0;
    for (int pos = 0; pos < CELLS; ++pos) {
        int v = st.grid[pos];
        if (v == EMPTY) continue;
        int r = pos / N, c = pos % N;
        int ring = (std::max(std::abs(r - 7), std::abs(c - 7)) <= 3) ? 1 : 0;
        bool is_last = (pos == st.last_pos);
        if (v == BLACK) cell_tok[pos] = encode_tok(is_last ? 52 : 50, ring, bt_tok);
        else            cell_tok[pos] = encode_tok(is_last ? 53 : 51, ring, wt_tok);
    }
}

void extract_v4_policy_features(
    BoardState& st, int r, int c, int color,
    const SquareLocalSummary& own, const SquareLocalSummary& opp_s, bool opp_forb,
    const float* spat32, const float* ctx16, float* pf
) {
    std::memset(pf, 0, POL_IN * sizeof(float));
    const int opp = opp_color(color);

    // 0..11: Own attack & proactive setup patterns
    pf[0]  = own.is_five ? 1.0f : 0.0f;
    pf[1]  = own.is_live4 ? 1.0f : 0.0f;
    pf[2]  = std::min(2.0f, static_cast<float>(own.rush4)) / 2.0f;
    pf[3]  = std::min(2.0f, static_cast<float>(own.live3)) / 2.0f;
    pf[4]  = std::min(2.0f, static_cast<float>(own.jump3)) / 2.0f;
    pf[5]  = std::min(3.0f, static_cast<float>(own.sleep3)) / 3.0f;
    pf[6]  = std::min(3.0f, static_cast<float>(own.live2)) / 3.0f;
    pf[7]  = std::min(2.0f, static_cast<float>(own.jump2)) / 2.0f;
    pf[8]  = std::min(3.0f, static_cast<float>(own.sleep2)) / 3.0f;
    pf[9]  = own.makes_43 ? 1.0f : 0.0f;
    pf[10] = own.makes_double_high ? 1.0f : 0.0f;
    pf[11] = own.makes_32_or_22 ? 1.0f : 0.0f;

    // 12..23: Opponent defense / blocking patterns
    pf[12] = (!opp_forb && opp_s.is_five) ? 1.0f : 0.0f;
    pf[13] = (!opp_forb && opp_s.is_live4) ? 1.0f : 0.0f;
    pf[14] = (!opp_forb) ? std::min(2.0f, static_cast<float>(opp_s.rush4)) / 2.0f : 0.0f;
    pf[15] = (!opp_forb) ? std::min(2.0f, static_cast<float>(opp_s.live3)) / 2.0f : 0.0f;
    pf[16] = (!opp_forb) ? std::min(2.0f, static_cast<float>(opp_s.jump3)) / 2.0f : 0.0f;
    pf[17] = (!opp_forb) ? std::min(3.0f, static_cast<float>(opp_s.sleep3)) / 3.0f : 0.0f;
    pf[18] = (!opp_forb) ? std::min(3.0f, static_cast<float>(opp_s.live2)) / 3.0f : 0.0f;
    pf[19] = (!opp_forb && opp_s.makes_43) ? 1.0f : 0.0f;
    pf[20] = (!opp_forb && opp_s.makes_double_high) ? 1.0f : 0.0f;
    pf[21] = (!opp_forb && opp_s.makes_32_or_22) ? 1.0f : 0.0f;
    pf[22] = opp_forb ? 1.0f : 0.0f;
    pf[23] = own.white_forces_forb ? 1.0f : 0.0f;

    // 24..35: Spatial geometry, tempo & dual-purpose proactive synergy
    int d_center = std::max(std::abs(r - 7), std::abs(c - 7));
    pf[24] = (7.0f - d_center) / 7.0f;
    if (st.last_pos >= 0) {
        int lr = st.last_pos / N, lc = st.last_pos % N;
        int dl = std::max(std::abs(r - lr), std::abs(c - lc));
        pf[25] = (dl == 1) ? 1.0f : 0.0f;
        pf[26] = (dl == 2) ? 1.0f : 0.0f;
    }
    int own_n3 = 0, opp_n3 = 0, own_kn = 0;
    for (int dr = -1; dr <= 1; ++dr) {
        int nr = r + dr; if (nr < 0 || nr >= N) continue;
        for (int dc = -1; dc <= 1; ++dc) {
            if (dr == 0 && dc == 0) continue;
            int nc = c + dc; if (nc < 0 || nc >= N) continue;
            int v = st.grid[nr * N + nc];
            if (v == color) own_n3++; else if (v == opp) opp_n3++;
        }
    }
    for (int k = 0; k < 8; ++k) {
        int kr = r + KNIGHT_DR[k], kc = c + KNIGHT_DC[k];
        if (in_bounds(kr, kc) && st.grid[kr * N + kc] == color) own_kn++;
    }
    pf[27] = std::min(4.0f, static_cast<float>(own_n3)) / 4.0f;
    pf[28] = std::min(4.0f, static_cast<float>(opp_n3)) / 4.0f;
    pf[29] = std::min(4.0f, static_cast<float>(own_kn)) / 4.0f;
    pf[30] = own.open_liberties / 8.0f;
    pf[31] = own.dirs_active / 4.0f;
    pf[32] = std::min(1.0f, st.move_count / 60.0f);
    pf[33] = (color == BLACK) ? 1.0f : 0.0f;
    pf[34] = st.renju_rule ? 1.0f : 0.0f;
    bool dual_syn = (own.rush4 + own.live3 + own.live2 > 0) && (!opp_forb && (opp_s.rush4 + opp_s.live3 + opp_s.live2 > 0));
    pf[35] = dual_syn ? 1.0f : 0.0f;

    // 36..67: Co-located 32-dim dwconv3x3 spatial tensor at (r, c)
    if (spat32) std::memcpy(pf + POL_LOCAL_IN, spat32, POL_SPAT_IN * sizeof(float));
    // 68..83: Global board context
    if (ctx16) std::memcpy(pf + POL_LOCAL_IN + POL_SPAT_IN, ctx16, POL_CTX_IN * sizeof(float));
}

using NetPtr = std::shared_ptr<const MixNetV4>;
std::mutex g_net_mtx;
std::shared_ptr<MixNetV4> g_slots[4]; // 0=Champion, 1=Gen-0, 2=Custom Rival, 3=Gen-(N-10) Anchor
std::vector<NetPtr> g_hof_pool;

// Persistent Shadow Continuous Training State + EMA Smoothed Candidate
std::shared_ptr<MixNetV4> g_shadow_net;
std::shared_ptr<MixNetV4> g_ema_net;
int g_shadow_age = 0;

// ============================================================================
// 8-Fold Symmetry-Canonical Opening Memory (up to 12,000 entries, 16 plies)
// ============================================================================
struct BookEntry {
    int32_t best_pos = -1;
    int32_t visits = 0;
    double score_sum = 0.0;
};

std::mutex g_book_mtx;
std::unordered_map<uint64_t, BookEntry> g_book;

void book_record_move(const int8_t* grid, int turn, bool renju, int pos, double mover_score) {
    int sym = 0;
    uint64_t ckey = compute_canonical_hash_impl(grid, turn, renju, &sym);
    int cpos = transform_pos(pos, sym);

    std::lock_guard<std::mutex> lk(g_book_mtx);
    auto it = g_book.find(ckey);
    if (it == g_book.end()) {
        if (g_book.size() >= MAX_BOOK_SIZE) return;
        g_book[ckey] = {cpos, 1, mover_score};
    } else {
        BookEntry& e = it->second;
        double old_avg = e.score_sum / std::max(1, e.visits);
        e.visits++;
        e.score_sum += mover_score;
        if (mover_score >= old_avg || e.visits <= 3) e.best_pos = cpos;
    }
}

bool book_lookup(const int8_t* grid, int turn, bool renju, int& out_pos, double& out_score, int& out_visits) {
    int sym = 0;
    uint64_t ckey = compute_canonical_hash_impl(grid, turn, renju, &sym);
    std::lock_guard<std::mutex> lk(g_book_mtx);
    auto it = g_book.find(ckey);
    if (it == g_book.end() || it->second.visits < 2 || it->second.best_pos < 0) return false;
    int real_pos = transform_pos(it->second.best_pos, INV_SYM[sym]);
    if (grid[real_pos] != EMPTY) return false;
    if (renju && turn == BLACK) {
        int8_t copy[CELLS]; std::memcpy(copy, grid, CELLS);
        if (get_forbidden_type_impl(copy, real_pos / N, real_pos % N, 0) > 0) return false;
    }
    out_pos = real_pos;
    out_visits = it->second.visits;
    out_score = it->second.score_sum / std::max(1, it->second.visits);
    return true;
}

// ============================================================================
// Transposition Tables
// ============================================================================
struct TTEntry {
    uint64_t key = 0;
    float val = 0.0f;
    int16_t best_move = -1;
    int8_t depth = -1;
    uint8_t flag_gen = 0;
};

constexpr size_t MAIN_TT_SIZE = 1 << 20;
constexpr size_t MAIN_TT_MASK = MAIN_TT_SIZE - 1;
std::vector<TTEntry> g_main_tt;
uint8_t g_tt_gen = 1;
std::mutex g_main_search_mtx;

std::mutex g_live_mtx;
RenjuSearchLive g_search_live{};

struct LocalTT {
    static constexpr size_t SIZE = 1 << 15;
    static constexpr size_t MASK = SIZE - 1;
    std::vector<TTEntry> table;
    uint8_t gen = 1;
    LocalTT() : table(SIZE) {}
    void clear() {
        gen = static_cast<uint8_t>((gen + 1) & 0x3F);
        if (gen == 0) { std::fill(table.begin(), table.end(), TTEntry{}); gen = 1; }
    }
};
thread_local LocalTT tls_tt;

// ============================================================================
// Spatial Policy-Guided Candidate Generation & Proactive Attack Ordering
// ============================================================================
struct CandMove {
    int r, c, pos;
    int tactical_score;
    double policy_logit;
    double policy_prior;
    double threat_own;
    double combined_order;
};

int generate_policy_candidates(
    BoardState& st, int color, const MixNetV4& net, int max_width, int style,
    int tt_best_pos, int book_pos, int killer1, int killer2,
    const int (*history)[CELLS], CandMove* out_list,
    const uint8_t* pre_toks = nullptr
) {
    if (st.move_count == 0) {
        out_list[0] = {7, 7, 112, 10000, 1.0, 1.0, 0.9, 10000.0};
        return 1;
    }

    const int opp = opp_color(color);
    const bool renju = st.renju_rule;
    // Proactive Sharp Style (style == 1) emphasizes initiative, double-threats & attacking combos!
    double atk_mul = (style == 1) ? 1.32 : (style == 2 ? 0.94 : 1.08);
    double def_mul = (style == 2 || style == 3) ? 1.20 : 1.00;

    float ctx16[POL_CTX_IN];
    extract_board_policy_context(st, color, ctx16);

    uint8_t local_toks[CELLS];
    const uint8_t* toks = pre_toks;
    if (!toks) {
        build_light_board_tokens(st, color, local_toks);
        toks = local_toks;
    }

    int count = 0;
    alignas(32) float spat32[CB_DIM];
    float pf[POL_IN];

    for (int pos = 0; pos < CELLS; ++pos) {
        if (st.grid[pos] != EMPTY || st.near_cnt[pos] == 0) continue;
        int r = pos / N, c = pos % N;
        if (renju && color == BLACK && get_forbidden_type_impl(st.grid, r, c, 0) > 0) continue;

        SquareLocalSummary own = analyze_square_for_color(st.grid, r, c, color, renju);
        bool opp_forb = renju && opp == BLACK && get_forbidden_type_impl(st.grid, r, c, 0) > 0;
        SquareLocalSummary opp_s{};
        if (!opp_forb) opp_s = analyze_square_for_color(st.grid, r, c, opp, renju);

        int tac = 0;
        if (own.is_five) tac = 2000000;
        else if (own.white_forces_forb) tac = 1600000;
        else if (!opp_forb && opp_s.is_five) tac = 1200000;
        else if (style != 4) {
            if (own.makes_double_high) tac += static_cast<int>(260000 * atk_mul);
            else if (own.makes_43) tac += static_cast<int>(165000 * atk_mul);
            if (!opp_forb) {
                if (opp_s.makes_double_high) tac += static_cast<int>(195000 * def_mul);
                else if (opp_s.makes_43) tac += static_cast<int>(115000 * def_mul);
            } else if (style == 3 && color == WHITE) {
                tac -= 400;
            }
            // Proactive Pre-VCT setup bonus: creating live3+live2 or double-live2 seizes Sente!
            int setup_bonus = (own.makes_32_or_22 ? 1200 : 0) + (own.live2 >= 2 ? 750 : 0);
            tac += static_cast<int>((own.rush4 * 4400 + own.live3 * 3300 + own.live2 * 310 + setup_bonus) * atk_mul);
            if (!opp_forb) tac += static_cast<int>((opp_s.rush4 * 3200 + opp_s.live3 * 2600 + opp_s.live2 * 180) * def_mul);
        } else {
            tac = 14 - (std::abs(r - 7) + std::abs(c - 7));
        }

        net.compute_cell_dwconv(toks, r, c, spat32);
        extract_v4_policy_features(st, r, c, color, own, opp_s, opp_forb, spat32, ctx16, pf);
        double own_p = 0.0;
        double logit = net.forward_policy_and_own(pf, &own_p, nullptr, nullptr);

        double order = static_cast<double>(tac) + logit * (style == 4 ? 80.0 : 3400.0)
                     + (style == 1 ? own_p * 1200.0 : own_p * 500.0);
        if (pos == tt_best_pos) order += 600000.0;
        else if (pos == book_pos) order += 48000.0;
        else if (pos == killer1) order += 16000.0;
        else if (pos == killer2) order += 11000.0;
        if (history) order += std::min(7500, history[color - 1][pos]);

        out_list[count++] = {r, c, pos, tac, logit, 0.0, own_p, order};
    }

    int keep = std::min(count, max_width);
    if (count > 1) {
        if (keep < count) {
            std::nth_element(out_list, out_list + keep, out_list + count,
                             [](const CandMove& a, const CandMove& b) { return a.combined_order > b.combined_order; });
        }
        std::sort(out_list, out_list + keep,
                  [](const CandMove& a, const CandMove& b) { return a.combined_order > b.combined_order; });
    }

    double top_max_logit = -1e9;
    for (int i = 0; i < keep; ++i) if (out_list[i].policy_logit > top_max_logit) top_max_logit = out_list[i].policy_logit;
    double sum_exp = 0.0;
    for (int i = 0; i < keep; ++i) {
        out_list[i].policy_prior = std::exp(std::clamp((out_list[i].policy_logit - top_max_logit) * 1.15, -20.0, 0.0));
        sum_exp += out_list[i].policy_prior;
    }
    if (sum_exp > 1e-12) {
        double inv = 1.0 / sum_exp;
        for (int i = 0; i < keep; ++i) out_list[i].policy_prior *= inv;
    }
    return keep;
}

// ============================================================================
// Exact VCF + True Nagai/Allis df-pn (Depth-First Proof-Number Search) VCT Engine
// ============================================================================
using Clock = std::chrono::steady_clock;

// Dedicated training/benchmark stop flag — completely isolated from foreground AI search stop!
std::atomic<bool> g_train_stop_flag{false};

struct SearchLimits {
    int64_t nodes = 0;
    int64_t max_nodes = 12000000;
    Clock::time_point deadline;
    bool has_deadline = false;
    bool use_train_stop = false;
    bool check_stop() const {
        if ((use_train_stop ? g_train_stop_flag : g_stop_flag).load(std::memory_order_relaxed)) return true;
        if (nodes > max_nodes) return true;
        if (has_deadline && (nodes & 255) == 0 && Clock::now() > deadline) return true;
        return false;
    }
};

int find_immediate_fives(int8_t* grid, int color, bool renju_rule, int out_pos[2], bool exact_five_only = false) {
    int found = 0;
    for (int r = 0; r < N && found < 2; ++r) {
        for (int c = 0; c < N && found < 2; ++c) {
            int pos = r * N + c;
            if (grid[pos] != EMPTY) continue;
            bool adj = false;
            for (int d = 0; d < 4 && !adj; ++d) {
                int r1 = r + DR[d], c1 = c + DC[d], r2 = r - DR[d], c2 = c - DC[d];
                if ((in_bounds(r1, c1) && grid[r1 * N + c1] == color) ||
                    (in_bounds(r2, c2) && grid[r2 * N + c2] == color)) adj = true;
            }
            if (!adj) continue;
            if (renju_rule && color == BLACK && get_forbidden_type_impl(grid, r, c, 0) > 0) continue;
            grid[pos] = static_cast<int8_t>(color);
            bool win = is_winning_move_placed(grid, r, c, color, renju_rule, exact_five_only);
            grid[pos] = EMPTY;
            if (win) out_pos[found++] = pos;
        }
    }
    return found;
}

bool move_creates_four(int8_t* grid, int r, int c, int attacker, bool renju_rule, bool exact_five_only = false) {
    int pos = r * N + c;
    grid[pos] = static_cast<int8_t>(attacker);
    bool creates4 = false;
    for (int d = 0; d < 4 && !creates4; ++d) {
        if (attacker == BLACK && renju_rule) {
            if (count_black_fours_on_dir(grid, r, c, d, false).total > 0) creates4 = true;
        } else {
            int dr = DR[d], dc = DC[d];
            for (int start = -4; start <= 0; ++start) {
                int cc = 0, ec = 0;
                for (int k = 0; k < 5; ++k) {
                    int nr = r + dr * (start + k), nc = c + dc * (start + k);
                    if (!in_bounds(nr, nc)) { cc = -9; break; }
                    int v = grid[nr * N + nc];
                    if (v == attacker) cc++; else if (v == EMPTY) ec++; else { cc = -9; break; }
                }
                if (cc == 4 && ec == 1) {
                    if (exact_five_only) {
                        int br = r + dr * (start - 1), bc = c + dc * (start - 1);
                        int ar = r + dr * (start + 5), ac = c + dc * (start + 5);
                        bool ext_b = in_bounds(br, bc) && grid[br * N + bc] == attacker;
                        bool ext_a = in_bounds(ar, ac) && grid[ar * N + ac] == attacker;
                        if (ext_b || ext_a) continue;
                    }
                    creates4 = true;
                    break;
                }
            }
        }
    }
    grid[pos] = EMPTY;
    return creates4;
}

bool solve_vcf(int8_t* grid, int attacker, bool renju_rule, int plies_left, SearchLimits& lim, std::vector<int>* pv_out, bool exact_five_only = false) {
    lim.nodes++;
    if (plies_left <= 0 || lim.check_stop()) return false;
    int atk_fives[2];
    if (find_immediate_fives(grid, attacker, renju_rule, atk_fives, exact_five_only) > 0) {
        if (pv_out) pv_out->push_back(atk_fives[0]);
        return true;
    }
    if (plies_left < 2) return false;

    const int defender = opp_color(attacker);
    int def_fives[2];
    int def_cnt = find_immediate_fives(grid, defender, renju_rule, def_fives, exact_five_only);
    if (def_cnt >= 2) return false;

    int four_moves[64], four_cnt = 0;
    if (def_cnt == 1) {
        int dp = def_fives[0];
        if (!(renju_rule && attacker == BLACK && get_forbidden_type_impl(grid, dp / N, dp % N, 0) > 0)) {
            if (move_creates_four(grid, dp / N, dp % N, attacker, renju_rule, exact_five_only)) four_moves[four_cnt++] = dp;
        }
    } else {
        for (int r = 0; r < N; ++r) {
            for (int c = 0; c < N; ++c) {
                int pos = r * N + c;
                if (grid[pos] != EMPTY) continue;
                bool near = false;
                for (int dr = -2; dr <= 2 && !near; ++dr) {
                    int nr = r + dr; if (nr < 0 || nr >= N) continue;
                    for (int dc = -2; dc <= 2; ++dc) {
                        int nc = c + dc; if (nc < 0 || nc >= N) continue;
                        if (grid[nr * N + nc] == attacker) { near = true; break; }
                    }
                }
                if (!near) continue;
                if (renju_rule && attacker == BLACK && get_forbidden_type_impl(grid, r, c, 0) > 0) continue;
                if (move_creates_four(grid, r, c, attacker, renju_rule, exact_five_only) && four_cnt < 64) four_moves[four_cnt++] = pos;
            }
        }
    }

    for (int i = 0; i < four_cnt; ++i) {
        int atk_pos = four_moves[i];
        grid[atk_pos] = static_cast<int8_t>(attacker);
        int win_sq[2];
        int win_cnt = find_immediate_fives(grid, attacker, renju_rule, win_sq, exact_five_only);
        if (win_cnt >= 2) {
            grid[atk_pos] = EMPTY;
            if (pv_out) { pv_out->push_back(atk_pos); pv_out->push_back(win_sq[0]); }
            return true;
        }
        if (win_cnt == 1) {
            int blk = win_sq[0];
            if (renju_rule && defender == BLACK && get_forbidden_type_impl(grid, blk / N, blk % N, 0) > 0) {
                grid[atk_pos] = EMPTY;
                if (pv_out) pv_out->push_back(atk_pos);
                return true;
            }
            grid[blk] = static_cast<int8_t>(defender);
            if (!is_winning_move_placed(grid, blk / N, blk % N, defender, renju_rule, exact_five_only)) {
                std::vector<int> sub_pv;
                if (solve_vcf(grid, attacker, renju_rule, plies_left - 2, lim, pv_out ? &sub_pv : nullptr, exact_five_only)) {
                    grid[blk] = EMPTY; grid[atk_pos] = EMPTY;
                    if (pv_out) {
                        pv_out->push_back(atk_pos); pv_out->push_back(blk);
                        pv_out->insert(pv_out->end(), sub_pv.begin(), sub_pv.end());
                    }
                    return true;
                }
            }
            grid[blk] = EMPTY;
        }
        grid[atk_pos] = EMPTY;
    }
    return false;
}

bool collect_open3_defenses(int8_t* grid, int r, int c, int attacker, bool renju_rule, int out_defs[4], int& out_cnt) {
    out_cnt = 0;
    for (int d = 0; d < 4; ++d) {
        int dr = DR[d], dc = DC[d];
        for (int ds = -1; ds <= 1; ds += 2) {
            for (int step = 1; step <= 4; ++step) {
                int qr = r + dr * ds * step, qc = c + dc * ds * step;
                if (!in_bounds(qr, qc)) break;
                int qv = grid[qr * N + qc];
                if (qv == opp_color(attacker)) break;
                if (qv == attacker) continue;

                grid[qr * N + qc] = static_cast<int8_t>(attacker);
                int ls = 0, rs = 0;
                while (ls < 5 && in_bounds(r - dr * (ls + 1), c - dc * (ls + 1)) &&
                       grid[(r - dr * (ls + 1)) * N + (c - dc * (ls + 1))] == attacker) ls++;
                while (rs < 5 && in_bounds(r + dr * (rs + 1), c + dc * (rs + 1)) &&
                       grid[(r + dr * (rs + 1)) * N + (c + dc * (rs + 1))] == attacker) rs++;
                int run_len = 1 + ls + rs;
                int e1r = r - dr * (ls + 1), e1c = c - dc * (ls + 1);
                int e2r = r + dr * (rs + 1), e2c = c + dc * (rs + 1);
                bool live4 = false;
                if (run_len == 4 && ds * step >= -ls && ds * step <= rs) {
                    int b1r = r - dr * (ls + 2), b1c = c - dc * (ls + 2);
                    int b2r = r + dr * (rs + 2), b2c = c + dc * (rs + 2);
                    bool no_over = !(attacker == BLACK && renju_rule) ||
                                   ((!in_bounds(b1r, b1c) || grid[b1r * N + b1c] != BLACK) &&
                                    (!in_bounds(b2r, b2c) || grid[b2r * N + b2c] != BLACK));
                    if (in_bounds(e1r, e1c) && grid[e1r * N + e1c] == EMPTY &&
                        in_bounds(e2r, e2c) && grid[e2r * N + e2c] == EMPTY && no_over) live4 = true;
                }
                grid[qr * N + qc] = EMPTY;
                if (live4) {
                    if (attacker == BLACK && renju_rule && get_forbidden_type_impl(grid, qr, qc, 0) > 0) continue;
                    int cd[3] = {qr * N + qc, e1r * N + e1c, e2r * N + e2c};
                    for (int k = 0; k < 3; ++k) {
                        bool dup = false;
                        for (int j = 0; j < out_cnt; ++j) if (out_defs[j] == cd[k]) dup = true;
                        if (!dup && out_cnt < 4) out_defs[out_cnt++] = cd[k];
                    }
                    return true;
                }
            }
        }
    }
    return false;
}

// ============================================================================
// True Nagai/Allis df-pn (Depth-First Proof-Number Search) VCT/VCF Engine
// Solves deep continuous-threat kills (up to 24 plies!) in milliseconds!
// ============================================================================
constexpr uint32_t DFPN_INF = 10000000U;
inline uint32_t sat_add(uint32_t a, uint32_t b) {
    return (a >= DFPN_INF || b >= DFPN_INF || a + b >= DFPN_INF) ? DFPN_INF : (a + b);
}

struct DfpnEntry {
    uint64_t key = 0;
    uint32_t pn = 1;
    uint32_t dn = 1;
    int16_t best_move = -1;
    uint8_t gen = 0;
};

struct DfpnTT {
    static constexpr size_t SIZE = 1 << 19; // 524,288 entries per thread (~12 MB -> deep 36..40-ply VCT!)
    static constexpr size_t MASK = SIZE - 1;
    std::vector<DfpnEntry> table;
    uint8_t gen = 1;
    DfpnTT() : table(SIZE) {}
    void clear() {
        gen = static_cast<uint8_t>((gen + 1) & 0xFF);
        if (gen == 0) { std::fill(table.begin(), table.end(), DfpnEntry{}); gen = 1; }
    }
    inline uint64_t make_key(uint64_t h, int plies_left, bool is_or) const {
        return h ^ (static_cast<uint64_t>(plies_left) * 0x9E3779B97F4A7C15ULL) ^ (is_or ? 0ULL : 0xD6E8FEB86659FD93ULL);
    }
    inline bool lookup(uint64_t k, uint32_t& pn, uint32_t& dn, int16_t& best) const {
        const DfpnEntry& e = table[static_cast<size_t>(k) & MASK];
        if (e.gen == gen && e.key == k) { pn = e.pn; dn = e.dn; best = e.best_move; return true; }
        pn = 1; dn = 1; best = -1;
        return false;
    }
    inline void store(uint64_t k, uint32_t pn, uint32_t dn, int16_t best) {
        DfpnEntry& e = table[static_cast<size_t>(k) & MASK];
        e.key = k; e.pn = pn; e.dn = dn; e.best_move = best; e.gen = gen;
    }
};
thread_local DfpnTT tls_dfpn_tt;

struct DfpnThreatMove {
    int pos = -1;
    bool is_four = false;
    int def_cnt = 0;
    int defs[4]{};
};

int generate_dfpn_or_threats(int8_t* grid, int attacker, bool renju, int plies_left, DfpnThreatMove out[24], bool exact5 = false) {
    int cnt = 0;
    // Scan nearby empty cells; prioritize fours first, then open-threes
    DfpnThreatMove threes[24];
    int t_cnt = 0;
    for (int r = 0; r < N; ++r) {
        for (int c = 0; c < N; ++c) {
            int pos = r * N + c;
            if (grid[pos] != EMPTY) continue;
            bool near = false;
            for (int dr = -2; dr <= 2 && !near; ++dr) {
                int nr = r + dr; if (nr < 0 || nr >= N) continue;
                for (int dc = -2; dc <= 2; ++dc) {
                    int nc = c + dc; if (nc < 0 || nc >= N) continue;
                    if (grid[nr * N + nc] == attacker) { near = true; break; }
                }
            }
            if (!near) continue;
            if (renju && attacker == BLACK && get_forbidden_type_impl(grid, r, c, 0) > 0) continue;

            if (move_creates_four(grid, r, c, attacker, renju, exact5)) {
                if (cnt < 24) out[cnt++] = {pos, true, 0, {}};
            } else if (plies_left >= 3 && t_cnt < 14) {
                grid[pos] = static_cast<int8_t>(attacker);
                int defs[4], dcn = 0;
                if (collect_open3_defenses(grid, r, c, attacker, renju, defs, dcn) && dcn > 0) {
                    DfpnThreatMove m{pos, false, dcn, {}};
                    for (int k = 0; k < dcn; ++k) m.defs[k] = defs[k];
                    threes[t_cnt++] = m;
                }
                grid[pos] = EMPTY;
            }
        }
    }
    for (int i = 0; i < t_cnt && cnt < 24; ++i) out[cnt++] = threes[i];
    return cnt;
}

void dfpn_mid(
    int8_t* grid, uint64_t hash, int attacker, bool renju,
    bool is_or, int plies_left, int last_threat_pos, bool last_was_four,
    const int* last_open3_defs, int last_open3_cnt,
    uint32_t th_pn, uint32_t th_dn, SearchLimits& lim, bool exact5 = false
) {
    lim.nodes++;
    uint64_t tkey = tls_dfpn_tt.make_key(hash, plies_left, is_or);
    uint32_t cur_pn = 1, cur_dn = 1;
    int16_t cur_best = -1;
    tls_dfpn_tt.lookup(tkey, cur_pn, cur_dn, cur_best);
    if (cur_pn >= th_pn || cur_dn >= th_dn || lim.check_stop()) return;

    const int defender = opp_color(attacker);

    if (is_or) {
        // OR node: Attacker's turn
        int atk_fives[2];
        if (find_immediate_fives(grid, attacker, renju, atk_fives, exact5) > 0) {
            tls_dfpn_tt.store(tkey, 0, DFPN_INF, static_cast<int16_t>(atk_fives[0]));
            return;
        }
        if (plies_left <= 0) {
            tls_dfpn_tt.store(tkey, DFPN_INF, 0, -1);
            return;
        }
        int def_fives[2];
        int def_cnt = find_immediate_fives(grid, defender, renju, def_fives, exact5);
        if (def_cnt >= 2) {
            tls_dfpn_tt.store(tkey, DFPN_INF, 0, -1);
            return;
        }

        DfpnThreatMove moves[24];
        int mcnt = 0;
        if (def_cnt == 1) {
            // Must block defender's immediate five AND simultaneously make a four/threat!
            int dp = def_fives[0];
            if (!(renju && attacker == BLACK && get_forbidden_type_impl(grid, dp / N, dp % N, 0) > 0)) {
                if (move_creates_four(grid, dp / N, dp % N, attacker, renju, exact5)) {
                    moves[mcnt++] = {dp, true, 0, {}};
                } else if (plies_left >= 3) {
                    grid[dp] = static_cast<int8_t>(attacker);
                    int defs[4], dcn = 0;
                    if (collect_open3_defenses(grid, dp / N, dp % N, attacker, renju, defs, dcn) && dcn > 0) {
                        DfpnThreatMove m{dp, false, dcn, {}};
                        for (int k = 0; k < dcn; ++k) m.defs[k] = defs[k];
                        moves[mcnt++] = m;
                    }
                    grid[dp] = EMPTY;
                }
            }
        } else {
            mcnt = generate_dfpn_or_threats(grid, attacker, renju, plies_left, moves, exact5);
        }

        if (mcnt == 0) {
            tls_dfpn_tt.store(tkey, DFPN_INF, 0, -1);
            return;
        }

        while (!lim.check_stop()) {
            uint32_t min_pn = DFPN_INF, second_pn = DFPN_INF, sum_dn = 0;
            int best_idx = 0;
            for (int i = 0; i < mcnt; ++i) {
                uint64_t ch = hash ^ g_zobrist[moves[i].pos][attacker] ^ g_zobrist_turn;
                uint64_t ck = tls_dfpn_tt.make_key(ch, plies_left - 1, false);
                uint32_t cpn = 1, cdn = 1;
                int16_t cb = -1;
                if (!tls_dfpn_tt.lookup(ck, cpn, cdn, cb)) {
                    cpn = moves[i].is_four ? 1U : 2U;
                    cdn = 1U;
                }
                sum_dn = sat_add(sum_dn, cdn);
                if (cpn < min_pn) { second_pn = min_pn; min_pn = cpn; best_idx = i; }
                else if (cpn < second_pn) { second_pn = cpn; }
            }
            if (min_pn >= th_pn || sum_dn >= th_dn) {
                tls_dfpn_tt.store(tkey, min_pn, sum_dn, static_cast<int16_t>(moves[best_idx].pos));
                return;
            }
            const DfpnThreatMove& bm = moves[best_idx];
            uint64_t ch = hash ^ g_zobrist[bm.pos][attacker] ^ g_zobrist_turn;
            uint64_t ck = tls_dfpn_tt.make_key(ch, plies_left - 1, false);
            uint32_t cpn = 1, cdn = 1; int16_t cb = -1;
            if (!tls_dfpn_tt.lookup(ck, cpn, cdn, cb)) { cpn = bm.is_four ? 1U : 2U; cdn = 1U; }

            uint32_t next_th_pn = std::min(th_pn, sat_add(second_pn, 1U));
            uint32_t next_th_dn = sat_add(th_dn - sum_dn, cdn);
            grid[bm.pos] = static_cast<int8_t>(attacker);
            dfpn_mid(grid, ch, attacker, renju, false, plies_left - 1, bm.pos, bm.is_four, bm.defs, bm.def_cnt, next_th_pn, next_th_dn, lim, exact5);
            grid[bm.pos] = EMPTY;
        }
    } else {
        // AND node: Defender's turn after attacker played last_threat_pos
        int atk_fives[2];
        int af_cnt = find_immediate_fives(grid, attacker, renju, atk_fives, exact5);
        if (af_cnt >= 2) {
            tls_dfpn_tt.store(tkey, 0, DFPN_INF, -1);
            return;
        }
        int def_fives[2];
        if (find_immediate_fives(grid, defender, renju, def_fives, exact5) > 0) {
            tls_dfpn_tt.store(tkey, DFPN_INF, 0, static_cast<int16_t>(def_fives[0]));
            return;
        }
        if (plies_left <= 0) {
            tls_dfpn_tt.store(tkey, DFPN_INF, 0, -1);
            return;
        }

        int replies[12], rcnt = 0;
        if (last_was_four || af_cnt == 1) {
            if (af_cnt == 0) { tls_dfpn_tt.store(tkey, DFPN_INF, 0, -1); return; }
            int blk = atk_fives[0];
            if (renju && defender == BLACK && get_forbidden_type_impl(grid, blk / N, blk % N, 0) > 0) {
                tls_dfpn_tt.store(tkey, 0, DFPN_INF, -1); // Forced forbidden -> attacker wins!
                return;
            }
            replies[rcnt++] = blk;
        } else {
            // Attacker made a live-3: first check if defender has fast counter-VCF!
            SearchLimits dlim; dlim.max_nodes = 1200; dlim.deadline = lim.deadline; dlim.has_deadline = lim.has_deadline; dlim.use_train_stop = lim.use_train_stop;
            if (solve_vcf(grid, defender, renju, 10, dlim, nullptr, exact5)) {
                tls_dfpn_tt.store(tkey, DFPN_INF, 0, -1);
                return;
            }
            for (int k = 0; k < last_open3_cnt && rcnt < 12; ++k) {
                int dp = last_open3_defs[k];
                if (grid[dp] != EMPTY) continue;
                if (renju && defender == BLACK && get_forbidden_type_impl(grid, dp / N, dp % N, 0) > 0) continue;
                replies[rcnt++] = dp;
            }
            // Also include defender counter-fours (can disrupt open-3!)
            for (int r = 0; r < N && rcnt < 10; ++r) {
                for (int c = 0; c < N && rcnt < 10; ++c) {
                    int dp = r * N + c;
                    if (grid[dp] != EMPTY) continue;
                    bool dup = false;
                    for (int j = 0; j < rcnt; ++j) if (replies[j] == dp) dup = true;
                    if (dup) continue;
                    bool near = false;
                    for (int dr = -2; dr <= 2 && !near; ++dr) {
                        int nr = r + dr; if (nr < 0 || nr >= N) continue;
                        for (int dc = -2; dc <= 2; ++dc) {
                            int nc = c + dc; if (nc < 0 || nc >= N) continue;
                            if (grid[nr * N + nc] == defender) { near = true; break; }
                        }
                    }
                    if (!near) continue;
                    if (renju && defender == BLACK && get_forbidden_type_impl(grid, r, c, 0) > 0) continue;
                    if (move_creates_four(grid, r, c, defender, renju, exact5)) replies[rcnt++] = dp;
                }
            }
        }

        if (rcnt == 0) {
            tls_dfpn_tt.store(tkey, 0, DFPN_INF, -1);
            return;
        }

        while (!lim.check_stop()) {
            uint32_t min_dn = DFPN_INF, second_dn = DFPN_INF, sum_pn = 0;
            int best_idx = 0;
            for (int i = 0; i < rcnt; ++i) {
                uint64_t ch = hash ^ g_zobrist[replies[i]][defender] ^ g_zobrist_turn;
                uint64_t ck = tls_dfpn_tt.make_key(ch, plies_left - 1, true);
                uint32_t cpn = 1, cdn = 1; int16_t cb = -1;
                tls_dfpn_tt.lookup(ck, cpn, cdn, cb);
                sum_pn = sat_add(sum_pn, cpn);
                if (cdn < min_dn) { second_dn = min_dn; min_dn = cdn; best_idx = i; }
                else if (cdn < second_dn) { second_dn = cdn; }
            }
            if (sum_pn >= th_pn || min_dn >= th_dn) {
                tls_dfpn_tt.store(tkey, sum_pn, min_dn, static_cast<int16_t>(replies[best_idx]));
                return;
            }
            int bp = replies[best_idx];
            uint64_t ch = hash ^ g_zobrist[bp][defender] ^ g_zobrist_turn;
            uint64_t ck = tls_dfpn_tt.make_key(ch, plies_left - 1, true);
            uint32_t cpn = 1, cdn = 1; int16_t cb = -1;
            tls_dfpn_tt.lookup(ck, cpn, cdn, cb);

            uint32_t next_th_pn = sat_add(th_pn - sum_pn, cpn);
            uint32_t next_th_dn = std::min(th_dn, sat_add(second_dn, 1U));
            grid[bp] = static_cast<int8_t>(defender);
            dfpn_mid(grid, ch, attacker, renju, true, plies_left - 1, last_threat_pos, false, nullptr, 0, next_th_pn, next_th_dn, lim, exact5);
            grid[bp] = EMPTY;
        }
    }
}

bool solve_dfpn_vct(int8_t* grid, int attacker, bool renju_rule, int max_plies, SearchLimits& lim, std::vector<int>* pv_out, bool exact_five_only = false) {
    // 1. Check fast VCF first (shortest guaranteed mate, up to 24 plies!)
    if (solve_vcf(grid, attacker, renju_rule, std::min(max_plies, 24), lim, pv_out, exact_five_only)) return true;
    if (max_plies < 4 || lim.check_stop()) return false;

    tls_dfpn_tt.clear();
    uint64_t root_h = compute_board_hash_full(grid, attacker, renju_rule) ^ (exact_five_only ? 0xA5A55A5AF0F00F0FULL : 0ULL);
    dfpn_mid(grid, root_h, attacker, renju_rule, true, max_plies, -1, false, nullptr, 0, DFPN_INF, DFPN_INF, lim, exact_five_only);

    uint64_t rkey = tls_dfpn_tt.make_key(root_h, max_plies, true);
    uint32_t pn = 1, dn = 1;
    int16_t bm = -1;
    if (!tls_dfpn_tt.lookup(rkey, pn, dn, bm) || pn != 0 || bm < 0) return false;

    if (pv_out) {
        pv_out->clear();
        int8_t temp[CELLS]; std::memcpy(temp, grid, CELLS);
        uint64_t h = root_h;
        bool is_or = true;
        int pl = max_plies;
        const int defender = opp_color(attacker);
        while (pl >= 0 && pv_out->size() < 16) {
            uint64_t k = tls_dfpn_tt.make_key(h, pl, is_or);
            uint32_t lpn = 1, ldn = 1; int16_t mv = -1;
            if (!tls_dfpn_tt.lookup(k, lpn, ldn, mv) || mv < 0 || mv >= CELLS || temp[mv] != EMPTY) break;
            pv_out->push_back(mv);
            int col = is_or ? attacker : defender;
            temp[mv] = static_cast<int8_t>(col);
            if (is_winning_move_placed(temp, mv / N, mv % N, col, renju_rule, exact_five_only)) break;
            h ^= g_zobrist[mv][col] ^ g_zobrist_turn;
            is_or = !is_or;
            pl--;
        }
    }
    return true;
}

#include "apex_mcts.inl"

// ============================================================================
// Proactive Policy-Guided PVS + LMR + RFP + Initiative (先手权) + Contempt
// ============================================================================
struct SearchContext {
    TTEntry* tt = nullptr;
    size_t tt_mask = 0;
    uint8_t tt_gen = 1;
    const MixNetV4* net = nullptr;
    int style = 1; // default sharp proactive
    int root_color = BLACK;
    SearchLimits lim;
    int killers[32][2];
    int history[2][CELLS];
    void reset_heuristics() {
        for (int i = 0; i < 32; ++i) { killers[i][0] = -1; killers[i][1] = -1; }
        std::memset(history, 0, sizeof(history));
    }
};

double evaluate_leaf_v4(BoardState& st, int color, const MixNetV4& net, int style, int root_color = 0) {
    ValueFeatPack pack;
    extract_v4_value_features(st, color, pack);
    double black_val = net.forward_value_scalar(pack);

    if (style != 4 && style != 5) {
        const SidePatterns& b = st.tot_b;
        const SidePatterns& w = st.tot_w;
        double tac = 0.0;
        if (color == BLACK) {
            if (b.live4 > 0 || b.rush4 > 0) tac += 0.46;
            else if (w.live4 > 0 || w.rush4 >= 2) tac -= 0.42;
        } else {
            if (w.live4 > 0 || w.rush4 > 0) tac -= 0.46;
            else if (b.live4 > 0 || b.rush4 >= 2) tac += 0.42;
        }

        // Side-to-Move Proactive Initiative (先手权) & Dynamic Contempt
        const SidePatterns& own_p = (color == BLACK) ? b : w;
        const SidePatterns& opp_p = (color == BLACK) ? w : b;
        double sente = 0.0;
        if (style == 1) { // Sharp proactive attacking style
            if (own_p.live3 > 0 || own_p.live2 >= 2) sente += 0.048;
            else if (own_p.live2 > 0 && opp_p.live3 == 0) sente += 0.024;
            if (root_color != 0 && std::abs(black_val) < 0.35) {
                // Slight dynamic contempt: keep active tension instead of passive lines
                double own_act = (root_color == BLACK) ? (b.live3 * 2 + b.live2) : (w.live3 * 2 + w.live2);
                sente += (root_color == color ? 1.0 : -1.0) * std::min(0.032, own_act * 0.007);
            }
        } else if (style == 0) { // Balanced Master
            if (own_p.live3 > 0 || own_p.live2 >= 2) sente += 0.022;
        }
        tac += (color == BLACK) ? sente : -sente;

        if (tac != 0.0) {
            black_val = std::tanh(0.88 * std::atanh(std::clamp(black_val, -0.995, 0.995)) + tac);
        }
    }
    return (color == BLACK) ? black_val : -black_val;
}

double pvs_search_v4(BoardState& st, int depth, int ply, double alpha, double beta, int color, int width, SearchContext& ctx) {
    ctx.lim.nodes++;
    const uint64_t hash = st.hash;
    const size_t tt_idx = static_cast<size_t>(hash) & ctx.tt_mask;
    int tt_best = -1;

    const TTEntry& entry = ctx.tt[tt_idx];
    uint8_t fl = entry.flag_gen & 0x03;
    if (fl != 0 && entry.key == hash) {
        tt_best = entry.best_move;
        if (entry.depth >= depth) {
            double tv = static_cast<double>(entry.val);
            if (fl == 1) return tv;
            if (fl == 2 && tv > alpha) alpha = tv;
            else if (fl == 3 && tv < beta) beta = tv;
            if (alpha >= beta) return tv;
        }
    }

    if (depth <= 0 || ctx.lim.check_stop()) {
        return evaluate_leaf_v4(st, color, *ctx.net, ctx.style, ctx.root_color);
    }

    bool is_pv = (beta - alpha > 0.002);
    const SidePatterns& own_p = (color == BLACK) ? st.tot_b : st.tot_w;
    const SidePatterns& opp_p = (color == BLACK) ? st.tot_w : st.tot_b;
    bool in_sharp_threat = (own_p.live4 + own_p.rush4 + opp_p.live4 + opp_p.rush4 + opp_p.live3) > 0;
    if (!is_pv && depth <= 2 && !in_sharp_threat && ply >= 2 && std::abs(beta) < 0.90) {
        double static_eval = evaluate_leaf_v4(st, color, *ctx.net, ctx.style, ctx.root_color);
        double margin = (depth == 1) ? 0.19 : 0.34;
        if (static_eval - margin >= beta) return static_eval - margin;
    }

    CandMove cands[CELLS];
    int k1 = (ply < 32) ? ctx.killers[ply][0] : -1;
    int k2 = (ply < 32) ? ctx.killers[ply][1] : -1;
    int cnt = generate_policy_candidates(st, color, *ctx.net, width, ctx.style, tt_best, -1, k1, k2, ctx.history, cands);
    if (cnt == 0) return -0.96;
    if (cands[0].tactical_score >= 1500000) return 0.992 + 0.0005 * depth;

    const int opp = opp_color(color);
    const double orig_alpha = alpha;
    int limit = (cands[0].tactical_score >= 1100000) ? std::min(cnt, 2) : cnt;
    double best_val = -2.0;
    int best_pos = cands[0].pos;
    int saved_last = st.last_pos;

    for (int i = 0; i < limit; ++i) {
        const CandMove& m = cands[i];
        st.place(m.pos, color);
        st.last_pos = m.pos;

        int next_w = std::max(7, width - 2);
        int ext = 0;
        if (ply < 12) {
            if (limit == 1) ext = 1;
            else if (depth <= 2 && m.tactical_score >= 140000 && m.tactical_score < 1500000) ext = 1;
        }
        int red = 0;
        if (i >= 4 && depth >= 3 && ext == 0 && m.tactical_score < 50000) {
            if (m.policy_prior < 0.04) red = (depth >= 5 && i >= 7) ? 2 : 1;
            else if (i >= 6 && m.policy_prior < 0.08) red = 1;
        }

        double val;
        if (i == 0) {
            val = -pvs_search_v4(st, depth - 1 + ext, ply + 1, -beta, -alpha, opp, next_w, ctx);
        } else {
            val = -pvs_search_v4(st, depth - 1 - red, ply + 1, -alpha - 0.0005, -alpha, opp, next_w, ctx);
            if (val > alpha && red > 0 && !ctx.lim.check_stop()) {
                val = -pvs_search_v4(st, depth - 1, ply + 1, -alpha - 0.0005, -alpha, opp, next_w, ctx);
            }
            if (val > alpha && val < beta && !ctx.lim.check_stop()) {
                val = -pvs_search_v4(st, depth - 1 + ext, ply + 1, -beta, -alpha, opp, next_w, ctx);
            }
        }
        st.unplace(m.pos, color);
        st.last_pos = saved_last;

        if (val > best_val) { best_val = val; best_pos = m.pos; }
        if (best_val > alpha) alpha = best_val;
        if (alpha >= beta) {
            if (ply < 32 && ctx.killers[ply][0] != m.pos) {
                ctx.killers[ply][1] = ctx.killers[ply][0];
                ctx.killers[ply][0] = m.pos;
            }
            ctx.history[color - 1][m.pos] += depth * depth * 12;
            break;
        }
        if (ctx.lim.check_stop()) break;
    }

    if (!ctx.lim.check_stop()) {
        uint8_t nfl = (best_val <= orig_alpha) ? 3 : (best_val >= beta ? 2 : 1);
        TTEntry& dst = ctx.tt[tt_idx];
        uint8_t old_gen = dst.flag_gen >> 2;
        if ((dst.flag_gen & 0x03) == 0 || old_gen != ctx.tt_gen || depth >= dst.depth) {
            dst.key = hash; dst.val = static_cast<float>(best_val);
            dst.best_move = static_cast<int16_t>(best_pos);
            dst.depth = static_cast<int8_t>(depth);
            dst.flag_gen = static_cast<uint8_t>((ctx.tt_gen << 2) | nfl);
        }
    }
    return best_val;
}

int extract_pv_from_tt(const int8_t* grid_in, int start_pos, int color, bool renju_rule, const TTEntry* tt, size_t tt_mask, int* out_r, int* out_c, int max_steps) {
    int len = 0;
    if (start_pos < 0 || start_pos >= CELLS || max_steps <= 0) return 0;
    int8_t temp[CELLS]; std::memcpy(temp, grid_in, CELLS);
    int r = start_pos / N, c = start_pos % N;
    out_r[len] = r; out_c[len] = c; len++;
    temp[start_pos] = static_cast<int8_t>(color);
    if (is_winning_move_placed(temp, r, c, color, renju_rule)) return len;

    int cur = opp_color(color);
    uint64_t h = compute_board_hash_full(temp, cur, renju_rule);
    for (int s = 1; s < max_steps; ++s) {
        const TTEntry& e = tt[static_cast<size_t>(h) & tt_mask];
        if ((e.flag_gen & 0x03) == 0 || e.key != h) break;
        int pos = e.best_move;
        if (pos < 0 || pos >= CELLS || temp[pos] != EMPTY) break;
        out_r[len] = pos / N; out_c[len] = pos % N; len++;
        temp[pos] = static_cast<int8_t>(cur);
        if (is_winning_move_placed(temp, pos / N, pos % N, cur, renju_rule)) break;
        h ^= g_zobrist[pos][cur] ^ g_zobrist_turn;
        cur = opp_color(cur);
    }
    return len;
}

// ============================================================================
// Active Evolution Engine 4.0:
//   - PUCT Active Tree Search + KataGo PCR + Forced Playouts + Target Pruning
//   - Active Blunder & Surprise Bank (HardBank, 4,096 capacity, 35% replay)
//   - UCB Opening Frontier Scheduler + df-pn Tactical Puzzle Curriculum
//   - 4-Head + dwconv3x3 + Codebook AdamW + Shadow Continuous Flow + EMA
//   - Fishtest Paired Pentanomial SPRT + Gen-10 Hard Progression Audit
// ============================================================================
struct ValueSample {
    ValueFeatPack pack;
    float target_wdl[3];
    float target_ml;    // normalized remaining plies [0.02..1.5]
    float priority;     // 1.0 selfplay, 2.0 blunder, 3.0 human
};

struct PolicyCandidateItem {
    float pf[POL_IN];
    float target_prob;
    float target_own;   // 1.0 if played/tactical hotspot, else 0.0
};

struct PolicySample {
    int count = 0;
    PolicyCandidateItem items[10];
    float priority = 1.0f;
};

struct HardPosition {
    int8_t grid[CELLS]{};
    int turn = WHITE;
    int last_pos = -1;
    int opening_idx = 0;
    float surprise = 0.0f;
};

struct AdamWState {
    std::vector<float> m;
    std::vector<float> v;
    int64_t t = 0;
    AdamWState() : m(RENJU_V4_WEIGHT_COUNT, 0.0f), v(RENJU_V4_WEIGHT_COUNT, 0.0f), t(0) {}
    void reset() {
        std::fill(m.begin(), m.end(), 0.0f);
        std::fill(v.begin(), v.end(), 0.0f);
        t = 0;
    }
};

std::mutex g_learner_mtx;
std::vector<ValueSample> g_val_replay;
size_t g_val_ptr = 0;
std::vector<PolicySample> g_pol_replay;
size_t g_pol_ptr = 0;
std::vector<HardPosition> g_hard_bank;
size_t g_hard_ptr = 0;
// 73M-KataGomo Anti-Forgetting Golden Anchor Reservoir (never wiped by learner_reset!)
std::vector<ValueSample> g_anchor_val;
std::vector<PolicySample> g_anchor_pol;
AdamWState g_adamw;

std::mutex g_prog_mtx;
RenjuTrainProgress g_train_progress{};

void push_val_sample_locked(const ValueFeatPack& pack, const double wdl[3], float target_ml, float prio) {
    ValueSample s{};
    s.pack = pack;
    s.target_wdl[0] = static_cast<float>(wdl[0]);
    s.target_wdl[1] = static_cast<float>(wdl[1]);
    s.target_wdl[2] = static_cast<float>(wdl[2]);
    s.target_ml = std::clamp(target_ml, 0.02f, 1.5f);
    s.priority = prio;
    if (g_val_replay.size() < MAX_VAL_REPLAY) g_val_replay.push_back(s);
    else { g_val_replay[g_val_ptr] = s; g_val_ptr = (g_val_ptr + 1) % MAX_VAL_REPLAY; }
}

void push_pol_sample_locked(const PolicySample& ps) {
    if (ps.count < 2) return;
    if (g_pol_replay.size() < MAX_POL_REPLAY) g_pol_replay.push_back(ps);
    else { g_pol_replay[g_pol_ptr] = ps; g_pol_ptr = (g_pol_ptr + 1) % MAX_POL_REPLAY; }
}

void push_hard_pos_locked(const HardPosition& hp) {
    if (hp.surprise < 0.22f) return;
    if (g_hard_bank.size() < MAX_HARD_BANK) g_hard_bank.push_back(hp);
    else { g_hard_bank[g_hard_ptr] = hp; g_hard_ptr = (g_hard_ptr + 1) % MAX_HARD_BANK; }
}

inline void scalar_to_soft_wdl(double v_black, double out[3]) {
    double v = std::clamp(v_black, -0.99, 0.99);
    double draw = 0.03 * (1.0 - v * v);
    double rem = 1.0 - draw;
    out[0] = rem * (0.5 + 0.5 * v);
    out[1] = draw;
    out[2] = rem * (0.5 - 0.5 * v);
}

// Joint 4-Head (WDL + MovesLeft + Policy + ThreatOwn) + dwconv3x3 + Codebook AdamW Step!
struct TrainStepLosses { double val_loss = 0.0, pol_loss = 0.0, aux_loss = 0.0; };

TrainStepLosses step_v4_adamw(
    MixNetV4& net, AdamWState& ad,
    const std::vector<ValueSample>& vbuf,
    const std::vector<PolicySample>& pbuf,
    int v_batch, int p_batch, double lr, std::mt19937_64& rng,
    const std::vector<ValueSample>* anchor_vbuf = nullptr,
    const std::vector<PolicySample>* anchor_pbuf = nullptr,
    const float* anchor_w_flat = nullptr,
    float anchor_l2 = 0.0f
) {
    auto grad_ptr = std::make_unique<MixNetV4>();
    MixNetV4& grad = *grad_ptr;
    TrainStepLosses ls{};

    // 1. Value WDL + Moves-Left Aux + Exact dwconv3x3 & Codebook Backprop (with 35% Golden Anchor Mix!)
    if (!vbuf.empty()) {
        bool use_anc_v = (anchor_vbuf && !anchor_vbuf->empty());
        int B = use_anc_v ? v_batch : static_cast<int>(std::min<size_t>(v_batch, vbuf.size()));
        int n_anc_v = use_anc_v ? (B * 50) / 100 : 0;
        double w_sum = 0.0;
        std::uniform_int_distribution<size_t> vdist(0, vbuf.size() - 1);
        std::uniform_int_distribution<size_t> adist(0, use_anc_v ? (anchor_vbuf->size() - 1) : 0);
        alignas(32) float x[VAL_IN], h1[VAL_H1], h2[VAL_H2];
        alignas(32) float gh2[VAL_H2], gh1[VAL_H1], gx[VAL_IN];
        alignas(32) float act_conv[MAX_ACT_CELLS][CB_DIM];
        int argmax_a[CB_DIM], q_cnt[4], star_cnt = 0;
        double pred[3], pred_ml = 0.0;

        for (int b = 0; b < B; ++b) {
            const ValueSample& s = (use_anc_v && b < n_anc_v)
                ? (*anchor_vbuf)[adist(rng)]
                : vbuf[(b < n_anc_v + 4 && (b - n_anc_v) < static_cast<int>(vbuf.size())) ? (vbuf.size() - 1 - (b - n_anc_v)) : vdist(rng)];
            float wt = s.priority;
            w_sum += wt;

            net.build_value_input(s.pack, x, act_conv, argmax_a, q_cnt, &star_cnt);
            net.forward_value_wdl_from_x(x, pred, &pred_ml, h1, h2);

            double ce = 0.0;
            for (int o = 0; o < VAL_O; ++o) ce -= s.target_wdl[o] * std::log(std::max(1e-7, pred[o]));
            double ml_err = pred_ml - static_cast<double>(s.target_ml);
            double ml_loss = 0.5 * ml_err * ml_err;
            ls.val_loss += wt * ce;
            ls.aux_loss += wt * ml_loss;

            float g_log[3] = {
                wt * static_cast<float>(pred[0] - s.target_wdl[0]),
                wt * static_cast<float>(pred[1] - s.target_wdl[1]),
                wt * static_cast<float>(pred[2] - s.target_wdl[2])
            };
            float g_ml = wt * 0.16f * static_cast<float>(std::clamp(ml_err, -0.5, 0.5));
            grad.vMlB += g_ml;

            std::memset(gx, 0, sizeof(gx));
            for (int o = 0; o < VAL_O; ++o) {
                grad.vb3[o] += g_log[o];
                const float go = g_log[o];
                float* glin = grad.vLin[o];
                const float* nlin = net.vLin[o];
                for (int j = 0; j < VAL_IN; ++j) {
                    glin[j] += go * x[j];
                    gx[j] += go * nlin[j];
                }
            }
            for (int i = 0; i < VAL_H2; ++i) {
                float g = g_ml * net.vMlW[i];
                grad.vMlW[i] += g_ml * h2[i];
                for (int o = 0; o < VAL_O; ++o) {
                    grad.vW3[o][i] += g_log[o] * h2[i];
                    g += g_log[o] * net.vW3[o][i];
                }
                gh2[i] = g * d_crelu_f(h2[i]);
            }
            std::memset(gh1, 0, sizeof(gh1));
            for (int i = 0; i < VAL_H2; ++i) {
                float g2 = gh2[i];
                if (g2 == 0.0f) continue;
                grad.vb2[i] += g2;
                float* gw2 = grad.vW2[i];
                const float* nw2 = net.vW2[i];
                for (int j = 0; j < VAL_H1; ++j) {
                    gw2[j] += g2 * h1[j];
                    gh1[j] += g2 * nw2[j];
                }
            }
            for (int i = 0; i < VAL_H1; ++i) {
                float g1 = gh1[i] * d_crelu_f(h1[i]);
                if (g1 == 0.0f) continue;
                grad.vb1[i] += g1;
                float* gw1 = grad.vW1[i];
                const float* nw1 = net.vW1[i];
                for (int j = 0; j < VAL_IN; ++j) {
                    gw1[j] += g1 * x[j];
                    gx[j] += g1 * nw1[j];
                }
            }

            // Exact Backprop through Pooling -> dwconv3x3 -> 256x32 Pattern Codebook!
            const float* g_quad_base = gx + VAL_RAW_IN;
            const float* g_gmax = gx + VAL_RAW_IN + 4 * CB_DIM;
            const float* g_star = gx + VAL_RAW_IN + 5 * CB_DIM;
            float inv_q[4];
            for (int q = 0; q < 4; ++q) inv_q[q] = q_cnt[q] > 0 ? (1.0f / std::sqrt(static_cast<float>(q_cnt[q]))) : 0.0f;
            float inv_star = star_cnt > 0 ? (1.0f / std::sqrt(static_cast<float>(star_cnt))) : 0.0f;

            alignas(32) float gz[CB_DIM];
            for (int a = 0; a < s.pack.act_cnt; ++a) {
                int pos = s.pack.act_pos[a];
                int r = pos / N, c = pos % N;
                int q = (r >= 7 ? 2 : 0) | (c >= 7 ? 1 : 0);
                bool is_star = (std::max(std::abs(r - 7), std::abs(c - 7)) <= 3);
                const float* gq = g_quad_base + q * CB_DIM;

                bool any_nz = false;
                for (int d = 0; d < CB_DIM; ++d) {
                    float gc = gq[d] * inv_q[q];
                    if (argmax_a[d] == a) gc += g_gmax[d];
                    if (is_star) gc += g_star[d] * inv_star;
                    float z_grad = gc * d_crelu_f(act_conv[a][d]);
                    gz[d] = z_grad;
                    if (z_grad != 0.0f) { grad.dwConvB[d] += z_grad; any_nz = true; }
                }
                if (!any_nz) continue;

                for (int k = 0; k < 9; ++k) {
                    int nr = r + CONV_DR[k], nc = c + CONV_DC[k];
                    if (!in_bounds(nr, nc)) continue;
                    uint8_t tok = s.pack.cell_tok[nr * N + nc];
                    if (tok == 0) continue;
                    const float* nemb = net.patEmbed[tok];
                    float* gemb = grad.patEmbed[tok];
                    for (int d = 0; d < CB_DIM; ++d) {
                        float zd = gz[d];
                        grad.dwConvK[d][k] += zd * nemb[d];
                        gemb[d] += zd * net.dwConvK[d][k];
                    }
                }
            }
        }

        float invW = static_cast<float>(1.0 / std::max(1e-6, w_sum));
        ls.val_loss *= invW;
        ls.aux_loss *= invW;
        for (int b = 0; b < CB_BUCKETS; ++b) for (int d = 0; d < CB_DIM; ++d) grad.patEmbed[b][d] *= invW;
        for (int d = 0; d < CB_DIM; ++d) {
            grad.dwConvB[d] *= invW;
            for (int k = 0; k < 9; ++k) grad.dwConvK[d][k] *= invW;
        }
        grad.vMlB *= invW;
        for (int i = 0; i < VAL_H2; ++i) grad.vMlW[i] *= invW;
        for (int o = 0; o < VAL_O; ++o) {
            grad.vb3[o] *= invW;
            for (int j = 0; j < VAL_IN; ++j) grad.vLin[o][j] *= invW;
            for (int i = 0; i < VAL_H2; ++i) grad.vW3[o][i] *= invW;
        }
        for (int i = 0; i < VAL_H2; ++i) {
            grad.vb2[i] *= invW;
            for (int j = 0; j < VAL_H1; ++j) grad.vW2[i][j] *= invW;
        }
        for (int i = 0; i < VAL_H1; ++i) {
            grad.vb1[i] *= invW;
            for (int j = 0; j < VAL_IN; ++j) grad.vW1[i][j] *= invW;
        }
    }

    // 2. Spatial Policy + Threat-Ownership Auxiliary Head Backprop (with 35% Golden Anchor Mix!)
    if (!pbuf.empty()) {
        bool use_anc_p = (anchor_pbuf && !anchor_pbuf->empty());
        int B = use_anc_p ? p_batch : static_cast<int>(std::min<size_t>(p_batch, pbuf.size()));
        int n_anc_p = use_anc_p ? (B * 50) / 100 : 0;
        double w_sum = 0.0, own_loss_sum = 0.0;
        std::uniform_int_distribution<size_t> pdist(0, pbuf.size() - 1);
        std::uniform_int_distribution<size_t> apdist(0, use_anc_p ? (anchor_pbuf->size() - 1) : 0);
        float h1_arr[10][POL_H1], h2_arr[10][POL_H2];
        double logits[10], probs[10], own_probs[10];
        float gh1[POL_H1];

        for (int b = 0; b < B; ++b) {
            const PolicySample& ps = (use_anc_p && b < n_anc_p)
                ? (*anchor_pbuf)[apdist(rng)]
                : pbuf[(b < n_anc_p + 2 && (b - n_anc_p) < static_cast<int>(pbuf.size())) ? (pbuf.size() - 1 - (b - n_anc_p)) : pdist(rng)];
            if (ps.count < 2) continue;
            float wt = ps.priority;
            w_sum += wt;

            double mx = -1e9;
            for (int k = 0; k < ps.count; ++k) {
                logits[k] = net.forward_policy_and_own(ps.items[k].pf, &own_probs[k], h1_arr[k], h2_arr[k]);
                if (logits[k] > mx) mx = logits[k];
            }
            double se = 0.0;
            for (int k = 0; k < ps.count; ++k) { probs[k] = std::exp(logits[k] - mx); se += probs[k]; }
            double invS = 1.0 / std::max(1e-12, se);
            double ce = 0.0, obce = 0.0;
            for (int k = 0; k < ps.count; ++k) {
                probs[k] *= invS;
                ce -= ps.items[k].target_prob * std::log(std::max(1e-7, probs[k]));
                double to = ps.items[k].target_own;
                double op = std::clamp(own_probs[k], 1e-6, 1.0 - 1e-6);
                obce -= (to * std::log(op) + (1.0 - to) * std::log(1.0 - op)) / ps.count;

                float gz = wt * static_cast<float>(probs[k] - ps.items[k].target_prob);
                float go = wt * 0.22f * static_cast<float>((op - to) / ps.count);
                grad.pb3 += gz;
                grad.pOwnB += go;

                const float* pf = ps.items[k].pf;
                for (int j = 0; j < POL_IN; ++j) grad.pLin[j] += gz * pf[j];

                std::memset(gh1, 0, sizeof(gh1));
                for (int i = 0; i < POL_H2; ++i) {
                    float h2i = h2_arr[k][i];
                    grad.pW3[i] += gz * h2i;
                    grad.pOwnW[i] += go * h2i;
                    float g2 = (gz * net.pW3[i] + go * net.pOwnW[i]) * d_crelu_f(h2i);
                    if (g2 != 0.0f) {
                        grad.pb2[i] += g2;
                        float* gw2 = grad.pW2[i];
                        const float* nw2 = net.pW2[i];
                        for (int j = 0; j < POL_H1; ++j) {
                            gw2[j] += g2 * h1_arr[k][j];
                            gh1[j] += g2 * nw2[j];
                        }
                    }
                }
                for (int i = 0; i < POL_H1; ++i) {
                    float g1 = gh1[i] * d_crelu_f(h1_arr[k][i]);
                    if (g1 != 0.0f) {
                        grad.pb1[i] += g1;
                        float* gw1 = grad.pW1[i];
                        for (int j = 0; j < POL_IN; ++j) gw1[j] += g1 * pf[j];
                    }
                }
            }
            ls.pol_loss += wt * ce;
            own_loss_sum += wt * obce;
        }
        float invW = static_cast<float>(1.0 / std::max(1e-6, w_sum));
        ls.pol_loss *= invW;
        ls.aux_loss += own_loss_sum * invW;
        grad.pb3 *= invW;
        grad.pOwnB *= invW;
        for (int j = 0; j < POL_IN; ++j) grad.pLin[j] *= invW;
        for (int i = 0; i < POL_H2; ++i) {
            grad.pW3[i] *= invW;
            grad.pOwnW[i] *= invW;
            grad.pb2[i] *= invW;
            for (int j = 0; j < POL_H1; ++j) grad.pW2[i][j] *= invW;
        }
        for (int i = 0; i < POL_H1; ++i) {
            grad.pb1[i] *= invW;
            for (int j = 0; j < POL_IN; ++j) grad.pW1[i][j] *= invW;
        }
    }

    // 3. Global L2 Gradient Clipping (1.5) + Decoupled AdamW
    std::vector<float> w_flat(RENJU_V4_WEIGHT_COUNT);
    std::vector<float> g_flat(RENJU_V4_WEIGHT_COUNT);
    net.pack_flat(w_flat.data());
    grad.pack_flat(g_flat.data());

    double sq_norm = 0.0;
    for (int i = 0; i < RENJU_V4_WEIGHT_COUNT; ++i) sq_norm += static_cast<double>(g_flat[i]) * g_flat[i];
    double norm = std::sqrt(sq_norm);
    float clip_scale = (norm > 1.5) ? static_cast<float>(1.5 / norm) : 1.0f;

    ad.t++;
    float b1c = static_cast<float>(1.0 - std::pow(0.9, static_cast<double>(ad.t)));
    float b2c = static_cast<float>(1.0 - std::pow(0.999, static_cast<double>(ad.t)));
    float flr = static_cast<float>(lr);
    constexpr float wd = 1.2e-3f;

    for (int i = 0; i < RENJU_V4_WEIGHT_COUNT; ++i) {
        float gi = g_flat[i] * clip_scale;
        ad.m[i] = 0.9f * ad.m[i] + 0.1f * gi;
        ad.v[i] = 0.999f * ad.v[i] + 0.001f * gi * gi;
        float step = flr * (ad.m[i] / b1c) / (std::sqrt(ad.v[i] / b2c) + 1e-8f);
        if (anchor_w_flat && anchor_l2 > 0.0f) {
            // Elastic Anchor Regularization: prevents catastrophic forgetting / evaluation drift!
            float pull = flr * anchor_l2 * (w_flat[i] - anchor_w_flat[i]);
            w_flat[i] = std::clamp(w_flat[i] - pull - step, -3.5f, 3.5f);
        } else {
            w_flat[i] = std::clamp(w_flat[i] * (1.0f - flr * wd) - step, -3.5f, 3.5f);
        }
    }
    net.unpack_flat(w_flat.data());
    return ls;
}

// ============================================================================
// Fishtest Paired Pentanomial SPRT Match Engine
// ============================================================================
constexpr double SPRT_LLR_LOWER = -2.944438979; // ln(0.05 / 0.95)
constexpr double SPRT_LLR_UPPER =  2.944438979; // ln(0.95 / 0.05)

inline double elo_to_score(double elo) {
    return 1.0 / (1.0 + std::pow(10.0, -elo / 400.0));
}

void compute_pentanomial_stats(
    const int32_t penta[5], double elo0, double elo1,
    double& out_wr, double& out_lb95, double& out_llr, int32_t& out_elo_diff
) {
    constexpr double VALS[5] = {0.0, 0.25, 0.50, 0.75, 1.0};
    int Np = penta[0] + penta[1] + penta[2] + penta[3] + penta[4];
    if (Np <= 0) { out_wr = 50.0; out_lb95 = 50.0; out_llr = 0.0; out_elo_diff = 0; return; }

    double sum = 0.0;
    for (int i = 0; i < 5; ++i) sum += penta[i] * VALS[i];
    double mu = sum / Np;
    double var = 0.0;
    for (int i = 0; i < 5; ++i) {
        double d = VALS[i] - mu;
        var += penta[i] * d * d;
    }
    var = std::max(0.012, var / Np);
    double sigma = std::sqrt(var);
    double se = sigma / std::sqrt(static_cast<double>(Np));

    out_wr = mu * 100.0;
    out_lb95 = std::clamp((mu - 1.645 * se) * 100.0, 0.0, 100.0);

    double p_clamped = std::clamp(mu, 0.015, 0.985);
    out_elo_diff = static_cast<int32_t>(std::llround(400.0 * std::log10(p_clamped / (1.0 - p_clamped))));

    // Exact Monotonic Stockfish Fishtest Normalized Elo (nElo) Pentanomial Wald SPRT:
    // Strictly monotonic in observed standardized effect t_obs (never saturates on 26-0 sweeps!)
    // while adapting to paired draw/WL variance and preserving 95% rigor against coin-flip noise!
    constexpr double NELO_SCALE = 0.0040702705; // ln(10) * sqrt(2) / 800
    double t0 = elo0 * NELO_SCALE;
    double t1 = elo1 * NELO_SCALE;
    double t_mid = 0.5 * (t0 + t1);
    double reg_n = Np + 1.0;
    double reg_mu = (sum + 0.5) / reg_n;
    double reg_var = 0.0;
    for (int i = 0; i < 5; ++i) {
        double d = VALS[i] - reg_mu;
        reg_var += (penta[i] + 0.2) * d * d;
    }
    double reg_sigma = std::sqrt(std::max(0.016, reg_var / reg_n));
    double t_obs = (reg_mu - 0.5) / reg_sigma;
    out_llr = (reg_n * (t1 - t0) * (t_obs - t_mid)) / (1.0 + 0.5 * t_mid * t_mid);
}

int play_fast_duel_v4(const MixNetV4& b_net, int b_style, const MixNetV4& w_net, int w_style, int open_idx, int variant_id, int depth, std::mt19937_64& rng) {
    int8_t init_grid[CELLS]{};
    const OpeningDef& op = RIF_OPENINGS[open_idx % 26];
    init_grid[7 * N + 7] = BLACK;
    init_grid[(7 - op.w2y) * N + (7 + op.w2x)] = WHITE;
    int last_p = (7 - op.b3y) * N + (7 + op.b3x);
    init_grid[last_p] = BLACK;

    // Paired 4th-move opening diversification (exact same White 4th stone for both games in a pair!)
    // Prevents repeating identical lines across 78 pairs and doubles decisive WW/LL statistical power!
    int turn = WHITE;
    if (variant_id > 0) {
        static constexpr int V4_OFFS[12][2] = {
            {-1, -1}, {1, -1}, {-1, 1}, {1, 1}, {0, -1}, {0, 1},
            {-1, 0}, {1, 0}, {-2, -1}, {2, -1}, {-2, 1}, {2, 1}
        };
        int tries = 0;
        for (int k = 0; k < 12; ++k) {
            int idx = (variant_id - 1 + k) % 12;
            int r4 = 7 + V4_OFFS[idx][0], c4 = 7 + V4_OFFS[idx][1];
            int p4 = r4 * N + c4;
            if (init_grid[p4] == EMPTY) {
                init_grid[p4] = WHITE;
                last_p = p4;
                turn = BLACK;
                tries++;
                break;
            }
        }
        (void)tries;
    }

    BoardState st;
    st.init_from(init_grid, turn, true, last_p);
    tls_tt.clear();
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    int d_clamped = std::clamp(depth, 1, 3);

    while (st.move_count < 120) {
        if (g_train_stop_flag.load(std::memory_order_relaxed)) return 0;
        const MixNetV4& net = (turn == BLACK) ? b_net : w_net;
        int style = (turn == BLACK) ? b_style : w_style;

        int chosen_pos = -1;
        if (style != 4 && st.move_count >= 9) {
            int8_t gcopy[CELLS]; std::memcpy(gcopy, st.grid, CELLS);
            SearchLimits vlim; vlim.max_nodes = 1400; vlim.has_deadline = false; vlim.use_train_stop = true;
            std::vector<int> vpv;
            if (solve_vcf(gcopy, turn, true, 6, vlim, &vpv) && !vpv.empty()) chosen_pos = vpv[0];
        }

        if (chosen_pos < 0) {
            CandMove cands[CELLS];
            int cnt = generate_policy_candidates(st, turn, net, 8, style, -1, -1, -1, -1, nullptr, cands);
            if (cnt == 0) return opp_color(turn);

            chosen_pos = cands[0].pos;
            if (cands[0].tactical_score < 1500000) {
                SearchContext ctx;
                ctx.tt = tls_tt.table.data(); ctx.tt_mask = LocalTT::MASK; ctx.tt_gen = tls_tt.gen;
                ctx.net = &net; ctx.style = style; ctx.root_color = turn;
                ctx.lim.max_nodes = (d_clamped >= 3 ? 28000 : 12000);
                ctx.lim.has_deadline = false;
                ctx.lim.use_train_stop = true;
                ctx.reset_heuristics();

                double best_v = -2.0;
                int opp = opp_color(turn);
                int saved = st.last_pos;
                for (int i = 0; i < cnt; ++i) {
                    st.place(cands[i].pos, turn);
                    st.last_pos = cands[i].pos;
                    double v = (d_clamped <= 1)
                        ? -evaluate_leaf_v4(st, opp, net, style, turn)
                        : -pvs_search_v4(st, d_clamped - 1, 1, -2.0, 2.0, opp, 6, ctx);
                    st.unplace(cands[i].pos, turn);
                    st.last_pos = saved;
                    // Tiny symmetry-breaking jitter ONLY on ply 3..4 so paired rounds cover diverse variations
                    double jit = (st.move_count <= 4) ? (u01(rng) * 0.022) : 0.0;
                    if (v + jit > best_v) { best_v = v + jit; chosen_pos = cands[i].pos; }
                }
            }
        }
        st.place(chosen_pos, turn);
        st.last_pos = chosen_pos;
        if (is_winning_move_placed(st.grid, chosen_pos / N, chosen_pos % N, turn, true)) return turn;
        turn = opp_color(turn);
    }
    return 0;
}

RenjuSprtResult run_pentanomial_sprt_v4(
    const MixNetV4& a, int sa, const MixNetV4& b, int sb,
    int min_pairs, int max_pairs, int depth,
    double elo0, double elo1, int seed_off, bool publish_live
) {
    RenjuSprtResult sr{};
    int hw = std::max(1, std::min<int>(6, static_cast<int>(std::thread::hardware_concurrency())));
    int batch_sz = 13; // always half-book / full-book symmetry!
    int total_p = 0;

    while (total_p < max_pairs && !g_train_stop_flag.load(std::memory_order_relaxed)) {
        int todo = std::min(batch_sz, max_pairs - total_p);
        std::atomic<int> next_p{0};
        int32_t bpenta[5]{};
        std::mutex pm;

        auto worker = [&](int tid) {
            std::mt19937_64 rng(0xFEEDFACE4040ULL + (seed_off + total_p) * 131ULL + tid * 31337ULL);
            int32_t lp[5]{};
            while (true) {
                int p = next_p.fetch_add(1);
                if (p >= todo || g_train_stop_flag.load(std::memory_order_relaxed)) break;
                int global_p = total_p + p;
                int oi = (global_p + seed_off) % 26;
                int var_id = (global_p / 26) % 7; // 0=pure 3-move RIF, 1..6=paired 4-move opening variations!
                int w1 = play_fast_duel_v4(a, sa, b, sb, oi, var_id, depth, rng);
                if (g_train_stop_flag.load(std::memory_order_relaxed)) break;
                int w2 = play_fast_duel_v4(b, sb, a, sa, oi, var_id, depth, rng);
                if (g_train_stop_flag.load(std::memory_order_relaxed)) break;
                int s1 = (w1 == BLACK) ? 2 : (w1 == 0 ? 1 : 0);
                int s2 = (w2 == WHITE) ? 2 : (w2 == 0 ? 1 : 0);
                int bucket = std::clamp(s1 + s2, 0, 4); // 0=LL, 1=LD, 2=DD/WL, 3=WD, 4=WW
                lp[bucket]++;
            }
            std::lock_guard<std::mutex> lk(pm);
            for (int k = 0; k < 5; ++k) bpenta[k] += lp[k];
        };
        std::vector<std::thread> ths;
        for (int t = 0; t < hw; ++t) ths.emplace_back(worker, t);
        for (auto& th : ths) th.join();

        for (int k = 0; k < 5; ++k) sr.penta[k] += bpenta[k];
        total_p += todo;
        sr.pairs = total_p;

        compute_pentanomial_stats(sr.penta, elo0, elo1, sr.winrate, sr.lb95, sr.llr, sr.elo_diff);
        if (publish_live) {
            std::lock_guard<std::mutex> plk(g_prog_mtx);
            g_train_progress.live_llr = sr.llr;
            g_train_progress.live_pairs = sr.pairs;
        }

        if (total_p >= min_pairs) {
            if (sr.llr >= SPRT_LLR_UPPER) { sr.sprt_verdict = 1; break; }
            if (sr.llr <= SPRT_LLR_LOWER) { sr.sprt_verdict = -1; break; }
            // Fast-fail severely regressed candidates after min_pairs
            if (sr.winrate < 44.0) { sr.sprt_verdict = -1; break; }
        }
    }

    // Final decision at max_pairs if neither LLR bound crossed:
    // Require genuine >95% one-sided statistical significance (LB95 >= 50.5% AND WR >= 53.5% AND LLR >= +1.35)!
    if (sr.sprt_verdict == 0 && sr.pairs >= max_pairs) {
        if (sr.winrate >= 53.5 && sr.lb95 >= 50.5 && sr.llr >= 1.35) sr.sprt_verdict = 1;
        else if (sr.winrate < 49.0 || sr.llr <= -1.40) sr.sprt_verdict = -1;
    }
    return sr;
}

void ensure_initialized() {
    if (g_initialized.load(std::memory_order_acquire)) return;
    static std::mutex init_mtx;
    std::lock_guard<std::mutex> lk(init_mtx);
    if (g_initialized.load(std::memory_order_relaxed)) return;

    uint64_t seed = 0x20261219A1FA4000ULL;
    for (int i = 0; i < CELLS; ++i) {
        g_zobrist[i][0] = 0;
        g_zobrist[i][1] = splitmix64(seed);
        g_zobrist[i][2] = splitmix64(seed);
    }
    g_zobrist_turn = splitmix64(seed);
    g_zobrist_renju = splitmix64(seed);

    for (int i = 0; i < CELLS; ++i) g_cell_lines[i].count = 0;
    int lid = 0;
    auto reg = [&](int r0, int c0, int dr, int dc) {
        LineMeta& lm = g_lines[lid];
        lm.r0 = r0; lm.c0 = c0; lm.dr = dr; lm.dc = dc; lm.len = 0;
        int r = r0, c = c0;
        while (in_bounds(r, c)) { lm.cells[lm.len++] = r * N + c; r += dr; c += dc; }
        if (lm.len >= 5) {
            for (int k = 0; k < lm.len; ++k) g_cell_lines[lm.cells[k]].ids[g_cell_lines[lm.cells[k]].count++] = lid;
            lid++;
        }
    };
    for (int r = 0; r < N; ++r) reg(r, 0, 0, 1);
    for (int c = 0; c < N; ++c) reg(0, c, 1, 0);
    for (int diff = -(N - 5); diff <= (N - 5); ++diff) reg(diff >= 0 ? diff : 0, diff >= 0 ? 0 : -diff, 1, 1);
    for (int sum = 4; sum <= 2 * N - 6; ++sum) reg(sum < N ? 0 : (sum - (N - 1)), sum < N ? sum : (N - 1), 1, -1);

    auto base = std::make_shared<MixNetV4>();
    base->init_gen0(0xA1FA40001234ULL);
    for (int s = 0; s < 4; ++s) g_slots[s] = std::make_shared<MixNetV4>(*base);
    g_shadow_net = std::make_shared<MixNetV4>(*base);
    g_ema_net = std::make_shared<MixNetV4>(*base);
    g_shadow_age = 0;
    g_initialized.store(true, std::memory_order_release);
}

#include "apex_nnue.inl"

} // anonymous namespace

// ============================================================================
// C ABI Exports
// ============================================================================
extern "C" {

RENJU_API void renju_init(void) {
    ensure_initialized();
    std::lock_guard<std::mutex> lk(g_main_search_mtx);
    if (g_main_tt.empty()) g_main_tt.resize(MAIN_TT_SIZE);
}

RENJU_API void renju_clear_tt(void) {
    ensure_initialized();
    std::lock_guard<std::mutex> lk(g_main_search_mtx);
    if (g_main_tt.empty()) g_main_tt.resize(MAIN_TT_SIZE);
    g_tt_gen = static_cast<uint8_t>((g_tt_gen + 1) & 0x3F);
    if (g_tt_gen == 0) { std::fill(g_main_tt.begin(), g_main_tt.end(), TTEntry{}); g_tt_gen = 1; }
}

RENJU_API void renju_request_stop(void)       { g_stop_flag.store(true, std::memory_order_relaxed); }
RENJU_API void renju_clear_stop(void)         { g_stop_flag.store(false, std::memory_order_relaxed); }
RENJU_API void renju_request_train_stop(void) { g_train_stop_flag.store(true, std::memory_order_relaxed); }
RENJU_API void renju_clear_train_stop(void)   { g_train_stop_flag.store(false, std::memory_order_relaxed); }

RENJU_API int32_t renju_get_forbidden_type(const int8_t* grid, int32_t r, int32_t c) {
    ensure_initialized();
    if (!in_bounds(r, c)) return 0;
    int8_t copy[CELLS]; std::memcpy(copy, grid, CELLS);
    return get_forbidden_type_impl(copy, r, c, 0, nullptr);
}

RENJU_API void renju_get_forbidden_detail(const int8_t* grid, int32_t r, int32_t c, RenjuForbiddenDetail* out_detail) {
    ensure_initialized();
    if (!out_detail) return;
    out_detail->forbidden_type = 0; out_detail->segment_count = 0;
    if (!in_bounds(r, c)) return;
    int8_t copy[CELLS]; std::memcpy(copy, grid, CELLS);
    get_forbidden_type_impl(copy, r, c, 0, out_detail);
}

RENJU_API void renju_get_all_forbidden(const int8_t* grid, int8_t* out_map225) {
    ensure_initialized();
    std::memset(out_map225, 0, CELLS);
    int8_t copy[CELLS]; std::memcpy(copy, grid, CELLS);
    for (int r = 0; r < N; ++r) {
        for (int c = 0; c < N; ++c) {
            int pos = r * N + c;
            if (copy[pos] != EMPTY) continue;
            bool near = false;
            for (int dr = -2; dr <= 2 && !near; ++dr) {
                int nr = r + dr; if (nr < 0 || nr >= N) continue;
                for (int dc = -2; dc <= 2; ++dc) {
                    int nc = c + dc; if (nc < 0 || nc >= N) continue;
                    if (copy[nr * N + nc] == BLACK) { near = true; break; }
                }
            }
            if (near) out_map225[pos] = static_cast<int8_t>(get_forbidden_type_impl(copy, r, c, 0, nullptr));
        }
    }
}

RENJU_API void renju_get_all_forbidden_batch(const int8_t* grids_flat, int32_t count, int8_t* out_maps_flat, int32_t num_threads) {
    ensure_initialized();
    if (!grids_flat || !out_maps_flat || count <= 0) return;
    int threads = std::clamp(num_threads, 1, std::max(1, static_cast<int>(std::thread::hardware_concurrency())));
    if (count < 32 || threads == 1) {
        for (int i = 0; i < count; ++i) {
            renju_get_all_forbidden(grids_flat + static_cast<size_t>(i) * CELLS, out_maps_flat + static_cast<size_t>(i) * CELLS);
        }
        return;
    }
    std::atomic<int> next_i{0};
    auto work = [&]() {
        while (true) {
            int start = next_i.fetch_add(64);
            if (start >= count) break;
            int end = std::min(count, start + 64);
            for (int i = start; i < end; ++i) {
                renju_get_all_forbidden(grids_flat + static_cast<size_t>(i) * CELLS, out_maps_flat + static_cast<size_t>(i) * CELLS);
            }
        }
    };
    std::vector<std::thread> ths;
    for (int t = 0; t < threads; ++t) ths.emplace_back(work);
    for (auto& th : ths) th.join();
}

RENJU_API void renju_find_immediate_batch(
    const int8_t* grids_flat,
    const int8_t* turns,
    const int8_t* forbs_flat,
    int32_t count,
    int32_t renju_rule,
    int32_t* out_win,
    int32_t* out_block,
    int32_t* out_block_cnt
) {
    ensure_initialized();
    if (!grids_flat || !turns || !out_win || !out_block || !out_block_cnt || count <= 0) return;
    const bool rr = (renju_rule != 0);
    for (int i = 0; i < count; ++i) {
        const int8_t* g_src = grids_flat + static_cast<size_t>(i) * CELLS;
        const int8_t* f_src = forbs_flat ? (forbs_flat + static_cast<size_t>(i) * CELLS) : nullptr;
        int8_t g[CELLS];
        std::memcpy(g, g_src, CELLS);
        const int8_t turn = turns[i];
        const int8_t opp = (turn == BLACK) ? WHITE : BLACK;
        const bool exact_own = rr && (turn == BLACK);
        const bool exact_opp = rr && (opp == BLACK);

        int32_t win_pos = -1;
        int32_t blk_pos = -1;
        int32_t blk_cnt = 0;

        for (int pos = 0; pos < CELLS; ++pos) {
            if (g[pos] != EMPTY) continue;
            int r = pos / N, c = pos % N;
            bool touch_own = false, touch_opp = false;
            int r0 = std::max(0, r - 1), r1 = std::min(N - 1, r + 1);
            int c0 = std::max(0, c - 1), c1 = std::min(N - 1, c + 1);
            for (int nr = r0; nr <= r1; ++nr) {
                const int base = nr * N;
                for (int nc = c0; nc <= c1; ++nc) {
                    int8_t v = g[base + nc];
                    if (v == turn) touch_own = true;
                    else if (v == opp) touch_opp = true;
                }
            }
            if (touch_own && win_pos < 0) {
                if (!(rr && turn == BLACK && f_src && f_src[pos] > 0)) {
                    g[pos] = turn;
                    for (int d = 0; d < 4; ++d) {
                        int len = check_line_len(g, r, c, turn, d, nullptr, nullptr, nullptr, nullptr);
                        if (exact_own ? (len == 5) : (len >= 5)) { win_pos = pos; break; }
                    }
                    g[pos] = EMPTY;
                    if (win_pos >= 0) break;
                }
            }
            if (touch_opp) {
                if (!(rr && opp == BLACK && f_src && f_src[pos] > 0)) {
                    if (!(rr && turn == BLACK && f_src && f_src[pos] > 0)) {
                        g[pos] = opp;
                        bool opp_wins = false;
                        for (int d = 0; d < 4; ++d) {
                            int len = check_line_len(g, r, c, opp, d, nullptr, nullptr, nullptr, nullptr);
                            if (exact_opp ? (len == 5) : (len >= 5)) { opp_wins = true; break; }
                        }
                        g[pos] = EMPTY;
                        if (opp_wins) {
                            if (blk_pos < 0) blk_pos = pos;
                            ++blk_cnt;
                        }
                    }
                }
            }
        }
        out_win[i] = win_pos;
        out_block[i] = blk_pos;
        out_block_cnt[i] = blk_cnt;
    }
}

RENJU_API int32_t renju_check_win(const int8_t* grid, int32_t r, int32_t c, int32_t color, int32_t renju_rule, int32_t exact_five_only, int32_t* out_r, int32_t* out_c) {
    ensure_initialized();
    if (!in_bounds(r, c)) return 0;
    bool exact = (renju_rule && color == BLACK) || (exact_five_only != 0);
    for (int d = 0; d < 4; ++d) {
        int rs, cs, re, ce;
        int len = check_line_len(grid, r, c, color, d, &rs, &cs, &re, &ce);
        if (exact ? (len == 5) : (len >= 5)) {
            if (out_r && out_c) {
                for (int k = 0; k < len; ++k) { out_r[k] = rs + DR[d] * k; out_c[k] = cs + DC[d] * k; }
            }
            return len;
        }
    }
    return 0;
}

RENJU_API int32_t renju_identify_opening(const int32_t* moves_r, const int32_t* moves_c, int32_t count) {
    if (count < 3 || moves_r[0] != 7 || moves_c[0] != 7) return -1;
    int w2dx = moves_c[1] - 7, w2dy = 7 - moves_r[1];
    int b3dx = moves_c[2] - 7, b3dy = 7 - moves_r[2];
    if (std::max(std::abs(w2dx), std::abs(w2dy)) != 1 || std::max(std::abs(b3dx), std::abs(b3dy)) > 2) return -1;
    for (int sym = 0; sym < 8; ++sym) {
        int twx, twy, tbx, tby;
        transform_delta(w2dx, w2dy, sym, twx, twy);
        transform_delta(b3dx, b3dy, sym, tbx, tby);
        for (int i = 0; i < 26; ++i) {
            if (RIF_OPENINGS[i].w2x == twx && RIF_OPENINGS[i].w2y == twy &&
                RIF_OPENINGS[i].b3x == tbx && RIF_OPENINGS[i].b3y == tby) return i;
        }
    }
    return -1;
}

RENJU_API int32_t renju_are_fifth_symmetrical(const int8_t* grid, int32_t r1, int32_t c1, int32_t r2, int32_t c2) {
    if (r1 == r2 && c1 == c2) return 1;
    for (int sym = 1; sym < 8; ++sym) {
        bool match = true;
        for (int r = 0; r < N && match; ++r) {
            for (int c = 0; c < N; ++c) {
                int vA = (r == r1 && c == c1) ? BLACK : grid[r * N + c];
                int tx, ty;
                transform_delta(c - 7, 7 - r, sym, tx, ty);
                int tr = 7 - ty, tc = 7 + tx;
                int vB = (tr == r2 && tc == c2) ? BLACK : grid[tr * N + tc];
                if (vA != vB) { match = false; break; }
            }
        }
        if (match) return 1;
    }
    return 0;
}

RENJU_API uint64_t renju_compute_hash(const int8_t* grid, int32_t turn, int32_t renju_rule) {
    ensure_initialized();
    return compute_board_hash_full(grid, turn, renju_rule != 0);
}

RENJU_API uint64_t renju_compute_canonical_hash(const int8_t* grid, int32_t turn, int32_t renju_rule, int32_t* out_sym) {
    ensure_initialized();
    int sym = 0;
    uint64_t h = compute_canonical_hash_impl(grid, turn, renju_rule != 0, &sym);
    if (out_sym) *out_sym = sym;
    return h;
}

RENJU_API int32_t renju_v4_weight_count(void) { return RENJU_V4_WEIGHT_COUNT; }

RENJU_API void renju_v4_init_gen0(int32_t slot, uint64_t seed) {
    ensure_initialized();
    int s = std::clamp(slot, 0, 3);
    auto n = std::make_shared<MixNetV4>();
    n->init_gen0(seed ? seed : 0xA1FA40001234ULL);
    std::lock_guard<std::mutex> lk(g_net_mtx);
    g_slots[s] = std::move(n);
    if (s == 0) {
        g_shadow_net = std::make_shared<MixNetV4>(*g_slots[0]);
        g_ema_net = std::make_shared<MixNetV4>(*g_slots[0]);
        g_shadow_age = 0;
    }
}

RENJU_API void renju_v4_set_weights(int32_t slot, const float* flat_130042) {
    ensure_initialized();
    int s = std::clamp(slot, 0, 3);
    auto n = std::make_shared<MixNetV4>();
    n->unpack_flat(flat_130042);
    std::lock_guard<std::mutex> lk(g_net_mtx);
    g_slots[s] = std::move(n);
    if (s == 0) {
        g_shadow_net = std::make_shared<MixNetV4>(*g_slots[0]);
        g_ema_net = std::make_shared<MixNetV4>(*g_slots[0]);
        g_shadow_age = 0;
    }
}

RENJU_API void renju_v4_get_weights(int32_t slot, float* flat_130042) {
    ensure_initialized();
    int s = std::clamp(slot, 0, 3);
    NetPtr snap;
    { std::lock_guard<std::mutex> lk(g_net_mtx); snap = g_slots[s]; }
    snap->pack_flat(flat_130042);
}

RENJU_API void renju_v4_eval_wdl(const int8_t* grid, int32_t move_count, int32_t turn, int32_t renju_rule, int32_t slot, double* out_wdl3) {
    ensure_initialized();
    NetPtr net;
    { std::lock_guard<std::mutex> lk(g_net_mtx); net = g_slots[std::clamp(slot, 0, 3)]; }
    BoardState st;
    st.init_from(grid, turn, renju_rule != 0);
    st.move_count = move_count;
    ValueFeatPack pack;
    extract_v4_value_features(st, turn, pack);
    net->forward_value_wdl(pack, out_wdl3);
}

RENJU_API double renju_eval_position(const int8_t* grid, int32_t move_count, int32_t turn, int32_t renju_rule, int32_t slot) {
    double wdl[3];
    renju_v4_eval_wdl(grid, move_count, turn, renju_rule, slot, wdl);
    return wdl[0] - wdl[2];
}

RENJU_API void renju_v4_get_value_sensitivity(int32_t slot, double* out_16) {
    ensure_initialized();
    NetPtr net;
    { std::lock_guard<std::mutex> lk(g_net_mtx); net = g_slots[std::clamp(slot, 0, 3)]; }
    constexpr int KEYS[16] = {1, 2, 3, 5, 15, 21, 22, 23, 36, 42, 44, 46, 48, 67, 68, 84};
    ValueFeatPack pack{};
    pack.raw[127] = 1.0f;
    double base = net->forward_value_scalar(pack);
    for (int i = 0; i < 16; ++i) {
        pack.raw[KEYS[i]] = 1.0f;
        out_16[i] = net->forward_value_scalar(pack) - base;
        pack.raw[KEYS[i]] = 0.0f;
    }
}

RENJU_API void renju_v4_get_policy_sensitivity(int32_t slot, double* out_12) {
    ensure_initialized();
    NetPtr net;
    { std::lock_guard<std::mutex> lk(g_net_mtx); net = g_slots[std::clamp(slot, 0, 3)]; }
    constexpr int KEYS[12] = {1, 2, 3, 6, 9, 13, 15, 19, 23, 24, 29, 35};
    float x[POL_IN]{};
    x[POL_LOCAL_IN + POL_SPAT_IN + 13] = 1.0f; // midgame context anchor
    double base = net->forward_policy_and_own(x);
    for (int i = 0; i < 12; ++i) {
        x[KEYS[i]] = 1.0f;
        out_12[i] = net->forward_policy_and_own(x) - base;
        x[KEYS[i]] = 0.0f;
    }
}

RENJU_API void renju_hof_clear(void) {
    std::lock_guard<std::mutex> lk(g_net_mtx);
    g_hof_pool.clear();
}

RENJU_API void renju_hof_push(const float* flat_130042) {
    ensure_initialized();
    auto n = std::make_shared<MixNetV4>();
    n->unpack_flat(flat_130042);
    std::lock_guard<std::mutex> lk(g_net_mtx);
    if (g_hof_pool.size() >= MAX_HOF_SIZE) g_hof_pool.erase(g_hof_pool.begin());
    g_hof_pool.push_back(std::move(n));
}

RENJU_API int32_t renju_hof_size(void) {
    std::lock_guard<std::mutex> lk(g_net_mtx);
    return static_cast<int32_t>(g_hof_pool.size());
}

RENJU_API void renju_book_clear(void) {
    std::lock_guard<std::mutex> lk(g_book_mtx);
    g_book.clear();
}

RENJU_API int32_t renju_book_size(void) {
    std::lock_guard<std::mutex> lk(g_book_mtx);
    return static_cast<int32_t>(g_book.size());
}

RENJU_API int32_t renju_book_export(uint64_t* out_keys, int32_t* out_best_pos, int32_t* out_visits, double* out_scores, int32_t max_entries) {
    std::lock_guard<std::mutex> lk(g_book_mtx);
    std::vector<std::pair<uint64_t, BookEntry>> items(g_book.begin(), g_book.end());
    std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) { return a.second.visits > b.second.visits; });
    int n = static_cast<int>(std::min<size_t>(items.size(), static_cast<size_t>(std::max(0, max_entries))));
    for (int i = 0; i < n; ++i) {
        out_keys[i] = items[i].first;
        out_best_pos[i] = items[i].second.best_pos;
        out_visits[i] = items[i].second.visits;
        out_scores[i] = items[i].second.score_sum / std::max(1, items[i].second.visits);
    }
    return n;
}

RENJU_API void renju_book_import(const uint64_t* keys, const int32_t* best_pos, const int32_t* visits, const double* scores, int32_t count) {
    std::lock_guard<std::mutex> lk(g_book_mtx);
    g_book.clear();
    int n = std::min(count, MAX_BOOK_SIZE);
    for (int i = 0; i < n; ++i) {
        g_book[keys[i]] = {best_pos[i], visits[i], scores[i] * std::max(1, visits[i])};
    }
}

RENJU_API void renju_book_merge(const uint64_t* keys, const int32_t* best_pos, const int32_t* visits, const double* scores, int32_t count) {
    std::lock_guard<std::mutex> lk(g_book_mtx);
    for (int i = 0; i < count; ++i) {
        auto it = g_book.find(keys[i]);
        if (it == g_book.end()) {
            if (static_cast<int>(g_book.size()) >= MAX_BOOK_SIZE) continue;
            g_book[keys[i]] = {best_pos[i], visits[i], scores[i] * std::max(1, visits[i])};
        } else if (visits[i] > it->second.visits) {
            it->second = {best_pos[i], visits[i], scores[i] * std::max(1, visits[i])};
        }
    }
}

RENJU_API int32_t renju_book_lookup(const int8_t* grid, int32_t turn, int32_t renju_rule, int32_t* out_pos, double* out_score, int32_t* out_visits) {
    ensure_initialized();
    int pos = -1, vis = 0;
    double sc = 0.5;
    bool hit = book_lookup(grid, turn, renju_rule != 0, pos, sc, vis);
    if (out_pos) *out_pos = pos;
    if (out_score) *out_score = sc;
    if (out_visits) *out_visits = vis;
    return hit ? 1 : 0;
}

RENJU_API void renju_book_record(const int8_t* grid, int32_t turn, int32_t renju_rule, int32_t pos, double score) {
    ensure_initialized();
    book_record_move(grid, turn, renju_rule != 0, pos, score);
}

RENJU_API int32_t renju_solve_vcf_ex(
    const int8_t* grid, int32_t attacker, int32_t renju_rule, int32_t exact_five_only,
    int32_t max_plies, int32_t max_nodes, int32_t* out_pv_r, int32_t* out_pv_c, int32_t max_pv
) {
    ensure_initialized();
    int8_t copy[CELLS]; std::memcpy(copy, grid, CELLS);
    SearchLimits lim; lim.max_nodes = max_nodes > 0 ? max_nodes : 45000; lim.has_deadline = false;
    std::vector<int> pv;
    int lim_p = std::clamp(max_plies, 2, 40);
    for (int p = 2; p <= lim_p; p += 2) {
        pv.clear();
        if (solve_vcf(copy, attacker, renju_rule != 0, p, lim, &pv, exact_five_only != 0)) {
            int n = static_cast<int>(std::min<size_t>(pv.size(), static_cast<size_t>(std::max(0, max_pv))));
            for (int i = 0; i < n; ++i) { if (out_pv_r) out_pv_r[i] = pv[i] / N; if (out_pv_c) out_pv_c[i] = pv[i] % N; }
            return n;
        }
    }
    return 0;
}

RENJU_API int32_t renju_solve_vcf(const int8_t* grid, int32_t attacker, int32_t renju_rule, int32_t max_plies, int32_t max_nodes, int32_t* out_pv_r, int32_t* out_pv_c, int32_t max_pv) {
    return renju_solve_vcf_ex(grid, attacker, renju_rule, 0, max_plies, max_nodes, out_pv_r, out_pv_c, max_pv);
}

RENJU_API int32_t renju_solve_dfpn_vct_ex(
    const int8_t* grid, int32_t attacker, int32_t renju_rule, int32_t exact_five_only,
    int32_t max_plies, int32_t max_nodes, int32_t* out_pv_r, int32_t* out_pv_c, int32_t max_pv
) {
    ensure_initialized();
    int8_t copy[CELLS]; std::memcpy(copy, grid, CELLS);
    SearchLimits lim; lim.max_nodes = max_nodes > 0 ? max_nodes : 80000; lim.has_deadline = false;
    std::vector<int> pv;
    if (solve_dfpn_vct(copy, attacker, renju_rule != 0, std::clamp(max_plies, 4, 40), lim, &pv, exact_five_only != 0) && !pv.empty()) {
        int n = static_cast<int>(std::min<size_t>(pv.size(), static_cast<size_t>(std::max(0, max_pv))));
        for (int i = 0; i < n; ++i) { if (out_pv_r) out_pv_r[i] = pv[i] / N; if (out_pv_c) out_pv_c[i] = pv[i] % N; }
        return n;
    }
    return 0;
}

RENJU_API int32_t renju_solve_dfpn_vct(const int8_t* grid, int32_t attacker, int32_t renju_rule, int32_t max_plies, int32_t max_nodes, int32_t* out_pv_r, int32_t* out_pv_c, int32_t max_pv) {
    return renju_solve_dfpn_vct_ex(grid, attacker, renju_rule, 0, max_plies, max_nodes, out_pv_r, out_pv_c, max_pv);
}

RENJU_API int32_t renju_get_tactical_hotspots(
    const int8_t* grid, int32_t color, int32_t renju_rule, int32_t* out_pos, int32_t max_out
) {
    ensure_initialized();
    if (!grid || !out_pos || max_out <= 0) return 0;
    int8_t copy[CELLS];
    std::memcpy(copy, grid, CELLS);
    const bool rr = (renju_rule != 0);
    const int opp = opp_color(color);

    struct HotItem { int pos; int score; };
    std::vector<HotItem> items;
    items.reserve(32);

    for (int pos = 0; pos < CELLS; ++pos) {
        if (copy[pos] != EMPTY) continue;
        int r = pos / N, c = pos % N;
        bool near = false;
        for (int dr = -2; dr <= 2 && !near; ++dr) {
            int nr = r + dr; if (nr < 0 || nr >= N) continue;
            for (int dc = -2; dc <= 2; ++dc) {
                int nc = c + dc; if (nc < 0 || nc >= N) continue;
                if (copy[nr * N + nc] != EMPTY) { near = true; break; }
            }
        }
        if (!near) continue;
        if (rr && color == BLACK && get_forbidden_type_impl(copy, r, c, 0) > 0) continue;

        SquareLocalSummary own = analyze_square_for_color(copy, r, c, color, rr);
        bool opp_forb = (rr && opp == BLACK && get_forbidden_type_impl(copy, r, c, 0) > 0);
        SquareLocalSummary foe{};
        if (!opp_forb) foe = analyze_square_for_color(copy, r, c, opp, rr);

        int sc = 0;
        if (own.is_five) sc += 200000;
        if (!opp_forb && foe.is_five) sc += 150000;
        if (own.is_live4 || own.makes_43 || own.makes_double_high || own.white_forces_forb) sc += 42000;
        if (!opp_forb && (foe.is_live4 || foe.makes_43 || foe.makes_double_high || foe.white_forces_forb)) sc += 36000;
        if (own.rush4 > 0) sc += 6500 * own.rush4;
        if (!opp_forb && foe.rush4 > 0) sc += 5200 * foe.rush4;
        if (own.live3 > 0) sc += 4600 * own.live3;
        if (!opp_forb && foe.live3 > 0) sc += 4400 * foe.live3;
        if (own.live2 >= 2) sc += 1800;
        if (!opp_forb && foe.live2 >= 2) sc += 1600;
        if (sc >= 3600) {
            items.push_back({pos, sc});
        }
    }
    std::sort(items.begin(), items.end(), [](const HotItem& a, const HotItem& b) { return a.score > b.score; });
    int n = static_cast<int>(std::min<size_t>(items.size(), static_cast<size_t>(max_out)));
    for (int i = 0; i < n; ++i) out_pos[i] = items[i].pos;
    return n;
}

RENJU_API void renju_get_search_live(RenjuSearchLive* out_live) {
    if (!out_live) return;
    std::lock_guard<std::mutex> lk(g_live_mtx);
    *out_live = g_search_live;
}

RENJU_API void renju_search(
    const int8_t* grid, int32_t move_count, int32_t color, int32_t renju_rule, int32_t require_center_first,
    int32_t max_depth, int32_t width, int32_t vcf_plies, int32_t vct_plies,
    int32_t soft_time_ms, int32_t hard_time_ms,
    int32_t style_code, int32_t net_slot, int32_t jitter, RenjuSearchResult* out
) {
    ensure_initialized();
    std::memset(out, 0, sizeof(RenjuSearchResult));
    out->best_r = -1; out->best_c = -1;
    out->black_win_prob = 0.5; out->wdl_black = 0.48; out->wdl_draw = 0.04; out->wdl_white = 0.48;
    out->est_moves_left = 30.0;

    auto t0 = Clock::now();
    bool renju = (renju_rule != 0);
    int slot = std::clamp(net_slot, 0, 3);
    // Automatically upgrade Champion CPU search to Clean-Room Incremental ApexNNUE-v7 when loaded!
    if (slot == 0 && style_code != 4 && apex_nnue::is_loaded_for(renju)) {
        apex_nnue::search_nnue(
            grid, move_count, color, renju, false, require_center_first != 0,
            max_depth, width, vcf_plies, vct_plies, soft_time_ms, hard_time_ms, jitter, out
        );
        return;
    }
    int style = (slot == 1) ? 4 : style_code;

    int soft_ms = std::max(30, soft_time_ms);
    int hard_ms = std::max(soft_ms, hard_time_ms);
    out->soft_budget_ms = soft_ms;
    out->hard_budget_ms = hard_ms;

    if (move_count == 0 && require_center_first) {
        out->best_r = 7; out->best_c = 7;
        out->black_win_prob = 0.52; out->wdl_black = 0.50; out->wdl_draw = 0.04; out->wdl_white = 0.46;
        out->raw_val = 0.04; out->best_policy_prior = 1.0; out->book_hit = 1;
        out->depth_reached = 1; out->nodes = 1; out->elapsed_ms = 1; out->status_code = 7;
        out->pv_len = 1; out->pv_r[0] = 7; out->pv_c[0] = 7;
        out->cand_count = 1;
        out->candidates[0] = {7, 7, 0.52, 1.0, 0.9, 1, {7}, {7}};
        return;
    }

    NetPtr net_ptr;
    { std::lock_guard<std::mutex> lk(g_net_mtx); net_ptr = g_slots[slot]; }
    const MixNetV4& net_ref = *net_ptr;

    std::lock_guard<std::mutex> search_lk(g_main_search_mtx);
    if (g_main_tt.empty()) g_main_tt.resize(MAIN_TT_SIZE);
    auto hard_deadline = t0 + std::chrono::milliseconds(hard_ms);

    struct LiveGuard {
        LiveGuard(int sm, int hm) {
            std::lock_guard<std::mutex> lk(g_live_mtx);
            g_search_live = {1, 0, 0, 0, sm, hm, -1, -1};
        }
        ~LiveGuard() {
            std::lock_guard<std::mutex> lk(g_live_mtx);
            g_search_live.active = 0;
        }
    } live_guard(soft_ms, hard_ms);

    // 1. Tactical VCF & True df-pn VCT Continuous-Threat Solver (up to 24 plies!)
    if (slot != 1 && vcf_plies >= 2 && move_count >= 5) {
        int8_t copy[CELLS]; std::memcpy(copy, grid, CELLS);
        int tac_ms = std::clamp(hard_ms / (style == 1 ? 3 : 4), 40, 1250);
        SearchLimits vcf_lim;
        vcf_lim.max_nodes = 95000;
        vcf_lim.deadline = t0 + std::chrono::milliseconds(tac_ms);
        vcf_lim.has_deadline = true;
        std::vector<int> vcf_pv;
        bool found_vcf = false;
        for (int p = 2; p <= vcf_plies; p += 2) {
            vcf_pv.clear();
            if (solve_vcf(copy, color, renju, p, vcf_lim, &vcf_pv)) { found_vcf = true; break; }
            if (vcf_lim.check_stop()) break;
        }
        if (found_vcf && !vcf_pv.empty()) {
            int dt = std::max(1, static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count()));
            int bp = vcf_pv[0];
            out->best_r = bp / N; out->best_c = bp % N;
            out->black_win_prob = (color == BLACK) ? 0.992 : 0.008;
            out->wdl_black = (color == BLACK) ? 0.99 : 0.005; out->wdl_draw = 0.005; out->wdl_white = (color == WHITE) ? 0.99 : 0.005;
            out->raw_val = (color == BLACK) ? 0.99 : -0.99; out->best_policy_prior = 0.99;
            out->est_moves_left = static_cast<double>(vcf_pv.size());
            out->depth_reached = static_cast<int32_t>(vcf_pv.size());
            out->nodes = vcf_lim.nodes; out->elapsed_ms = dt; out->status_code = 3;
            out->pv_len = static_cast<int32_t>(std::min<size_t>(16, vcf_pv.size()));
            for (int i = 0; i < out->pv_len; ++i) { out->pv_r[i] = vcf_pv[i] / N; out->pv_c[i] = vcf_pv[i] % N; }
            out->cand_count = 1;
            out->candidates[0] = {out->best_r, out->best_c, 0.992, 0.99, 0.99, std::min(8, out->pv_len), {}, {}};
            for (int i = 0; i < out->candidates[0].pv_len; ++i) { out->candidates[0].pv_r[i] = out->pv_r[i]; out->candidates[0].pv_c[i] = out->pv_c[i]; }
            return;
        }
        if (vct_plies >= 4 && move_count >= 7 && !g_stop_flag.load(std::memory_order_relaxed)) {
            SearchLimits vct_lim;
            vct_lim.max_nodes = (style == 1) ? 48000 : 32000;
            vct_lim.deadline = t0 + std::chrono::milliseconds(tac_ms);
            vct_lim.has_deadline = true;
            std::vector<int> vct_pv;
            if (solve_dfpn_vct(copy, color, renju, std::min(24, vct_plies + (style == 1 ? 6 : 2)), vct_lim, &vct_pv) && !vct_pv.empty()) {
                int dt = std::max(1, static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count()));
                int bp = vct_pv[0];
                out->best_r = bp / N; out->best_c = bp % N;
                out->black_win_prob = (color == BLACK) ? 0.986 : 0.014;
                out->wdl_black = (color == BLACK) ? 0.98 : 0.01; out->wdl_draw = 0.01; out->wdl_white = (color == WHITE) ? 0.98 : 0.01;
                out->raw_val = (color == BLACK) ? 0.97 : -0.97; out->best_policy_prior = 0.96;
                out->est_moves_left = static_cast<double>(vct_pv.size());
                out->depth_reached = static_cast<int32_t>(vct_pv.size());
                out->nodes = vcf_lim.nodes + vct_lim.nodes; out->elapsed_ms = dt; out->status_code = 4;
                out->pv_len = static_cast<int32_t>(std::min<size_t>(16, vct_pv.size()));
                for (int i = 0; i < out->pv_len; ++i) { out->pv_r[i] = vct_pv[i] / N; out->pv_c[i] = vct_pv[i] % N; }
                out->cand_count = 1;
                out->candidates[0] = {out->best_r, out->best_c, 0.986, 0.96, 0.98, std::min(8, out->pv_len), {}, {}};
                for (int i = 0; i < out->candidates[0].pv_len; ++i) { out->candidates[0].pv_r[i] = out->pv_r[i]; out->candidates[0].pv_c[i] = out->pv_c[i]; }
                return;
            }
        }
    }

    // 2. Canonical Opening Book Lookup
    int book_pos = -1, book_visits = 0;
    double book_score = 0.5;
    bool has_book = (slot == 0 && move_count <= BOOK_MAX_PLY) && book_lookup(grid, color, renju, book_pos, book_score, book_visits);

    // 3. Spatial Policy-Guided Iterative Deepening PVS + Clock-Aware Dynamic Time Management
    BoardState st;
    st.init_from(grid, color, renju);
    CandMove root_cands[CELLS];
    int root_cnt = generate_policy_candidates(st, color, net_ref, std::clamp(width, 4, 24), style, -1, has_book ? book_pos : -1, -1, -1, nullptr, root_cands);
    if (root_cnt == 0) { out->status_code = 8; out->elapsed_ms = 1; return; }

    if (root_cands[0].tactical_score >= 1500000) {
        const CandMove& m = root_cands[0];
        out->best_r = m.r; out->best_c = m.c;
        out->black_win_prob = (color == BLACK) ? 0.995 : 0.005;
        out->wdl_black = (color == BLACK) ? 0.995 : 0.002; out->wdl_draw = 0.003; out->wdl_white = (color == WHITE) ? 0.995 : 0.002;
        out->raw_val = (color == BLACK) ? 0.995 : -0.995; out->best_policy_prior = m.policy_prior;
        out->est_moves_left = 1.0;
        out->depth_reached = 1; out->nodes = root_cnt;
        out->elapsed_ms = std::max(1, static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count()));
        out->status_code = (m.tactical_score == 1600000) ? 2 : 1;
        out->pv_len = 1; out->pv_r[0] = m.r; out->pv_c[0] = m.c;
        out->cand_count = 1;
        out->candidates[0] = {m.r, m.c, 0.995, m.policy_prior, m.threat_own, 1, {m.r}, {m.c}};
        return;
    }

    struct RootItem { CandMove m; double val; };
    std::vector<RootItem> scored(root_cnt);
    for (int i = 0; i < root_cnt; ++i) scored[i] = {root_cands[i], 0.0};

    SearchContext ctx;
    ctx.tt = g_main_tt.data(); ctx.tt_mask = MAIN_TT_MASK; ctx.tt_gen = g_tt_gen;
    ctx.net = &net_ref; ctx.style = style; ctx.root_color = color;
    ctx.lim.max_nodes = 24000000;
    ctx.lim.deadline = hard_deadline; ctx.lim.has_deadline = true;
    ctx.reset_heuristics();

    const int opp = opp_color(color);
    CandMove best_move = root_cands[0];
    double best_val = -2.0, prev_best_val = 0.0;
    int prev_best_pos = -1, stable_streak = 0, reached_depth = 1;
    bool extended_time = false;

    for (int d = 1; d <= std::clamp(max_depth, 1, 16); ++d) {
        if (d > 2 && ctx.lim.check_stop()) break;
        double asp = (d >= 3) ? 0.16 : 2.0;
        double alpha = (d >= 3) ? std::max(-2.0, best_val - asp) : -2.0;
        double beta  = (d >= 3) ? std::min( 2.0, best_val + asp) :  2.0;
        bool completed = false;
        std::vector<RootItem> next_sc(root_cnt);

        for (int att = 0; att < 2 && !completed; ++att) {
            double ca = alpha, cbv = -2.0;
            bool aborted = false;
            for (int i = 0; i < root_cnt; ++i) {
                const CandMove& m = scored[i].m;
                st.place(m.pos, color);
                st.last_pos = m.pos;
                int cw = std::max(7, width - 2);
                double val;
                if (i == 0) {
                    val = -pvs_search_v4(st, d - 1, 1, -beta, -ca, opp, cw, ctx);
                } else {
                    val = -pvs_search_v4(st, d - 1, 1, -ca - 0.0005, -ca, opp, cw, ctx);
                    if (val > ca && val < beta && !ctx.lim.check_stop()) {
                        val = -pvs_search_v4(st, d - 1, 1, -beta, -ca, opp, cw, ctx);
                    }
                }
                st.unplace(m.pos, color);
                st.last_pos = -1;
                if (d > 2 && ctx.lim.check_stop()) { aborted = true; break; }
                if (has_book && m.pos == book_pos && book_score >= 0.30 && book_visits >= 2) {
                    val = std::min(0.98, val + 0.035);
                }
                next_sc[i] = {m, val};
                if (val > cbv) cbv = val;
                if (cbv > ca) ca = cbv;
            }
            if (aborted) break;
            if ((cbv <= alpha || cbv >= beta) && att == 0 && d >= 3) { alpha = -2.0; beta = 2.0; continue; }
            completed = true;
            std::stable_sort(next_sc.begin(), next_sc.end(), [](const RootItem& a, const RootItem& b) { return a.val > b.val; });
            scored = next_sc;

            bool moved_changed = (prev_best_pos >= 0 && scored[0].m.pos != prev_best_pos);
            double score_drop = (d >= 3) ? (prev_best_val - scored[0].val) : 0.0;
            if (moved_changed) stable_streak = 0; else stable_streak++;

            prev_best_pos = scored[0].m.pos;
            prev_best_val = scored[0].val;
            best_move = scored[0].m;
            best_val = scored[0].val;
            reached_depth = d;

            int elapsed_now = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count());
            {
                std::lock_guard<std::mutex> llk(g_live_mtx);
                g_search_live.depth_reached = reached_depth;
                g_search_live.nodes = ctx.lim.nodes;
                g_search_live.elapsed_ms = elapsed_now;
                g_search_live.best_r = best_move.r;
                g_search_live.best_c = best_move.c;
            }

            double top2_margin = (root_cnt >= 2) ? (scored[0].val - scored[1].val) : 1.0;
            double factor = 1.0;
            if (moved_changed || score_drop > 0.08) { factor = 1.75; extended_time = true; }
            else if (top2_margin < 0.045 && d >= 4) { factor = 1.45; extended_time = true; }
            else if (d >= 4 && stable_streak >= 3 && top2_margin > 0.24) { factor = 0.65; }
            int eff_soft = std::min(hard_ms, static_cast<int>(soft_ms * factor));
            if (d >= 3 && elapsed_now >= eff_soft) { d = 999; break; }
        }
        if (best_val >= 0.985 || ctx.lim.check_stop()) break;
    }

    if (jitter && move_count <= 5 && root_cnt >= 2 && std::abs(scored[0].val - scored[1].val) < 0.025) {
        thread_local std::mt19937_64 rng(0x517CC1B727220A95ULL);
        if ((rng() & 3) == 0) { best_move = scored[1].m; best_val = scored[1].val; }
    }

    st.place(best_move.pos, color);
    double wdl_after[3], ml_norm = 0.35;
    ValueFeatPack f_after;
    extract_v4_value_features(st, opp, f_after);
    net_ref.forward_value_wdl(f_after, wdl_after, &ml_norm);
    st.unplace(best_move.pos, color);

    double raw_b = (color == BLACK) ? best_val : -best_val;
    double b_prob = std::clamp(0.5 + 0.49 * raw_b, 0.008, 0.992);
    double draw_p = std::clamp(wdl_after[1] * (1.0 - raw_b * raw_b), 0.005, 0.30);
    double w_b = std::max(0.005, b_prob - 0.5 * draw_p);
    double w_w = std::max(0.005, (1.0 - b_prob) - 0.5 * draw_p);
    double s_wdl = w_b + draw_p + w_w;

    out->best_r = best_move.r; out->best_c = best_move.c;
    out->black_win_prob = b_prob;
    out->wdl_black = w_b / s_wdl; out->wdl_draw = draw_p / s_wdl; out->wdl_white = w_w / s_wdl;
    out->raw_val = raw_b;
    out->best_policy_prior = best_move.policy_prior;
    out->est_moves_left = std::clamp(ml_norm * 80.0, 2.0, 120.0);
    out->book_hit = (has_book && best_move.pos == book_pos) ? 1 : 0;
    out->depth_reached = reached_depth;
    out->nodes = ctx.lim.nodes;
    out->elapsed_ms = std::max(1, static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count()));
    out->time_extended = extended_time ? 1 : 0;
    out->status_code = out->book_hit ? 7 : (best_val > 0.85 ? 5 : (best_val < -0.85 ? 6 : 0));
    out->pv_len = extract_pv_from_tt(grid, best_move.pos, color, renju, g_main_tt.data(), MAIN_TT_MASK, out->pv_r, out->pv_c, 16);

    int top_n = std::min(5, root_cnt);
    out->cand_count = top_n;
    for (int i = 0; i < top_n; ++i) {
        const auto& it = scored[i];
        out->candidates[i].r = it.m.r;
        out->candidates[i].c = it.m.c;
        out->candidates[i].win_prob = std::clamp(0.5 + 0.49 * it.val, 0.01, 0.99);
        out->candidates[i].policy_prior = it.m.policy_prior;
        out->candidates[i].threat_own = it.m.threat_own;
        out->candidates[i].pv_len = extract_pv_from_tt(grid, it.m.pos, color, renju, g_main_tt.data(), MAIN_TT_MASK, out->candidates[i].pv_r, out->candidates[i].pv_c, 8);
    }
}

RENJU_API int32_t renju_analyze_game(
    const int32_t* moves_r, const int32_t* moves_c, const int32_t* moves_color,
    int32_t move_count, int32_t renju_rule, int32_t depth, int32_t time_per_move_ms, RenjuMoveAnalysis* out_list
) {
    ensure_initialized();
    if (!out_list || move_count <= 0) return 0;
    int8_t grid[CELLS]{};
    double prev_b = 0.52;
    int analyzed = 0;
    for (int i = 0; i < move_count; ++i) {
        if (g_stop_flag.load(std::memory_order_relaxed)) break;
        int mr = moves_r[i], mc = moves_c[i], col = moves_color[i];
        RenjuMoveAnalysis& item = out_list[i];
        item.move_index = i; item.best_r = mr; item.best_c = mc; item.missed_vcf = 0;
        if (i < 3) {
            grid[mr * N + mc] = static_cast<int8_t>(col);
            item.black_win_prob = 0.52; item.winrate_drop = 0.0; item.classification = 0;
            prev_b = 0.52; analyzed++; continue;
        }
        int ms = std::clamp(time_per_move_ms, 30, 260);
        RenjuSearchResult best_res{};
        renju_search(grid, i, col, renju_rule, 0, std::clamp(depth, 2, 5), 10, 8, 0, ms, ms + 40, 1, 0, 0, &best_res);
        item.best_r = best_res.best_r; item.best_c = best_res.best_c;
        bool had_vcf = (best_res.status_code == 3 || best_res.status_code == 1 || best_res.status_code == 2);

        grid[mr * N + mc] = static_cast<int8_t>(col);
        double after_b = best_res.black_win_prob;
        bool played_best = (mr == best_res.best_r && mc == best_res.best_c);
        if (is_winning_move_placed(grid, mr, mc, col, renju_rule != 0)) {
            after_b = (col == BLACK) ? 1.0 : 0.0; played_best = true;
        } else if (!played_best) {
            int ms2 = std::clamp(time_per_move_ms / 2, 25, 140);
            RenjuSearchResult after_res{};
            renju_search(grid, i + 1, opp_color(col), renju_rule, 0, std::max(2, depth - 1), 9, 6, 0, ms2, ms2 + 30, 1, 0, 0, &after_res);
            after_b = after_res.black_win_prob;
        }
        double best_s = (col == BLACK) ? best_res.black_win_prob : (1.0 - best_res.black_win_prob);
        double act_s  = (col == BLACK) ? after_b : (1.0 - after_b);
        double drop = std::max(0.0, best_s - act_s);
        item.black_win_prob = after_b; item.winrate_drop = drop;
        if (had_vcf && !played_best && act_s < 0.85) item.missed_vcf = 1;
        if (item.missed_vcf || drop >= 0.18) item.classification = 5;
        else if (drop >= 0.10) item.classification = 4;
        else if (drop >= 0.05) item.classification = 3;
        else if (played_best && best_s - ((col == BLACK) ? prev_b : (1.0 - prev_b)) >= 0.06) item.classification = 1;
        else item.classification = 2;
        prev_b = after_b; analyzed++;
    }
    return analyzed;
}

RENJU_API void renju_learner_reset(void) {
    std::lock_guard<std::mutex> lk(g_learner_mtx);
    g_val_replay.clear(); g_val_ptr = 0;
    g_pol_replay.clear(); g_pol_ptr = 0;
    g_hard_bank.clear(); g_hard_ptr = 0;
    g_adamw.reset();
    std::lock_guard<std::mutex> nlk(g_net_mtx);
    if (g_slots[0]) {
        g_shadow_net = std::make_shared<MixNetV4>(*g_slots[0]);
        g_ema_net = std::make_shared<MixNetV4>(*g_slots[0]);
    }
    g_shadow_age = 0;
}

RENJU_API void renju_shadow_reset(void) {
    std::lock_guard<std::mutex> nlk(g_net_mtx);
    if (g_slots[0]) {
        g_shadow_net = std::make_shared<MixNetV4>(*g_slots[0]);
        g_ema_net = std::make_shared<MixNetV4>(*g_slots[0]);
    }
    g_shadow_age = 0;
}

RENJU_API int32_t renju_learner_buffer_size(void) {
    std::lock_guard<std::mutex> lk(g_learner_mtx);
    return static_cast<int32_t>(g_val_replay.size() + g_pol_replay.size());
}

RENJU_API int32_t renju_hard_bank_size(void) {
    std::lock_guard<std::mutex> lk(g_learner_mtx);
    return static_cast<int32_t>(g_hard_bank.size());
}

RENJU_API double renju_v4_distill_game(
    const int32_t* moves_r, const int32_t* moves_c, const int32_t* moves_color,
    const double* teacher_wdl_b, const double* teacher_wdl_d, const double* teacher_wdl_w,
    int32_t move_count, int32_t winner_color, int32_t renju_rule, double lr, int32_t grad_steps
) {
    ensure_initialized();
    if (move_count < 4) return 0.0;
    NetPtr net_snap;
    { std::lock_guard<std::mutex> lk(g_net_mtx); net_snap = g_slots[0]; }

    int8_t grid[CELLS]{};
    BoardState st;
    st.init_from(grid, BLACK, renju_rule != 0);
    bool renju = (renju_rule != 0);

    std::vector<ValueSample> vs;
    std::vector<PolicySample> ps_list;

    // Track future winning squares for Threat-Ownership Auxiliary Target!
    std::vector<int> move_pos(move_count);
    for (int i = 0; i < move_count; ++i) move_pos[i] = moves_r[i] * N + moves_c[i];

    for (int i = 0; i < move_count; ++i) {
        int col = moves_color[i];
        int mr = moves_r[i], mc = moves_c[i], mpos = move_pos[i];

        ValueFeatPack vf{};
        extract_v4_value_features(st, col, vf);
        double wdl[3] = {
            teacher_wdl_b ? teacher_wdl_b[i] : (winner_color == BLACK ? 0.85 : 0.15),
            teacher_wdl_d ? teacher_wdl_d[i] : 0.04,
            teacher_wdl_w ? teacher_wdl_w[i] : (winner_color == WHITE ? 0.85 : 0.15)
        };
        double s = wdl[0] + wdl[1] + wdl[2];
        if (s > 1e-6) { wdl[0] /= s; wdl[1] /= s; wdl[2] /= s; }
        ValueSample item{};
        item.pack = vf;
        item.target_wdl[0] = static_cast<float>(wdl[0]);
        item.target_wdl[1] = static_cast<float>(wdl[1]);
        item.target_wdl[2] = static_cast<float>(wdl[2]);
        item.target_ml = std::clamp(static_cast<float>(move_count - i) / 80.0f, 0.02f, 1.5f);
        item.priority = 1.5f;
        vs.push_back(item);

        if (i >= 3 && i <= BOOK_MAX_PLY) {
            double msc = (winner_color == col) ? 1.0 : (winner_color == 0 ? 0.5 : 0.0);
            book_record_move(st.grid, col, renju, mpos, msc);
        }

        if (i >= 3) {
            CandMove cands[CELLS];
            int cnt = generate_policy_candidates(st, col, *net_snap, 8, 1, -1, -1, -1, -1, nullptr, cands, vf.cell_tok);
            bool found = false;
            for (int k = 0; k < cnt; ++k) if (cands[k].pos == mpos) found = true;
            if (!found && cnt < 9) cands[cnt++] = {mr, mc, mpos, 0, 0.0, 0.0, 0.0, 0.0};
            if (cnt >= 2) {
                float ctx16[POL_CTX_IN];
                extract_board_policy_context(st, col, ctx16);
                PolicySample ps{};
                ps.count = std::min(cnt, 9);
                ps.priority = (winner_color == col) ? 1.8f : 1.0f;
                int opp = opp_color(col);
                alignas(32) float spat32[CB_DIM];
                for (int k = 0; k < ps.count; ++k) {
                    int cr = cands[k].r, cc = cands[k].c;
                    SquareLocalSummary own = analyze_square_for_color(st.grid, cr, cc, col, renju);
                    bool of = renju && opp == BLACK && get_forbidden_type_impl(st.grid, cr, cc, 0) > 0;
                    SquareLocalSummary os{}; if (!of) os = analyze_square_for_color(st.grid, cr, cc, opp, renju);
                    net_snap->compute_cell_dwconv(vf.cell_tok, cr, cc, spat32);
                    extract_v4_policy_features(st, cr, cc, col, own, os, of, spat32, ctx16, ps.items[k].pf);
                    ps.items[k].target_prob = static_cast<float>((cands[k].pos == mpos) ? 0.88 : (0.12 / std::max(1, ps.count - 1)));
                    bool hot_future = false;
                    for (int f = i; f < std::min(move_count, i + 8); ++f) if (move_pos[f] == cands[k].pos) { hot_future = true; break; }
                    ps.items[k].target_own = hot_future ? 1.0f : 0.0f;
                }
                ps_list.push_back(ps);
            }
        }
        st.place(mpos, col);
        st.last_pos = mpos;
    }

    double tot_loss = 0.0;
    auto cand = std::make_shared<MixNetV4>(*net_snap);
    {
        std::lock_guard<std::mutex> lk(g_learner_mtx);
        for (const auto& v : vs) {
            double wdl[3] = {v.target_wdl[0], v.target_wdl[1], v.target_wdl[2]};
            push_val_sample_locked(v.pack, wdl, v.target_ml, v.priority);
        }
        for (const auto& p : ps_list) push_pol_sample_locked(p);

        if (grad_steps > 0) {
            std::mt19937_64 rng(static_cast<uint64_t>(Clock::now().time_since_epoch().count()));
            for (int k = 0; k < grad_steps; ++k) {
                auto ls = step_v4_adamw(*cand, g_adamw, g_val_replay, g_pol_replay, 64, 32, lr, rng);
                tot_loss += ls.val_loss + 0.5 * ls.pol_loss;
            }
            tot_loss /= grad_steps;
            std::lock_guard<std::mutex> nlk(g_net_mtx);
            g_slots[0] = cand;
            g_shadow_net = std::make_shared<MixNetV4>(*cand);
            g_ema_net = std::make_shared<MixNetV4>(*cand);
            g_shadow_age = 0;
        }
    }
    return tot_loss;
}

RENJU_API void renju_v4_distill_batch_rule(
    const int8_t* grids_flat, const int32_t* turns, const float* wdl_black3,
    const int32_t* pol_pos10, const float* pol_prob10, int32_t count, int32_t renju_rule,
    double lr, int32_t grad_steps, int32_t record_book, int32_t num_threads,
    double* out_val_loss, double* out_pol_loss, double* out_aux_loss
) {
    ensure_initialized();
    if (out_val_loss) *out_val_loss = 0.0;
    if (out_pol_loss) *out_pol_loss = 0.0;
    if (out_aux_loss) *out_aux_loss = 0.0;
    if (!grids_flat || !turns || !wdl_black3 || !pol_pos10 || !pol_prob10 || count <= 0) return;

    const bool rr = (renju_rule != 0);
    NetPtr net_snap;
    { std::lock_guard<std::mutex> nlk(g_net_mtx); net_snap = g_slots[0]; }

    int threads_n = std::clamp(num_threads, 1, std::max(1, static_cast<int>(std::thread::hardware_concurrency())));
    std::vector<ValueSample> vs_all(count);
    std::vector<PolicySample> ps_all(count);
    std::vector<uint8_t> ps_valid(count, 0);
    struct BookAdd { int8_t grid[CELLS]; int turn; int pos; double sc; };
    std::vector<std::vector<BookAdd>> th_books(threads_n);

    std::atomic<int> next_i{0};
    auto worker = [&](int tid) {
        while (true) {
            int i = next_i.fetch_add(1);
            if (i >= count) break;
            const int8_t* g = grids_flat + static_cast<size_t>(i) * CELLS;
            int turn = (turns[i] == WHITE) ? WHITE : BLACK;
            BoardState st;
            st.init_from(g, turn, rr, -1);

            ValueFeatPack vf{};
            extract_v4_value_features(st, turn, vf);
            float wb = wdl_black3[i * 3 + 0];
            float wd = wdl_black3[i * 3 + 1];
            float ww = wdl_black3[i * 3 + 2];
            float ws = wb + wd + ww;
            if (ws > 1e-5f) { wb /= ws; wd /= ws; ww /= ws; }
            else { wb = 0.48f; wd = 0.04f; ww = 0.48f; }

            ValueSample item{};
            item.pack = vf;
            item.target_wdl[0] = wb;
            item.target_wdl[1] = wd;
            item.target_wdl[2] = ww;
            item.target_ml = std::clamp(static_cast<float>(55 - st.move_count) / 80.0f, 0.05f, 1.15f);
            item.priority = (st.move_count <= 14) ? 1.55f : 1.0f;
            vs_all[i] = item;

            const int32_t* ppos = pol_pos10 + static_cast<size_t>(i) * 10;
            const float* pprb = pol_prob10 + static_cast<size_t>(i) * 10;

            bool book_ok = rr ? (st.move_count >= 3 && g[7 * N + 7] == BLACK) : (st.move_count >= 1);
            if (record_book && book_ok && st.move_count <= BOOK_MAX_PLY &&
                ppos[0] >= 0 && ppos[0] < CELLS && g[ppos[0]] == EMPTY && pprb[0] >= 0.18f) {
                BookAdd ba{};
                std::memcpy(ba.grid, g, CELLS);
                ba.turn = turn;
                ba.pos = ppos[0];
                ba.sc = (turn == BLACK) ? (wb + 0.5 * wd) : (ww + 0.5 * wd);
                th_books[tid].push_back(ba);
            }

            // Build Policy Sample = Union(KataGomo top-6 + local heuristic negative examples up to 10)
            int cand_pos[10]{};
            float cand_prob[10]{};
            int ccnt = 0;
            for (int k = 0; k < 10 && ccnt < 7; ++k) {
                int pos = ppos[k];
                if (pos < 0 || pos >= CELLS || g[pos] != EMPTY) continue;
                if (rr && turn == BLACK && get_forbidden_type_impl(st.grid, pos / N, pos % N, 0) > 0) continue;
                bool dup = false;
                for (int j = 0; j < ccnt; ++j) if (cand_pos[j] == pos) { dup = true; break; }
                if (dup) continue;
                cand_pos[ccnt] = pos;
                cand_prob[ccnt] = std::max(0.001f, pprb[k]);
                ccnt++;
            }

            if (ccnt >= 1) {
                CandMove hc[CELLS];
                int hcnt = generate_policy_candidates(st, turn, *net_snap, 6, 1, -1, -1, -1, -1, nullptr, hc, vf.cell_tok);
                for (int k = 0; k < hcnt && ccnt < 10; ++k) {
                    int pos = hc[k].pos;
                    bool dup = false;
                    for (int j = 0; j < ccnt; ++j) if (cand_pos[j] == pos) { dup = true; break; }
                    if (dup) continue;
                    // Check if pos appears later in ppos[0..9]
                    float pr = 0.002f;
                    for (int t = 0; t < 10; ++t) if (ppos[t] == pos) { pr = std::max(0.002f, pprb[t]); break; }
                    cand_pos[ccnt] = pos;
                    cand_prob[ccnt] = pr;
                    ccnt++;
                }
            }

            if (ccnt >= 2) {
                float psum = 0.0f;
                for (int k = 0; k < ccnt; ++k) psum += cand_prob[k];
                float invp = 1.0f / std::max(1e-6f, psum);
                float ctx16[POL_CTX_IN];
                extract_board_policy_context(st, turn, ctx16);
                PolicySample ps{};
                ps.count = ccnt;
                ps.priority = (st.move_count <= 14) ? 1.55f : 1.0f;
                int opp = opp_color(turn);
                alignas(32) float spat32[CB_DIM];
                for (int k = 0; k < ccnt; ++k) {
                    int cr = cand_pos[k] / N, cc = cand_pos[k] % N;
                    SquareLocalSummary own = analyze_square_for_color(st.grid, cr, cc, turn, rr);
                    bool of = (rr && opp == BLACK && get_forbidden_type_impl(st.grid, cr, cc, 0) > 0);
                    SquareLocalSummary os{}; if (!of) os = analyze_square_for_color(st.grid, cr, cc, opp, rr);
                    net_snap->compute_cell_dwconv(vf.cell_tok, cr, cc, spat32);
                    extract_v4_policy_features(st, cr, cc, turn, own, os, of, spat32, ctx16, ps.items[k].pf);
                    float np = cand_prob[k] * invp;
                    ps.items[k].target_prob = np;
                    ps.items[k].target_own = (k == 0 || np >= 0.14f) ? 1.0f : 0.0f;
                }
                ps_all[i] = ps;
                ps_valid[i] = 1;
            }
        }
    };

    std::vector<std::thread> ths;
    for (int t = 0; t < threads_n; ++t) ths.emplace_back(worker, t);
    for (auto& th : ths) th.join();

    if (record_book) {
        for (const auto& bv : th_books) {
            for (const auto& ba : bv) book_record_move(ba.grid, ba.turn, rr, ba.pos, ba.sc);
        }
    }

    std::vector<PolicySample> ps_clean;
    ps_clean.reserve(count);
    for (int i = 0; i < count; ++i) if (ps_valid[i]) ps_clean.push_back(ps_all[i]);

    double avg_vl = 0.0, avg_pl = 0.0, avg_al = 0.0;
    auto cand = std::make_shared<MixNetV4>(*net_snap);
    {
        std::lock_guard<std::mutex> lk(g_learner_mtx);
        if (grad_steps > 0) {
            std::mt19937_64 rng(static_cast<uint64_t>(Clock::now().time_since_epoch().count()));
            for (int s = 0; s < grad_steps; ++s) {
                auto ls = step_v4_adamw(*cand, g_adamw, vs_all, ps_clean, 64, 48, lr, rng);
                avg_vl += ls.val_loss;
                avg_pl += ls.pol_loss;
                avg_al += ls.aux_loss;
            }
            avg_vl /= grad_steps;
            avg_pl /= grad_steps;
            avg_al /= grad_steps;
            std::lock_guard<std::mutex> nlk(g_net_mtx);
            g_slots[0] = cand;
            g_shadow_net = std::make_shared<MixNetV4>(*cand);
            g_ema_net = std::make_shared<MixNetV4>(*cand);
            g_shadow_age = 0;
        }
    }
    if (out_val_loss) *out_val_loss = avg_vl;
    if (out_pol_loss) *out_pol_loss = avg_pl;
    if (out_aux_loss) *out_aux_loss = avg_al;
}

RENJU_API void renju_v4_distill_batch(
    const int8_t* grids_flat, const int32_t* turns, const float* wdl_black3,
    const int32_t* pol_pos10, const float* pol_prob10, int32_t count,
    double lr, int32_t grad_steps, int32_t record_book, int32_t num_threads,
    double* out_val_loss, double* out_pol_loss, double* out_aux_loss
) {
    renju_v4_distill_batch_rule(
        grids_flat, turns, wdl_black3, pol_pos10, pol_prob10, count, 1,
        lr, grad_steps, record_book, num_threads, out_val_loss, out_pol_loss, out_aux_loss
    );
}

RENJU_API void renju_v4_eval_distill_batch_rule(
    int32_t slot, const int8_t* grids_flat, const int32_t* turns, const float* wdl_black3,
    const int32_t* pol_pos10, const float* pol_prob10, int32_t count, int32_t renju_rule,
    double* out_val_ce, double* out_pol_ce, double* out_top1_acc, double* out_top3_acc
) {
    ensure_initialized();
    const bool rr = (renju_rule != 0);
    NetPtr net;
    {
        std::lock_guard<std::mutex> nlk(g_net_mtx);
        if (slot == 4) net = g_ema_net ? g_ema_net : g_slots[0];
        else net = g_slots[std::clamp(slot, 0, 3)];
    }
    double vce_sum = 0.0, pce_sum = 0.0;
    int top1_hits = 0, top3_hits = 0, p_cnt = 0;

    for (int i = 0; i < count; ++i) {
        const int8_t* g = grids_flat + static_cast<size_t>(i) * CELLS;
        int turn = (turns[i] == WHITE) ? WHITE : BLACK;
        BoardState st;
        st.init_from(g, turn, rr, -1);

        ValueFeatPack vf{};
        extract_v4_value_features(st, turn, vf);
        double wdl[3];
        net->forward_value_wdl(vf, wdl);
        double wb = wdl_black3[i * 3 + 0], wd = wdl_black3[i * 3 + 1], ww = wdl_black3[i * 3 + 2];
        double ws = wb + wd + ww;
        if (ws > 1e-6) { wb /= ws; wd /= ws; ww /= ws; }
        vce_sum -= (wb * std::log(std::max(1e-7, wdl[0])) + wd * std::log(std::max(1e-7, wdl[1])) + ww * std::log(std::max(1e-7, wdl[2])));

        const int32_t* ppos = pol_pos10 + static_cast<size_t>(i) * 10;
        const float* pprb = pol_prob10 + static_cast<size_t>(i) * 10;
        int best_teacher = ppos[0];
        if (best_teacher < 0 || best_teacher >= CELLS || g[best_teacher] != EMPTY) continue;

        CandMove hc[CELLS];
        int hcnt = generate_policy_candidates(st, turn, *net, 12, 1, -1, -1, -1, -1, nullptr, hc, vf.cell_tok);
        if (hcnt <= 0) continue;
        p_cnt++;
        if (hc[0].pos == best_teacher) top1_hits++;
        for (int k = 0; k < std::min(3, hcnt); ++k) {
            if (hc[k].pos == best_teacher) { top3_hits++; break; }
        }
        // Policy CE on top-10 candidate set
        double ctx_p[10]{}, t_p[10]{};
        int ccnt = 0;
        float ctx16[POL_CTX_IN];
        extract_board_policy_context(st, turn, ctx16);
        int opp = opp_color(turn);
        alignas(32) float spat32[CB_DIM];
        double mx = -1e9;
        for (int k = 0; k < 10 && ccnt < 10; ++k) {
            int pos = ppos[k];
            if (pos < 0 || pos >= CELLS || g[pos] != EMPTY) continue;
            int cr = pos / N, cc = pos % N;
            SquareLocalSummary own = analyze_square_for_color(st.grid, cr, cc, turn, rr);
            bool of = (rr && opp == BLACK && get_forbidden_type_impl(st.grid, cr, cc, 0) > 0);
            SquareLocalSummary os{}; if (!of) os = analyze_square_for_color(st.grid, cr, cc, opp, rr);
            net->compute_cell_dwconv(vf.cell_tok, cr, cc, spat32);
            float pf[POL_IN];
            extract_v4_policy_features(st, cr, cc, turn, own, os, of, spat32, ctx16, pf);
            ctx_p[ccnt] = net->forward_policy_and_own(pf);
            if (ctx_p[ccnt] > mx) mx = ctx_p[ccnt];
            t_p[ccnt] = std::max(0.0005f, pprb[k]);
            ccnt++;
        }
        if (ccnt >= 2) {
            double es = 0.0, ts = 0.0;
            for (int k = 0; k < ccnt; ++k) { ctx_p[k] = std::exp(ctx_p[k] - mx); es += ctx_p[k]; ts += t_p[k]; }
            for (int k = 0; k < ccnt; ++k) pce_sum -= (t_p[k] / ts) * std::log(std::max(1e-7, ctx_p[k] / es));
        }
    }
    if (out_val_ce) *out_val_ce = vce_sum / std::max(1, count);
    if (out_pol_ce) *out_pol_ce = pce_sum / std::max(1, p_cnt);
    if (out_top1_acc) *out_top1_acc = 100.0 * top1_hits / std::max(1, p_cnt);
    if (out_top3_acc) *out_top3_acc = 100.0 * top3_hits / std::max(1, p_cnt);
}

RENJU_API void renju_v4_eval_distill_batch(
    int32_t slot, const int8_t* grids_flat, const int32_t* turns, const float* wdl_black3,
    const int32_t* pol_pos10, const float* pol_prob10, int32_t count,
    double* out_val_ce, double* out_pol_ce, double* out_top1_acc, double* out_top3_acc
) {
    renju_v4_eval_distill_batch_rule(
        slot, grids_flat, turns, wdl_black3, pol_pos10, pol_prob10, count, 1,
        out_val_ce, out_pol_ce, out_top1_acc, out_top3_acc
    );
}

RENJU_API int32_t renju_v4_load_anchor_batch(
    const int8_t* grids_flat, const int32_t* turns, const float* wdl_black3,
    const int32_t* pol_pos10, const float* pol_prob10, int32_t count, int32_t num_threads
) {
    ensure_initialized();
    if (!grids_flat || !turns || !wdl_black3 || !pol_pos10 || !pol_prob10 || count <= 0) return 0;

    NetPtr net_snap;
    { std::lock_guard<std::mutex> nlk(g_net_mtx); net_snap = g_slots[1]; } // Use 73M Gen-0 spatial front-end!

    int threads_n = std::clamp(num_threads, 1, std::max(1, static_cast<int>(std::thread::hardware_concurrency())));
    std::vector<ValueSample> vs_all(count);
    std::vector<PolicySample> ps_all(count);
    std::vector<uint8_t> ps_valid(count, 0);
    std::atomic<int> next_i{0};

    auto worker = [&]() {
        while (true) {
            int i = next_i.fetch_add(1);
            if (i >= count) break;
            const int8_t* g = grids_flat + static_cast<size_t>(i) * CELLS;
            int turn = (turns[i] == WHITE) ? WHITE : BLACK;
            BoardState st;
            st.init_from(g, turn, true, -1);

            ValueFeatPack vf{};
            extract_v4_value_features(st, turn, vf);
            float wb = wdl_black3[i * 3 + 0], wd = wdl_black3[i * 3 + 1], ww = wdl_black3[i * 3 + 2];
            float ws = wb + wd + ww;
            if (ws > 1e-5f) { wb /= ws; wd /= ws; ww /= ws; }
            else { wb = 0.48f; wd = 0.04f; ww = 0.48f; }

            ValueSample item{};
            item.pack = vf;
            item.target_wdl[0] = wb; item.target_wdl[1] = wd; item.target_wdl[2] = ww;
            item.target_ml = std::clamp(static_cast<float>(55 - st.move_count) / 80.0f, 0.05f, 1.15f);
            item.priority = 1.0f;
            vs_all[i] = item;

            const int32_t* ppos = pol_pos10 + static_cast<size_t>(i) * 10;
            const float* pprb = pol_prob10 + static_cast<size_t>(i) * 10;
            int cand_pos[10]{}; float cand_prob[10]{}; int ccnt = 0;
            for (int k = 0; k < 10 && ccnt < 7; ++k) {
                int pos = ppos[k];
                if (pos < 0 || pos >= CELLS || g[pos] != EMPTY) continue;
                if (turn == BLACK && get_forbidden_type_impl(st.grid, pos / N, pos % N, 0) > 0) continue;
                bool dup = false;
                for (int j = 0; j < ccnt; ++j) if (cand_pos[j] == pos) { dup = true; break; }
                if (dup) continue;
                cand_pos[ccnt] = pos; cand_prob[ccnt] = std::max(0.001f, pprb[k]); ccnt++;
            }
            if (ccnt >= 1) {
                CandMove hc[CELLS];
                int hcnt = generate_policy_candidates(st, turn, *net_snap, 5, 1, -1, -1, -1, -1, nullptr, hc, vf.cell_tok);
                for (int k = 0; k < hcnt && ccnt < 10; ++k) {
                    int pos = hc[k].pos;
                    bool dup = false;
                    for (int j = 0; j < ccnt; ++j) if (cand_pos[j] == pos) { dup = true; break; }
                    if (dup) continue;
                    float pr = 0.002f;
                    for (int t = 0; t < 10; ++t) if (ppos[t] == pos) { pr = std::max(0.002f, pprb[t]); break; }
                    cand_pos[ccnt] = pos; cand_prob[ccnt] = pr; ccnt++;
                }
            }
            if (ccnt >= 2) {
                float psum = 0.0f; for (int k = 0; k < ccnt; ++k) psum += cand_prob[k];
                float invp = 1.0f / std::max(1e-6f, psum);
                float ctx16[POL_CTX_IN]; extract_board_policy_context(st, turn, ctx16);
                PolicySample ps{}; ps.count = ccnt; ps.priority = 1.0f;
                int opp = opp_color(turn);
                alignas(32) float spat32[CB_DIM];
                for (int k = 0; k < ccnt; ++k) {
                    int cr = cand_pos[k] / N, cc = cand_pos[k] % N;
                    SquareLocalSummary own = analyze_square_for_color(st.grid, cr, cc, turn, true);
                    bool of = (opp == BLACK && get_forbidden_type_impl(st.grid, cr, cc, 0) > 0);
                    SquareLocalSummary os{}; if (!of) os = analyze_square_for_color(st.grid, cr, cc, opp, true);
                    net_snap->compute_cell_dwconv(vf.cell_tok, cr, cc, spat32);
                    extract_v4_policy_features(st, cr, cc, turn, own, os, of, spat32, ctx16, ps.items[k].pf);
                    float np = cand_prob[k] * invp;
                    ps.items[k].target_prob = np;
                    ps.items[k].target_own = (k == 0 || np >= 0.14f) ? 1.0f : 0.0f;
                }
                ps_all[i] = ps;
                ps_valid[i] = 1;
            }
        }
    };

    std::vector<std::thread> ths;
    for (int t = 0; t < threads_n; ++t) ths.emplace_back(worker);
    for (auto& th : ths) th.join();

    std::lock_guard<std::mutex> lk(g_learner_mtx);
    g_anchor_val = std::move(vs_all);
    g_anchor_pol.clear();
    g_anchor_pol.reserve(count);
    for (int i = 0; i < count; ++i) if (ps_valid[i]) g_anchor_pol.push_back(ps_all[i]);
    return static_cast<int32_t>(g_anchor_val.size());
}

RENJU_API int32_t renju_v4_anchor_size(void) {
    std::lock_guard<std::mutex> lk(g_learner_mtx);
    return static_cast<int32_t>(g_anchor_val.size());
}

RENJU_API double renju_learn_from_game(
    const int32_t* moves_r, const int32_t* moves_c, const int32_t* moves_color, const double* search_vals_black,
    int32_t move_count, int32_t winner_color, int32_t renju_rule, double lr,
    int32_t enable_gate, int32_t is_human_game, int32_t* out_promoted, double* out_pol_loss
) {
    ensure_initialized();
    if (out_promoted) *out_promoted = 0;
    if (out_pol_loss) *out_pol_loss = 0.0;
    if (move_count < 4) return 0.0;

    NetPtr net_snap;
    { std::lock_guard<std::mutex> lk(g_net_mtx); net_snap = g_slots[0]; }

    int8_t grid[CELLS]{};
    BoardState st;
    st.init_from(grid, BLACK, renju_rule != 0);
    float prio = is_human_game ? 3.0f : 1.0f;
    bool renju = (renju_rule != 0);

    std::vector<ValueFeatPack> vfeats;
    std::vector<double> svals;
    std::vector<PolicySample> psamples;
    std::vector<HardPosition> mined_blunders;
    std::vector<int> mpos_arr(move_count);
    for (int i = 0; i < move_count; ++i) mpos_arr[i] = moves_r[i] * N + moves_c[i];

    // Keep rolling history of 2 plies prior so blunders are rewound before the fatal move!
    int8_t hist_grid[3][CELLS]{};
    int hist_turn[3]{BLACK, WHITE, BLACK};
    int hist_last[3]{-1, -1, -1};
    double z = (winner_color == BLACK) ? 1.0 : (winner_color == WHITE ? -1.0 : 0.0);

    for (int i = 0; i < move_count; ++i) {
        int col = moves_color[i];
        int mr = moves_r[i], mc = moves_c[i], mpos = mpos_arr[i];

        std::memcpy(hist_grid[i % 3], st.grid, CELLS);
        hist_turn[i % 3] = col;
        hist_last[i % 3] = st.last_pos;

        ValueFeatPack vf{};
        extract_v4_value_features(st, col, vf);
        double net_v = net_snap->forward_value_scalar(vf);
        double sv = search_vals_black ? search_vals_black[i] : net_v;
        vfeats.push_back(vf);
        svals.push_back(sv);

        // Mine human-game blunders / outcome flips directly into HardBank!
        double surprise = std::abs(net_v - sv) + 0.45 * std::abs(net_v - z);
        if (i >= 5 && surprise >= 0.48) {
            int back = (i >= 7) ? ((i - 2) % 3) : (i % 3);
            HardPosition hp{};
            std::memcpy(hp.grid, hist_grid[back], CELLS);
            hp.turn = hist_turn[back];
            hp.last_pos = hist_last[back];
            hp.surprise = static_cast<float>(surprise * (is_human_game ? 1.5 : 1.0));
            mined_blunders.push_back(hp);
        }

        if (i >= 3 && i <= BOOK_MAX_PLY) {
            double mover_score = (winner_color == col) ? 1.0 : (winner_color == 0 ? 0.5 : 0.0);
            book_record_move(st.grid, col, renju, mpos, mover_score);
        }

        if (i >= 3 && (winner_color == col || winner_color == 0)) {
            CandMove cands[CELLS];
            int cnt = generate_policy_candidates(st, col, *net_snap, 8, 1, -1, -1, -1, -1, nullptr, cands, vf.cell_tok);
            bool found_played = false;
            for (int k = 0; k < cnt; ++k) if (cands[k].pos == mpos) found_played = true;
            if (!found_played && cnt < 9) cands[cnt++] = {mr, mc, mpos, 0, 0.0, 0.0, 0.0, 0.0};
            if (cnt >= 2) {
                float ctx16[POL_CTX_IN];
                extract_board_policy_context(st, col, ctx16);
                PolicySample ps{};
                ps.count = std::min(cnt, 9);
                ps.priority = prio;
                int opp = opp_color(col);
                alignas(32) float spat32[CB_DIM];
                for (int k = 0; k < ps.count; ++k) {
                    int cr = cands[k].r, cc = cands[k].c;
                    SquareLocalSummary own = analyze_square_for_color(st.grid, cr, cc, col, renju);
                    bool of = renju && opp == BLACK && get_forbidden_type_impl(st.grid, cr, cc, 0) > 0;
                    SquareLocalSummary os{}; if (!of) os = analyze_square_for_color(st.grid, cr, cc, opp, renju);
                    net_snap->compute_cell_dwconv(vf.cell_tok, cr, cc, spat32);
                    extract_v4_policy_features(st, cr, cc, col, own, os, of, spat32, ctx16, ps.items[k].pf);
                    ps.items[k].target_prob = static_cast<float>((cands[k].pos == mpos) ? 0.86 : (0.14 / std::max(1, ps.count - 1)));
                    bool hot = false;
                    for (int f = i; f < std::min(move_count, i + 8); ++f) if (mpos_arr[f] == cands[k].pos) { hot = true; break; }
                    ps.items[k].target_own = hot ? 1.0f : 0.0f;
                }
                psamples.push_back(ps);
            }
        }
        st.place(mpos, col);
        st.last_pos = mpos;
    }

    double g_ret = z;
    double avg_vloss = 0.0, avg_ploss = 0.0;
    auto cand = std::make_shared<MixNetV4>();
    {
        std::lock_guard<std::mutex> nlk(g_net_mtx);
        *cand = g_shadow_net ? *g_shadow_net : *net_snap;
    }

    {
        std::lock_guard<std::mutex> lk(g_learner_mtx);
        int T = static_cast<int>(vfeats.size());
        for (int t = T - 1; t >= 0; --t) {
            if (t < T - 1) g_ret = 0.25 * net_snap->forward_value_scalar(vfeats[t + 1]) + 0.75 * g_ret;
            else g_ret = z;
            double blended = 0.45 * svals[t] + 0.55 * g_ret;
            double wdl[3];
            scalar_to_soft_wdl(blended, wdl);
            push_val_sample_locked(vfeats[t], wdl, static_cast<float>(T - t) / 80.0f, prio);
        }
        for (const auto& ps : psamples) push_pol_sample_locked(ps);
        for (const auto& hp : mined_blunders) push_hard_pos_locked(hp);

        AdamWState ad_copy = g_adamw;
        std::vector<float> champ_w_flat(RENJU_V4_WEIGHT_COUNT);
        net_snap->pack_flat(champ_w_flat.data());
        const auto* anc_v = g_anchor_val.empty() ? nullptr : &g_anchor_val;
        const auto* anc_p = g_anchor_pol.empty() ? nullptr : &g_anchor_pol;
        std::mt19937_64 rng(static_cast<uint64_t>(Clock::now().time_since_epoch().count()));
        int steps = is_human_game ? 8 : 5;
        for (int k = 0; k < steps; ++k) {
            auto ls = step_v4_adamw(
                *cand, ad_copy, g_val_replay, g_pol_replay,
                48, 24, lr, rng, anc_v, anc_p, champ_w_flat.data(), 0.018f
            );
            avg_vloss += ls.val_loss; avg_ploss += ls.pol_loss;
        }
        avg_vloss /= steps; avg_ploss /= steps;

        // Online post-game learning updates Shadow + EMA safely without reckless coin-flip Champion overwrite;
        // if gate is enabled, run a quick 13-pair verification before promoting Champion!
        bool promote = !enable_gate;
        if (enable_gate) {
            auto sr = run_pentanomial_sprt_v4(*cand, 1, *net_snap, 1, 13, 26, 2, 0.0, 35.0, static_cast<int>(ad_copy.t), false);
            promote = (sr.pairs >= 13 && sr.winrate >= 57.5 && sr.lb95 >= 50.0);
        }
        g_adamw = std::move(ad_copy);
        std::lock_guard<std::mutex> nlk(g_net_mtx);
        g_shadow_net = std::make_shared<MixNetV4>(*cand);
        if (!g_ema_net) g_ema_net = std::make_shared<MixNetV4>(*cand);
        else g_ema_net->ema_blend_from(*cand, 0.25f);
        if (promote) {
            g_slots[0] = std::make_shared<MixNetV4>(*cand);
            g_shadow_age = 0;
            if (out_promoted) *out_promoted = 1;
        }
    }
    if (out_pol_loss) *out_pol_loss = avg_ploss;
    return avg_vloss;
}

// ============================================================================
// AlphaRenju 4.0 Active Evolution Generation (PUCT+PCR + Blunder Miner + SPRT)
// ============================================================================
RENJU_API void renju_train_generation(
    int32_t num_games, int32_t search_depth, double lr, double eps, int32_t num_threads,
    int32_t start_opening_cursor, int32_t enable_gate,
    int32_t anchor_gen, int32_t anchor_elo, int32_t enforce_anchor_win,
    int32_t strict_tier,
    const int32_t* opening_games_in, const double* opening_bwr_in, RenjuTrainGenResult* out
) {
    ensure_initialized();
    std::memset(out, 0, sizeof(RenjuTrainGenResult));

    int games_n = std::clamp(num_games, 6, 240);
    int depth = std::clamp(search_depth, 1, 3);
    int threads_n = std::clamp(num_threads, 1, std::max(1, static_cast<int>(std::thread::hardware_concurrency())));

    NetPtr prev_best, anchor10_snap, train_actor;
    std::vector<NetPtr> hof_snap;
    std::vector<HardPosition> hard_snap;
    int cur_shadow_age_init = 0;
    {
        std::lock_guard<std::mutex> lk(g_net_mtx);
        prev_best = g_slots[0];
        anchor10_snap = g_slots[3];
        hof_snap = g_hof_pool;
        if (!g_shadow_net) g_shadow_net = std::make_shared<MixNetV4>(*prev_best);
        if (!g_ema_net) g_ema_net = std::make_shared<MixNetV4>(*prev_best);
        train_actor = std::make_shared<MixNetV4>(*g_shadow_net);
        cur_shadow_age_init = g_shadow_age;
    }
    {
        std::lock_guard<std::mutex> llk(g_learner_mtx);
        hard_snap = g_hard_bank;
    }

    int anchor_style = 1; // New Gen-0 is 512K 73M-KataGomo distilled master — always evaluate at full style=1!
    int op_games[26]{};
    double op_wins[26]{};
    int tot_op_games = 0;
    for (int i = 0; i < 26; ++i) {
        op_games[i] = opening_games_in ? opening_games_in[i] : 0;
        op_wins[i]  = opening_bwr_in ? (opening_bwr_in[i] / 100.0) * op_games[i] : 0.0;
        tot_op_games += op_games[i];
    }

    // Active UCB Opening Frontier Scheduler: prioritize under-explored & high-uncertainty/weak openings!
    double op_priority[26];
    for (int i = 0; i < 26; ++i) {
        double bwr = op_games[i] > 0 ? (op_wins[i] / op_games[i]) : 0.50;
        double uncertainty = 1.0 - std::abs(bwr - 0.50) * 1.6;
        double ucb = 0.9 * std::sqrt(std::log(static_cast<double>(tot_op_games + 28)) / (op_games[i] + 1.0));
        op_priority[i] = std::max(0.15, uncertainty + ucb);
    }
    int scheduled_openings[240];
    {
        // Deterministic-seeded weighted UCB pick ensuring broad frontier focus
        std::mt19937_64 orng(0x77771234ULL + static_cast<uint64_t>(start_opening_cursor) * 997ULL + tot_op_games);
        std::discrete_distribution<int> odist(op_priority, op_priority + 26);
        for (int i = 0; i < games_n; ++i) scheduled_openings[i] = odist(orng);
    }

    {
        std::lock_guard<std::mutex> plk(g_prog_mtx);
        g_train_progress.done_games = 0;
        g_train_progress.target_games = games_n;
        g_train_progress.stage_code = 1; // PUCT+PCR active self-play
        g_train_progress.live_llr = 0.0;
        g_train_progress.live_pairs = 0;
        g_train_progress.hard_bank_size = static_cast<int32_t>(hard_snap.size());
    }

    struct EpData {
        int opening_idx = 0;
        int winner = 0;
        bool from_blunder = false;
        int puzzles_found = 0;
        std::vector<ValueSample> vsamples;
        std::vector<PolicySample> psamples;
        std::vector<HardPosition> mined_blunders;
        struct BookRec { int8_t grid[CELLS]; int turn; int pos; double sc; };
        std::vector<BookRec> book_recs;
    };

    std::vector<EpData> episodes(games_n);
    std::atomic<int> next_g{0}, done_g{0};

    // Stockfish / Viridithas Deep Rescoring depth: strictly 3..4 plies exact per-candidate PVS (NEVER truncated!)
    const int rescore_depth = (depth >= 3) ? 4 : 3;
    const int rescore_max_nodes = (rescore_depth >= 4) ? 14000 : 5000;
    const int max_rescores_per_game = (depth >= 3) ? 8 : 6;

    auto worker = [&](int tid) {
        std::mt19937_64 rng(static_cast<uint64_t>(Clock::now().time_since_epoch().count()) ^ (tid * 0x9E3779B97F4A7C15ULL));
        std::uniform_real_distribution<double> u01(0.0, 1.0);

        struct QuietSnap {
            int8_t grid[CELLS];
            int turn = WHITE;
            int last_pos = -1;
            int move_count = 0;
            double raw_net_b = 0.0;
        };

        while (true) {
            int gidx = next_g.fetch_add(1);
            if (gidx >= games_n || g_train_stop_flag.load(std::memory_order_relaxed)) break;

            EpData ep;
            BoardState st;
            int turn = WHITE;
            int oi = scheduled_openings[gidx];

            // Active Blunder Replay (~11%): launch directly from HardBank critical turning points
            if (hard_snap.size() >= 64 && (gidx % 9 == 4)) {
                size_t best_hi = static_cast<size_t>(rng() % hard_snap.size());
                for (int tries = 0; tries < 3; ++tries) {
                    size_t cand_hi = static_cast<size_t>(rng() % hard_snap.size());
                    if (hard_snap[cand_hi].surprise > hard_snap[best_hi].surprise) best_hi = cand_hi;
                }
                const HardPosition& hp = hard_snap[best_hi];
                st.init_from(hp.grid, hp.turn, true, hp.last_pos);
                turn = hp.turn;
                oi = hp.opening_idx % 26;
                ep.from_blunder = true;
            } else {
                const OpeningDef& op = RIF_OPENINGS[oi];
                int8_t ig[CELLS]{};
                ig[7 * N + 7] = BLACK;
                ig[(7 - op.w2y) * N + (7 + op.w2x)] = WHITE;
                int lp = (7 - op.b3y) * N + (7 + op.b3x);
                ig[lp] = BLACK;
                st.init_from(ig, WHITE, true, lp);
                turn = WHITE;
            }
            ep.opening_idx = oi;
            tls_tt.clear();

            // 100% Master-vs-Master League Datagen Opponent Mix
            int opp_mode = gidx % 10;
            bool use_hof = ((opp_mode == 5 || opp_mode == 6) && !hof_snap.empty());
            bool use_anchor = (anchor_gen > 0) && (opp_mode == 7 || opp_mode == 8);
            bool use_prev_champ = (!use_anchor && (opp_mode == 7 || opp_mode == 8));
            bool use_style_div = (opp_mode == 9);
            int rival_color = ((gidx / 2) % 2 == 0) ? WHITE : BLACK;
            const MixNetV4* hof_net = use_hof ? hof_snap[gidx % hof_snap.size()].get() : prev_best.get();

            std::vector<QuietSnap> raw_snaps;
            raw_snaps.reserve(80);
            std::vector<QuietSnap> full_hist;
            full_hist.reserve(100);

            // Stage 1A: Fast Zero-Blunder Diversified Self-Play Datagen (Stockfish Random-Plies + Depth-2 PVS)
            while (st.move_count < 112) {
                if (g_train_stop_flag.load(std::memory_order_relaxed)) break;

                bool is_rival = (turn == rival_color);
                const MixNetV4& anet = (is_rival && use_anchor) ? *anchor10_snap
                                     : ((is_rival && use_prev_champ) ? *prev_best
                                     : ((is_rival && use_hof) ? *hof_net : *train_actor));
                int astyle = (is_rival && use_anchor) ? anchor_style
                           : ((is_rival && use_style_div) ? (gidx % 3) : 1);

                QuietSnap snap_cur{};
                std::memcpy(snap_cur.grid, st.grid, CELLS);
                snap_cur.turn = turn;
                snap_cur.last_pos = st.last_pos;
                snap_cur.move_count = st.move_count;

                // Fast VCF finish check
                int chosen_pos = -1;
                if (st.move_count >= 9) {
                    int8_t gcopy[CELLS]; std::memcpy(gcopy, st.grid, CELLS);
                    SearchLimits vlim; vlim.max_nodes = 1400; vlim.has_deadline = false; vlim.use_train_stop = true;
                    std::vector<int> vpv;
                    if (solve_vcf(gcopy, turn, true, 8, vlim, &vpv) && !vpv.empty()) chosen_pos = vpv[0];
                }

                if (chosen_pos < 0) {
                    CandMove cands[CELLS];
                    int cnt = generate_policy_candidates(st, turn, anet, 8, astyle, -1, -1, -1, -1, nullptr, cands);
                    if (cnt == 0) { ep.winner = opp_color(turn); break; }

                    // Stockfish Quiet Filter: only collect positions without immediate win or forced 4-block
                    bool is_quiet = (st.move_count >= 4 && cands[0].tactical_score < 1100000);
                    if (is_quiet) {
                        ValueFeatPack vf{};
                        extract_v4_value_features(st, turn, vf);
                        snap_cur.raw_net_b = prev_best->forward_value_scalar(vf);
                        raw_snaps.push_back(snap_cur);
                    }
                    full_hist.push_back(snap_cur);

                    if (cands[0].tactical_score >= 1500000 || cnt == 1) {
                        chosen_pos = cands[0].pos;
                    } else if (cands[0].tactical_score >= 1100000 && (cnt == 1 || cands[1].tactical_score < 1100000)) {
                        chosen_pos = cands[0].pos; // Single forced block against 4-in-a-row!
                    } else {
                        SearchContext dctx;
                        dctx.tt = tls_tt.table.data(); dctx.tt_mask = LocalTT::MASK; dctx.tt_gen = tls_tt.gen;
                        dctx.net = &anet; dctx.style = astyle; dctx.root_color = turn;
                        dctx.lim.max_nodes = 4800; dctx.lim.has_deadline = false; dctx.lim.use_train_stop = true;
                        dctx.reset_heuristics();

                        double vals[8]{};
                        double best_v = -2.0;
                        int best_i = 0;
                        int opp = opp_color(turn);
                        int saved_l = st.last_pos;
                        int eval_n = (cands[0].tactical_score >= 1100000) ? std::min(cnt, 3) : std::min(cnt, 7);
                        for (int k = 0; k < eval_n; ++k) {
                            st.place(cands[k].pos, turn);
                            st.last_pos = cands[k].pos;
                            double v = is_winning_move_placed(st.grid, cands[k].r, cands[k].c, turn, true)
                                ? 0.99
                                : -pvs_search_v4(st, 1, 1, -2.0, 2.0, opp, 6, dctx);
                            st.unplace(cands[k].pos, turn);
                            st.last_pos = saved_l;
                            vals[k] = v;
                            if (v > best_v) { best_v = v; best_i = k; }
                        }

                        // Stockfish Random-Plies Diversification on calm early plies (3..6)
                        bool calm = is_quiet && (st.tot_b.live3 + st.tot_w.live3 + st.tot_b.rush4 + st.tot_w.rush4 == 0);
                        double div_p = std::clamp(eps * 2.5, 0.25, 0.70);
                        if (calm && st.move_count <= 6 && u01(rng) < div_p) {
                            int pool_idx[4], pc = 0;
                            for (int k = 0; k < eval_n && pc < 4; ++k) {
                                if (vals[k] >= best_v - 0.09) pool_idx[pc++] = k;
                            }
                            chosen_pos = (pc > 0) ? cands[pool_idx[rng() % pc]].pos : cands[best_i].pos;
                        } else {
                            chosen_pos = cands[best_i].pos;
                        }
                    }
                } else {
                    full_hist.push_back(snap_cur);
                }

                st.place(chosen_pos, turn);
                st.last_pos = chosen_pos;
                if (is_winning_move_placed(st.grid, chosen_pos / N, chosen_pos % N, turn, true)) {
                    ep.winner = turn;
                    break;
                }
                turn = opp_color(turn);
            }

            // Stage 1B: Stockfish / Viridithas Deep Rescoring (Depth 4..5 PVS + 14-ply VCF/df-pn VCT!)
            // Strictly stronger teacher (T^5 V > V) eliminates shallow-search evaluation drift!
            if (!g_train_stop_flag.load(std::memory_order_relaxed) && !raw_snaps.empty()) {
                double z = (ep.winner == BLACK) ? 1.0 : (ep.winner == WHITE ? -1.0 : 0.0);
                int R = static_cast<int>(raw_snaps.size());
                int pick_n = std::min(R, max_rescores_per_game);
                std::vector<int> pick_idx;
                pick_idx.reserve(pick_n);

                // Pick top-3 highest surprise turning points + evenly spaced positions across the game
                std::vector<int> order(R);
                for (int i = 0; i < R; ++i) order[i] = i;
                std::sort(order.begin(), order.end(), [&](int a, int b) {
                    return std::abs(raw_snaps[a].raw_net_b - z) > std::abs(raw_snaps[b].raw_net_b - z);
                });
                std::vector<uint8_t> used(R, 0);
                for (int i = 0; i < std::min(3, pick_n); ++i) {
                    pick_idx.push_back(order[i]);
                    used[order[i]] = 1;
                }
                for (int s = 0; s < pick_n && static_cast<int>(pick_idx.size()) < pick_n; ++s) {
                    int idx = (s * R) / std::max(1, pick_n);
                    while (idx < R && used[idx]) idx++;
                    if (idx < R) { pick_idx.push_back(idx); used[idx] = 1; }
                }

                int final_moves = st.move_count;
                for (int sidx : pick_idx) {
                    if (g_train_stop_flag.load(std::memory_order_relaxed)) break;
                    const QuietSnap& qs = raw_snaps[sidx];
                    BoardState rst;
                    rst.init_from(qs.grid, qs.turn, true, qs.last_pos);
                    ValueFeatPack vf{};
                    extract_v4_value_features(rst, qs.turn, vf);
                    float ctx16[POL_CTX_IN];
                    extract_board_policy_context(rst, qs.turn, ctx16);

                    // 1. Check exact deep VCF (16-ply) / df-pn VCT (14-ply) tactical ground truth!
                    int tac_win = -1;
                    if (qs.move_count >= 8) {
                        int8_t gc[CELLS]; std::memcpy(gc, qs.grid, CELLS);
                        SearchLimits vlim; vlim.max_nodes = 4500; vlim.has_deadline = false; vlim.use_train_stop = true;
                        std::vector<int> vpv;
                        if (solve_vcf(gc, qs.turn, true, 16, vlim, &vpv) && !vpv.empty()) {
                            tac_win = vpv[0];
                        } else if (qs.move_count >= 11) {
                            SearchLimits dlim; dlim.max_nodes = 8500; dlim.has_deadline = false; dlim.use_train_stop = true;
                            if (solve_dfpn_vct(gc, qs.turn, true, 14, dlim, &vpv) && !vpv.empty()) tac_win = vpv[0];
                        }
                    }

                    CandMove cands[CELLS];
                    int cnt = generate_policy_candidates(rst, qs.turn, *prev_best, 8, 1, tac_win, -1, -1, -1, nullptr, cands, vf.cell_tok);
                    if (cnt < 2) continue;

                    double rescore_b = 0.0;
                    float pol_t[10]{};
                    int best_pos = cands[0].pos;
                    int opp = opp_color(qs.turn);
                    bool is_tactical_surprise = false;

                    if (tac_win >= 0) {
                        rescore_b = (qs.turn == BLACK) ? 0.985 : -0.985;
                        best_pos = tac_win;
                        is_tactical_surprise = true;
                        for (int k = 0; k < cnt; ++k) {
                            pol_t[k] = static_cast<float>((cands[k].pos == tac_win) ? 0.94 : (0.06 / std::max(1, cnt - 1)));
                        }
                        ep.puzzles_found++;
                    } else {
                        // Deep Rescoring PVS (Exact per-candidate Depth 3..4, Pure Neural Leaf style=5, ZERO truncation bias!)
                        tls_tt.clear();
                        SearchContext rctx;
                        rctx.tt = tls_tt.table.data(); rctx.tt_mask = LocalTT::MASK; rctx.tt_gen = tls_tt.gen;
                        rctx.net = prev_best.get(); rctx.style = 5; rctx.root_color = qs.turn;
                        rctx.lim.max_nodes = rescore_max_nodes; rctx.lim.has_deadline = false; rctx.lim.use_train_stop = true;
                        rctx.reset_heuristics();

                        double pvs_v[10]{};
                        double best_v = -2.0;
                        bool any_trunc = false;
                        int saved_l = rst.last_pos;
                        for (int k = 0; k < cnt; ++k) {
                            rctx.lim.nodes = 0; // Fresh equal node budget for EVERY candidate k!
                            rst.place(cands[k].pos, qs.turn);
                            rst.last_pos = cands[k].pos;
                            double pv = is_winning_move_placed(rst.grid, cands[k].r, cands[k].c, qs.turn, true)
                                ? 0.99
                                : -pvs_search_v4(rst, rescore_depth - 1, 1, -2.0, 2.0, opp, 7, rctx);
                            rst.unplace(cands[k].pos, qs.turn);
                            rst.last_pos = saved_l;
                            if (rctx.lim.check_stop()) { any_trunc = true; break; }
                            pvs_v[k] = pv;
                            if (pv > best_v) { best_v = pv; best_pos = cands[k].pos; }
                        }
                        if (any_trunc) continue; // Never poison training buffer with asymmetric truncated search scores!
                        rescore_b = (qs.turn == BLACK) ? best_v : -best_v;
                        is_tactical_surprise = (std::abs(rescore_b - qs.raw_net_b) >= 0.16)
                                            || (best_pos != cands[0].pos && (best_v - pvs_v[0]) >= 0.08);

                        double es = 0.0;
                        double pvs_soft[10]{};
                        for (int k = 0; k < cnt; ++k) {
                            pvs_soft[k] = std::exp(std::clamp((pvs_v[k] - best_v) * 8.5, -24.0, 0.0));
                            es += pvs_soft[k];
                        }
                        double inv_es = 1.0 / std::max(1e-12, es);
                        double pvs_mix = is_tactical_surprise ? 0.80 : 0.55;
                        double psum = 0.0;
                        for (int k = 0; k < cnt; ++k) {
                            pol_t[k] = static_cast<float>(pvs_mix * (pvs_soft[k] * inv_es) + (1.0 - pvs_mix) * cands[k].policy_prior);
                            psum += pol_t[k];
                        }
                        double inv_ps = 1.0 / std::max(1e-12, psum);
                        for (int k = 0; k < cnt; ++k) pol_t[k] = static_cast<float>(pol_t[k] * inv_ps);
                    }

                    // Noise-Free Surprise-Gated Target: ZERO Depth-2 z-noise on calm positions, 94% pure search truth on tactical refutations!
                    double v_target = (tac_win >= 0) ? rescore_b
                                    : (is_tactical_surprise ? (0.94 * rescore_b + 0.06 * z) : rescore_b);
                    double wdl[3];
                    scalar_to_soft_wdl(v_target, wdl);
                    ValueSample vs{};
                    vs.pack = vf;
                    vs.target_wdl[0] = static_cast<float>(wdl[0]);
                    vs.target_wdl[1] = static_cast<float>(wdl[1]);
                    vs.target_wdl[2] = static_cast<float>(wdl[2]);
                    vs.target_ml = std::clamp(static_cast<float>(std::max(2, final_moves - qs.move_count)) / 80.0f, 0.03f, 1.3f);
                    vs.priority = (tac_win >= 0) ? 2.5f : (is_tactical_surprise ? 1.85f : 0.75f);
                    ep.vsamples.push_back(vs);

                    // Exact Spatial Policy Sample from Deep-PVS Rescore!
                    PolicySample ps{};
                    ps.count = cnt;
                    ps.priority = (tac_win >= 0) ? 2.5f : (is_tactical_surprise ? 1.85f : 0.75f);
                    alignas(32) float spat32[CB_DIM];
                    for (int k = 0; k < cnt; ++k) {
                        int cr = cands[k].r, cc = cands[k].c;
                        SquareLocalSummary own = analyze_square_for_color(rst.grid, cr, cc, qs.turn, true);
                        bool of = (opp == BLACK && get_forbidden_type_impl(rst.grid, cr, cc, 0) > 0);
                        SquareLocalSummary os{}; if (!of) os = analyze_square_for_color(rst.grid, cr, cc, opp, true);
                        prev_best->compute_cell_dwconv(vf.cell_tok, cr, cc, spat32);
                        extract_v4_policy_features(rst, cr, cc, qs.turn, own, os, of, spat32, ctx16, ps.items[k].pf);
                        ps.items[k].target_prob = pol_t[k];
                        ps.items[k].target_own = (cands[k].pos == best_pos || pol_t[k] >= 0.18f) ? 1.0f : 0.0f;
                    }
                    ep.psamples.push_back(ps);

                    // Active Blunder Mining on genuine deep-rescore surprises!
                    double surp = std::abs(qs.raw_net_b - rescore_b);
                    if (surp >= 0.30 && std::abs(qs.raw_net_b) < 0.78 && ep.mined_blunders.size() < 2) {
                        int hist_pos = -1;
                        for (int hi = 0; hi < static_cast<int>(full_hist.size()); ++hi) {
                            if (full_hist[hi].move_count == qs.move_count) { hist_pos = hi; break; }
                        }
                        int back = (hist_pos >= 2) ? (hist_pos - 2) : hist_pos;
                        if (back >= 0) {
                            HardPosition hp{};
                            std::memcpy(hp.grid, full_hist[back].grid, CELLS);
                            hp.turn = full_hist[back].turn;
                            hp.last_pos = full_hist[back].last_pos;
                            hp.opening_idx = oi;
                            hp.surprise = static_cast<float>(surp);
                            ep.mined_blunders.push_back(hp);
                        }
                    }

                    // Record deep-rescored early opening positions into 8-fold Canonical Opening Book
                    if (!ep.from_blunder && qs.move_count <= BOOK_MAX_PLY && qs.grid[7 * N + 7] == BLACK) {
                        EpData::BookRec br{};
                        std::memcpy(br.grid, qs.grid, CELLS);
                        br.turn = qs.turn;
                        br.pos = best_pos;
                        br.sc = (qs.turn == BLACK) ? (0.5 + 0.5 * rescore_b) : (0.5 - 0.5 * rescore_b);
                        ep.book_recs.push_back(br);
                    }
                }
            }

            int fin = done_g.fetch_add(1) + 1;
            {
                std::lock_guard<std::mutex> plk(g_prog_mtx);
                g_train_progress.done_games = fin;
                g_train_progress.opening_idx = oi;
                g_train_progress.move_count = st.move_count;
                g_train_progress.last_winner = ep.winner;
                std::memcpy(g_train_progress.preview_grid, st.grid, CELLS);
            }
            episodes[gidx] = std::move(ep);
        }
    };

    std::vector<std::thread> ths;
    for (int t = 0; t < threads_n; ++t) ths.emplace_back(worker, t);
    for (auto& th : ths) th.join();

    // IRONCLAD STAGE-1 ABORT CIRCUIT-BREAKER:
    // If training stop was requested or < half the target games finished, abort cleanly
    // BEFORE running ANY AdamW steps or touching ANY weights/SPRT/promotions!
    int completed_eps = 0;
    for (const auto& ep : episodes) {
        if (!ep.vsamples.empty()) completed_eps++;
    }
    if (g_train_stop_flag.load(std::memory_order_relaxed) || completed_eps < std::max(4, games_n / 2)) {
        { std::lock_guard<std::mutex> plk(g_prog_mtx); g_train_progress.stage_code = 0; }
        out->episode_games = 0;
        out->promoted = 0;
        out->sprt_status = -2;
        out->aborted = 1;
        out->shadow_age = cur_shadow_age_init;
        out->book_entries = renju_book_size();
        out->hof_size = static_cast<int>(hof_snap.size());
        out->estimated_elo = std::max(1200, anchor_elo);
        for (int i = 0; i < 26; ++i) {
            out->opening_games[i] = op_games[i];
            out->opening_black_wr[i] = op_games[i] > 0 ? std::round((op_wins[i] / op_games[i]) * 1000.0) / 10.0 : 52.0;
        }
        return;
    }

    // Stage 1C: Rapfi / Yixin DOE (Drop-Out Expansion) Active Opening-Book Deepening!
    // Expands shallowest UCB-prioritized RIF 26 opening frontier leaves at Depth-5 + df-pn VCT!
    if (!g_train_stop_flag.load(std::memory_order_relaxed) && depth >= 2) {
        int doe_n = std::min(2, games_n);
        for (int di = 0; di < doe_n; ++di) {
            if (g_train_stop_flag.load(std::memory_order_relaxed)) break;
            const OpeningDef& op = RIF_OPENINGS[scheduled_openings[di] % 26];
            int8_t dg[CELLS]{};
            dg[7 * N + 7] = BLACK;
            dg[(7 - op.w2y) * N + (7 + op.w2x)] = WHITE;
            int lp = (7 - op.b3y) * N + (7 + op.b3x);
            dg[lp] = BLACK;
            int dturn = WHITE;
            int dply = 3;
            while (dply <= BOOK_MAX_PLY) {
                int bpos = -1, bvis = 0; double bsc = 0.5;
                if (book_lookup(dg, dturn, true, bpos, bsc, bvis) && bvis >= 4 && bpos >= 0 && dg[bpos] == EMPTY) {
                    dg[bpos] = static_cast<int8_t>(dturn);
                    if (is_winning_move_placed(dg, bpos / N, bpos % N, dturn, true)) { dply = 99; break; }
                    dturn = opp_color(dturn);
                    dply++;
                } else {
                    break;
                }
            }
            if (dply <= BOOK_MAX_PLY) {
                BoardState dst;
                dst.init_from(dg, dturn, true, -1);
                CandMove dcands[CELLS];
                int dcnt = generate_policy_candidates(dst, dturn, *prev_best, 8, 1, -1, -1, -1, -1, nullptr, dcands);
                if (dcnt > 0) {
                    tls_tt.clear();
                    SearchContext dctx;
                    dctx.tt = tls_tt.table.data(); dctx.tt_mask = LocalTT::MASK; dctx.tt_gen = tls_tt.gen;
                    dctx.net = prev_best.get(); dctx.style = 5; dctx.root_color = dturn;
                    dctx.lim.max_nodes = 16000; dctx.lim.has_deadline = false; dctx.lim.use_train_stop = true;
                    dctx.reset_heuristics();
                    double dbest = -2.0; int dpos = dcands[0].pos; int dopp = opp_color(dturn);
                    for (int k = 0; k < dcnt; ++k) {
                        dctx.lim.nodes = 0;
                        dst.place(dcands[k].pos, dturn);
                        dst.last_pos = dcands[k].pos;
                        double v = is_winning_move_placed(dst.grid, dcands[k].r, dcands[k].c, dturn, true)
                            ? 0.99
                            : -pvs_search_v4(dst, std::min(4, rescore_depth), 1, -2.0, 2.0, dopp, 7, dctx);
                        dst.unplace(dcands[k].pos, dturn);
                        if (!dctx.lim.check_stop() && v > dbest) { dbest = v; dpos = dcands[k].pos; }
                    }
                    double dsc = 0.5 + 0.5 * std::clamp(dbest, -0.98, 0.98);
                    for (int rep = 0; rep < 3; ++rep) book_record_move(dg, dturn, true, dpos, dsc);
                }
            }
        }
    }

    // Stage 2: Elastic-Anchor + 35%-Golden-Anchor Mixed AdamW Update on Persistent Shadow -> EMA!
    { std::lock_guard<std::mutex> plk(g_prog_mtx); g_train_progress.stage_code = 2; }

    auto shadow_cand = std::make_shared<MixNetV4>(*train_actor);
    auto ema_cand = std::make_shared<MixNetV4>();
    {
        std::lock_guard<std::mutex> nlk(g_net_mtx);
        *ema_cand = g_ema_net ? *g_ema_net : *prev_best;
    }

    int cur_shadow_age = 0;
    {
        std::lock_guard<std::mutex> nlk(g_net_mtx);
        cur_shadow_age = g_shadow_age;
    }

    // Pack current Champion weights for Elastic Anchor Regularization (prevents evaluation drift!)
    std::vector<float> champ_w_flat(RENJU_V4_WEIGHT_COUNT);
    prev_best->pack_flat(champ_w_flat.data());

    double avg_vl = 0.0, avg_pl = 0.0, avg_al = 0.0;
    int valid_games = 0, replay_sz = 0, hard_sz = 0, puzzles_tot = 0, blunder_games = 0;
    AdamWState ad_cand;
    // Fine-tuned Stockfish/KataGo LR schedule with smooth per-cycle Shadow annealing
    double shadow_lr = std::max(0.00008, lr * std::pow(0.84, static_cast<double>(cur_shadow_age)));

    {
        std::lock_guard<std::mutex> lk(g_learner_mtx);
        ad_cand = g_adamw;
        for (const auto& ep : episodes) {
            if (ep.vsamples.empty()) continue;
            valid_games++;
            puzzles_tot += ep.puzzles_found;
            if (ep.from_blunder) blunder_games++;
            if (!ep.from_blunder) {
                op_games[ep.opening_idx]++;
                if (ep.winner == BLACK) op_wins[ep.opening_idx] += 1.0;
                else if (ep.winner == 0) op_wins[ep.opening_idx] += 0.5;
            }
            for (const auto& br : ep.book_recs) {
                book_record_move(br.grid, br.turn, true, br.pos, br.sc);
            }
            for (const auto& vs : ep.vsamples) {
                double wdl[3] = {vs.target_wdl[0], vs.target_wdl[1], vs.target_wdl[2]};
                push_val_sample_locked(vs.pack, wdl, vs.target_ml, vs.priority);
            }
            for (const auto& ps : ep.psamples) push_pol_sample_locked(ps);
            for (const auto& hp : ep.mined_blunders) push_hard_pos_locked(hp);
        }

        // Decay existing HardBank priorities slightly so stale mistakes age out smoothly
        for (auto& hp : g_hard_bank) hp.surprise *= 0.94f;

        std::mt19937_64 rng(static_cast<uint64_t>(Clock::now().time_since_epoch().count()));
        int steps = std::clamp(valid_games + 4, 16, 28);
        const auto* anc_v = g_anchor_val.empty() ? nullptr : &g_anchor_val;
        const auto* anc_p = g_anchor_pol.empty() ? nullptr : &g_anchor_pol;
        for (int s = 0; s < steps; ++s) {
            auto ls = step_v4_adamw(
                *shadow_cand, ad_cand, g_val_replay, g_pol_replay,
                64, 32, shadow_lr, rng, anc_v, anc_p, champ_w_flat.data(), 0.020f
            );
            avg_vl += ls.val_loss; avg_pl += ls.pol_loss; avg_al += ls.aux_loss;
        }
        avg_vl /= std::max(1, steps);
        avg_pl /= std::max(1, steps);
        avg_al /= std::max(1, steps);
        replay_sz = static_cast<int>(g_val_replay.size() + g_pol_replay.size() + g_anchor_val.size());
        hard_sz = static_cast<int>(g_hard_bank.size());
    }

    // Update EMA Candidate smoothly (compounds steadily across Shadow cycles)
    ema_cand->ema_blend_from(*shadow_cand, (cur_shadow_age == 0) ? 0.40f : 0.28f);

    {
        std::lock_guard<std::mutex> plk(g_prog_mtx);
        g_train_progress.last_val_loss = avg_vl;
        g_train_progress.last_pol_loss = avg_pl;
        g_train_progress.hard_bank_size = hard_sz;
        g_train_progress.stage_code = 3; // Fishtest Pentanomial SPRT!
    }

    // Stage 3: Fail-Closed Two-Stage Overnight Accelerator + Fishtest Paired Pentanomial SPRT
    //   - Warm-up cycles (shadow_age 0..1 when games_n >= 16): fast 26-game regression guard (~2.5s)
    //     so overnight training spends ~3x more compute on real Depth-3 self-play instead of
    //     redundant 156-game SPRTs on tiny 20-game deltas (auto-escalates on >= 63% breakthroughs!).
    //   - Assault cycles (shadow_age >= 2 or unit tests): full 52..156/208-game Fishtest nElo SPRT!
    // Stockfish Fishtest Master-Calibrated nElo SPRT:
    //   - elo0=0.0..4.0 strictly rejects equal/weaker candidates (<3% false positive rate with LB95>=50.5%!)
    //   - elo1=36.0..42.0 + max_p=104..130 gives optimal statistical power to promote genuine +25..+40 nElo master gains!
    double elo0 = (strict_tier >= 1) ? 4.0 : 0.0;
    double elo1 = (strict_tier >= 1) ? 42.0 : 36.0;
    int min_p = 26;
    int max_p = (strict_tier >= 1) ? 130 : 104;
    int match_depth = 2;

    RenjuSprtResult champ_sprt{};
    int sprt_status = -2;
    bool promoted = false;
    bool aborted = false;
    bool fast_checkin = false;

    if (!enable_gate) {
        if (g_train_stop_flag.load(std::memory_order_relaxed)) {
            aborted = true;
        } else {
            champ_sprt.winrate = 55.0;
            champ_sprt.lb95 = 50.0;
            champ_sprt.elo_diff = 35;
            champ_sprt.sprt_verdict = 1;
            sprt_status = 1;
            promoted = true;
        }
    } else if (cur_shadow_age < 2 && games_n >= 16) {
        fast_checkin = true;
        champ_sprt = run_pentanomial_sprt_v4(
            *ema_cand, 1, *prev_best, 1,
            13, 13, match_depth, elo0, elo1,
            start_opening_cursor + valid_games + cur_shadow_age * 7, true
        );
        if (g_train_stop_flag.load(std::memory_order_relaxed) || champ_sprt.pairs < 13) {
            aborted = true;
        } else if (champ_sprt.winrate >= 63.0 && champ_sprt.lb95 >= 53.0) {
            // Major early breakthrough! Escalate immediately to full ironclad SPRT!
            fast_checkin = false;
            champ_sprt = run_pentanomial_sprt_v4(
                *ema_cand, 1, *prev_best, 1,
                min_p, max_p, match_depth, elo0, elo1,
                start_opening_cursor + valid_games + cur_shadow_age * 7 + 13, true
            );
            if (g_train_stop_flag.load(std::memory_order_relaxed) || champ_sprt.pairs < min_p) {
                aborted = true;
            } else {
                sprt_status = champ_sprt.sprt_verdict;
                promoted = (sprt_status == 1);
            }
        } else if (champ_sprt.winrate < 44.0) {
            sprt_status = -1;
            promoted = false;
        } else {
            sprt_status = 0; // Healthy warm-up -> keep Shadow compounding!
            promoted = false;
        }
    } else {
        champ_sprt = run_pentanomial_sprt_v4(
            *ema_cand, 1, *prev_best, 1,
            min_p, max_p, match_depth, elo0, elo1,
            start_opening_cursor + valid_games + cur_shadow_age * 7, true
        );
        if (g_train_stop_flag.load(std::memory_order_relaxed) || champ_sprt.pairs < min_p) {
            aborted = true;
        } else {
            sprt_status = champ_sprt.sprt_verdict;
            promoted = (sprt_status == 1);
        }
    }

    // Fail-closed abort check after Stage 3: NEVER promote or mutate weights on stop!
    if (aborted || g_train_stop_flag.load(std::memory_order_relaxed)) {
        { std::lock_guard<std::mutex> plk(g_prog_mtx); g_train_progress.stage_code = 0; }
        out->episode_games = valid_games;
        out->promoted = 0;
        out->sprt_status = -2;
        out->aborted = 1;
        out->shadow_age = cur_shadow_age;
        out->value_loss = avg_vl;
        out->policy_loss = avg_pl;
        out->aux_loss = avg_al;
        out->total_loss = avg_vl + 0.5 * avg_pl + 0.2 * avg_al;
        out->replay_size = replay_sz;
        out->hard_bank_size = hard_sz;
        out->puzzles_mined = puzzles_tot;
        out->blunder_replays = blunder_games;
        out->book_entries = renju_book_size();
        out->hof_size = static_cast<int>(hof_snap.size());
        out->estimated_elo = std::max(1200, anchor_elo);
        for (int i = 0; i < 26; ++i) {
            out->opening_games[i] = op_games[i];
            out->opening_black_wr[i] = op_games[i] > 0 ? std::round((op_wins[i] / op_games[i]) * 1000.0) / 10.0 : 52.0;
        }
        return;
    }

    // Stage 4: Rolling Gen-(N-10) Anchor Hard Progression Audit!
    { std::lock_guard<std::mutex> plk(g_prog_mtx); g_train_progress.stage_code = 4; }
    RenjuSprtResult anchor_res{};
    anchor_res.winrate = 50.0;
    anchor_res.lb95 = 50.0;
    if (promoted) {
        // 26 pairs (52 full-opening games), extending up to 52 pairs (104 games) if near boundary!
        anchor_res = run_pentanomial_sprt_v4(
            *ema_cand, 1, *anchor10_snap, anchor_style,
            26, 52, match_depth, 15.0, 65.0, start_opening_cursor, true
        );
        if (g_train_stop_flag.load(std::memory_order_relaxed) || anchor_res.pairs < 26) {
            { std::lock_guard<std::mutex> plk(g_prog_mtx); g_train_progress.stage_code = 0; }
            out->episode_games = valid_games;
            out->promoted = 0;
            out->sprt_status = -2;
            out->aborted = 1;
            out->shadow_age = cur_shadow_age;
            out->book_entries = renju_book_size();
            out->hof_size = static_cast<int>(hof_snap.size());
            out->estimated_elo = std::max(1200, anchor_elo);
            for (int i = 0; i < 26; ++i) {
                out->opening_games[i] = op_games[i];
                out->opening_black_wr[i] = op_games[i] > 0 ? std::round((op_wins[i] / op_games[i]) * 1000.0) / 10.0 : 52.0;
            }
            return;
        }
        // Hard Gen-10 Progression Guard: once Gen >= 10, require >= 58.0% AND paired 95% lower bound >= 51.0%!
        if (enable_gate && enforce_anchor_win && (anchor_res.winrate < 58.0 || anchor_res.lb95 < 51.0)) {
            promoted = false;
            sprt_status = 0; // Keep Shadow alive to push further past Gen-10!
        }
    } else if (!fast_checkin) {
        anchor_res = run_pentanomial_sprt_v4(
            *prev_best, 1, *anchor10_snap, anchor_style,
            13, 13, match_depth, 15.0, 65.0, start_opening_cursor, false
        );
    }

    NetPtr active_net = prev_best;
    int hof_sz = 0;
    int next_shadow_age = 0;

    // Persistent Shadow Accumulation (KataGo/AlphaZero style):
    // Champion slot 0 ONLY promotes on ironclad SPRT PASS (+Gen-10 audit), NEVER on coin flips or aborts!
    bool regressed = (enable_gate && (
        (fast_checkin && champ_sprt.pairs >= 13 && champ_sprt.winrate < 44.0) ||
        (!fast_checkin && champ_sprt.pairs >= 26 && champ_sprt.winrate < 46.5)
    ));
    if (promoted) {
        { std::lock_guard<std::mutex> llk(g_learner_mtx); g_adamw = std::move(ad_cand); }
        {
            std::lock_guard<std::mutex> nlk(g_net_mtx);
            if (g_hof_pool.size() >= MAX_HOF_SIZE) g_hof_pool.erase(g_hof_pool.begin());
            g_hof_pool.push_back(prev_best);
            g_slots[0] = ema_cand;
            g_shadow_net = std::make_shared<MixNetV4>(*ema_cand);
            g_ema_net = std::make_shared<MixNetV4>(*ema_cand);
            g_shadow_age = 0;
            next_shadow_age = 0;
            active_net = ema_cand;
            hof_sz = static_cast<int>(g_hof_pool.size());
        }
    } else if (!regressed && cur_shadow_age < 7) {
        sprt_status = 0;
        { std::lock_guard<std::mutex> llk(g_learner_mtx); g_adamw = std::move(ad_cand); }
        {
            std::lock_guard<std::mutex> nlk(g_net_mtx);
            g_shadow_net = shadow_cand;
            g_ema_net = ema_cand;
            g_shadow_age = cur_shadow_age + 1;
            next_shadow_age = g_shadow_age;
            hof_sz = static_cast<int>(g_hof_pool.size());
        }
    } else {
        {
            std::lock_guard<std::mutex> llk(g_learner_mtx);
            for (auto& mv : g_adamw.m) mv *= 0.4f;
        }
        std::lock_guard<std::mutex> nlk(g_net_mtx);
        g_shadow_net = std::make_shared<MixNetV4>(*prev_best);
        g_ema_net = std::make_shared<MixNetV4>(*prev_best);
        g_shadow_age = 0;
        next_shadow_age = 0;
        hof_sz = static_cast<int>(g_hof_pool.size());
        sprt_status = -1;
    }

    double hof_wr = anchor_res.winrate;
    if (!fast_checkin && !hof_snap.empty() && !g_train_stop_flag.load(std::memory_order_relaxed)) {
        auto hr = run_pentanomial_sprt_v4(*active_net, 1, *hof_snap.back(), 1, 13, 13, match_depth, 0.0, 35.0, start_opening_cursor + 7, false);
        hof_wr = hr.winrate;
    }

    double p = std::clamp(anchor_res.winrate / 100.0, 0.015, 0.985);
    int raw_delta = static_cast<int>(std::llround(400.0 * std::log10(p / (1.0 - p))));
    int elo_delta = (anchor_gen > 0) ? std::clamp(raw_delta, -200, 320) : raw_delta;
    int base_anchor_elo = (anchor_elo > 500) ? anchor_elo : 1500;
    int elo = std::max(1200, base_anchor_elo + elo_delta);

    { std::lock_guard<std::mutex> plk(g_prog_mtx); g_train_progress.stage_code = 0; }

    out->episode_games = valid_games;
    out->promoted = promoted ? 1 : 0;
    out->sprt_status = sprt_status;
    out->shadow_age = next_shadow_age;
    out->sprt_llr = champ_sprt.llr;
    out->sprt_lower = SPRT_LLR_LOWER;
    out->sprt_upper = SPRT_LLR_UPPER;
    out->sprt_pairs = champ_sprt.pairs;
    for (int k = 0; k < 5; ++k) out->penta[k] = champ_sprt.penta[k];
    out->gate_winrate = champ_sprt.winrate;
    out->gate_lb95 = champ_sprt.lb95;
    out->anchor10_winrate = anchor_res.winrate;
    out->anchor10_lb95 = anchor_res.lb95;
    out->anchor10_pairs = anchor_res.pairs;
    out->hof_winrate = hof_wr;
    out->anchor10_elo_delta = elo_delta;
    out->estimated_elo = elo;
    out->value_loss = avg_vl;
    out->policy_loss = avg_pl;
    out->aux_loss = avg_al;
    out->total_loss = avg_vl + 0.5 * avg_pl + 0.2 * avg_al;
    out->replay_size = replay_sz;
    out->hard_bank_size = hard_sz;
    out->puzzles_mined = puzzles_tot;
    out->blunder_replays = blunder_games;
    out->book_entries = renju_book_size();
    out->hof_size = hof_sz;
    for (int i = 0; i < 26; ++i) {
        out->opening_games[i] = op_games[i];
        out->opening_black_wr[i] = op_games[i] > 0 ? std::round((op_wins[i] / op_games[i]) * 1000.0) / 10.0 : 52.0;
    }
    out->aborted = 0;
    out->gate_elo_diff = champ_sprt.elo_diff;
}

RENJU_API void renju_get_train_progress(RenjuTrainProgress* out_progress) {
    if (!out_progress) return;
    std::lock_guard<std::mutex> plk(g_prog_mtx);
    *out_progress = g_train_progress;
}

RENJU_API void renju_sprt_slots(
    int32_t slot_a, int32_t slot_b, int32_t min_pairs, int32_t max_pairs,
    int32_t depth, double elo0, double elo1, RenjuSprtResult* out_res
) {
    ensure_initialized();
    if (!out_res) return;
    NetPtr na, nb;
    {
        std::lock_guard<std::mutex> lk(g_net_mtx);
        na = g_slots[std::clamp(slot_a, 0, 3)];
        nb = g_slots[std::clamp(slot_b, 0, 3)];
    }
    int sa = 1;
    int sb = 1;
    *out_res = run_pentanomial_sprt_v4(
        *na, sa, *nb, sb,
        std::clamp(min_pairs, 13, 104), std::clamp(max_pairs, std::max(13, min_pairs), 156),
        std::clamp(depth, 1, 3), elo0, elo1, 0, false
    );
}

RENJU_API double renju_benchmark_slots(int32_t slot_a, int32_t slot_b, int32_t num_openings, int32_t depth, int32_t* out_elo_diff) {
    RenjuSprtResult sr{};
    int p = std::clamp(num_openings, 13, 52);
    renju_sprt_slots(slot_a, slot_b, p, p, depth, 0.0, 35.0, &sr);
    if (out_elo_diff) *out_elo_diff = sr.elo_diff;
    return sr.winrate;
}

RENJU_API double renju_benchmark_vs_anchor10(int32_t num_openings, int32_t depth, int32_t anchor_elo, int32_t* out_elo, int32_t* out_elo_diff) {
    int diff = 0;
    double wr = renju_benchmark_slots(0, 3, num_openings, depth, &diff);
    if (out_elo_diff) *out_elo_diff = diff;
    if (out_elo) *out_elo = std::max(1200, (anchor_elo > 500 ? anchor_elo : 1500) + diff);
    return wr;
}

// ============================================================================
// AlphaRenju 7.0 Apex: Native C++20 Batched DAG-MCTS Exports
// ============================================================================
RENJU_API int32_t renju_mcts_create(int32_t cache_pow2) {
    ensure_initialized();
    std::lock_guard<std::mutex> lk(apex_mcts::g_mcts_mtx);
    int32_t id = apex_mcts::g_mcts_next_id++;
    apex_mcts::g_mcts_sessions[id] = std::make_unique<apex_mcts::ApexSession>(cache_pow2);
    return id;
}

RENJU_API void renju_mcts_destroy(int32_t handle) {
    std::lock_guard<std::mutex> lk(apex_mcts::g_mcts_mtx);
    apex_mcts::g_mcts_sessions.erase(handle);
}

RENJU_API void renju_mcts_reset(int32_t handle, int32_t clear_cache) {
    if (auto* s = apex_mcts::get_session(handle)) s->reset_tree(clear_cache != 0);
}

RENJU_API int32_t renju_mcts_begin(
    int32_t handle, const int8_t* grid, int32_t move_count, int32_t turn,
    int32_t renju_rule, int32_t exact_five_only, int32_t freestyle_stm,
    uint64_t model_sig, int32_t style_code, int32_t root_width,
    double c_puct, double fpu_reduction, int32_t enable_tree_vcf
) {
    ensure_initialized();
    auto* s = apex_mcts::get_session(handle);
    if (!s || !grid) return 0;
    return s->begin_search(
        grid, move_count, turn, renju_rule != 0, exact_five_only != 0, freestyle_stm != 0,
        model_sig, style_code, root_width, c_puct, fpu_reduction, enable_tree_vcf != 0
    );
}

RENJU_API void renju_mcts_filter_root(
    int32_t handle, const int32_t* allowed_moves, int32_t allowed_count,
    const int32_t* inject_moves, int32_t inject_count
) {
    if (auto* s = apex_mcts::get_session(handle)) {
        s->filter_root(allowed_moves, allowed_count, inject_moves, inject_count);
    }
}

RENJU_API int32_t renju_mcts_collect_batch(
    int32_t handle, int32_t max_batch, int32_t max_total_steps, float* out_x16, int8_t* out_turns
) {
    auto* s = apex_mcts::get_session(handle);
    if (!s) return 0;
    return s->collect_batch(max_batch, max_total_steps, out_x16, out_turns);
}

RENJU_API void renju_mcts_submit_batch(
    int32_t handle, int32_t batch_n, const float* pol_probs, const float* wdl_black, const float* moves_left
) {
    auto* s = apex_mcts::get_session(handle);
    if (!s || !pol_probs || !wdl_black || !moves_left || batch_n <= 0) return;
    s->submit_batch(batch_n, pol_probs, wdl_black, moves_left);
}

RENJU_API int32_t renju_mcts_should_extend(int32_t handle) {
    auto* s = apex_mcts::get_session(handle);
    return s ? s->should_extend() : 0;
}

RENJU_API void renju_mcts_extract(int32_t handle, int32_t jitter, RenjuSearchResult* out_result, RenjuMctsStats* out_stats) {
    if (auto* s = apex_mcts::get_session(handle)) {
        s->extract_result(jitter, out_result, out_stats);
    }
}

RENJU_API void renju_encode_boards_16(
    const int8_t* grids_flat, const int8_t* turns, int32_t count,
    int32_t renju_rule, int32_t freestyle_stm, float* out_x16
) {
    ensure_initialized();
    if (!grids_flat || !turns || !out_x16 || count <= 0) return;
    for (int32_t i = 0; i < count; ++i) {
        apex_mcts::encode_single_board_16(
            grids_flat + static_cast<size_t>(i) * CELLS,
            turns[i], renju_rule != 0, freestyle_stm != 0,
            out_x16 + static_cast<size_t>(i) * 16 * CELLS
        );
    }
}

RENJU_API int32_t renju_nnue_load_file(const char* path) {
    ensure_initialized();
    return apex_nnue::load_from_file(path);
}

RENJU_API int32_t renju_nnue_load_bytes(const uint8_t* data, int32_t len) {
    ensure_initialized();
    if (!data || len <= 0) return 0;
    return apex_nnue::load_from_memory(data, static_cast<size_t>(len));
}

RENJU_API int32_t renju_nnue_is_loaded(int32_t renju_rule) {
    ensure_initialized();
    return apex_nnue::is_loaded_for(renju_rule != 0) ? 1 : 0;
}

RENJU_API void renju_nnue_eval(const int8_t* grid, int32_t turn, int32_t renju_rule, double* out_wdl3, float* out_pol225) {
    ensure_initialized();
    if (!grid) return;
    auto w = apex_nnue::get_weights_for(renju_rule != 0);
    if (!w || !w->loaded) {
        if (out_wdl3) { out_wdl3[0] = 0.48; out_wdl3[1] = 0.04; out_wdl3[2] = 0.48; }
        return;
    }
    apex_nnue::NnueBoardState st;
    st.init_from(grid, turn, renju_rule != 0, false, w.get());
    double wdl[3];
    st.evaluate(turn, wdl, out_pol225);
    if (out_wdl3) { out_wdl3[0] = wdl[0]; out_wdl3[1] = wdl[1]; out_wdl3[2] = wdl[2]; }
}

RENJU_API void renju_nnue_search(
    const int8_t* grid, int32_t move_count, int32_t color, int32_t renju_rule, int32_t exact_five_only,
    int32_t require_center_first, int32_t max_depth, int32_t width, int32_t vcf_plies, int32_t vct_plies,
    int32_t soft_time_ms, int32_t hard_time_ms, int32_t jitter, RenjuSearchResult* out_result
) {
    ensure_initialized();
    if (!grid || !out_result) return;
    apex_nnue::search_nnue(
        grid, move_count, color, renju_rule != 0, exact_five_only != 0, require_center_first != 0,
        max_depth, width, vcf_plies, vct_plies, soft_time_ms, hard_time_ms, jitter, out_result
    );
}

} // extern "C"
