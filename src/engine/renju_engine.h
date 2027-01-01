#pragma once

#include <stdint.h>

#ifdef _WIN32
#define RENJU_API __declspec(dllexport)
#else
#define RENJU_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// AlphaRenju 4.0 Architecture Constants (Rapfi MixNet-dwconv3x3 + KataGomo Aux)
//   - Shared Spatial Front-End:
//       * Pattern Codebook: 256 tactical tokens x 32 dims = 8,192
//       * Depthwise 3x3 Spatial Conv (dwconv3x3): 32 x 9 + 32 = 320
//       * Subtotal: 8,512
//   - Deep 2-Layer Residual Value Head + Moves-Left Aux Head:
//       * Input = 128 exact Renju/Sente features
//               + 128 4-quadrant dwconv3x3 pooled
//               + 32 global max-pooled dwconv3x3 peak
//               + 32 center/star dwconv3x3 pooled = 320
//       * 320 -> 224 (CReLU) -> 128 (CReLU) -> 3 (WDL) + 320->3 Skip + 128->1 MovesLeft
//       * Subtotal: 224*320 + 224 + 128*224 + 128 + 3*128 + 3 + 3*320 + 128 + 1 = 102,180
//   - Co-Located Spatial Policy Head + Threat-Ownership Aux Head:
//       * Input = 36 local square features + 32 dwconv3x3 cell tensor + 16 global ctx = 84
//       * 84 -> 128 (CReLU) -> 64 (CReLU) -> 1 Policy + 84->1 Skip + 64->1 ThreatOwn
//       * Subtotal: 128*84 + 128 + 64*128 + 64 + 64 + 1 + 84 + 64 + 1 = 19,350
//   - GRAND TOTAL: 130,042 float32 AVX2/FMA SIMD parameters!
//   - Tactical Solver: True Nagai/Allis df-pn Proof-Number VCF/VCT (up to 24 plies)
//   - Active Evolution: PUCT + KataGo PCR + Forced Playouts + Blunder Miner + UCB Openings
//   - Rigorous Gating: Fishtest Paired Pentanomial SPRT + Shadow EMA + Gen-10 Hard Audit
//   - Network Slots: 0=Champion, 1=Gen-0, 2=Rival, 3=Gen-(N-10) Anchor
// ============================================================================
#define RENJU_V4_CB_BUCKETS    256
#define RENJU_V4_CB_DIM        32
#define RENJU_V4_VAL_RAW_IN    128
#define RENJU_V4_VAL_IN        320
#define RENJU_V4_VAL_H1        224
#define RENJU_V4_VAL_H2        128
#define RENJU_V4_VAL_OUT       3
#define RENJU_V4_POL_LOCAL_IN  36
#define RENJU_V4_POL_SPAT_IN   32
#define RENJU_V4_POL_CTX_IN    16
#define RENJU_V4_POL_IN        84
#define RENJU_V4_POL_H1        128
#define RENJU_V4_POL_H2        64
#define RENJU_V4_WEIGHT_COUNT  130042

typedef struct {
    int32_t r;
    int32_t c;
    double win_prob;        // side-to-move expected score [0.005, 0.995]
    double policy_prior;    // learned Spatial Policy Head probability [0.0, 1.0]
    double threat_own;      // Auxiliary Threat-Ownership probability [0.0, 1.0]
    int32_t pv_len;
    int32_t pv_r[8];
    int32_t pv_c[8];
} RenjuCandidate;

typedef struct {
    int32_t best_r;
    int32_t best_c;
    double black_win_prob;  // expected Black score [0.005, 0.995]
    double wdl_black;       // P(Black wins)
    double wdl_draw;        // P(Draw)
    double wdl_white;       // P(White wins)
    double raw_val;         // [-1.0, 1.0] from Black's perspective
    double best_policy_prior;
    double est_moves_left;  // Auxiliary Moves-Left prediction (plies)
    int32_t book_hit;       // 1 if Canonical Opening Memory guided this move
    int32_t depth_reached;
    int64_t nodes;
    int32_t elapsed_ms;
    int32_t soft_budget_ms;
    int32_t hard_budget_ms;
    int32_t time_extended;  // 1 if search dynamically extended time on tactical instability
    int32_t status_code;    // 0=normal,1=win1,2=trap,3=vcf,4=dfpn_vct,5=winning,6=defending,7=book,8=no_moves
    int32_t pv_len;
    int32_t pv_r[16];
    int32_t pv_c[16];
    int32_t cand_count;
    RenjuCandidate candidates[5];
} RenjuSearchResult;

typedef struct {
    int32_t active;
    int32_t depth_reached;
    int64_t nodes;
    int32_t elapsed_ms;
    int32_t soft_budget_ms;
    int32_t hard_budget_ms;
    int32_t best_r;
    int32_t best_c;
} RenjuSearchLive;

typedef struct {
    int32_t r1;
    int32_t c1;
    int32_t r2;
    int32_t c2;
    int32_t kind;           // 1 = overline, 2 = four, 3 = live_three
} RenjuLineSegment;

typedef struct {
    int32_t forbidden_type; // 0, 1, 2, 3
    int32_t segment_count;
    RenjuLineSegment segments[8];
} RenjuForbiddenDetail;

typedef struct {
    int32_t move_index;
    double black_win_prob;
    double winrate_drop;
    int32_t best_r;
    int32_t best_c;
    int32_t missed_vcf;
    int32_t classification; // 0=book, 1=brilliant, 2=good, 3=inaccuracy, 4=mistake, 5=blunder
} RenjuMoveAnalysis;

typedef struct {
    int32_t episode_games;
    int32_t promoted;           // 1 ONLY when Champion SPRT PASS + Gen-10 Hard Audit PASS
    int32_t sprt_status;        // 1=PASS(H1), 0=INCONCLUSIVE(Shadow Kept), -1=FAIL(H0 Reset)
    int32_t shadow_age;         // Current consecutive Shadow accumulation cycles (0 after promo/reset)
    double sprt_llr;            // Fishtest Pentanomial Log-Likelihood Ratio [-2.944 .. +2.944]
    double sprt_lower;          // -2.944
    double sprt_upper;          // +2.944
    int32_t sprt_pairs;         // Total paired matches played in SPRT (games = pairs * 2)
    int32_t penta[5];           // Pentanomial paired counts: [LL, LD, DD/WL, WD, WW]
    double gate_winrate;        // Candidate EMA vs Champion winrate [0..100]
    double gate_lb95;           // Paired 95% lower confidence bound [0..100]
    double anchor10_winrate;    // vs Gen-(N-10) anchor (slot 3) [0..100]
    double anchor10_lb95;       // Paired 95% lower bound vs Gen-(N-10) [0..100]
    int32_t anchor10_pairs;     // Paired matches played against Gen-(N-10)
    double hof_winrate;         // vs Hall-of-Fame pool [0..100]
    int32_t anchor10_elo_delta; // Elo delta over Gen-(N-10) anchor
    int32_t estimated_elo;      // Cumulative rolling Elo = anchor_elo + anchor10_elo_delta
    double value_loss;          // WDL Cross-Entropy loss
    double policy_loss;         // Spatial Policy Cross-Entropy loss (PCR full-search targets)
    double aux_loss;            // Moves-Left + Threat-Ownership Auxiliary loss
    double total_loss;
    int32_t replay_size;
    int32_t hard_bank_size;     // Active Blunder & Surprise Bank size
    int32_t puzzles_mined;      // df-pn tactical puzzles injected this cycle
    int32_t blunder_replays;    // Self-play games launched directly from HardBank blunders
    int32_t book_entries;
    int32_t hof_size;
    int32_t opening_games[26];
    double opening_black_wr[26];
    int32_t aborted;            // 1 if stopped/interrupted mid-cycle (NEVER promotes or mutates weights!)
    int32_t gate_elo_diff;      // Paired SPRT Elo delta of Candidate EMA vs previous Champion
} RenjuTrainGenResult;

typedef struct {
    int32_t done_games;
    int32_t target_games;
    int32_t opening_idx;
    int32_t move_count;
    int32_t last_winner;
    int32_t stage_code;         // 0=idle, 1=puct_pcr_selfplay, 2=adamw_ema, 3=pentanomial_sprt, 4=anchor10_audit
    double last_val_loss;
    double last_pol_loss;
    double live_llr;
    int32_t live_pairs;
    int32_t hard_bank_size;
    int8_t preview_grid[225];
} RenjuTrainProgress;

typedef struct {
    int32_t pairs;
    int32_t penta[5];           // [LL, LD, DD/WL, WD, WW]
    double winrate;             // [0..100]
    double lb95;                // paired 95% lower bound [0..100]
    double llr;                 // Fishtest pentanomial LLR
    int32_t elo_diff;
    int32_t sprt_verdict;       // 1=H1 PASS, 0=INCONCLUSIVE, -1=H0 FAIL
} RenjuSprtResult;

// Lifecycle (search & training stop signals are strictly isolated!)
RENJU_API void renju_init(void);
RENJU_API void renju_clear_tt(void);
RENJU_API void renju_request_stop(void);
RENJU_API void renju_clear_stop(void);
RENJU_API void renju_request_train_stop(void);
RENJU_API void renju_clear_train_stop(void);

// Rules & Forbidden Moves (100% RIF 9.3 Faithful)
RENJU_API int32_t renju_get_forbidden_type(const int8_t* grid, int32_t r, int32_t c);
RENJU_API void renju_get_forbidden_detail(const int8_t* grid, int32_t r, int32_t c, RenjuForbiddenDetail* out_detail);
RENJU_API void renju_get_all_forbidden(const int8_t* grid, int8_t* out_map225);
RENJU_API void renju_get_all_forbidden_batch(const int8_t* grids_flat, int32_t count, int8_t* out_maps_flat, int32_t num_threads);
RENJU_API void renju_find_immediate_batch(const int8_t* grids_flat, const int8_t* turns, const int8_t* forbs_flat, int32_t count, int32_t renju_rule, int32_t* out_win, int32_t* out_block, int32_t* out_block_cnt);
RENJU_API int32_t renju_check_win(const int8_t* grid, int32_t r, int32_t c, int32_t color, int32_t renju_rule, int32_t exact_five_only, int32_t* out_r, int32_t* out_c);
RENJU_API int32_t renju_identify_opening(const int32_t* moves_r, const int32_t* moves_c, int32_t count);
RENJU_API int32_t renju_are_fifth_symmetrical(const int8_t* grid, int32_t r1, int32_t c1, int32_t r2, int32_t c2);
RENJU_API uint64_t renju_compute_hash(const int8_t* grid, int32_t turn, int32_t renju_rule);
RENJU_API uint64_t renju_compute_canonical_hash(const int8_t* grid, int32_t turn, int32_t renju_rule, int32_t* out_sym);

// AlphaRenju 4.0 MixNet-dwconv3x3 API (slot 0=Champion, 1=Gen-0, 2=Rival, 3=Gen-10 Anchor)
RENJU_API int32_t renju_v4_weight_count(void);
RENJU_API void renju_v4_init_gen0(int32_t slot, uint64_t seed);
RENJU_API void renju_v4_set_weights(int32_t slot, const float* flat_130042);
RENJU_API void renju_v4_get_weights(int32_t slot, float* flat_130042);
RENJU_API void renju_v4_eval_wdl(const int8_t* grid, int32_t move_count, int32_t turn, int32_t renju_rule, int32_t slot, double* out_wdl3);
RENJU_API double renju_eval_position(const int8_t* grid, int32_t move_count, int32_t turn, int32_t renju_rule, int32_t slot);
RENJU_API void renju_v4_get_value_sensitivity(int32_t slot, double* out_16_groups);
RENJU_API void renju_v4_get_policy_sensitivity(int32_t slot, double* out_12_groups);

// Hall-of-Fame Champion Pool (up to 12) & Canonical Opening Memory (up to 12,000)
RENJU_API void renju_hof_clear(void);
RENJU_API void renju_hof_push(const float* flat_130042);
RENJU_API int32_t renju_hof_size(void);
RENJU_API void renju_book_clear(void);
RENJU_API int32_t renju_book_size(void);
RENJU_API int32_t renju_book_export(uint64_t* out_keys, int32_t* out_best_pos, int32_t* out_visits, double* out_scores, int32_t max_entries);
RENJU_API void renju_book_import(const uint64_t* keys, const int32_t* best_pos, const int32_t* visits, const double* scores, int32_t count);
RENJU_API void renju_book_merge(const uint64_t* keys, const int32_t* best_pos, const int32_t* visits, const double* scores, int32_t count);
RENJU_API int32_t renju_book_lookup(const int8_t* grid, int32_t turn, int32_t renju_rule, int32_t* out_pos, double* out_score, int32_t* out_visits);
RENJU_API void renju_book_record(const int8_t* grid, int32_t turn, int32_t renju_rule, int32_t pos, double score);

// Clock-Aware Deep Search & df-pn Tactical Solvers
RENJU_API void renju_search(
    const int8_t* grid,
    int32_t move_count,
    int32_t color,
    int32_t renju_rule,
    int32_t require_center_first,
    int32_t max_depth,
    int32_t width,
    int32_t vcf_plies,
    int32_t vct_plies,
    int32_t soft_time_ms,
    int32_t hard_time_ms,
    int32_t style_code,      // 0=balanced, 1=sharp(proactive aggro), 2=solid, 3=trap, 4=gen0
    int32_t net_slot,        // 0=champion, 1=gen0, 2=rival, 3=anchor10
    int32_t jitter,
    RenjuSearchResult* out_result
);

RENJU_API void renju_get_search_live(RenjuSearchLive* out_live);

RENJU_API int32_t renju_solve_vcf(
    const int8_t* grid,
    int32_t attacker,
    int32_t renju_rule,
    int32_t max_plies,
    int32_t max_nodes,
    int32_t* out_pv_r,
    int32_t* out_pv_c,
    int32_t max_pv
);

RENJU_API int32_t renju_solve_dfpn_vct(
    const int8_t* grid,
    int32_t attacker,
    int32_t renju_rule,
    int32_t max_plies,
    int32_t max_nodes,
    int32_t* out_pv_r,
    int32_t* out_pv_c,
    int32_t max_pv
);

RENJU_API int32_t renju_get_tactical_hotspots(
    const int8_t* grid,
    int32_t color,
    int32_t renju_rule,
    int32_t* out_pos,
    int32_t max_out
);

// ============================================================================
// AlphaRenju 7.0 Apex: Native C++20 Batched DAG-MCTS + 8-Fold Canonical Cache
//   + 0/1/2-Ply Subtree Reuse + KataGo Dynamic FPU + LCB + Tree-Internal VCF
//   + Bit-Exact 16-Channel Encoder + 40-Ply Exact-Five-Aware df-pn VCT
// ============================================================================
typedef struct {
    int32_t root_visits;
    int32_t reused_visits;
    int32_t cache_hits;
    int32_t cache_misses;
    int32_t vcf_probes;
    int32_t vcf_terminals;
    int32_t max_tree_depth;
    int32_t total_nodes;
} RenjuMctsStats;

RENJU_API int32_t renju_mcts_create(int32_t cache_pow2);
RENJU_API void renju_mcts_destroy(int32_t handle);
RENJU_API void renju_mcts_reset(int32_t handle, int32_t clear_cache);

RENJU_API int32_t renju_mcts_begin(
    int32_t handle,
    const int8_t* grid,
    int32_t move_count,
    int32_t turn,
    int32_t renju_rule,
    int32_t exact_five_only,
    int32_t freestyle_stm,
    uint64_t model_sig,
    int32_t style_code,
    int32_t root_width,
    double c_puct,
    double fpu_reduction,
    int32_t enable_tree_vcf
);

RENJU_API void renju_mcts_filter_root(
    int32_t handle,
    const int32_t* allowed_moves,
    int32_t allowed_count,
    const int32_t* inject_moves,
    int32_t inject_count
);

RENJU_API int32_t renju_mcts_collect_batch(
    int32_t handle,
    int32_t max_batch,
    int32_t max_total_steps,
    float* out_x16,
    int8_t* out_turns
);

RENJU_API void renju_mcts_submit_batch(
    int32_t handle,
    int32_t batch_n,
    const float* pol_probs,
    const float* wdl_black,
    const float* moves_left
);

RENJU_API int32_t renju_mcts_should_extend(int32_t handle);

RENJU_API void renju_mcts_extract(
    int32_t handle,
    int32_t jitter,
    RenjuSearchResult* out_result,
    RenjuMctsStats* out_stats
);

RENJU_API void renju_encode_boards_16(
    const int8_t* grids_flat,
    const int8_t* turns,
    int32_t count,
    int32_t renju_rule,
    int32_t freestyle_stm,
    float* out_x16
);

RENJU_API int32_t renju_solve_vcf_ex(
    const int8_t* grid,
    int32_t attacker,
    int32_t renju_rule,
    int32_t exact_five_only,
    int32_t max_plies,
    int32_t max_nodes,
    int32_t* out_pv_r,
    int32_t* out_pv_c,
    int32_t max_pv
);

RENJU_API int32_t renju_solve_dfpn_vct_ex(
    const int8_t* grid,
    int32_t attacker,
    int32_t renju_rule,
    int32_t exact_five_only,
    int32_t max_plies,
    int32_t max_nodes,
    int32_t* out_pv_r,
    int32_t* out_pv_c,
    int32_t max_pv
);

// AlphaRenju 7.0 ApexNNUE-v7: Clean-Room Incremental 4-Dir Line-Pattern NNUE (~10 us/eval!)
RENJU_API int32_t renju_nnue_load_file(const char* path);
RENJU_API int32_t renju_nnue_load_bytes(const uint8_t* data, int32_t len);
RENJU_API int32_t renju_nnue_is_loaded(int32_t renju_rule);
RENJU_API void renju_nnue_eval(const int8_t* grid, int32_t turn, int32_t renju_rule, double* out_wdl3, float* out_pol225);
RENJU_API void renju_nnue_search(
    const int8_t* grid,
    int32_t move_count,
    int32_t color,
    int32_t renju_rule,
    int32_t exact_five_only,
    int32_t require_center_first,
    int32_t max_depth,
    int32_t width,
    int32_t vcf_plies,
    int32_t vct_plies,
    int32_t soft_time_ms,
    int32_t hard_time_ms,
    int32_t jitter,
    RenjuSearchResult* out_result
);

// Game Analysis
RENJU_API int32_t renju_analyze_game(
    const int32_t* moves_r,
    const int32_t* moves_c,
    const int32_t* moves_color,
    int32_t move_count,
    int32_t renju_rule,
    int32_t depth,
    int32_t time_per_move_ms,
    RenjuMoveAnalysis* out_list
);

// Active Evolution Engine 4.0 (PUCT+PCR + Blunder Miner + Shadow EMA + Pentanomial SPRT)
RENJU_API void renju_learner_reset(void);
RENJU_API void renju_shadow_reset(void);
RENJU_API int32_t renju_learner_buffer_size(void);
RENJU_API int32_t renju_hard_bank_size(void);

// Teacher-Student Distillation helpers (supports KataGomo 73M Renju batch distillation!)
RENJU_API double renju_v4_distill_game(
    const int32_t* moves_r,
    const int32_t* moves_c,
    const int32_t* moves_color,
    const double* teacher_wdl_b,
    const double* teacher_wdl_d,
    const double* teacher_wdl_w,
    int32_t move_count,
    int32_t winner_color,
    int32_t renju_rule,
    double lr,
    int32_t grad_steps
);

RENJU_API void renju_v4_distill_batch(
    const int8_t* grids_flat,
    const int32_t* turns,
    const float* wdl_black3,
    const int32_t* pol_pos10,
    const float* pol_prob10,
    int32_t count,
    double lr,
    int32_t grad_steps,
    int32_t record_book,
    int32_t num_threads,
    double* out_val_loss,
    double* out_pol_loss,
    double* out_aux_loss
);

RENJU_API void renju_v4_distill_batch_rule(
    const int8_t* grids_flat,
    const int32_t* turns,
    const float* wdl_black3,
    const int32_t* pol_pos10,
    const float* pol_prob10,
    int32_t count,
    int32_t renju_rule,
    double lr,
    int32_t grad_steps,
    int32_t record_book,
    int32_t num_threads,
    double* out_val_loss,
    double* out_pol_loss,
    double* out_aux_loss
);

RENJU_API void renju_v4_eval_distill_batch(
    int32_t slot,
    const int8_t* grids_flat,
    const int32_t* turns,
    const float* wdl_black3,
    const int32_t* pol_pos10,
    const float* pol_prob10,
    int32_t count,
    double* out_val_ce,
    double* out_pol_ce,
    double* out_top1_acc,
    double* out_top3_acc
);

RENJU_API void renju_v4_eval_distill_batch_rule(
    int32_t slot,
    const int8_t* grids_flat,
    const int32_t* turns,
    const float* wdl_black3,
    const int32_t* pol_pos10,
    const float* pol_prob10,
    int32_t count,
    int32_t renju_rule,
    double* out_val_ce,
    double* out_pol_ce,
    double* out_top1_acc,
    double* out_top3_acc
);

// Anti-Forgetting 73M Golden Anchor Reservoir (mixed 35% into every evolution AdamW mini-batch!)
RENJU_API int32_t renju_v4_load_anchor_batch(
    const int8_t* grids_flat,
    const int32_t* turns,
    const float* wdl_black3,
    const int32_t* pol_pos10,
    const float* pol_prob10,
    int32_t count,
    int32_t num_threads
);
RENJU_API int32_t renju_v4_anchor_size(void);

RENJU_API double renju_learn_from_game(
    const int32_t* moves_r,
    const int32_t* moves_c,
    const int32_t* moves_color,
    const double* search_vals_black,
    int32_t move_count,
    int32_t winner_color,
    int32_t renju_rule,
    double lr,
    int32_t enable_gate,
    int32_t is_human_game,
    int32_t* out_promoted,
    double* out_pol_loss
);

RENJU_API void renju_train_generation(
    int32_t num_games,
    int32_t search_depth,       // 1=fast PCR, 2=standard PUCT+PCR, 3=deep overnight PUCT+PCR+VCT
    double lr,
    double eps,                 // controls PUCT Dirichlet root noise weight & exploration temperature
    int32_t num_threads,
    int32_t start_opening_cursor,
    int32_t enable_gate,        // 1=Fishtest Pentanomial SPRT + Gen-10 Hard Audit
    int32_t anchor_gen,
    int32_t anchor_elo,
    int32_t enforce_anchor_win,
    int32_t strict_tier,        // 0=competitive SPRT (+5..+35 nElo), 1=tournament SPRT (+10..+45 nElo)
    const int32_t* opening_games_in,
    const double* opening_bwr_in,
    RenjuTrainGenResult* out_result
);

RENJU_API void renju_get_train_progress(RenjuTrainProgress* out_progress);

// Rigorous Pentanomial SPRT & Benchmark APIs
RENJU_API void renju_sprt_slots(
    int32_t slot_a,
    int32_t slot_b,
    int32_t min_pairs,
    int32_t max_pairs,
    int32_t depth,
    double elo0,
    double elo1,
    RenjuSprtResult* out_res
);

RENJU_API double renju_benchmark_slots(int32_t slot_a, int32_t slot_b, int32_t num_openings, int32_t depth, int32_t* out_elo_diff);
RENJU_API double renju_benchmark_vs_anchor10(int32_t num_openings, int32_t depth, int32_t anchor_elo, int32_t* out_elo, int32_t* out_elo_diff);

#ifdef __cplusplus
}
#endif
