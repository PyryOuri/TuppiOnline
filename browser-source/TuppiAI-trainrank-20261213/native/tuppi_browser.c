/* Versioned browser adapter. The canonical Python engine remains the oracle.
 * One worker owns this module. Public methods validate actions before the
 * fast core; private hands never need to cross the worker's UI boundary. */
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "tuppi_core.h"
#include "tuppi_mlp.h"
#include "tuppi_parallel.h"
#include "tuppi_dan.h"
#include "tuppi_prof.h"

typedef struct TcEnv TcEnv;
TcEnv *tc_env_new(int n, uint64_t seed);
void tc_env_free(TcEnv *e);
void tc_env_set_encoder(TcEnv *e, int encoder);
void tc_env_set_equity(TcEnv *e, const double *equity);
void tc_env_set_options(TcEnv *e, double random_start, int single_deal);
void tc_env_set_team_rollout(TcEnv *e, const TcMlp *m);
void tc_env_set_exact_speed(TcEnv *e, int enabled);
void tc_env_set_belief(TcEnv *e, const TcMlp *m, int mult, double temperature, double eps, int all_seats);
void tc_env_set_belief_humans(TcEnv *e, int mask, double temperature, double eps);
int tc_lite_net_applies(const TcObs *o, int tricks, int rami_tricks);
int tc_lite_net_h(const TcMlp *m, const double *equity, const TcObs *o, int action,
                 int layouts, int mult, int human_mask, double temperature, double eps,
                 uint64_t *gate_rng, uint64_t *belief_rng);
void tc_env_set_sooli(TcEnv *e, int belief, int return_pi, int play_heur, double lambda);
int tc_search_values(TcEnv *e, const TcMlp *m, const TcObs *o, const int32_t *actions,
                     int k, int w, int dd_left, uint64_t *rng, double *out);
int tc_search_world_values(TcEnv *e, const TcMlp *m, const TcObs *o, const int32_t *actions,
                           int k, int w, int dd_left, uint64_t *rng, double *mean, double *out);
void tc_set_showing_fix(int on);
void tc_set_rollout_chunk(int n);
void tc_set_belief_lanes(int lanes);
void tc_belief_profile(double *seconds, long *counts, int reset);
int tc_belief_counters(double *out, int reset);
void tc_set_dedup_worlds(int on);
void tc_set_world_capture(TcDeal *buf, int cap);
int tc_env_copy_settings(TcEnv *dst, const TcEnv *src);

static TcDeal game;
static int hand_order[4][14], hand_count[4];
/* Roles: 0 rollouts (VRPO1), 1 anchor (VRPO3), 2 the Heidi 1.2 network.
 * Modes 5 and 6 read role 0 as the small play-out/likelihood network and
 * role 2 as the anchor (training/SEARCH_SPEC.md section 2). */
static TcMlp *models[3];
static TcEnv *envs[4];
static uint64_t rngs[4];
static int sooli_modes[4], worlds = 128;
static double last_values[TC_NUM_ACTIONS_V2];
static int last_ids[TC_NUM_ACTIONS_V2], last_count;
/* Additive API: old callers keep the original controller and 3-word context. */
static int bot_mode, human_mask;
/* Mode 3 is mode 1 on role 2 (Nelli 1.1); mode 4 is mode 2 with role 2 as
 * the anchor only (Heidi 1.2). */
static int lite_mode(int mode) { return mode == 1 || mode == 3 || mode == 8; }
static int pib_mode(int mode) { return mode == 2 || mode == 4; }
/* Modes 5 and 6: the tested look-ahead around the anchor (role 2); role 0
 * plays the play-outs to the end of the deal (no solver tail) and scores the
 * worlds' play inference. 5: 64 worlds, 2 standard errors in every phase;
 * 6: 16 worlds, 2, 2, 1, 0 standard errors for bids, tricks 1-4, 5-9, 10-13. */
/* Mode 7 (RC2c) is mode 5 plus two extra searches in card play (choose_rc2c);
 * mode 8 (RC1 v2) is mode 3's lite C1H bot plus the endgame look-ahead of
 * tb_look_choose in tricks 10-13. Both read role 0 (the small network: play-outs
 * and play inference) and role 2 (vrpo4sym_v1). */
static int sym_mode(int mode) { return mode == 5 || mode == 6 || mode == 7; }
static int sym_worlds(int mode) { return mode == 6 ? 16 : 64; }
/* The searches' environment as in modes 5 and 6 (play inference on role 0, sooli
 * by the heuristics). */
static int sym_env(int mode) { return sym_mode(mode) || mode == 8; }
/* Game slots per seat a mode's largest search needs (4 candidates). */
static int sym_slots(int mode) { return mode == 7 ? 4 * 256 : sym_env(mode) ? 4 * sym_worlds(mode) : 0; }
/* Play inference reads the other seats' moves (people's loosely). */
static int infer_mode(int mode) { return pib_mode(mode) || sym_env(mode); }
/* The anchor: the keep rule's network for bids and play, the anchor-only bid
 * and the lite policy. Role 2 in modes 3 and 4, role 1 otherwise. */
static TcMlp *anchor_for(int mode) { return models[mode >= 3 ? 2 : 1]; }
/* The likelihood model: play inference (modes 2 and 4) and the safety net's
 * belief (modes 1 and 3, the lite policy's own network). Role 2 in mode 3
 * only; Heidi 1.2 keeps role 1 here. Rollouts always use models[0]. */
static TcMlp *likelihood_for(int mode) { return models[sym_env(mode) ? 0 : mode == 3 ? 2 : 1]; }
/* The lite safety net's belief: the likelihood model, except role 2 in mode 8
 * (as mode 3; its environment's play inference is role 0). */
static TcMlp *net_model_for(int mode) { return mode == 8 ? models[2] : likelihood_for(mode); }
static TcMlp *anchor_model(void) { return anchor_for(bot_mode); }
static TcMlp *likelihood_model(void) { return likelihood_for(bot_mode); }
/* Every network a mode reads is loaded (role 0 is required by tb_configure). */
static int mode_ready(int mode) {
  return models[0] && anchor_for(mode) && likelihood_for(mode) && net_model_for(mode) && 26 * worlds >= sym_slots(mode);
}
/* 0: searched bids (the default); 1: the anchor's bid in the show phase. */
static int bid_mode;
static uint64_t gate_rngs[4], belief_rngs[4];
/* Mode 8's look-ahead cursor (context words 7 and 8), separate from the lite
 * bot's sooli and safety-net cursors; it starts as tb_configure's search cursor. */
static uint64_t look_rngs[4];
static uint64_t look_initial(int seat) { return (uint64_t)(2 * seat) * 2654435761ULL + 1; }
/* Mode 8's root-only suit averaging (Nelli 1.8, 8 December 2026): 0 off (Nelli 1.6 / 1.7),
 * 2 Sym2. tb_configure and tb_configure_bot reset it; tb_configure_sym sets it. */
static int look_sym;
static double match_equity[50];
/* Dan is an additive explicit entry point; modes 0-4 and their context
 * formats remain unchanged. The caller owns proposal/commit of Dan state. */
static TcEnv *dan_envs[4];
static int dan_env_worlds[4];

static void set_sooli(int seat, int mode);
static void coach_free(void);
int tb_configure_sooli_search(int w, double margin, double z);
int tb_configure_sooli_play(int w, int kinds, long budget, int mode_rami, int mode_return, double lambda);
int tb_configure_early_search(const double *p, int n);
int tb_configure_early_pair(const double *a, const double *b, int n);
int tb_configure_early_search8(const double *p, int n);
int tb_configure_early_pair8(const double *a, const double *b, int n);
int tb_configure_early_search13(const double *p, int n);
int tb_configure_early_pair13(const double *a, const double *b, int n);
enum { EARLY_PARAMS = 9, EARLY_STATS = 12 };

int tb_api_version(void) { return 1; }

int tb_load_model(int role, int in_dim, int width, int blocks, int encoder,
                  int count, const float *params) {
  if (role < 0 || role > 2 || width < 1 || width > 1024 || blocks < 0 || blocks > 8 ||
      encoder < 1 || encoder > 2 || in_dim != tc_feature_dim_v(encoder) || !params) return -1;
  int expected = width * in_dim + width + blocks * (2 * width * width + 4 * width)
                 + 2 * width + TC_NUM_ACTIONS * width + TC_NUM_ACTIONS;
  if (count != expected) return -2;
  /* Reloading models would invalidate existing environment pointers. */
  if (envs[0]) return -3;
  TcMlp *model = tc_mlp_new(in_dim, width, blocks, TC_NUM_ACTIONS, encoder, params);
  if (!model) return -4;
  tc_mlp_free(models[role]); models[role] = model;
  return 0;
}

int tb_configure(int n_worlds, const double *equity) {
  if (!models[0] || (!models[1] && !models[2]) || !equity || n_worlds < 1 || n_worlds > 1024 ||
      (n_worlds > 128 && n_worlds % 128)) return -1;
  worlds = n_worlds;
  bot_mode = 0; human_mask = 0; bid_mode = 0; look_sym = 0;
  memcpy(match_equity, equity, sizeof match_equity);
  tc_set_showing_fix(1);
#ifdef __EMSCRIPTEN__
  /* Exact in WASM (row-independent kernel): each repeated world is played once
   * and its value added once per copy, in order. The hosted library keeps it off. */
  tc_set_dedup_worlds(1);
#endif
  for (int s = 0; s < 4; ++s) {
    if (dan_envs[s]) tc_env_free(dan_envs[s]);
    dan_envs[s] = NULL; dan_env_worlds[s] = 0;
    if (envs[s]) tc_env_free(envs[s]);
    envs[s] = tc_env_new(worlds * 26, (uint64_t)(2 * s));
    if (!envs[s]) return -2;
    tc_env_set_encoder(envs[s], tc_mlp_encoder(models[0]));
    tc_env_set_equity(envs[s], equity);
    tc_env_set_options(envs[s], 0, 1);
    tc_env_set_team_rollout(envs[s], NULL);
    tc_env_set_exact_speed(envs[s], 1);
    rngs[s] = (uint64_t)(2 * s) * 2654435761ULL + 1;
    look_rngs[s] = look_initial(s);
    sooli_modes[s] = 0;
  }
  last_count = 0;
  return 0;
}

/* 0: unchanged search; 1: Heidi 0.5 / Nelli 1.0 (C1H); 2: Heidi 1.0 / 1.1
 * (PIB4 humans); 3: Nelli 1.1 (mode 1 on role 2); 4: Heidi 1.2 (mode 2 with
 * role 2 as the anchor only; likelihood role 1); 5 and 6: the look-ahead of
 * choose_sym (anchor role 2, play-outs and likelihood role 0). Modes 0-2 need
 * role 1, mode 3 role 2, mode 4 roles 1 and 2, modes 5 and 6 roles 0 and 2
 * and tb_configure worlds of at least 10 (64 for mode 5: 26 * worlds slots).
 * 7: RC2c (Heidi, mode 5 plus choose_rc2c's searches; roles 0 and 2, worlds of
 * at least 40 for 256-world searches); 8: RC1 v2 (Nelli, mode 3 plus
 * tb_look_choose in tricks 10-13; roles 0 and 2, worlds of at least 10). */
int tb_configure_bot(int mode, int people) {
  if (mode < 0 || mode > 8 || people < 0 || people > 15 || !envs[0] || !mode_ready(mode)) return -1;
  bot_mode = mode; human_mask = people; bid_mode = 0; look_sym = 0;
  const int pib = infer_mode(mode);
  for (int s = 0; s < 4; ++s) {
    tc_env_set_belief(envs[s], pib ? likelihood_model() : NULL, pib ? 4 : 0, 2.0, 0.5, 1);
    tc_env_set_belief_humans(envs[s], pib ? people & ~(1 << s) : 0, 4.0, 0.8);
    /* The play-out sooli settings follow the mode (a pure function of the
     * seat's persistent sooli mode in modes 0-4, so unchanged for them). */
    set_sooli(s, sooli_modes[s]);
    if (lite_mode(mode)) rngs[s] = UINT64_C(0x9E3779B97F4A7C15) * (s + 1);
    look_rngs[s] = look_initial(s);
    gate_rngs[s] = UINT64_C(0x5AFE0000) + s;
    belief_rngs[s] = UINT64_C(0xBE11EF00) + s;
  }
  return 0;
}

/* Search profile is explicit; execution backend never changes it. The old
 * configure_bot API retains PIB4 for existing callers and fixtures. The
 * threaded build keeps lanes - 1 workers for scoring and rollouts until
 * tb_dispose; the single build has none. */
int tb_configure_inference(int mult, int lanes) {
  if (!infer_mode(bot_mode) || (mult != 4 && mult != 8) || (sym_env(bot_mode) && mult != 4) ||
      lanes < 1 || lanes > 4) return -1;
  tc_set_belief_lanes(lanes);
  tc_parallel_start(lanes);
  for (int s = 0; s < 4; ++s)
    tc_env_set_belief(envs[s], likelihood_model(), mult, 2.0, 0.5, 1);
  return 0;
}

/* Seat ownership may change online. This must not reset a controller cursor
 * or its persistent sooli setting. */
int tb_set_human_seats(int people) {
  if (people < 0 || people > 15 || !envs[0]) return -1;
  human_mask = people;
  for (int s = 0; s < 4; ++s)
    tc_env_set_belief_humans(envs[s], infer_mode(bot_mode) ? people & ~(1 << s) : 0, 4.0, 0.8);
  return 0;
}

/* Bid profile of Heidi 1.0 (Heidi fast plan, Stage 3). Mode 0 searches the
 * show phase as before. Mode 1 takes the anchor's bid there: the argmax of
 * its logits over the legal bids with tb_choose's tie rule, no search, no RNG
 * draw and no values recorded; every other phase is unchanged. Off unless a
 * caller sets it; saves record it so a game never changes mode. */
int tb_configure_bids(int mode) {
  if (mode < 0 || mode > 1 || (mode == 1 && !pib_mode(bot_mode))) return -1;
  bid_mode = mode;
  return 0;
}

static int anchor_index(const TcObs *obs, const int *ids, int k) {
  const TcMlp *model = anchor_model();
  uint8_t features[2048]; float logits[TC_NUM_ACTIONS];
  tc_encode_v(obs, features, tc_mlp_encoder(model));
  tc_mlp_forward(model, features, 1, logits);
  int anchor = 0;
  for (int i = 1; i < k; ++i) if (logits[ids[i]] > logits[ids[anchor]]) anchor = i;
  return anchor;
}

int tb_belief_profile(double *out, int reset) {
  if (!out) return -1;
  long counts[2];
  tc_belief_profile(out, counts, reset);
  out[5] = (double)counts[0]; out[6] = (double)counts[1];
  return 0;
}

/* Exact work counters; returns how many were written. */
int tb_belief_counters(double *out, int reset) { return out ? tc_belief_counters(out, reset) : -1; }

void tb_dispose(void) {
  for (int s = 0; s < 4; s++) {
    if (dan_envs[s]) tc_env_free(dan_envs[s]);
    dan_envs[s] = NULL; dan_env_worlds[s] = 0;
  }
  tc_parallel_stop();
  for (int s = 0; s < 4; s++) { if (envs[s]) tc_env_free(envs[s]); envs[s] = NULL; }
  for (int role = 0; role < 3; role++) { tc_mlp_free(models[role]); models[role] = NULL; }
  tb_configure_sooli_search(0, 0, 0);
  tb_configure_sooli_play(0, 0, 0, 0, 0, 0);
  { const double off[EARLY_PARAMS] = {0}; tb_configure_early_search(off, EARLY_PARAMS); tb_configure_early_pair(off, off, EARLY_PARAMS);
    tb_configure_early_search8(off, EARLY_PARAMS); tb_configure_early_pair8(off, off, EARLY_PARAMS);
    tb_configure_early_search13(off, EARLY_PARAMS); tb_configure_early_pair13(off, off, EARLY_PARAMS); }
  coach_free();
  last_count = 0;
}

int tb_init(const int32_t *cards, int dealer, int score0, int score1) {
  if (!cards || dealer < 0 || dealer > 3 || score0 < 0 || score1 < 0 ||
      score0 >= 52 || score1 >= 52 || score0 % 4 || score1 % 4 || (score0 && score1)) return -1;
  uint64_t hands[4] = {0}, seen = 0;
  for (int i = 0; i < 52; ++i) {
    int c = cards[i];
    if (c < 0 || c >= 52 || (seen & (1ULL << c))) return -2;
    seen |= 1ULL << c; hands[i / 13] |= 1ULL << c;
  }
  tc_deal_init_v(&game, hands, dealer, score0, score1, 3);
  for (int s = 0; s < 4; ++s) {
    hand_count[s] = 13;
    for (int i = 0; i < 13; ++i) hand_order[s][i] = cards[s * 13 + i];
  }
  last_count = 0;
  return 0;
}

int tb_legal(int seat, int32_t *out) {
  if (seat < 0 || seat > 3 || !out || game.phase == TC_PH_DONE) return 0;
  if (game.phase != TC_PH_SHOW && game.cur != seat) return 0;
  TcObs obs; tc_observe(&game, seat, &obs);
  int legal[TC_NUM_ACTIONS_V2], k = tc_legal_obs(&obs, legal), n = 0;
  if (game.phase == TC_PH_SOOLI_OFFER) { memcpy(out, legal, sizeof(int) * k); return k; }
  /* Canonical PlayerObservation retains the explicit deal's hand order.
   * It affects tie-breaking and per-action rollout RNG assignment. */
  for (int contract = 0; contract < (game.phase == TC_PH_SHOW ? 2 : 1); ++contract)
    for (int i = 0; i < hand_count[seat]; ++i) {
      int id = hand_order[seat][i];
      if (game.phase == TC_PH_SHOW) id += 52 + 52 * contract;
      else if (game.phase == TC_PH_SOOLI_GIVE || game.phase == TC_PH_SOOLI_RETURN) id += TC_ACT_EXCHANGE;
      for (int j = 0; j < k; ++j) if (legal[j] == id) out[n++] = id;
    }
  return n;
}

int tb_apply(int action) {
  int ids[TC_NUM_ACTIONS_V2], k = tc_legal(&game, ids), legal = 0;
  for (int i = 0; i < k; ++i) if (ids[i] == action) legal = 1;
  if (!legal) return -1;
  int phase = game.phase, actor = game.cur;
  int result = tc_apply(&game, action);
  if (result == 0 && phase != TC_PH_SHOW && phase != TC_PH_SOOLI_OFFER) {
    int card = action >= TC_ACT_EXCHANGE ? action - TC_ACT_EXCHANGE : action;
    int position = -1;
    for (int i = 0; i < hand_count[actor]; ++i) if (hand_order[actor][i] == card) position = i;
    if (position < 0) return -2;
    for (int i = position; i + 1 < hand_count[actor]; ++i) hand_order[actor][i] = hand_order[actor][i + 1];
    --hand_count[actor];
    if (phase == TC_PH_SOOLI_GIVE || phase == TC_PH_SOOLI_RETURN) {
      int receiver = (actor + 2) % 4;
      hand_order[receiver][hand_count[receiver]++] = card;
    }
  }
  return result;
}

int tb_state(int field) {
  uint8_t after[2] = {game.score[0], game.score[1]};
  int terminal = 0;
  if (game.phase == TC_PH_DONE)
    terminal = tc_next_score(game.score, game.winner_team, game.points, after);
  const int fields[] = {game.phase, game.cur, game.dealer, game.contract, game.declarer,
    game.n_shows, game.n_played, game.team_tricks[0], game.team_tricks[1],
    after[0], after[1], game.points, game.winner_team, game.soolaaja, game.trick_size,
    terminal, game.given, game.returned};
  return field >= 0 && field < (int)(sizeof fields / sizeof *fields) ? fields[field] : -999;
}

int tb_hand(int seat, int32_t *out) {
  if (seat < 0 || seat > 3 || !out) return -1;
  memcpy(out, hand_order[seat], sizeof(int) * hand_count[seat]);
  return hand_count[seat];
}

int tb_history(int32_t *cards, int32_t *seats) {
  for (int i = 0; i < game.n_played; ++i) { cards[i] = game.play_card[i]; seats[i] = game.play_seat[i]; }
  return game.n_played;
}

int tb_bids(int32_t *cards, int32_t *seats, int32_t *contracts) {
  if (game.phase == TC_PH_SHOW) return 0;
  for (int i = 0; i < game.n_shows; ++i) {
    cards[i] = game.show_card[i]; seats[i] = game.show_seat[i]; contracts[i] = game.show_contract[i];
  }
  return game.n_shows;
}

static void set_sooli(int seat, int mode) {
  /* Modes 5 and 6 never search a sooli decision: their play-outs draw worlds
   * without a sooli belief and play sooli tricks by the heuristics. */
  if (sym_env(bot_mode)) tc_env_set_sooli(envs[seat], 0, 0, 1, 0);
  else tc_env_set_sooli(envs[seat], mode ? 17 : 0, 0, mode == 1, mode ? 0.3 : 0);
  sooli_modes[seat] = mode;
}

uint32_t tb_context(int seat, int field) {
  if (seat < 0 || seat > 3) return 0;
  switch (field) {
    case 0: return (uint32_t)rngs[seat];
    case 1: return (uint32_t)(rngs[seat] >> 32);
    case 2: return (uint32_t)sooli_modes[seat];
    case 3: return (uint32_t)gate_rngs[seat];
    case 4: return (uint32_t)(gate_rngs[seat] >> 32);
    case 5: return (uint32_t)belief_rngs[seat];
    case 6: return (uint32_t)(belief_rngs[seat] >> 32);
    case 7: return (uint32_t)look_rngs[seat];
    case 8: return (uint32_t)(look_rngs[seat] >> 32);
    default: return 0;
  }
}
int tb_restore_context(int seat, uint32_t lo, uint32_t hi, int mode) {
  if (seat < 0 || seat > 3 || !envs[seat] || mode < 0 || mode > 2) return -1;
  rngs[seat] = (uint64_t)lo | ((uint64_t)hi << 32); set_sooli(seat, mode); return 0;
}
/* Mode 8 only: the look-ahead cursor (context words 7 and 8). */
int tb_restore_look_context(int seat, uint32_t lo, uint32_t hi) {
  if (seat < 0 || seat > 3 || bot_mode != 8) return -1;
  look_rngs[seat] = (uint64_t)lo | ((uint64_t)hi << 32);
  return 0;
}
int tb_restore_net_context(int seat, uint32_t glo, uint32_t ghi, uint32_t blo, uint32_t bhi) {
  if (seat < 0 || seat > 3 || !lite_mode(bot_mode)) return -1;
  gate_rngs[seat] = (uint64_t)glo | ((uint64_t)ghi << 32);
  belief_rngs[seat] = (uint64_t)blo | ((uint64_t)bhi << 32);
  return 0;
}

static int argmax(const double *values, int k) {
  int best = 0;
  for (int i = 1; i < k; ++i) if (values[i] > values[best]) best = i;
  return best;
}

static int adaptive(int seat, const TcObs *obs, const int *ids, int k, double *values) {
  double *rows = malloc(sizeof(double) * (size_t)worlds * k);
  double *batch_rows = malloc(sizeof(double) * (size_t)128 * k);
  int active[52], counts[52] = {0}, n_active = k, drawn = 0, lead = 0;
  for (int i = 0; i < k; ++i) active[i] = i;
  for (;;) {
    int actions[52]; double means[52];
    for (int i = 0; i < n_active; ++i) actions[i] = ids[active[i]];
    if (tc_search_world_values(envs[seat], models[0], obs, actions, n_active, 128, 6,
                               &rngs[seat], means, batch_rows)) { free(rows); free(batch_rows); return -1; }
    for (int a = 0; a < n_active; ++a) {
      int index = active[a];
      for (int r = 0; r < 128; ++r) rows[(size_t)index * worlds + counts[index] + r] = batch_rows[(size_t)r * n_active + a];
      counts[index] += 128;
      double sum = 0;
      for (int r = 0; r < counts[index]; ++r) sum += rows[(size_t)index * worlds + r];
      values[index] = sum / counts[index];
    }
    drawn += 128; lead = active[0];
    for (int a = 1; a < n_active; ++a) if (values[active[a]] > values[lead]) lead = active[a];
    if (n_active == 1 || drawn >= worlds) break;
    int kept[52], n_kept = 0, settled = 1;
    for (int a = 0; a < n_active; ++a) {
      int index = active[a];
      if (index == lead) { kept[n_kept++] = index; continue; }
      double gap = 0, variance = 0;
      for (int r = 0; r < drawn; ++r) gap += rows[(size_t)lead * worlds + r] - rows[(size_t)index * worlds + r];
      gap /= drawn;
      for (int r = 0; r < drawn; ++r) {
        double d = rows[(size_t)lead * worlds + r] - rows[(size_t)index * worlds + r] - gap;
        variance += d * d;
      }
      double se = sqrt(variance / (drawn - 1) / drawn);
      if (gap - 2.5 * se > 0) continue;
      kept[n_kept++] = index;
      if (-gap + 2.5 * se >= 0.005) settled = 0;
    }
    memcpy(active, kept, sizeof(int) * n_kept); n_active = n_kept;
    if (settled) break;
  }
  free(rows); free(batch_rows); return lead;
}

/* Modes 5 and 6 (training/SEARCH_SPEC.md section 2; reference
 * training/tuppi_train/lookahead.py on TuppiOnline
 * claude/colab-pro-compute-eval-nu8in4 911517a). Candidates: the anchor's
 * greedy move (first maximum by id), then its next most probable legal moves
 * by softmax over the legal logits, at most 4 in all, each with probability
 * at least 0.01; one candidate is not searched. Every candidate is played out
 * in the same worlds; d[w] = value[w][j] - value[w][anchor]. A candidate is
 * eligible if mean(d) > 0.003 and mean(d) > z se, se = sd(d, n - 1) / sqrt(n),
 * every world counted (repeated ones too); the eligible candidate with the
 * largest mean is played, else the anchor. Sooli phases: the heuristics. */
enum { SYM_TOP = 4 };
static double sym_gain[SYM_TOP], sym_se[SYM_TOP];
static int sym_count;
/* The last card-play or bid decision's anchor logits and shortlist (also when
 * nothing was searched), for choose_rc2c. */
static float sym_logits[TC_NUM_ACTIONS];
static int32_t sym_cand[SYM_TOP];
static int sym_ncand;

/* Research (8 December 2026; off by default): searched sooli acceptance in modes 5-7
 * (tb_configure_sooli_search). At a sooli offer the heuristic answers first, on the seat's
 * cursor, which therefore advances exactly as without the option (the context is unchanged
 * whenever the answer is). Then the other answer is compared with the heuristic's over `w`
 * worlds by tc_search_world_values from a copy of the cursor taken before the heuristic (never
 * written back): play inference as in card play (role 0, PIB4, T2, eps 0.5), play-outs with the
 * mode's sooli settings (exchange and sooli tricks by the heuristics, RAMI tricks by role 0 to the
 * end). d[r] = value[r][other] - value[r][heuristic]; the other answer is played iff mean(d) >
 * margin and mean(d) > z * se, se = sd(d, n - 1) / sqrt(n). No consistent world: the heuristic.
 * w 0 (the default) is the plain controller. */
static int sooli_w;
static double sooli_margin, sooli_z;
/* Offers searched, switched to accept, switched to decline, no world; last gain and se. */
static double sooli_stats[6];

int tb_configure_sooli_search(int w, double margin, double z) {
  if (w == 0) { sooli_w = 0; sooli_margin = sooli_z = 0; return 0; }
  if (w < 2 || 2 * w > 26 * worlds || !(margin >= 0) || !(z >= 0) || !isfinite(margin) || !isfinite(z)) return -1;
  sooli_w = w; sooli_margin = margin; sooli_z = z;
  return 0;
}

int tb_sooli_search_stats(double *out, int reset) {
  if (!out) return -1;
  memcpy(out, sooli_stats, sizeof sooli_stats);
  if (reset) memset(sooli_stats, 0, sizeof sooli_stats);
  return 6;
}

/* The searched offer of one seat (the rule above), shared by the controller (modes 5-7, its own
 * environment, role 0 and cursor) and tb_sooli_offer_choose (Nelli 1.9, hosted lite). `seat_rng` is
 * the seat's cursor: the heuristic draws from it; the search runs on a copy taken before. */
static int sooli_offer_core(TcEnv *env, const TcMlp *rollout, const TcObs *obs, uint64_t *seat_rng, int w,
                            double margin, double z, double *stats) {
  uint64_t rng = *seat_rng;
  const int heuristic = tc_sooli_policy(obs, seat_rng);
  if (heuristic != TC_ACT_SOOLI_ACCEPT && heuristic != TC_ACT_SOOLI_DECLINE) return heuristic;
  const int32_t acts[2] = {heuristic, heuristic == TC_ACT_SOOLI_ACCEPT ? TC_ACT_SOOLI_DECLINE : TC_ACT_SOOLI_ACCEPT};
  double means[2], *per_world = malloc(sizeof(double) * (size_t)w * 2);
  if (!per_world) return -3;
  int status = tc_search_world_values(env, rollout, obs, acts, 2, w, 0, &rng, means, per_world);
  stats[0] += 1;
  if (status == -1) { free(per_world); stats[3] += 1; return heuristic; }
  if (status) { free(per_world); return -3; }
  double mean = 0, var = 0;
  for (int r = 0; r < w; ++r) mean += per_world[r * 2 + 1] - per_world[r * 2];
  mean /= w;
  for (int r = 0; r < w; ++r) {
    double d = per_world[r * 2 + 1] - per_world[r * 2] - mean;
    var += d * d;
  }
  free(per_world);
  const double se = sqrt(var / (w - 1)) / sqrt((double)w);
  stats[4] = mean; stats[5] = se;
  if (mean > margin && mean > z * se) {
    stats[acts[1] == TC_ACT_SOOLI_ACCEPT ? 1 : 2] += 1;
    return acts[1];
  }
  return heuristic;
}

static int sooli_offer_searched(int seat, const TcObs *obs) {
  return sooli_offer_core(envs[seat], models[0], obs, &rngs[seat], sooli_w, sooli_margin, sooli_z, sooli_stats);
}

/* Nelli 1.9 (research, 9 December 2026; tuppi_ai.lite LiteOptions.sooli_search_worlds): the same searched
 * offer for a caller-owned environment, as tb_look_choose. The caller owns `env` (at least 2 * w game slots,
 * configured as the controller's mode-7 environments: encoder and play inference of `rollout` (PIB4, T2,
 * eps 0.5, all seats; people as tc_env_set_belief_humans), exact speed, sooli by the heuristics
 * (tc_env_set_sooli(env, 0, 0, 1, 0)), single deal, the bot's equity table) and `stats` (6 doubles,
 * accumulated as tb_sooli_search_stats). `rng` is the seat's cursor, advanced exactly as by the heuristic.
 * Returns the answer (accept / decline), -1 on invalid arguments, -3 on a failure. */
int tb_sooli_offer_choose(TcEnv *env, const TcMlp *rollout, const TcObs *obs, uint64_t *rng, int w,
                          double margin, double z, double *stats) {
  if (!env || !rollout || !obs || !rng || !stats || obs->phase != TC_PH_SOOLI_OFFER || w < 2 || w > 4096 ||
      !(margin >= 0) || !(z >= 0) || !isfinite(margin) || !isfinite(z)) return -1;
  return sooli_offer_core(env, rollout, obs, rng, w, margin, z, stats);
}

/* Research (8 December 2026, Heidi queue item 4; off by default): searched sooli play in mode 7
 * (tb_configure_sooli_play). At a sooli decision of an enabled kind with at least two legal
 * actions, h = tc_sooli_policy (which draws nothing in the give, return and play phases, so the
 * seat's cursor and context are untouched, whatever is played) and the candidate actions below
 * are compared over `w` worlds drawn by tc_sample_world_sooli(mode, lambda) from a separate
 * stream (the cursor XOR a salt, the phase and the number of cards played; a local copy, never
 * written back). In each world every candidate is applied (a give is followed by the partner's
 * heuristic return) and the rest of sooli play is solved with perfect information
 * (tc_sooli_solve_table, at most `budget` lead nodes per solve, 0 = none, on a private table
 * cleared at every decision, so the result never depends on earlier solves; an aborted solve
 * counts 1/2). A success is the soolaaja surviving for the soolaaja's side (give, return, the
 * soolaaja's cards) and the soolaaja taking a trick for the RAMI pair. The candidate with the
 * most successes is played: h whenever h is among the most, else the first such candidate in
 * candidate order (suit, then ace-low rank). No consistent world: h.
 * Candidates (each choice among them loses nothing under perfect information):
 *  - cards: one per class of legal cards; two cards of a suit share a class when every card of
 *    that suit ranked between them (ace low) is the mover's own or was played in an earlier
 *    trick (so they are adjacent among live cards in every world); the class's card is h if h
 *    is in it, else its lowest-ranked card;
 *  - return: the lowest-ranked legal card of each suit (a lower card of a suit is never worse for
 *    the soolaaja; the partner's other cards are dead), and h;
 *  - give: the highest-ranked card of each suit, and h.
 * Kinds (bit mask): 1 the RAMI pair's cards, 2 the soolaaja's cards, 4 the return, 8 the give.
 * Worlds: tc_sample_world_sooli with `mode_rami` for the RAMI pair, `mode_return` for the partner
 * at the return; the soolaaja's worlds are tc_sample_world's (no mode applies to the soolaaja).
 * w 0 (the default) is the plain controller. */
#define SPLAY_BITS 16
static int splay_w, splay_kinds, splay_mode_rami, splay_mode_return;
static long splay_budget;
static double splay_lambda;
static void *splay_table;
/* Decisions searched, switched, without a world; worlds used, solves, aborted solves;
 * last decision: candidates, index of h, chosen index. */
static double splay_stats[9];

int tb_configure_sooli_play(int w, int kinds, long budget, int mode_rami, int mode_return, double lambda) {
  if (w == 0) {
    splay_w = splay_kinds = splay_mode_rami = splay_mode_return = 0; splay_budget = 0; splay_lambda = 0;
    free(splay_table); splay_table = NULL;
    return 0;
  }
  if (w < 1 || w > 4096 || kinds < 1 || kinds > 15 || budget < 0 || mode_rami < 0 || mode_rami > 31 ||
      mode_return < 0 || mode_return > 31 || !(lambda >= 0) || !isfinite(lambda)) return -1;
  if (!splay_table && !(splay_table = tc_sooli_table_new(SPLAY_BITS))) return -3;
  splay_w = w; splay_kinds = kinds; splay_budget = budget;
  splay_mode_rami = mode_rami; splay_mode_return = mode_return; splay_lambda = lambda;
  return 0;
}

int tb_sooli_play_stats(double *out, int reset) {
  if (!out) return -1;
  memcpy(out, splay_stats, sizeof splay_stats);
  if (reset) memset(splay_stats, 0, sizeof splay_stats);
  return 9;
}

static int splay_rank(int c) { int r = c % 13; return r == 12 ? 0 : r + 1; }
static int splay_before(int a, int b) { return a / 13 != b / 13 ? a / 13 < b / 13 : splay_rank(a) < splay_rank(b); }

/* Card candidates (ids < 52) as above, in candidate order. */
static int splay_cards(const TcObs *obs, const int *ids, int k, int h, int32_t *out) {
  uint64_t gone = 0;
  const int done = obs->n_played - obs->n_played % 3;
  for (int i = 0; i < done; ++i) gone |= 1ULL << obs->play_card[i];
  int cards[13], n = 0;
  for (int i = 0; i < k && n < 13; ++i) if (ids[i] >= 0 && ids[i] < 52) cards[n++] = ids[i];
  for (int i = 1; i < n; ++i)
    for (int j = i; j > 0 && splay_before(cards[j], cards[j - 1]); --j) { int t = cards[j]; cards[j] = cards[j - 1]; cards[j - 1] = t; }
  int m = 0;
  for (int i = 0; i < n;) {
    int j = i;
    while (j + 1 < n && cards[j + 1] / 13 == cards[i] / 13) {
      const int suit = cards[i] / 13, lo = splay_rank(cards[j]), hi = splay_rank(cards[j + 1]);
      int adjacent = 1;
      for (int r = lo + 1; r < hi; ++r) {
        const int c = suit * 13 + (r == 0 ? 12 : r - 1);
        if (!((obs->hand | gone) >> c & 1ULL)) { adjacent = 0; break; }
      }
      if (!adjacent) break;
      ++j;
    }
    int rep = cards[i];
    for (int t = i; t <= j; ++t) if (cards[t] == h) rep = h;
    out[m++] = rep;
    i = j + 1;
  }
  return m;
}

/* Exchange candidates: per suit the lowest (return) or highest (give) ranked legal card, then h. */
static int splay_exchange(const int *ids, int k, int h, int give, int32_t *out) {
  int best[4] = {-1, -1, -1, -1};
  for (int i = 0; i < k; ++i) {
    const int c = ids[i] - TC_ACT_EXCHANGE;
    if (c < 0 || c >= 52) continue;
    const int s = c / 13;
    if (best[s] < 0 || (give ? splay_rank(c) > splay_rank(best[s]) : splay_rank(c) < splay_rank(best[s]))) best[s] = c;
  }
  int m = 0, has_h = 0;
  for (int s = 0; s < 4; ++s)
    if (best[s] >= 0) { out[m] = TC_ACT_EXCHANGE + best[s]; has_h |= out[m] == h; ++m; }
  if (!has_h) out[m++] = h;
  return m;
}

/* The searched sooli play of one seat (the rule above), shared by the controller (mode 7: its settings,
 * table and cursor) and tb_sooli_play_choose (Nelli 1.9, hosted lite). `seat_rng` is the seat's cursor
 * (the heuristic draws nothing in these phases); `table` has 2^SPLAY_BITS entries. */
static int sooli_play_core(int seat, const TcObs *obs, const int *ids, int k, uint64_t *seat_rng, int w,
                           int kinds, long budget, int mode_rami, int mode_return, double lambda, void *table,
                           double *stats) {
  const int h = tc_sooli_policy(obs, seat_rng);
  const int S = obs->soolaaja, P = (S + 2) & 3, side = seat == S || seat == P;
  int kind = obs->phase == TC_PH_SOOLI_GIVE ? 8 : obs->phase == TC_PH_SOOLI_RETURN ? 4 :
             obs->phase == TC_PH_SOOLI_PLAY ? (seat == S ? 2 : 1) : 0;
  if (h < 0 || k < 2 || S < 0 || !(kinds & kind) || !table) return h;
  int32_t cand[16];
  const int n = kind <= 2 ? splay_cards(obs, ids, k, h, cand) : splay_exchange(ids, k, h, kind == 8, cand);
  int hi = -1;
  for (int j = 0; j < n; ++j) if (cand[j] == h) hi = j;
  if (n < 2 || hi < 0) return h;
  const int mode = kind == 1 ? mode_rami : kind == 4 ? mode_return : 0;
  uint64_t rng = *seat_rng ^ UINT64_C(0x5001150011AB1E5D) ^ ((uint64_t)obs->n_played << 40) ^ ((uint64_t)obs->phase << 56);
  tc_sooli_table_clear(table, SPLAY_BITS);
  double score[16] = {0};
  int used = 0;
  stats[0] += 1;
  for (int r = 0; r < w; ++r) {
    TcDeal world;
    if (tc_sample_world_sooli(obs, &rng, &world, mode, lambda) != 0) continue;
    if (world.cur != seat || world.hand[seat] != obs->hand) continue;
    ++used;
    for (int j = 0; j < n; ++j) {
      TcDeal c = world;
      if (tc_apply(&c, cand[j]) != 0) return -3;
      if (kind == 8) {
        TcObs po; uint64_t unused = 0;
        tc_observe(&c, c.cur, &po);
        if (tc_apply(&c, tc_sooli_policy(&po, &unused)) != 0) return -3;
      }
      const int v = tc_sooli_solve_table(&c, budget, table, SPLAY_BITS);
      stats[4] += 1;
      if (v == -2) { stats[5] += 1; score[j] += 0.5; }
      else if (v == 0 || v == 1) score[j] += side ? v : 1 - v;
      else return -3;
    }
  }
  stats[3] += used;
  stats[6] = n; stats[7] = hi; stats[8] = hi;
  if (!used) { stats[2] += 1; return h; }
  int choice = hi;
  for (int j = 0; j < n; ++j) if (score[j] > score[choice]) choice = j;
  stats[8] = choice;
  if (choice != hi) stats[1] += 1;
  return cand[choice];
}

static int sooli_play_searched(int seat, const TcObs *obs, const int *ids, int k) {
  return sooli_play_core(seat, obs, ids, k, &rngs[seat], splay_w, splay_kinds, splay_budget, splay_mode_rami,
                         splay_mode_return, splay_lambda, splay_table, splay_stats);
}

/* Nelli 1.9 (research, 9 December 2026; tuppi_ai.lite LiteOptions.sooli_play_worlds): the same searched
 * sooli play for the hosted lite bot, at a give / return / sooli-trick decision of obs->seat with legal
 * action ids `ids` (any order). Settings as tb_configure_sooli_play; `table` from tb_sooli_play_table
 * (the caller's, cleared at every decision); `stats` 9 doubles, accumulated as tb_sooli_play_stats.
 * `rng` is the seat's cursor (the heuristic draws nothing in these phases). Returns the action, -1 on
 * invalid arguments, -3 on a failure. */
int tb_sooli_play_choose(const TcObs *obs, const int32_t *ids, int k, uint64_t *rng, int w, int kinds, long budget,
                         int mode_rami, int mode_return, double lambda, void *table, double *stats) {
  if (!obs || !ids || !rng || !table || !stats || obs->seat > 3 || k < 1 || k > TC_NUM_ACTIONS_V2 ||
      obs->phase <= TC_PH_SOOLI_OFFER || w < 1 || w > 4096 || kinds < 1 || kinds > 15 || budget < 0 ||
      mode_rami < 0 || mode_rami > 31 || mode_return < 0 || mode_return > 31 || !(lambda >= 0) || !isfinite(lambda))
    return -1;
  int local[TC_NUM_ACTIONS_V2];
  for (int i = 0; i < k; ++i) local[i] = ids[i];
  return sooli_play_core(obs->seat, obs, local, k, rng, w, kinds, budget, mode_rami, mode_return, lambda, table, stats);
}

/* The table tb_sooli_play_choose needs (2^SPLAY_BITS entries; process lifetime, or tb_sooli_play_table_free). */
void *tb_sooli_play_table(void) { return tc_sooli_table_new(SPLAY_BITS); }
void tb_sooli_play_table_free(void *table) { free(table); }

static int sym_phase(const TcObs *obs) {
  if (obs->phase == TC_PH_SHOW) return 0;
  int trick = obs->n_played / 4;
  return trick < 4 ? 1 : trick < 9 ? 2 : 3;
}

static int choose_sym(int seat, const TcObs *obs, const int *ids, int k) {
  if (obs->phase == TC_PH_SOOLI_OFFER && sooli_w > 0) return sooli_offer_searched(seat, obs);
  if (obs->phase > TC_PH_SOOLI_OFFER && splay_w > 0 && bot_mode == 7) return sooli_play_searched(seat, obs, ids, k);
  if (obs->phase >= TC_PH_SOOLI_OFFER) return tc_sooli_policy(obs, &rngs[seat]);
  const TcMlp *model = anchor_model();
  uint8_t features[2048]; float q[TC_NUM_ACTIONS];
  tc_encode_v(obs, features, tc_mlp_encoder(model));
  tc_mlp_forward(model, features, 1, q);
  int anchor = 0;
  for (int i = 1; i < k; ++i)
    if (q[ids[i]] > q[ids[anchor]] || (q[ids[i]] == q[ids[anchor]] && ids[i] < ids[anchor])) anchor = i;
  double top = q[ids[anchor]], sum = 0, p[TC_NUM_ACTIONS_V2];
  for (int i = 0; i < k; ++i) sum += (p[i] = exp((double)q[ids[i]] - top));
  for (int i = 0; i < k; ++i) p[i] /= sum;
  int32_t cand[SYM_TOP]; int n = 0, used[TC_NUM_ACTIONS_V2] = {0};
  cand[n++] = ids[anchor]; used[anchor] = 1;
  while (n < SYM_TOP) {
    int best = -1;
    for (int i = 0; i < k; ++i)
      if (!used[i] && (best < 0 || p[i] > p[best] || (p[i] == p[best] && ids[i] < ids[best]))) best = i;
    if (best < 0 || !(p[best] >= 0.01)) break;
    used[best] = 1; cand[n++] = ids[best];
  }
  memcpy(sym_logits, q, sizeof sym_logits);
  memcpy(sym_cand, cand, sizeof(int32_t) * n); sym_ncand = n;
  if (n == 1) return cand[0];
  static const double z_by_mode[2][4] = {{2, 2, 2, 2}, {2, 2, 1, 0}};
  const int w = sym_worlds(bot_mode);
  const double z = z_by_mode[bot_mode == 6][sym_phase(obs)];
  double means[SYM_TOP], *per_world = malloc(sizeof(double) * (size_t)w * n);
  if (!per_world) return -3;
  int status = tc_search_world_values(envs[seat], models[0], obs, cand, n, w, 0, &rngs[seat], means, per_world);
  if (status == -1) { free(per_world); return cand[0]; }  /* no consistent world: the anchor */
  if (status) { free(per_world); return -3; }
  int choice = 0;
  sym_gain[0] = sym_se[0] = 0;
  for (int j = 1; j < n; ++j) {
    double mean = 0, var = 0;
    for (int r = 0; r < w; ++r) mean += per_world[r * n + j] - per_world[r * n];
    mean /= w;
    for (int r = 0; r < w; ++r) {
      double d = per_world[r * n + j] - per_world[r * n] - mean;
      var += d * d;
    }
    double se = sqrt(var / (w - 1)) / sqrt((double)w);
    sym_gain[j] = mean; sym_se[j] = se;
    if (mean > 0.003 && mean > z * se && (choice == 0 || mean > sym_gain[choice])) choice = j;
  }
  free(per_world);
  sym_count = n;
  last_count = n;
  for (int j = 0; j < n; ++j) { last_ids[j] = cand[j]; last_values[j] = means[j]; }
  return cand[choice];
}

/* Modes 7 and 8: release candidates RC2c (Heidi) and RC1 v2 (Nelli) of the
 * TuppiExplore level-c gates (arms heidih5w256 and nelliplus_h5; frozen rules
 * proposals/4_heidi_endgame_h5all, 1_heidi_w256_midlate, 5_heidi_h5all_w256).
 *
 * H5 classes of the legal cards in ordinary card play: by suit, in ascending
 * card id. A legal card bid (shown) in this deal is a class of its own; two
 * neighbouring legal cards of a suit share a class unless a card between them
 * is unseen (not in the hand, not played, not shown and not a known exchanged
 * card). A class's representative is its card of highest anchor logit (lower id
 * on ties); representatives are ranked by logit, highest first, lower id on ties.
 * Writes the representatives of the classes without a card in `skip` (the
 * search's shortlist), ranked, at most `max` of them; returns how many. */
static int h5_representatives(const TcObs *obs, const int *ids, int k, const float *logits,
                              const int32_t *skip, int n_skip, int32_t *out, int max) {
  uint64_t hand = obs->hand, played = 0, shown = 0, legal = 0;
  for (int i = 0; i < obs->n_played; ++i) played |= 1ULL << obs->play_card[i];
  for (int i = 0; i < obs->n_shows; ++i) shown |= 1ULL << obs->show_card[i];
  uint64_t unseen = ~(hand | played | shown) & ((1ULL << 52) - 1);
  if (obs->known_given >= 0) unseen &= ~(1ULL << obs->known_given);
  if (obs->known_returned >= 0) unseen &= ~(1ULL << obs->known_returned);
  for (int i = 0; i < k; ++i) if (ids[i] >= 0 && ids[i] < 52) legal |= 1ULL << ids[i];
  uint64_t skipped = 0;
  for (int i = 0; i < n_skip; ++i) skipped |= 1ULL << skip[i];
  int32_t reps[52]; int n = 0, rep = -1, prev = -1, covered = 0;
  for (int c = 0; c <= 52; ++c) {
    int close = c == 52;
    if (!close && !(legal >> c & 1)) continue;
    if (!close && rep >= 0) {
      /* A new suit, a shown card or an unseen card between ends the class. */
      uint64_t between = (c - prev > 1) ? (((1ULL << c) - 1) & ~((1ULL << (prev + 1)) - 1)) : 0;
      close = c / 13 != prev / 13 || (shown >> c & 1) || (shown >> prev & 1) || (unseen & between);
    }
    if (close && rep >= 0) {
      if (!covered) reps[n++] = rep;
      rep = -1; covered = 0;
    }
    if (c == 52) break;
    if (rep < 0 || logits[c] > logits[rep]) rep = c;
    covered |= (int)(skipped >> c & 1);
    prev = c;
  }
  /* Rank: higher logit first, lower id on ties (insertion sort, stable). */
  for (int i = 1; i < n; ++i) {
    int32_t v = reps[i]; int j = i;
    while (j > 0 && (logits[reps[j - 1]] < logits[v] || (logits[reps[j - 1]] == logits[v] && reps[j - 1] > v))) {
      reps[j] = reps[j - 1]; --j;
    }
    reps[j] = v;
  }
  if (n > max) n = max;
  memcpy(out, reps, sizeof(int32_t) * n);
  return n;
}

/* The paired rule over `w` worlds (per_world[r * n + j]): the candidate whose mean
 * gain over candidate 0 is > 0.003 and > z standard errors (sd with n - 1, every
 * world counted) with the largest mean (the first on ties), else 0. */
static int paired_choice(const double *per_world, int w, int n, double z) {
  int choice = 0; double best = 0;
  for (int j = 1; j < n; ++j) {
    double mean = 0, var = 0;
    for (int r = 0; r < w; ++r) mean += per_world[r * n + j] - per_world[r * n];
    mean /= w;
    for (int r = 0; r < w; ++r) {
      double d = per_world[r * n + j] - per_world[r * n] - mean;
      var += d * d;
    }
    double se = sqrt(var / (w - 1)) / sqrt((double)w);
    if (mean > 0.003 && mean > z * se && (choice == 0 || mean > best)) { choice = j; best = mean; }
  }
  return choice;
}

/* The coach's own arithmetic is never contracted into fused multiply-adds, so the macOS default
 * build (which contracts) gives the same bits as the WASM and portable builds (-ffp-contract=off).
 * Existing decision code keeps its compiler settings. */
#if defined(__clang__)
#define COACH_NO_CONTRACT _Pragma("clang fp contract(off)")
#else
#define COACH_NO_CONTRACT
#endif

/* Every candidate's mean paired gain over candidate 0 and its standard error, as paired_choice
 * computes them (gain[0] = se[0] = 0). For reports only (the coach's trace). */
static void paired_stats(const double *per_world, int w, int n, double *gain, double *se) {
  COACH_NO_CONTRACT
  gain[0] = se[0] = 0;
  for (int j = 1; j < n; ++j) {
    double mean = 0, var = 0;
    for (int r = 0; r < w; ++r) mean += per_world[r * n + j] - per_world[r * n];
    mean /= w;
    for (int r = 0; r < w; ++r) {
      double d = per_world[r * n + j] - per_world[r * n] - mean;
      var += d * d;
    }
    gain[j] = mean; se[j] = sqrt(var / (w - 1)) / sqrt((double)w);
  }
}

/* One paired search; returns the rule's index, 0 when no world exists (-1 from the
 * search) and -3 on any other failure. `gain` and `se` (NULL: not wanted) receive
 * paired_stats when the search found worlds; the choice never depends on them. */
static int paired_search(TcEnv *env, const TcMlp *rollout, const TcObs *obs, const int32_t *actions,
                         int n, int w, double z, uint64_t *rng, double *gain, double *se) {
  double means[SYM_TOP], *per_world = malloc(sizeof(double) * (size_t)w * n);
  if (!per_world || n > SYM_TOP) { free(per_world); return -3; }
  int status = tc_search_world_values(env, rollout, obs, actions, n, w, 0, rng, means, per_world);
  int choice = status == 0 ? paired_choice(per_world, w, n, z) : status == -1 ? 0 : -3;
  if (status == 0 && gain && se) paired_stats(per_world, w, n, gain, se);
  free(per_world);
  return choice;
}

/* The coach's record of mode 7's extra searches at the last decision (tb_analyse reads it;
 * written on every decision, never read by a decision). */
static struct {
  int h5_ran, h5_n, h5_choice;
  int32_t h5_actions[SYM_TOP];
  double h5_gain[SYM_TOP], h5_se[SYM_TOP];
  int recheck_ran, recheck_choice;
  double recheck_gain[SYM_TOP], recheck_se[SYM_TOP];
  int base_action;  /* mode 7's own card before the broad searches (Heidi 2.0; written on every mode-7 decision) */
} rc_trace;

/* Mode 7 (RC2c, arm heidih5w256): mode 5's decision, then in ordinary card play
 * from trick 5, only while mode 5 keeps the anchor:
 * - tricks 10-13: if the shortlist leaves out H5 classes, the anchor against the
 *   representatives of at most 3 of them (ranked), 64 worlds, z 2;
 * - else, tricks 5-13: if mode 5 searched and some candidate's mean gain is
 *   positive, the shortlist again in 256 worlds, z 3.5.
 * Both searches start from the cursor before the decision and leave it where
 * mode 5 left it; tb_values and tb_sym_last report mode 5's search. */
void tc_keep_worlds(TcDeal *buf, int *src, int cap);
int tc_kept_worlds(void);
void tc_give_worlds(const TcDeal *worlds, const int *src, int w);
void tc_key_cache(int mode);
void tc_rollout_cache(int mode);
void tc_keep_log_weights(double *buf, uint64_t (*hands)[4], int cap);
int tc_kept_log_weights(void);
void tc_give_log_weights(const double *lw, const uint64_t (*hands)[4], int n);
/* choose_sym's 256 candidates' log-weights, the first 256 of the W256 recheck's 1,024 (tc_keep_log_weights). */
static double w256_logw[256];
static uint64_t w256_hands[256][4];
/* The H5 search's worlds (speed work 2026-12-11, exact): choose_sym's search keeps its 64 worlds, which are the
 * worlds H5 would draw from the same cursor, and H5 uses them instead of drawing and scoring them again. */
static TcDeal h5_worlds[64];
static int h5_src[64];
/* The W256 recheck's play-inference keys (speed work 2026-12-11; tc_key_cache in tuppi_env.c): choose_sym's search
 * records its scored keys in tricks 5-13, the recheck uses them, and the table is cleared after every decision. */
static int choose_rc2c_body(int seat, const TcObs *obs, const int *ids, int k);
static int choose_rc2c(int seat, const TcObs *obs, const int *ids, int k) {
  int action = choose_rc2c_body(seat, obs, ids, k);
  tc_keep_worlds(NULL, NULL, 0);
  tc_give_worlds(NULL, NULL, 0);
  tc_key_cache(0);
  tc_rollout_cache(0);
  tc_keep_log_weights(NULL, NULL, 0);
  tc_give_log_weights(NULL, NULL, 0);
  return action;
}
static int choose_rc2c_body(int seat, const TcObs *obs, const int *ids, int k) {
  const uint64_t before = rngs[seat];
  const int h5_trick = obs->phase == TC_PH_PLAY && obs->soolaaja < 0 && obs->n_played / 4 >= 9 && obs->n_played / 4 < 13;
  const int w256_trick = obs->phase == TC_PH_PLAY && obs->soolaaja < 0 && obs->n_played / 4 >= 4;
  if (h5_trick) tc_keep_worlds(h5_worlds, h5_src, 64);
  if (w256_trick) { tc_key_cache(1); tc_rollout_cache(1); tc_keep_log_weights(w256_logw, w256_hands, 256); }
  int baseline = choose_sym(seat, obs, ids, k);
  const int kept = h5_trick ? tc_kept_worlds() : -1, kept_logw = w256_trick ? tc_kept_log_weights() : -1;
  tc_keep_worlds(NULL, NULL, 0);
  tc_keep_log_weights(NULL, NULL, 0);
  tc_key_cache(w256_trick ? 3 : 0);
  tc_rollout_cache(w256_trick ? 3 : 0);
  if (baseline < 0 || obs->phase != TC_PH_PLAY || obs->soolaaja >= 0 || obs->n_played / 4 < 4 ||
      sym_ncand < 1 || baseline != sym_cand[0]) return baseline;
  const int trick = obs->n_played / 4;
  if (trick >= 9 && trick < 13 && k > sym_ncand) {
    int32_t actions[SYM_TOP] = {baseline};
    int m = h5_representatives(obs, ids, k, sym_logits, sym_cand, sym_ncand, actions + 1, SYM_TOP - 1);
    if (m) {
      uint64_t rng = before;
      rc_trace.h5_ran = 1; rc_trace.h5_n = 1 + m;
      memcpy(rc_trace.h5_actions, actions, sizeof(int32_t) * (size_t)(1 + m));
#ifdef TC_SPEED_PROF
      const int sp_tag0 = tc_sp_tag; tc_sp_tag = SPT_H5;
#endif
      if (kept == 64) tc_give_worlds(h5_worlds, h5_src, 64);
      int choice = paired_search(envs[seat], models[0], obs, actions, 1 + m, 64, 2.0, &rng,
                                 rc_trace.h5_gain, rc_trace.h5_se);
      tc_give_worlds(NULL, NULL, 0);
#ifdef TC_SPEED_PROF
      tc_sp_tag = sp_tag0;
#endif
      rc_trace.h5_choice = choice;
      if (choice < 0) return -3;
      if (choice) return actions[choice];
    }
  }
  if (sym_count >= 2) {
    double top = sym_gain[1];
    for (int j = 2; j < sym_count; ++j) if (sym_gain[j] > top) top = sym_gain[j];
    if (top > 0) {
      uint64_t rng = before;
      rc_trace.recheck_ran = 1;
#ifdef TC_SPEED_PROF
      const int sp_tag0 = tc_sp_tag; tc_sp_tag = SPT_W256;
#endif
      tc_key_cache(2);
      tc_rollout_cache(2);
      if (kept_logw == 256) tc_give_log_weights(w256_logw, (const uint64_t (*)[4])w256_hands, 256);
      int choice = paired_search(envs[seat], models[0], obs, sym_cand, sym_count, 256, 3.5, &rng,
                                 rc_trace.recheck_gain, rc_trace.recheck_se);
      tc_key_cache(0);
      tc_rollout_cache(0);
      tc_give_log_weights(NULL, NULL, 0);
#ifdef TC_SPEED_PROF
      tc_sp_tag = sp_tag0;
#endif
      rc_trace.recheck_choice = choice;
      if (choice < 0) return -3;
      if (choice) return sym_cand[choice];
    }
  }
  return baseline;
}

/* RC1 v2's endgame look-ahead (arm nelliplus_h5): in ordinary card play, the
 * representatives of every H5 class (at most 4 cards in tricks 10-13), ranked by
 * the anchor's logits, searched in 64 worlds by `rollout` (z 2, dd_left 0) from
 * *rng, which it advances; one class is not searched (cursor unchanged); no
 * consistent world gives the first. Returns the chosen card, which is the
 * anchor's greedy card unless the search switches. The caller owns the
 * environment: 4 * 64 game slots, play inference on `rollout` (PIB4, T2,
 * eps 0.5, all seats; people as tc_env_set_belief_humans), sooli by the
 * heuristics. Mode 8 and tuppi_ai.lite (hosted) both call it. */
static int look_valid(const TcEnv *env, const TcMlp *rollout, const TcObs *obs, const int32_t *ids, int k,
                      const uint64_t *rng) {
  if (!env || !rollout || !obs || !ids || !rng || k < 1 || k > 13 ||
      obs->phase != TC_PH_PLAY || obs->soolaaja >= 0) return 0;
  for (int i = 0; i < k; ++i) if (ids[i] < 0 || ids[i] >= 52) return 0;
  return 1;
}

/* tb_look_choose with the root ranking given: `q` (156 logits, original action ids) ranks
 * and picks the class representatives instead of the anchor's own forward pass. The
 * hosted lite bot's root-only SymK (LiteOptions.sym) passes its suit-averaged logits;
 * play-outs and play inference still use `rollout` alone. */
int tb_look_choose_q(TcEnv *env, const TcMlp *rollout, const TcObs *obs, const float *q,
                     const int32_t *ids, int k, uint64_t *rng) {
  if (!q || !look_valid(env, rollout, obs, ids, k, rng)) return -1;
  int32_t reps[SYM_TOP];
  int n = h5_representatives(obs, ids, k, q, NULL, 0, reps, SYM_TOP);
  if (n < 1) return -1;
  if (n == 1) return reps[0];
  int choice = paired_search(env, rollout, obs, reps, n, 64, 2.0, rng, NULL, NULL);
  return choice < 0 ? -3 : reps[choice];
}

int tb_look_choose(TcEnv *env, const TcMlp *rollout, const TcMlp *anchor, const TcObs *obs,
                   const int32_t *ids, int k, uint64_t *rng) {
  if (!anchor || !look_valid(env, rollout, obs, ids, k, rng)) return -1;
  uint8_t features[2048]; float q[TC_NUM_ACTIONS];
  tc_encode_v(obs, features, tc_mlp_encoder(anchor));
  tc_mlp_forward(anchor, features, 1, q);
  return tb_look_choose_q(env, rollout, obs, q, ids, k, rng);
}

static int look_window(const TcObs *obs) {
  return obs->phase == TC_PH_PLAY && obs->soolaaja < 0 && obs->n_played / 4 >= 9 && obs->n_played / 4 < 13;
}

/* Root-only Sym2 (Nelli 1.8 = Nelli 1.7 + Sym2; tuppi_ai.lite LiteOptions.sym = 2 and
 * tuppi_ai/suitsym.py, the Colab bundle symavg_20261207's view set {identity, swap both colour
 * pairs}): the anchor's logits averaged over the two views, each mapped back to the original
 * action ids, q[a] = (net(x)[a] + net(x[src])[back[a]]) / 2, from one two-row forward. Mode 8
 * uses them for the greedy bid or card and as the look-ahead's root ranking
 * (tb_look_choose_q); play-outs, play inference and the safety net stay plain. */
enum { SYM2_MAX_DIM = 2048 };
static const int sym2_suits[4] = {1, 0, 3, 2};
static int32_t sym2_src[SYM2_MAX_DIM], sym2_back[TC_NUM_ACTIONS];
static int sym2_encoder;

static int sym2_card(int c) { return sym2_suits[c / 13] * 13 + c % 13; }

/* Column j of a row is column image[j] of the relabelled row's (suitsym.feature_image). */
static void sym2_put(int32_t *image, int start, int stride, int n, int c) {
  for (int i = 0; i < n; ++i) image[start + c + stride * i] = start + sym2_card(c) + stride * i;
}

static int sym2_tables(int encoder) {
  if (encoder != 1 && encoder != 2) return -1;
  if (sym2_encoder == encoder) return 0;
  const int dim = tc_feature_dim_v(encoder);
  if (dim > SYM2_MAX_DIM) return -1;
  /* Encoder layout (tuppi_core.c F_* and F2_*). */
  const int led_suit = 832, void_ = 836, show = 848, unseen = 1076, f_dim = 1223;
  const int trick_of = f_dim, won = f_dim + 52 * 13;
  if (tc_feature_dim_v(1) != f_dim || tc_feature_dim_v(2) != won + 52) return -1;
  int32_t image[SYM2_MAX_DIM];
  for (int j = 0; j < dim; ++j) image[j] = j;
  for (int c = 0; c < 52; ++c) {
    sym2_put(image, 0, 52, 1, c);        /* hand */
    sym2_put(image, 52, 52, 4, c);       /* played x4 */
    sym2_put(image, 260, 52, 4, c);      /* led x4 */
    sym2_put(image, 468, 52, 4, c);      /* discard x4 */
    sym2_put(image, 676, 52, 3, c);      /* trick x3 */
    sym2_put(image, show, 56, 4, c);     /* show x4 (card columns of each 56-column block) */
    sym2_put(image, unseen, 52, 1, c);   /* unseen */
    if (encoder == 2) {
      for (int i = 0; i < 13; ++i) image[trick_of + 13 * c + i] = trick_of + 13 * sym2_card(c) + i;
      image[won + c] = won + sym2_card(c);
    }
  }
  for (int s = 0; s < 4; ++s) {
    image[led_suit + s] = led_suit + sym2_suits[s];
    for (int r = 0; r < 3; ++r) image[void_ + 4 * r + s] = void_ + 4 * r + sym2_suits[s];
  }
  for (int j = 0; j < dim; ++j) sym2_src[image[j]] = j;
  for (int a = 0; a < TC_NUM_ACTIONS; ++a)
    sym2_back[a] = a < 52 ? sym2_card(a) : 52 + 52 * ((a - 52) / 52) + sym2_card((a - 52) % 52);
  sym2_encoder = encoder;
  return 0;
}

static int sym2_logits(const TcMlp *model, const TcObs *obs, float *q) {
  const int encoder = tc_mlp_encoder(model), dim = tc_feature_dim_v(encoder);
  if (sym2_tables(encoder)) return -1;
  uint8_t rows[2 * SYM2_MAX_DIM]; float out[2 * TC_NUM_ACTIONS];
  tc_encode_v(obs, rows, encoder);
  for (int j = 0; j < dim; ++j) rows[dim + j] = rows[sym2_src[j]];
  tc_mlp_forward(model, rows, 2, out);
  for (int a = 0; a < TC_NUM_ACTIONS; ++a)
    q[a] = (out[a] + out[TC_NUM_ACTIONS + sym2_back[a]]) / 2.0f;
  return 0;
}

/* Mode 8 only, after tb_configure_bot: 0 or 1 off, 2 Sym2. */
int tb_configure_sym(int k) {
  if (bot_mode != 8 || (k != 0 && k != 1 && k != 2)) return -1;
  if (k == 2 && sym2_tables(tc_mlp_encoder(anchor_model()))) return -1;
  look_sym = k == 2 ? 2 : 0;
  return 0;
}

/* Test hook: Sym2's feature gather (src, tc_feature_dim_v(encoder) entries) and action map
 * back (156 entries), as suitsym.SymViews(2, encoder) view 1. */
int tb_sym_tables(int encoder, int32_t *src, int32_t *back) {
  if (!src || !back || sym2_tables(encoder)) return -1;
  memcpy(src, sym2_src, sizeof(int32_t) * (size_t)tc_feature_dim_v(encoder));
  memcpy(back, sym2_back, sizeof sym2_back);
  return tc_feature_dim_v(encoder);
}

/* Test hook: the mean gains over the anchor and their standard errors of the
 * last searched decision of modes 5 and 6 (candidate order as tb_values). */
int tb_sym_last(double *gain, double *se) {
  if (!gain || !se) return -1;
  for (int j = 0; j < sym_count; ++j) { gain[j] = sym_gain[j]; se[j] = sym_se[j]; }
  return sym_count;
}

/* ------------------------------------------------------------------ early search
 * Research (10 December 2026, early-game fast; off by default): the early-game search of
 * early-game step 2 (tools/earlyheidi/early.py) natively in mode 7 (tb_configure_early_search).
 * At an unforced card decision of ordinary play (no accepted sooli) with 1..15 cards played,
 * after mode 7 has decided (its card j is the reference; its cursor and context are kept), the
 * candidate cards are valued on play-inference worlds in a private environment (play inference
 * by role 0 x4, T2, eps 0.5 on every seat, people as the seat's environment; play-outs by role
 * 0, greedy, sooli by the heuristics; the last dd_left tricks solved exactly; each repeated world
 * played once, exact). The world stream is seeded by the first 8 bytes (little endian) of
 * sha256(salt, the observation with zero padding, the legal ids as Python's str(list)), as
 * early.py: equal observations give equal answers and no cursor of the controller moves.
 * Rule: b = the candidate of largest mean (first in legal order on ties); j is replaced by b iff
 * gain = m[b] - m[j] > floor and gain > k se, se = sqrt(var(q[:, b] - q[:, j], n - 1) / neff),
 * neff = n^2 / sum of squared lengths of runs of identical consecutive value rows (n worlds).
 * Options (tb_configure_early_search's array):
 *  [0] worlds n (0: off, the plain controller), [1] k, [2] floor, [3] dd_left (0..6),
 *  [4] racing stage-1 worlds n1 (0: none; else 2 <= n1 < n): with g1, se1 the gain and se of the
 *      stage-1 best candidate other than j, the search stops with j iff g1 + [5] * se1 <= floor,
 *      switches to it at stage 1 iff [6] > 0 and g1 > floor + [6] * se1 (and the rule holds at
 *      n1), else draws n - n1 more worlds from the same stream and applies the rule to all n;
 *  [7] candidates: 0 every legal card, 1 one per H5 class (j for its own class, else the class's
 *      card of highest anchor logit); [8] showing fix during the search: 0 off (as step 2's
 *      search), 1 as the controller (on).
 * Stats (tb_early_search_stats): searched, switched, stage 2 drawn, no world, last gain, last se,
 * last neff, last best id, last candidates, worlds drawn, stopped at stage 1 keeping j, switched
 * at stage 1. */
static double early_p[EARLY_PARAMS];
static double early_stats[EARLY_STATS];
static TcEnv *early_env;
static int early_env_slots;
static const char early_salt[] = "earlyheidi-20261210";

int tc_get_dedup_worlds(void);
int tc_get_showing_fix(void);

/* SHA-256 (FIPS 180-4), for the early search's seed only. */
typedef struct { uint32_t h[8]; uint8_t buf[64]; uint64_t len; int fill; } EarlySha;
static const uint32_t early_k256[64] = {
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
static uint32_t early_ror(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
static void early_sha_block(EarlySha *s, const uint8_t *p) {
  uint32_t w[64], a[8];
  for (int i = 0; i < 16; ++i) w[i] = (uint32_t)p[4 * i] << 24 | (uint32_t)p[4 * i + 1] << 16 | (uint32_t)p[4 * i + 2] << 8 | p[4 * i + 3];
  for (int i = 16; i < 64; ++i) {
    uint32_t s0 = early_ror(w[i - 15], 7) ^ early_ror(w[i - 15], 18) ^ (w[i - 15] >> 3);
    uint32_t s1 = early_ror(w[i - 2], 17) ^ early_ror(w[i - 2], 19) ^ (w[i - 2] >> 10);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }
  memcpy(a, s->h, sizeof a);
  for (int i = 0; i < 64; ++i) {
    uint32_t S1 = early_ror(a[4], 6) ^ early_ror(a[4], 11) ^ early_ror(a[4], 25);
    uint32_t ch = (a[4] & a[5]) ^ (~a[4] & a[6]);
    uint32_t t1 = a[7] + S1 + ch + early_k256[i] + w[i];
    uint32_t S0 = early_ror(a[0], 2) ^ early_ror(a[0], 13) ^ early_ror(a[0], 22);
    uint32_t mj = (a[0] & a[1]) ^ (a[0] & a[2]) ^ (a[1] & a[2]);
    uint32_t t2 = S0 + mj;
    memmove(a + 1, a, sizeof(uint32_t) * 7);
    a[4] += t1; a[0] = t1 + t2;
  }
  for (int i = 0; i < 8; ++i) s->h[i] += a[i];
}
static void early_sha_init(EarlySha *s) {
  static const uint32_t h0[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  memcpy(s->h, h0, sizeof h0); s->len = 0; s->fill = 0;
}
static void early_sha_add(EarlySha *s, const void *data, size_t n) {
  const uint8_t *p = data;
  s->len += n;
  while (n--) { s->buf[s->fill++] = *p++; if (s->fill == 64) { early_sha_block(s, s->buf); s->fill = 0; } }
}
static void early_sha_end(EarlySha *s, uint8_t out[32]) {
  uint64_t bits = s->len * 8;
  uint8_t pad = 0x80, zero = 0, len[8];
  early_sha_add(s, &pad, 1);
  while (s->fill != 56) early_sha_add(s, &zero, 1);
  for (int i = 0; i < 8; ++i) len[i] = (uint8_t)(bits >> (56 - 8 * i));
  early_sha_add(s, len, 8);
  for (int i = 0; i < 8; ++i) { out[4 * i] = (uint8_t)(s->h[i] >> 24); out[4 * i + 1] = (uint8_t)(s->h[i] >> 16);
    out[4 * i + 2] = (uint8_t)(s->h[i] >> 8); out[4 * i + 3] = (uint8_t)s->h[i]; }
}

/* The seed of early.py's EarlySearch.seed_of for this observation and legal order. */
static uint64_t early_seed(const TcObs *observation, const int *ids, int k) {
  TcObs obs;
  memset(&obs, 0, sizeof obs);
  memcpy(&obs, observation, offsetof(TcObs, known_returned) + sizeof obs.known_returned);
  EarlySha s; uint8_t digest[32]; char text[16];
  early_sha_init(&s);
  early_sha_add(&s, early_salt, sizeof early_salt - 1);
  early_sha_add(&s, &obs, sizeof obs);
  early_sha_add(&s, "[", 1);
  for (int i = 0; i < k; ++i) {
    int n = snprintf(text, sizeof text, i ? ", %d" : "%d", ids[i]);
    early_sha_add(&s, text, (size_t)n);
  }
  early_sha_add(&s, "]", 1);
  early_sha_end(&s, digest);
  uint64_t seed = 0;
  for (int i = 7; i >= 0; --i) seed = seed << 8 | digest[i];
  return seed;
}

/* Test hook: early_seed. */
uint64_t tb_early_seed(const TcObs *obs, const int32_t *ids, int k) {
  int copy[TC_NUM_ACTIONS_V2];
  if (!obs || !ids || k < 1 || k > TC_NUM_ACTIONS_V2) return 0;
  for (int i = 0; i < k; ++i) copy[i] = ids[i];
  return early_seed(obs, copy, k);
}

static int early_configure(double *dst, TcEnv **env_out, int *env_slots_out, const double *p, int n) {
  if (!p || n != EARLY_PARAMS) return -1;
  if (p[0] == 0) {
    memset(dst, 0, sizeof(double) * EARLY_PARAMS);
    if (*env_out) tc_env_free(*env_out);
    *env_out = NULL; *env_slots_out = 0;
    return 0;
  }
  for (int i = 0; i < n; ++i) if (!isfinite(p[i])) return -1;
  const int w = (int)p[0], w1 = (int)p[4], dd = (int)p[3];
  if (!envs[0] || !models[0] || bot_mode != 7 || p[0] != w || w < 2 || w > 4096 || !(p[1] >= 0) || !(p[2] >= 0) ||
      p[3] != dd || dd < 0 || dd > 6 || p[4] != w1 || w1 < 0 || (w1 && (w1 < 2 || w1 >= w)) || !(p[5] >= 0) ||
      (p[7] != 0 && p[7] != 1) || (p[8] != 0 && p[8] != 1)) return -1;
  const int slots = w * 13;
  if (!*env_out || *env_slots_out < slots) {
    if (*env_out) tc_env_free(*env_out);
    *env_out = tc_env_new(slots, 1);
    if (!*env_out) { *env_slots_out = 0; return -2; }
    *env_slots_out = slots;
    tc_env_set_encoder(*env_out, tc_mlp_encoder(models[0]));
    tc_env_set_equity(*env_out, match_equity);
    tc_env_set_options(*env_out, 0, 1);
    tc_env_set_exact_speed(*env_out, 1);
    tc_env_set_sooli(*env_out, 0, 0, 1, 0);
    tc_env_set_belief(*env_out, models[0], 4, 2.0, 0.5, 1);
  }
  memcpy(dst, p, sizeof(double) * EARLY_PARAMS);
  return 0;
}

int tb_configure_early_search(const double *p, int n) {
  return early_configure(early_p, &early_env, &early_env_slots, p, n);
}

/* Tricks 5-8 scope (research 2026-12-11, early8; off by default): the same search with its own settings,
 * environment and stats at unforced card decisions of ordinary play with 16..31 cards played. */
static double early8_p[EARLY_PARAMS];
static double early8_stats[EARLY_STATS];
static TcEnv *early8_env;
static int early8_env_slots;
int tb_configure_early_search8(const double *p, int n) {
  return early_configure(early8_p, &early8_env, &early8_env_slots, p, n);
}

/* Tricks 9-13 scope (research 2026-12-11, early13; off by default): the same search with its own settings,
 * environment and stats at unforced card decisions of ordinary play with 32..51 cards played. */
static double early13_p[EARLY_PARAMS];
static double early13_stats[EARLY_STATS];
static TcEnv *early13_env;
static int early13_env_slots;
int tb_configure_early_search13(const double *p, int n) {
  return early_configure(early13_p, &early13_env, &early13_env_slots, p, n);
}

int tb_early_search_stats(double *out, int reset) {
  if (!out) return -1;
  memcpy(out, early_stats, sizeof early_stats);
  if (reset) memset(early_stats, 0, sizeof early_stats);
  return EARLY_STATS;
}

int tb_early_search8_stats(double *out, int reset) {
  if (!out) return -1;
  memcpy(out, early8_stats, sizeof early8_stats);
  if (reset) memset(early8_stats, 0, sizeof early8_stats);
  return EARLY_STATS;
}

int tb_early_search13_stats(double *out, int reset) {
  if (!out) return -1;
  memcpy(out, early13_stats, sizeof early13_stats);
  if (reset) memset(early13_stats, 0, sizeof early13_stats);
  return EARLY_STATS;
}

static int early_in_scope(const TcObs *obs, int k) {
  return early_p[0] > 0 && early_env && k > 1 && obs->phase == TC_PH_PLAY && obs->soolaaja < 0 &&
         obs->n_played >= 1 && obs->n_played < 16;
}

static int early8_in_scope(const TcObs *obs, int k) {
  return early8_p[0] > 0 && early8_env && k > 1 && obs->phase == TC_PH_PLAY && obs->soolaaja < 0 &&
         obs->n_played >= 16 && obs->n_played < 32;
}

static int early13_in_scope(const TcObs *obs, int k) {
  return early13_p[0] > 0 && early13_env && k > 1 && obs->phase == TC_PH_PLAY && obs->soolaaja < 0 &&
         obs->n_played >= 32 && obs->n_played < 52;
}

/* neff of rows [0, n) of q (n x k): n^2 / sum of squared run lengths of identical rows. */
static double early_neff(const double *q, int n, int k) {
  double runs = 0; int cur = 1;
  for (int r = 1; r < n; ++r) {
    if (!memcmp(q + (size_t)r * k, q + (size_t)(r - 1) * k, sizeof(double) * (size_t)k)) ++cur;
    else { runs += (double)cur * cur; cur = 1; }
  }
  runs += (double)cur * cur;
  return (double)n * n / runs;
}

/* Gain of candidate b over j on rows [0, n) and its se (early.py's arithmetic). */
static void early_gain(const double *q, int n, int k, int b, int j, double neff, double *gain, double *se) {
  double mb = 0, mj = 0;
  for (int r = 0; r < n; ++r) { mb += q[(size_t)r * k + b]; mj += q[(size_t)r * k + j]; }
  mb /= n; mj /= n;
  *gain = mb - mj;
  double md = 0, var = 0;
  for (int r = 0; r < n; ++r) md += q[(size_t)r * k + b] - q[(size_t)r * k + j];
  md /= n;
  for (int r = 0; r < n; ++r) { double d = q[(size_t)r * k + b] - q[(size_t)r * k + j] - md; var += d * d; }
  var = n > 1 ? var / (n - 1) : 0;
  *se = sqrt((var > 0 ? var : 0) / neff);
}

/* The best candidate on rows [0, n): first maximum of the means (any = 1), or the first maximum
 * among candidates other than j (any = 0). */
static int early_best(const double *q, int n, int k, int j, int any) {
  int b = -1; double best = 0;
  for (int a = 0; a < k; ++a) {
    if (!any && a == j) continue;
    double m = 0;
    for (int r = 0; r < n; ++r) m += q[(size_t)r * k + a];
    m /= n;
    if (b < 0 || m > best) { b = a; best = m; }
  }
  return b;
}

/* The early search's core for one setting `ep` / stats `es` in environment `env` with play-out (and, through the
 * environment, play-inference) network `rollout`; `people` = the seats read as people (tc_env_set_belief_humans,
 * T4, eps 0.8). The controller's scopes call it through early_decide_s (role 0, its human mask without the seat);
 * tb_broad_choose (Nelli broad search, 2026-12-11) with a caller-owned environment and network. */
static int early_core(const double *ep, double *es, TcEnv *env, const TcMlp *rollout, int people,
                      const TcObs *observation, const TcObs *obs, const int *ids, int k, int ref) {
  const int w = (int)ep[0], w1 = (int)ep[4], dd = (int)ep[3];
  int32_t cand[TC_NUM_ACTIONS_V2]; int n = 0, j = -1;
  if (ep[7] == 1) {
    /* One card per H5 class: the reference for its own class, else the highest anchor logit. */
    int32_t reps[52]; const int32_t skip = ref; int m = h5_representatives(obs, ids, k, sym_logits, &skip, 1, reps, 52);
    uint64_t keep = 1ULL << ref;
    for (int i = 0; i < m; ++i) keep |= 1ULL << reps[i];
    for (int i = 0; i < k; ++i) if (ids[i] >= 0 && ids[i] < 52 && (keep >> ids[i] & 1)) cand[n++] = ids[i];
  } else {
    for (int i = 0; i < k; ++i) cand[n++] = ids[i];
  }
  for (int i = 0; i < n; ++i) if (cand[i] == ref) j = i;
  if (j < 0 || n < 2) return ref;
  uint64_t rng = early_seed(observation, ids, k);
  double *q = malloc(sizeof(double) * (size_t)w * n), means[TC_NUM_ACTIONS_V2];
  if (!q) return -3;
#ifdef TC_SPEED_PROF
  const int sp_tag0 = tc_sp_tag; tc_sp_tag = SPT_EARLY;
#endif
  const int dedup = tc_get_dedup_worlds(), fix = tc_get_showing_fix();
  tc_set_dedup_worlds(1);
  tc_set_showing_fix(ep[8] == 1);
  tc_env_set_belief_humans(env, people, 4.0, 0.8);
  es[0] += 1; es[8] = n;
  int drawn = w1 ? w1 : w, status = tc_search_world_values(env, rollout, obs, cand, n, drawn, dd, &rng, means, q);
  int result = ref, stage = 0;
  if (status == 0 && w1) {
    es[9] += w1;
    const int b1 = early_best(q, w1, n, j, 0);
    double g1, se1, neff1 = early_neff(q, w1, n);
    early_gain(q, w1, n, b1, j, neff1, &g1, &se1);
    if (g1 + ep[5] * se1 <= ep[2]) { stage = 1; es[10] += 1; }
    else if (ep[6] > 0 && g1 > ep[2] + ep[6] * se1 && g1 > ep[1] * se1 &&
             early_best(q, w1, n, j, 1) == b1) {
      stage = 1; result = cand[b1]; es[11] += 1;
      es[4] = g1; es[5] = se1; es[6] = neff1; es[7] = cand[b1];
    } else {
      es[2] += 1;
      status = tc_search_world_values(env, rollout, obs, cand, n, w - w1, dd, &rng, means, q + (size_t)w1 * n);
      drawn = w;
    }
  }
  if (status == 0 && !stage) {
    if (!w1) es[9] += w;
    const int b = early_best(q, w, n, j, 1);
    double gain = 0, se = 0, neff = early_neff(q, w, n);
    if (b != j) early_gain(q, w, n, b, j, neff, &gain, &se);
    else { double s1; early_gain(q, w, n, b, j, neff, &gain, &s1); }
    es[4] = gain; es[5] = se; es[6] = neff; es[7] = cand[b];
    if (b != j && gain > ep[2] && gain > ep[1] * se) result = cand[b];
  }
  tc_set_dedup_worlds(dedup);
  tc_set_showing_fix(fix);
  free(q);
#ifdef TC_SPEED_PROF
  tc_sp_tag = sp_tag0;
#endif
  if (status == -1) { es[3] += 1; return ref; }
  if (status) return -3;
  if (result != ref) es[1] += 1;
  (void)drawn;
  return result;
}

static int early_decide_s(const double *ep, double *es, TcEnv *env, int seat, const TcObs *observation,
                          const TcObs *obs, const int *ids, int k, int ref) {
  return early_core(ep, es, env, models[0], human_mask & ~(1 << seat), observation, obs, ids, k, ref);
}

static int early_decide(int seat, const TcObs *observation, const TcObs *obs, const int *ids, int k, int ref) {
  return early_decide_s(early_p, early_stats, early_env, seat, observation, obs, ids, k, ref);
}

static int early8_decide(int seat, const TcObs *observation, const TcObs *obs, const int *ids, int k, int ref) {
  return early_decide_s(early8_p, early8_stats, early8_env, seat, observation, obs, ids, k, ref);
}

static int early13_decide(int seat, const TcObs *observation, const TcObs *obs, const int *ids, int k, int ref) {
  return early_decide_s(early13_p, early13_stats, early13_env, seat, observation, obs, ids, k, ref);
}

/* ------------------------------------------------------------------ paired early search
 * Research (speed work 2026-12-11, audit C1/G1; off unless configured): the early search of two settings A and B
 * (tb_configure_early_search's arrays) at one decision, after the controller's own mode-7 decision `ref` in THIS
 * image (no mode-7 re-run; equal observations give equal mode-7 decisions and cursors), with each answer equal to
 * the answer of an image configured with that setting alone (early_decide), and the stats it would record.
 * Shared when A and B differ only in the rule (k, floor, race_c, race_switch) and in dd_left: the same worlds and
 * one play-out pass per stage (tc_search_world_values_pair; one search when dd_left is equal too); otherwise each
 * setting searches on its own. The image's own decisions are unaffected (early_p stays as configured, normally off).
 *   tb_configure_early_pair(a, b, 9): -1 invalid, 0 ok (worlds 0 in both: off).
 *   tb_early_pair(seat, obs, ids, k, ref, mask, out[2], stats[2 * 12]): the answers of the settings in mask (bit 0
 *   A, bit 1 B; an arm not asked for answers ref, uncounted) as card ids; stats per setting
 *   [searched, switched, stage 2, no world, last gain, last se, last neff, last best, last n, worlds drawn, stop
 *   keep, stop switch] for this call. Returns 0 (searched or out of scope: out = ref), -1 not configured, -3 failure. */
static double pair_p[2][EARLY_PARAMS];
/* Tricks 5-8 scope (early8, 2026-12-11): a second pair of settings used at decisions with 16..31 cards played
 * (tb_configure_early_pair8; each answer equal to an image configured with tb_configure_early_search8 alone);
 * pair_cur = the pair of the decision's scope. */
static double pair8_p[2][EARLY_PARAMS];
/* Tricks 9-13 scope (early13, 2026-12-11): a third pair used at decisions with 32..51 cards played
 * (tb_configure_early_pair13; each answer equal to an image configured with tb_configure_early_search13 alone). */
static double pair13_p[2][EARLY_PARAMS];
static double (*pair_cur)[EARLY_PARAMS] = pair_p;
static TcEnv *pair_env;
static int pair_env_slots;
int tc_search_world_values_pair(TcEnv *e, const TcMlp *m, const TcObs *o, const int32_t *actions, int k, int w,
                                int dd_a, int dd_b, uint64_t *rng, double *values_a, double *per_world_a,
                                double *values_b, double *per_world_b);

static int early_params_ok(const double *p) {
  for (int i = 0; i < EARLY_PARAMS; ++i) if (!isfinite(p[i])) return 0;
  const int w = (int)p[0], w1 = (int)p[4], dd = (int)p[3];
  return p[0] == w && w >= 2 && w <= 4096 && p[1] >= 0 && p[2] >= 0 && p[3] == dd && dd >= 0 && dd <= 6 &&
         p[4] == w1 && w1 >= 0 && (!w1 || (w1 >= 2 && w1 < w)) && p[5] >= 0 && (p[7] == 0 || p[7] == 1) &&
         (p[8] == 0 || p[8] == 1);
}

static int pair_off(double (*pp)[EARLY_PARAMS]) { return pp[0][0] == 0 && pp[1][0] == 0; }

static int pair_configure(double (*dst)[EARLY_PARAMS], const double *a, const double *b, int n) {
  if (!a || !b || n != EARLY_PARAMS) return -1;
  if (a[0] == 0 && b[0] == 0) {
    memset(dst, 0, sizeof(double) * 2 * EARLY_PARAMS);
    if (pair_off(pair_p) && pair_off(pair8_p) && pair_off(pair13_p)) {
      if (pair_env) tc_env_free(pair_env);
      pair_env = NULL; pair_env_slots = 0;
    }
    return 0;
  }
  if (!envs[0] || !models[0] || bot_mode != 7 || !early_params_ok(a) || !early_params_ok(b)) return -1;
  int slots = 13 * (int)(a[0] > b[0] ? a[0] : b[0]);
  /* the environment is shared by all scopes: as large as the other scopes' settings too */
  double (*scopes[3])[EARLY_PARAMS] = {pair_p, pair8_p, pair13_p};
  for (int c = 0; c < 3; ++c) {
    if (scopes[c] == dst) continue;
    for (int s = 0; s < 2; ++s) if (13 * (int)scopes[c][s][0] > slots) slots = 13 * (int)scopes[c][s][0];
  }
  if (!pair_env || pair_env_slots < slots) {
    if (pair_env) tc_env_free(pair_env);
    pair_env = tc_env_new(slots, 1);
    if (!pair_env) { pair_env_slots = 0; return -2; }
    pair_env_slots = slots;
    /* early_env's settings (tb_configure_early_search) */
    tc_env_set_encoder(pair_env, tc_mlp_encoder(models[0]));
    tc_env_set_equity(pair_env, match_equity);
    tc_env_set_options(pair_env, 0, 1);
    tc_env_set_exact_speed(pair_env, 1);
    tc_env_set_sooli(pair_env, 0, 0, 1, 0);
    tc_env_set_belief(pair_env, models[0], 4, 2.0, 0.5, 1);
  }
  memcpy(dst[0], a, sizeof(double) * EARLY_PARAMS);
  memcpy(dst[1], b, sizeof(double) * EARLY_PARAMS);
  return 0;
}

int tb_configure_early_pair(const double *a, const double *b, int n) { return pair_configure(pair_p, a, b, n); }

/* ------------------------------------------------------------------ Nelli broad search
 * Research (2026-12-11, audit_deliverables/tuppi_nelli_broad_20261211; off unless the caller asks): the early search
 * (early_core, the rule and racing of tb_configure_early_search; candidates must be 0 = every legal card) for the
 * hosted lite bot (tuppi_ai.lite LiteOptions.broad_worlds), at an unforced card decision of ordinary play (no accepted
 * sooli) after the agent has decided `ref`. The caller owns `env` (at least 13 x p[0] game slots, configured as the
 * controller's early-search environment: encoder and play inference of the play-out network (PIB4, T2, eps 0.5, all
 * seats), exact speed, sooli by the heuristics (tc_env_set_sooli(env, 0, 0, 1, 0)), single deal, the bot's equity
 * table) and `rollout` (the play-out network). `people` = seats played by people (the actor's bit is ignored);
 * `stats` 12 doubles, accumulated as tb_early_search_stats. The world stream is seeded from the observation and the
 * legal ids (early_seed): no cursor of the caller moves and equal observations give equal answers.
 * Returns the card id, -1 on invalid arguments, -3 on a failure. */
int tb_broad_choose(TcEnv *env, const TcMlp *rollout, const TcObs *obs, const int32_t *ids, int k, int ref,
                    const double *p, int n, int people, double *stats) {
  if (!env || !rollout || !obs || !ids || !p || !stats || n != EARLY_PARAMS || !early_params_ok(p) || p[7] != 0 ||
      k < 1 || k > TC_NUM_ACTIONS_V2 || obs->seat > 3 || people < 0 || people > 15) return -1;
  int local[TC_NUM_ACTIONS_V2], found = 0;
  for (int i = 0; i < k; ++i) { local[i] = ids[i]; if (ids[i] == ref) found = 1; }
  if (!found) return -1;
  if (k < 2 || obs->phase != TC_PH_PLAY || obs->soolaaja >= 0) return ref;
  return early_core(p, stats, env, rollout, people & ~(1 << obs->seat), obs, obs, local, k, ref);
}

/* Tricks 5-8 (early8): the pair used at decisions with 16..31 cards played. */
int tb_configure_early_pair8(const double *a, const double *b, int n) { return pair_configure(pair8_p, a, b, n); }

/* Tricks 9-13 (early13): the pair used at decisions with 32..51 cards played. */
int tb_configure_early_pair13(const double *a, const double *b, int n) { return pair_configure(pair13_p, a, b, n); }

/* One setting's state through the stages (early_decide's rule, step by step). */
typedef struct { const double *p; int active, stage, result; double *st; } PairArm;

/* early_decide's stage-1 rule on rows [0, w1): 1 stop keeping j, 2 switch at stage 1, 0 continue. */
static int pair_stage1(PairArm *a, const double *q, int w1, int n, int j, const int32_t *cand) {
  a->st[9] += w1;
  const int b1 = early_best(q, w1, n, j, 0);
  double g1, se1, neff1 = early_neff(q, w1, n);
  early_gain(q, w1, n, b1, j, neff1, &g1, &se1);
  if (g1 + a->p[5] * se1 <= a->p[2]) { a->st[10] += 1; return 1; }
  if (a->p[6] > 0 && g1 > a->p[2] + a->p[6] * se1 && g1 > a->p[1] * se1 && early_best(q, w1, n, j, 1) == b1) {
    a->result = cand[b1]; a->st[11] += 1;
    a->st[4] = g1; a->st[5] = se1; a->st[6] = neff1; a->st[7] = cand[b1];
    return 2;
  }
  a->st[2] += 1;
  return 0;
}

/* early_decide's final rule on rows [0, w). */
static void pair_final(PairArm *a, const double *q, int w, int n, int j, const int32_t *cand, int staged) {
  if (!staged) a->st[9] += w;
  const int b = early_best(q, w, n, j, 1);
  double gain = 0, se = 0, neff = early_neff(q, w, n);
  if (b != j) early_gain(q, w, n, b, j, neff, &gain, &se);
  else { double s1; early_gain(q, w, n, b, j, neff, &gain, &s1); }
  a->st[4] = gain; a->st[5] = se; a->st[6] = neff; a->st[7] = cand[b];
  if (b != j && gain > a->p[2] && gain > a->p[1] * se) a->result = cand[b];
}

static int pair_shared(const double *a, const double *b) {
  return a[0] == b[0] && a[4] == b[4] && a[7] == b[7] && a[8] == b[8];
}

/* Values of rows [r0, r0 + rows) for the arms in `which` (bit 0 A, bit 1 B) into qa / qb, shared when allowed. */
static int pair_values(const TcObs *obs, const int32_t *cand, int n, int r0, int rows, int which, int shared,
                       uint64_t *rng, double *qa, double *qb, double *means) {
  const int dda = (int)pair_cur[0][3], ddb = (int)pair_cur[1][3];
  if (which == 3 && shared) {
    double means_b[TC_NUM_ACTIONS_V2];
    return tc_search_world_values_pair(pair_env, models[0], obs, cand, n, rows, dda, ddb, rng, means,
                                       qa + (size_t)r0 * n, means_b, qb + (size_t)r0 * n);
  }
  return which & 1 ? tc_search_world_values(pair_env, models[0], obs, cand, n, rows, dda, rng, means, qa + (size_t)r0 * n)
                   : tc_search_world_values(pair_env, models[0], obs, cand, n, rows, ddb, rng, means, qb + (size_t)r0 * n);
}

/* One setting alone (when the settings cannot share worlds): early_decide's search for p with rule state a. */
static int pair_single(PairArm *a, int which, const TcObs *obs, const int32_t *cand, int n, int j, uint64_t seed,
                       double *q) {
  const int w = (int)a->p[0], w1 = (int)a->p[4];
  uint64_t rng = seed;
  double means[TC_NUM_ACTIONS_V2];
  int status = pair_values(obs, cand, n, 0, w1 ? w1 : w, which, 0, &rng, which & 1 ? q : NULL, which & 2 ? q : NULL, means);
  int staged = 0;
  if (status == 0 && w1) {
    staged = 1;
    a->stage = pair_stage1(a, q, w1, n, j, cand);
    if (!a->stage) status = pair_values(obs, cand, n, w1, w - w1, which, 0, &rng, which & 1 ? q : NULL,
                                        which & 2 ? q : NULL, means);
  }
  if (status == 0 && !a->stage) pair_final(a, q, w, n, j, cand, staged);
  return status;
}

/* Label capture (early13, 2026-12-11; research, read-only side output): the last tb_early_pair call's per-candidate
 * means over the rows its rule used (w1 if it stopped at stage 1, else w) and the standard error of each candidate's
 * paired difference to the reference card (sqrt(var / neff), as early_gain), per slot. Never changes a decision. */
static int pair_last_n[2], pair_last_rows[2], pair_last_j[2];
static int32_t pair_last_cand[2][TC_NUM_ACTIONS_V2];
static double pair_last_mean[2][TC_NUM_ACTIONS_V2], pair_last_se[2][TC_NUM_ACTIONS_V2], pair_last_neff[2];

static void pair_capture(int s, const double *q, int rows, int n, int j, const int32_t *cand) {
  const double neff = early_neff(q, rows, n);
  pair_last_n[s] = n; pair_last_rows[s] = rows; pair_last_j[s] = j; pair_last_neff[s] = neff;
  for (int c = 0; c < n; ++c) {
    double g, se;
    early_gain(q, rows, n, c, j, neff, &g, &se);
    double m = 0;
    for (int r = 0; r < rows; ++r) m += q[(size_t)r * n + c];
    pair_last_cand[s][c] = cand[c]; pair_last_mean[s][c] = m / rows; pair_last_se[s][c] = se;
  }
}

/* tb_early_pair_values(slot, cand, mean, se, meta[4]): the last call's capture for slot 0 (A) / 1 (B): returns the
 * number of candidates n (0: the slot did not search or found no world); meta = [rows, neff, reference index, 0]. */
int tb_early_pair_values(int slot, int32_t *cand, double *mean, double *se, double *meta) {
  if (slot < 0 || slot > 1 || !cand || !mean || !se || !meta) return -1;
  const int n = pair_last_n[slot];
  for (int c = 0; c < n; ++c) { cand[c] = pair_last_cand[slot][c]; mean[c] = pair_last_mean[slot][c]; se[c] = pair_last_se[slot][c]; }
  meta[0] = pair_last_rows[slot]; meta[1] = pair_last_neff[slot]; meta[2] = pair_last_j[slot]; meta[3] = 0;
  return n;
}

int tb_early_pair(int seat, const TcObs *observation, const int32_t *legal, int k, int ref, int mask, int32_t *out,
                  double *stats) {
  pair_last_n[0] = pair_last_n[1] = 0;
  if (!observation || !legal || !out || !stats || seat < 0 || seat > 3 || k < 1 || k > TC_NUM_ACTIONS_V2) return -3;
  if (!pair_env || (pair_off(pair_p) && pair_off(pair8_p) && pair_off(pair13_p))) return -1;
  memset(stats, 0, sizeof(double) * 2 * EARLY_STATS);
  out[0] = out[1] = ref;
  TcObs obs = *observation;
  int ids[TC_NUM_ACTIONS_V2];
  for (int i = 0; i < k; ++i) ids[i] = legal[i];
  if (!(k > 1 && obs.phase == TC_PH_PLAY && obs.soolaaja < 0 && obs.n_played >= 1 && obs.n_played < 52)) return 0;
  pair_cur = obs.n_played < 16 ? pair_p : obs.n_played < 32 ? pair8_p : pair13_p;
  /* Candidates: as early_decide (setting A's candidates option; B's must be equal to share, else B on its own). */
  int32_t cand[2][TC_NUM_ACTIONS_V2]; int nc[2] = {0, 0}, jj[2] = {-1, -1};
  for (int s = 0; s < 2; ++s) {
    if (pair_cur[s][7] == 1) {
      int32_t reps[52]; const int32_t skip = ref; int m = h5_representatives(&obs, ids, k, sym_logits, &skip, 1, reps, 52);
      uint64_t keep = 1ULL << ref;
      for (int i = 0; i < m; ++i) keep |= 1ULL << reps[i];
      for (int i = 0; i < k; ++i) if (ids[i] >= 0 && ids[i] < 52 && (keep >> ids[i] & 1)) cand[s][nc[s]++] = ids[i];
    } else {
      for (int i = 0; i < k; ++i) cand[s][nc[s]++] = ids[i];
    }
    for (int i = 0; i < nc[s]; ++i) if (cand[s][i] == ref) jj[s] = i;
  }
  PairArm arm[2] = {{pair_cur[0], 0, 0, ref, stats}, {pair_cur[1], 0, 0, ref, stats + EARLY_STATS}};
  for (int s = 0; s < 2; ++s) {
    arm[s].active = (mask >> s & 1) && pair_cur[s][0] > 0 && jj[s] >= 0 && nc[s] >= 2;
    if (arm[s].active) { arm[s].st[0] += 1; arm[s].st[8] = nc[s]; }
  }
  if (!arm[0].active && !arm[1].active) return 0;
  const uint64_t seed = early_seed(observation, ids, k);
  const int dedup = tc_get_dedup_worlds(), fix = tc_get_showing_fix();
  const int both = arm[0].active && arm[1].active;
  const int shared = both && pair_shared(pair_cur[0], pair_cur[1]);
  int status[2] = {0, 0};
  const int wmax = (int)(pair_cur[0][0] > pair_cur[1][0] ? pair_cur[0][0] : pair_cur[1][0]);
  double *q[2] = {malloc(sizeof(double) * (size_t)wmax * nc[0]), malloc(sizeof(double) * (size_t)wmax * nc[1])};
  if (!q[0] || !q[1]) { free(q[0]); free(q[1]); return -3; }
  tc_set_dedup_worlds(1);
  tc_env_set_belief_humans(pair_env, human_mask & ~(1 << seat), 4.0, 0.8);
  if (shared) {
    /* same worlds, candidates, stages and showing fix: one world stream for both */
    tc_set_showing_fix(pair_cur[0][8] == 1);
    const int w = (int)pair_cur[0][0], w1 = (int)pair_cur[0][4], n = nc[0], j = jj[0];
    uint64_t rng = seed;
    double means[TC_NUM_ACTIONS_V2];
    const int st1 = pair_values(&obs, cand[0], n, 0, w1 ? w1 : w, 3, 1, &rng, q[0], q[1], means);
    int st2 = 0, staged = 0;
    if (st1 == 0 && w1) {
      staged = 1;
      for (int s = 0; s < 2; ++s) arm[s].stage = pair_stage1(&arm[s], q[s], w1, n, j, cand[0]);
      const int which = (!arm[0].stage ? 1 : 0) | (!arm[1].stage ? 2 : 0);
      if (which) st2 = pair_values(&obs, cand[0], n, w1, w - w1, which, 1, &rng, q[0], q[1], means);
    }
    for (int s = 0; s < 2; ++s) {
      status[s] = st1 ? st1 : arm[s].stage ? 0 : st2;
      if (status[s] == 0 && !arm[s].stage) pair_final(&arm[s], q[s], w, n, j, cand[0], staged);
    }
  } else {
    for (int s = 0; s < 2; ++s) {
      if (!arm[s].active) continue;
      tc_set_showing_fix(pair_cur[s][8] == 1);
      status[s] = pair_single(&arm[s], s ? 2 : 1, &obs, cand[s], nc[s], jj[s], seed, q[s]);
    }
  }
  tc_set_dedup_worlds(dedup);
  tc_set_showing_fix(fix);
  for (int s = 0; s < 2; ++s) {
    if (!arm[s].active || status[s]) continue;
    const double *pp = shared ? pair_cur[0] : pair_cur[s];
    const int w = (int)pp[0], w1 = (int)pp[4];
    pair_capture(s, q[s], (w1 && arm[s].stage) ? w1 : w, shared ? nc[0] : nc[s], shared ? jj[0] : jj[s],
                 shared ? cand[0] : cand[s]);
  }
  free(q[0]); free(q[1]);
  for (int s = 0; s < 2; ++s) {
    if (!arm[s].active) continue;
    if (status[s] == -1) { arm[s].st[3] += 1; out[s] = ref; continue; }
    if (status[s]) return -3;
    out[s] = arm[s].result;
    if (arm[s].result != ref) arm[s].st[1] += 1;
  }
  return 0;
}

#ifdef TC_SPEED_PROF
static int choose_observation_body(int seat, const TcObs *observation, const int *legal, int k);
static int choose_observation(int seat, const TcObs *observation, const int *legal, int k) {
  const TcObs *o = observation;
  const int t = o->n_played / 4;
  tc_sp_tag = o->phase == TC_PH_SHOW ? SPT_BID : o->phase == TC_PH_PLAY ? (t < 4 ? SPT_SYM1 : t < 8 ? SPT_SYM2 : SPT_SYM3)
            : o->phase == TC_PH_SOOLI_OFFER ? SPT_OFFER : o->phase > TC_PH_SOOLI_OFFER ? SPT_SPLAY : SPT_OTHER;
  long sp_c0 = 0;
  for (int i = 0; i < SPT_NTAGS; i++) sp_c0 += tc_sp_k[i][SPK_CDRAWS];
  SP_T(sp_d);
  int r = choose_observation_body(seat, observation, legal, k);
  if (k > 1) { SP_ADD(SPC_DECIDE, sp_d); SP_CNT(SPK_DECISIONS, 1); }
  for (int i = 0; i < SPT_NTAGS; i++) sp_c0 -= tc_sp_k[i][SPK_CDRAWS];
  if (sp_c0 < 0) SP_CNT(SPK_CDEC, 1);
  tc_sp_tag = SPT_OTHER;
  return r;
}
#define choose_observation choose_observation_body
#endif
static int choose_observation(int seat, const TcObs *observation, const int *legal, int k) {
  last_count = 0;
  TcObs obs = *observation;
  int ids[TC_NUM_ACTIONS_V2];
  memcpy(ids, legal, sizeof(int) * k);
  if (k == 0) return -2;
  sym_count = 0; sym_ncand = 0;
  if (k == 1) return ids[0];
  if (bot_mode == 7) {
    int action = choose_rc2c(seat, &obs, ids, k);
    rc_trace.base_action = action;
    if (action >= 0 && early_in_scope(&obs, k)) action = early_decide(seat, observation, &obs, ids, k, action);
    else if (action >= 0 && early8_in_scope(&obs, k)) action = early8_decide(seat, observation, &obs, ids, k, action);
    else if (action >= 0 && early13_in_scope(&obs, k)) action = early13_decide(seat, observation, &obs, ids, k, action);
    return action;
  }
  if (sym_mode(bot_mode)) return choose_sym(seat, &obs, ids, k);
  if (lite_mode(bot_mode)) {
    if (obs.phase >= TC_PH_SOOLI_OFFER) {
      /* Nelli 2.0 (release 13 December 2026): mode 8 plays Nelli 1.9's searched sooli acceptance and
       * sooli play when tb_configure_sooli_search / tb_configure_sooli_play set them (off by default, so
       * every earlier mode-8 bot is unchanged). The same cores as the hosted lite bot's
       * tb_sooli_offer_choose / tb_sooli_play_choose, on the seat's environment (play inference on role 0,
       * sooli by the heuristics, exact speed, as tuppi_ai.lite._Sooli's) and the seat's sooli cursor. */
      if (bot_mode == 8 && obs.phase == TC_PH_SOOLI_OFFER && sooli_w > 0) return sooli_offer_searched(seat, &obs);
      if (bot_mode == 8 && obs.phase > TC_PH_SOOLI_OFFER && splay_w > 0) return sooli_play_searched(seat, &obs, ids, k);
      return tc_sooli_policy(&obs, &rngs[seat]);
    }
    TcMlp *model = anchor_model();
    uint8_t features[2048]; float q[TC_NUM_ACTIONS];
    if (look_sym == 2) {
      if (sym2_logits(model, &obs, q)) return -3;
    } else {
      tc_encode_v(&obs, features, tc_mlp_encoder(model));
      tc_mlp_forward(model, features, 1, q);
    }
    int best = 0;
    for (int i = 1; i < k; ++i)
      if (q[ids[i]] > q[ids[best]] || (q[ids[i]] == q[ids[best]] && ids[i] < ids[best])) best = i;
    int action = ids[best];
    if (bot_mode == 8 && look_window(&obs)) {
      /* Mode 8: the look-ahead's card when it differs from the greedy one. */
      int look = look_sym == 2 ? tb_look_choose_q(envs[seat], models[0], &obs, q, ids, k, &look_rngs[seat])
                               : tb_look_choose(envs[seat], models[0], model, &obs, ids, k, &look_rngs[seat]);
      if (look < 0) return -3;
      if (look != action) return look;
    }
    if (tc_lite_net_applies(&obs, 9, 0))
      action = tc_lite_net_h(net_model_for(bot_mode), match_equity, &obs, action, 16, 4,
                            human_mask & ~(1 << seat), 4.0, 0.8, &gate_rngs[seat], &belief_rngs[seat]);
    return action;
  }
  double values[TC_NUM_ACTIONS_V2]; int best;
  if (obs.phase >= TC_PH_SOOLI_OFFER) {
    if (obs.phase == TC_PH_SOOLI_OFFER) {
      set_sooli(seat, 1);
      if (tc_search_values(envs[seat], models[0], &obs, ids, k, worlds, 6, &rngs[seat], values)) return -3;
      best = values[1] - values[0] > 0.02 ? 1 : 0;
    } else {
      int heuristic = tc_sooli_policy(&obs, &rngs[seat]);
      if (obs.phase == TC_PH_SOOLI_RETURN) return heuristic;
      int ordered[TC_NUM_ACTIONS_V2], n = 0; ordered[n++] = heuristic;
      for (int i = 0; i < k; ++i) if (ids[i] != heuristic) ordered[n++] = ids[i];
      if (n != k) return -4;
      memcpy(ids, ordered, sizeof(int) * k); set_sooli(seat, 2);
      if (tc_search_values(envs[seat], models[0], &obs, ids, k, worlds, 6, &rngs[seat], values)) return -3;
      best = argmax(values, k);
    }
  } else {
    if (obs.phase == TC_PH_SHOW && bid_mode == 1) return ids[anchor_index(&obs, ids, k)];
    /* Preserve the current v3 controller's persistent sooli setting. */
    if (obs.phase == TC_PH_SHOW && worlds > 128) best = adaptive(seat, &obs, ids, k, values);
    else {
      if (tc_search_values(envs[seat], models[0], &obs, ids, k, worlds, 6, &rngs[seat], values)) return -3;
      best = argmax(values, k);
    }
    if (best < 0) return -3;
    int anchor = anchor_index(&obs, ids, k);
    double margin = obs.phase == TC_PH_SHOW ? 0.03 : 0.003;
    if (values[anchor] >= values[best] - margin) best = anchor;
  }
  last_count = k;
  memcpy(last_ids, ids, sizeof(int) * k); memcpy(last_values, values, sizeof(double) * k);
  return ids[best];
}
#ifdef TC_SPEED_PROF
#undef choose_observation
#endif

int tb_choose(int seat) {
  last_count = 0;
  if (seat != game.cur || seat < 0 || seat > 3 || !envs[seat] || !mode_ready(bot_mode) || game.phase == TC_PH_DONE) return -1;
  TcObs obs; tc_observe(&game, seat, &obs);
  int ids[TC_NUM_ACTIONS_V2], k = tb_legal(seat, ids);
  return choose_observation(seat, &obs, ids, k);
}

/* Trusted server adapter: only the acting seat's observation, never a full
 * deal. Preserve the authoritative engine's legal-action order for ties and
 * per-action RNG assignment. Validate its complete legal set before search. */
int tb_choose_observation(const TcObs *obs, const int32_t *ids, int k) {
  last_count = 0;
  if (!obs || !ids || obs->seat > 3 || !envs[obs->seat] || !mode_ready(bot_mode) || k < 1 || k > TC_NUM_ACTIONS_V2 ||
      obs->phase == TC_PH_DONE || obs->phase > TC_PH_SOOLI_PLAY || obs->dealer > 3 ||
      obs->n_shows > 4 || obs->n_played > 52 || obs->n_decisions > 2 ||
      (obs->hand >> 52) || obs->ruleset != 3) return -1;
  int canonical[TC_NUM_ACTIONS_V2], count = tc_legal_obs(obs, canonical);
  if (count != k) return -2;
  for (int i = 0; i < k; ++i) {
    int found = 0;
    for (int j = 0; j < count; ++j) if (ids[i] == canonical[j]) ++found;
    for (int j = 0; j < i; ++j) if (ids[i] == ids[j]) return -2;
    if (found != 1) return -2;
  }
  return choose_observation(obs->seat, obs, ids, k);
}

int tb_values(int32_t *ids, double *values) {
  memcpy(ids, last_ids, sizeof(int) * last_count); memcpy(values, last_values, sizeof(double) * last_count);
  return last_count;
}

/* Uses only the acting seat's legal observation. Context pointers must be
 * copies until the chosen action is accepted; no live cursors are mutated. */
int tb_dan_choose_observation(const TcObs *obs, const int32_t *ids, int k,
    const TcDanConfig *config, uint64_t *base_rng, TcDanContext *proposal, TcDanResult *result) {
  if (!obs || !ids || !base_rng || !proposal || !result || !tc_dan_config_valid(config) ||
      !models[1] || !envs[0] || obs->seat > 3 || obs->dealer > 3 || k < 1 || k > TC_NUM_ACTIONS_V2 ||
      obs->phase == TC_PH_DONE || obs->phase > TC_PH_SOOLI_PLAY || obs->n_played > 52 ||
      obs->n_shows > 4 || obs->n_decisions > 2 || obs->ruleset != 3 || (obs->hand >> 52)) return -1;
  int canonical[TC_NUM_ACTIONS_V2], n = tc_legal_obs(obs, canonical);
  if (n != k) return -2;
  for (int i = 0; i < k; i++) {
    int found = 0;
    for (int j = 0; j < n; j++) found += ids[i] == canonical[j];
    for (int j = 0; j < i; j++) if (ids[i] == ids[j]) return -2;
    if (found != 1) return -2;
  }
  uint64_t next_base = *base_rng;
  int base = ids[0];
  if (obs->phase == TC_PH_SHOW) {
    /* Dan 1.1 uses the actual Nelli 1.1 bidding network, with a one-way RAMI
     * veto; card play and rollouts continue on plain VRPO3. */
    TcDanBidResult bid;
    if (!models[2] || tc_dan_bid(models[2], obs, ids, k, config->rami_margin, &bid)) return -5;
    base = bid.action;
  }
  else if (k > 1 && obs->phase >= TC_PH_SOOLI_OFFER) base = tc_sooli_policy(obs, &next_base);
  else if (k > 1) {
    uint8_t features[2048]; float q[TC_NUM_ACTIONS];
    tc_encode_v(obs, features, tc_mlp_encoder(models[1]));
    tc_mlp_forward(models[1], features, 1, q);
    for (int i = 1; i < k; i++)
      if (q[ids[i]] > q[base] || (q[ids[i]] == q[base] && ids[i] < base)) base = ids[i];
  }
  int seat = obs->seat;
  int need = tc_dan_allowance(obs, config) > 0 && k > 1 && base < 52 && base % 13 < 11 &&
             proposal->remaining > config->epsilon;
  if (need && (!dan_envs[seat] || dan_env_worlds[seat] != config->worlds)) {
    if (dan_envs[seat]) tc_env_free(dan_envs[seat]);
    dan_envs[seat] = tc_env_new(config->worlds * 13, 0);
    dan_env_worlds[seat] = config->worlds;
    if (!dan_envs[seat]) return -3;
    tc_env_set_equity(dan_envs[seat], match_equity);
    tc_env_set_options(dan_envs[seat], 0, 1);
  }
  if (tc_dan_choose(dan_envs[seat], models[1], obs, ids, k, base, config, proposal, result)) return -4;
  *base_rng = next_base;
  return result->action;
}

int tb_dan_choose(int seat, const TcDanConfig *config, uint64_t *base_rng,
                  TcDanContext *proposal, TcDanResult *result) {
  if (seat < 0 || seat > 3 || game.cur != seat || game.phase == TC_PH_DONE) return -1;
  TcObs obs; tc_observe(&game, seat, &obs);
  int32_t ids[TC_NUM_ACTIONS_V2]; int k = tb_legal(seat, ids);
  return tb_dan_choose_observation(&obs, ids, k, config, base_rng, proposal, result);
}

/* Browser save ABI for Dan 1.1. All values are uint32 words, including the
 * exact double bits of the ledger. A proposal never mutates the before row. */
#define DAN_WORDS 8
#define DAN_MAGIC UINT32_C(0xDA110001)
static uint64_t dan_u64(const uint32_t *p) { return (uint64_t)p[0] | ((uint64_t)p[1] << 32); }
static void dan_put_u64(uint32_t *p, uint64_t v) { p[0] = (uint32_t)v; p[1] = (uint32_t)(v >> 32); }
int tb_dan_context_words(void) { return DAN_WORDS; }
int tb_dan_validate_context(const uint32_t *row) {
  if (!row || row[6] != DAN_MAGIC || row[7] != 0) return -1;
  uint64_t bits = dan_u64(row+4); double remaining; memcpy(&remaining, &bits, sizeof remaining);
  TcDanConfig cfg; tc_dan_default_config(&cfg);
  return isfinite(remaining) && remaining >= 0 && remaining <= cfg.deal_loss ? 0 : -1;
}
int tb_dan_reset_deal(uint32_t *row) {
  if (tb_dan_validate_context(row)) return -1;
  TcDanConfig cfg; tc_dan_default_config(&cfg);
  uint64_t bits; memcpy(&bits, &cfg.deal_loss, sizeof bits); dan_put_u64(row+4, bits);
  return 0;
}
int tb_dan_initial_context(int seat, uint32_t *out) {
  if (!out || seat < 0 || seat > 3) return -1;
  memset(out, 0, sizeof(uint32_t)*DAN_WORDS);
  dan_put_u64(out, UINT64_C(0x9E3779B97F4A7C15)*(seat+1));
  dan_put_u64(out+2, UINT64_C(0xDAA00000)+seat);
  out[6] = DAN_MAGIC;
  return tb_dan_reset_deal(out);
}
int tb_dan_choose_context(int seat, const uint32_t *before, uint32_t *after) {
  last_count = 0;
  if (!after || tb_dan_validate_context(before)) return -1;
  TcDanConfig cfg; tc_dan_default_config(&cfg);
  uint64_t base = dan_u64(before), bits = dan_u64(before+4);
  TcDanContext proposal = {.rng=dan_u64(before+2)};
  memcpy(&proposal.remaining, &bits, sizeof proposal.remaining);
  TcDanResult result;
  int action = tb_dan_choose(seat, &cfg, &base, &proposal, &result);
  if (action < 0) return action;
  memcpy(after, before, sizeof(uint32_t)*DAN_WORDS);
  dan_put_u64(after, base); dan_put_u64(after+2, proposal.rng);
  memcpy(&bits, &proposal.remaining, sizeof bits); dan_put_u64(after+4, bits);
  if (result.k) {
    int32_t ids[TC_NUM_ACTIONS_V2]; int k = tb_legal(seat, ids);
    if (k != result.k) return -6;
    last_count = k;
    memcpy(last_ids, ids, sizeof(int)*k); memcpy(last_values, result.means, sizeof(double)*k);
  }
  return action;
}

int tb_observation_size(void) { return sizeof(TcObs); }
int tb_observation(int seat, uint8_t *out) {
  if (seat < 0 || seat > 3 || !out) return -1;
  TcObs obs; tc_observe(&game, seat, &obs); memcpy(out, &obs, sizeof obs); return 0;
}
int tb_features(int seat, int encoder, uint8_t *out) {
  if (seat < 0 || seat > 3 || !out || encoder < 1 || encoder > 2) return -1;
  TcObs obs; tc_observe(&game, seat, &obs); tc_encode_v(&obs, out, encoder); return tc_feature_dim_v(encoder);
}
int tb_inference(int role, const uint8_t *features, int rows, float *out) {
  if (role < 0 || role > 2 || !models[role] || rows < 1 || rows > 64) return -1;
  tc_mlp_forward(models[role], features, rows, out); return 0;
}

/* ---------------------------------------------------------------- coach analysis
 * Training tab (10 December 2026; audit_deliverables/tuppi_coach_native_20261210). tb_analyse
 * reports, for the seat to act, the configured look-ahead bot's decision (modes 5, 6 and 7:
 * Heidi 1.5, Heidi 1.6, and Heidi 1.7 = mode 7 with tb_configure_sooli_search and
 * tb_configure_sooli_play) and values the player's move against it on fresh worlds.
 *
 * 1. The decision: every seat's cursors and sooli words and the process-wide decision state
 *    (tb_values' record, mode 5's shortlist, logits and gains, the sooli searches' statistics) are
 *    saved, the unmodified decision runs (choose_observation, as tb_choose), its trace is read,
 *    and everything is restored: the call changes no later decision and no tb_context word. (The
 *    measurement-only tb_belief_profile / tb_belief_counters totals do include its work.)
 * 2. Fresh-world valuation (card play, bids, and Heidi 1.7's sooli offers; two or more
 *    candidates): `worlds` worlds from a separate stream, seeded from a hash of the seat's context
 *    before the decision, the position's phase / bid / card / sooli counts and a fixed tag (the seat's
 *    cursor never moves), drawn as the bot's own searches draw them (play inference in card play
 *    and at offers, none in bidding), every candidate played out on the same worlds with the play-out
 *    settings of the bot's first search (small network, role 0, no solver tail), in a private
 *    environment of worlds * 8 game slots (play's environments are unchanged). Candidates, at most
 *    8: Heidi's choice (index 0, the reference), the played action, the shortlist (anchor first),
 *    mode 7's late-trick class representatives; at an offer, Heidi's answer and the other one.
 *    gain[j] = mean over worlds of value[j] - value[0], exactly 0 for Heidi's own action. Its SE
 *    counts a world repeated by play-inference resampling once: over the distinct worlds (runs of
 *    equal adjacent worlds) with copy-count weights m, se^2 = D/(D-1) sum (m/w)^2 (dbar - gain)^2
 *    (D distinct worlds; the per-world SE, which treats copies as independent, is reported for the
 *    played action too, and ess = w^2 / sum m^2).
 * 3. Sooli: Heidi 1.7's offers report the decision's own search (other answer minus the
 *    heuristic's over its 512 worlds, per-world SE) in sooli_gain / sooli_se and the fresh-world
 *    valuation (the consistent option, used for gain / gain_se); sooli play (give, return, sooli
 *    tricks) reports the choice and agreement only (its solver counts are not equity); with the
 *    searches off (Heidi 1.6) every sooli decision is the heuristic's, without values.
 *
 * Output: TBA_SIZE doubles (tb_analysis_size); NaN where a field does not apply.
 *   header 0-39 (TBA_* fields below); candidates at 40 (8 x 8: action, prior, flags, mean, gain, se,
 *   first-search mean, first-search gain); the first search's shortlist at 104 (4 x 5: action, prior,
 *   mean, gain over the anchor, se); mode 7's class representatives at 124 and 256-world re-check at
 *   136 (4 x 3: action, gain over the anchor, se); sooli play at 148 (candidates, the heuristic's
 *   index, the chosen index); card locations at 152 (52 x 3: share of the analysis worlds with the
 *   card at seat + 1, + 2, + 3).
 * Returns the status (>= 0) or a negative error (-1 refused, -2 bad legal set or played action,
 * -3 allocation or search failure). */
enum {
  TBA_SIZE = 320, TBA_MAX_CAND = 8, TBA_CAND = 40, TBA_CAND_STRIDE = 8, TBA_SHORT = 104, TBA_SHORT_STRIDE = 5,
  TBA_H5 = 124, TBA_RECHECK = 136, TBA_TRACE_STRIDE = 3, TBA_SPLAY = 148, TBA_LOC = 152,
  TBA_DEFAULT_WORLDS = 128, TBA_MAX_WORLDS = 512
};
/* Header fields. */
enum {
  TBA_VERSION, TBA_STATUS, TBA_SEAT, TBA_PHASE, TBA_CHOSEN, TBA_PLAYED, TBA_ANCHOR, TBA_BASE_EQUITY,
  TBA_WORLDS, TBA_WORLDS_USED, TBA_DISTINCT, TBA_NCAND, TBA_PLAYED_INDEX, TBA_SHORT_N, TBA_FIRST_SEARCHED,
  TBA_FIRST_WINNER, TBA_H5_RAN, TBA_H5_N, TBA_H5_WINNER, TBA_RECHECK_RAN, TBA_RECHECK_WINNER,
  TBA_SOOLI_SEARCHED, TBA_SOOLI_GAIN, TBA_SOOLI_SE, TBA_AGREE, TBA_LEGAL, TBA_GAIN, TBA_GAIN_SE,
  TBA_BASE_EQUITY0, TBA_MODE, TBA_ESS, TBA_GAIN_SE_PER_WORLD, TBA_SEED_LO, TBA_SEED_HI,
  /* Version 2 (Heidi 2.0's broad searches FC / E8A / T13, tb_configure_early_search / 8 / 13): the scope that ran
   * (0 none, 1 tricks 1-4, 2 tricks 5-8, 3 tricks 9-13), its candidates, best card, its gain over mode 7's card and
   * se (the broad search's own worlds, its neff), worlds drawn; at TBA_BROAD2: switched, neff, stage-1 outcome
   * (0 both stages, 1 stopped keeping mode 7's card, 2 switched at stage 1), exact tail tricks, mode 7's card. */
  TBA_BROAD_SCOPE, TBA_BROAD_N, TBA_BROAD_BEST, TBA_BROAD_GAIN, TBA_BROAD_SE, TBA_BROAD_WORLDS
};
enum { TBA_BROAD2 = 308, TBA_BROAD_SWITCHED = TBA_BROAD2, TBA_BROAD_NEFF, TBA_BROAD_STAGE1, TBA_BROAD_DD, TBA_BROAD_BASE };
/* Statuses. */
enum { TBA_SEARCHED, TBA_FORCED, TBA_SINGLE, TBA_SOOLI_HEURISTIC, TBA_SOOLI_OFFER, TBA_NO_WORLD, TBA_SOOLI_PLAY };
/* Candidate flags. */
enum { TBA_IS_CHOSEN = 1, TBA_IS_PLAYED = 2, TBA_IN_SHORTLIST = 4, TBA_IS_ANCHOR = 8, TBA_IS_H5 = 16, TBA_IS_BROAD = 32,
       TBA_IS_BASE = 64 };

int tb_analysis_size(void) { return TBA_SIZE; }

static TcEnv *coach_env;
static int coach_slots;
static TcDeal *coach_worlds;
static int coach_world_cap;

static void coach_free(void) {
  if (coach_env) tc_env_free(coach_env);
  coach_env = NULL; coach_slots = 0;
  free(coach_worlds); coach_worlds = NULL; coach_world_cap = 0;
}

/* Team-0 match-win probability at the start of this deal (tuppi_env.c equity0 on the loaded
 * table: match_equity[2 * state + (team 0 deals)]). */
static double coach_equity0(const TcObs *o) {
  const int s0 = o->score[0], s1 = o->score[1];
  if (s0 >= TC_TARGET) return 1.0;
  if (s1 >= TC_TARGET) return 0.0;
  const int state = s0 == 0 && s1 == 0 ? 0 : s0 > 0 ? s0 / 4 : 12 + s1 / 4;
  return match_equity[2 * state + ((o->dealer & 1) == 0)];
}

static uint64_t coach_mix(uint64_t z) {
  z += 0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

/* Everything a look-ahead decision may change (modes 5-7). */
typedef struct {
  uint64_t rngs[4], gate[4], belief[4], look[4];
  int sooli_modes[4];
  double last_values[TC_NUM_ACTIONS_V2];
  int last_ids[TC_NUM_ACTIONS_V2], last_count;
  double sym_gain[SYM_TOP], sym_se[SYM_TOP];
  int sym_count, sym_ncand;
  float sym_logits[TC_NUM_ACTIONS];
  int32_t sym_cand[SYM_TOP];
  double sooli_stats[6], splay_stats[9];
  double early_stats[3][EARLY_STATS];
} CoachSaved;

static void coach_save(CoachSaved *c) {
  memcpy(c->rngs, rngs, sizeof rngs); memcpy(c->gate, gate_rngs, sizeof gate_rngs);
  memcpy(c->belief, belief_rngs, sizeof belief_rngs); memcpy(c->look, look_rngs, sizeof look_rngs);
  memcpy(c->sooli_modes, sooli_modes, sizeof sooli_modes);
  memcpy(c->last_values, last_values, sizeof last_values); memcpy(c->last_ids, last_ids, sizeof last_ids);
  c->last_count = last_count;
  memcpy(c->sym_gain, sym_gain, sizeof sym_gain); memcpy(c->sym_se, sym_se, sizeof sym_se);
  c->sym_count = sym_count; c->sym_ncand = sym_ncand;
  memcpy(c->sym_logits, sym_logits, sizeof sym_logits); memcpy(c->sym_cand, sym_cand, sizeof sym_cand);
  memcpy(c->sooli_stats, sooli_stats, sizeof sooli_stats); memcpy(c->splay_stats, splay_stats, sizeof splay_stats);
  memcpy(c->early_stats[0], early_stats, sizeof early_stats); memcpy(c->early_stats[1], early8_stats, sizeof early8_stats);
  memcpy(c->early_stats[2], early13_stats, sizeof early13_stats);
}

static void coach_restore(const CoachSaved *c) {
  memcpy(rngs, c->rngs, sizeof rngs); memcpy(gate_rngs, c->gate, sizeof gate_rngs);
  memcpy(belief_rngs, c->belief, sizeof belief_rngs); memcpy(look_rngs, c->look, sizeof look_rngs);
  memcpy(sooli_modes, c->sooli_modes, sizeof sooli_modes);
  memcpy(last_values, c->last_values, sizeof last_values); memcpy(last_ids, c->last_ids, sizeof last_ids);
  last_count = c->last_count;
  memcpy(sym_gain, c->sym_gain, sizeof sym_gain); memcpy(sym_se, c->sym_se, sizeof sym_se);
  sym_count = c->sym_count; sym_ncand = c->sym_ncand;
  memcpy(sym_logits, c->sym_logits, sizeof sym_logits); memcpy(sym_cand, c->sym_cand, sizeof sym_cand);
  memcpy(sooli_stats, c->sooli_stats, sizeof sooli_stats); memcpy(splay_stats, c->splay_stats, sizeof splay_stats);
  memcpy(early_stats, c->early_stats[0], sizeof early_stats); memcpy(early8_stats, c->early_stats[1], sizeof early8_stats);
  memcpy(early13_stats, c->early_stats[2], sizeof early13_stats);
}

static double coach_prior(const int *ids, const double *prior, int k, int action) {
  for (int i = 0; i < k; ++i) if (ids[i] == action) return prior[i];
  return NAN;
}

static int coach_add(int32_t *cand, int *flags, int n, int action, int flag) {
  for (int j = 0; j < n; ++j) if (cand[j] == action) { flags[j] |= flag; return n; }
  if (n >= TBA_MAX_CAND) return n;
  cand[n] = action; flags[n] = flag;
  return n + 1;
}

static int coach_analyse(int seat, const TcObs *obs, const int *ids, int k, int played, int n_worlds, double *out) {
  COACH_NO_CONTRACT
  if (!out || !sym_mode(bot_mode) || !envs[seat] || !mode_ready(bot_mode)) return -1;
  if (n_worlds == 0) n_worlds = TBA_DEFAULT_WORLDS;
  if (n_worlds < 2 || n_worlds > TBA_MAX_WORLDS) return -1;
  int played_legal = played == -1;
  for (int i = 0; i < k; ++i) played_legal |= ids[i] == played;
  if (!played_legal) return -2;
  const double nan = NAN;
  for (int i = 0; i < TBA_SIZE; ++i) out[i] = nan;
  for (int i = TBA_LOC; i < TBA_LOC + 156; ++i) out[i] = 0;

  /* 1. The decision, its trace, and the restore. */
  CoachSaved saved;
  coach_save(&saved);
  memset(&rc_trace, 0, sizeof rc_trace);
  const int chosen = choose_observation(seat, obs, ids, k);
  const int ncand = sym_ncand, nsearched = sym_count;
  int32_t shortlist[SYM_TOP]; double first_mean[SYM_TOP], first_gain[SYM_TOP], first_se[SYM_TOP];
  memcpy(shortlist, sym_cand, sizeof shortlist);
  for (int j = 0; j < SYM_TOP; ++j) {
    first_mean[j] = j < nsearched && last_count == nsearched ? last_values[j] : nan;
    first_gain[j] = j < nsearched ? sym_gain[j] : nan;
    first_se[j] = j < nsearched ? sym_se[j] : nan;
  }
  float logits[TC_NUM_ACTIONS];
  memcpy(logits, sym_logits, sizeof logits);
  double sooli_delta[6], splay_delta[9];
  for (int i = 0; i < 6; ++i) sooli_delta[i] = sooli_stats[i] - saved.sooli_stats[i];
  for (int i = 0; i < 9; ++i) splay_delta[i] = splay_stats[i] - saved.splay_stats[i];
  const double sooli_gain = sooli_stats[4], sooli_se = sooli_stats[5];
  const double splay_last[3] = {splay_stats[6], splay_stats[7], splay_stats[8]};
  /* Heidi 2.0's broad search: the scope whose search counter moved, and its last-decision fields. */
  int broad = 0; double broad_now[EARLY_STATS], broad_delta[EARLY_STATS];
  {
    const double *now[3] = {early_stats, early8_stats, early13_stats};
    const double *dd_left[3] = {early_p, early8_p, early13_p};
    for (int s = 0; s < 3 && !broad; ++s)
      if (now[s][0] > saved.early_stats[s][0]) {
        broad = s + 1;
        for (int i = 0; i < EARLY_STATS; ++i) { broad_now[i] = now[s][i]; broad_delta[i] = now[s][i] - saved.early_stats[s][i]; }
        broad_delta[0] = dd_left[s][3];  /* reused below as the exact tail's tricks */
      }
  }
  const int base_action = rc_trace.base_action;
  coach_restore(&saved);
  if (chosen < 0) return chosen;

  const int phase = obs->phase, card_play = phase == TC_PH_SHOW || phase == TC_PH_PLAY;
  const double eq0 = coach_equity0(obs);
  out[TBA_VERSION] = 2; out[TBA_SEAT] = seat; out[TBA_PHASE] = phase; out[TBA_CHOSEN] = chosen;
  out[TBA_PLAYED] = played; out[TBA_LEGAL] = k; out[TBA_MODE] = bot_mode;
  out[TBA_BASE_EQUITY0] = eq0; out[TBA_BASE_EQUITY] = (seat & 1) == 0 ? eq0 : 1.0 - eq0;
  out[TBA_WORLDS] = n_worlds; out[TBA_WORLDS_USED] = 0; out[TBA_DISTINCT] = 0; out[TBA_NCAND] = 0;
  out[TBA_AGREE] = played < 0 ? nan : played == chosen;
  out[TBA_GAIN] = played == chosen ? 0.0 : nan; out[TBA_GAIN_SE] = played == chosen ? 0.0 : nan;
  out[TBA_GAIN_SE_PER_WORLD] = out[TBA_GAIN_SE];
  out[TBA_SHORT_N] = card_play && k > 1 ? ncand : 0;
  out[TBA_FIRST_SEARCHED] = card_play && k > 1 && nsearched > 0;
  out[TBA_H5_RAN] = rc_trace.h5_ran; out[TBA_RECHECK_RAN] = rc_trace.recheck_ran;
  out[TBA_SOOLI_SEARCHED] = 0;
  out[TBA_BROAD_SCOPE] = broad;
  if (broad) {
    /* No world: the search drew none and kept mode 7's card (its last-decision fields are stale). */
    const int no_world = broad_delta[3] > 0;
    out[TBA_BROAD_N] = broad_now[8];
    out[TBA_BROAD_WORLDS] = broad_delta[9];
    out[TBA_BROAD_SWITCHED] = broad_delta[1] > 0;
    out[TBA_BROAD_STAGE1] = broad_delta[11] > 0 ? 2 : broad_delta[10] > 0 ? 1 : 0;
    out[TBA_BROAD_DD] = broad_delta[0];
    out[TBA_BROAD_BASE] = bot_mode == 7 ? base_action : nan;
    /* The last-decision fields are written when the search compares on all its worlds or switches at stage 1; a
     * stage-1 stop that keeps mode 7's card leaves them as they were (no numbers then). */
    int best_legal = 0;
    for (int i = 0; i < k; ++i) best_legal |= ids[i] == (int)broad_now[7];
    if (!no_world && out[TBA_BROAD_STAGE1] != 1 && best_legal) {
      out[TBA_BROAD_BEST] = broad_now[7]; out[TBA_BROAD_GAIN] = broad_now[4]; out[TBA_BROAD_SE] = broad_now[5];
      out[TBA_BROAD_NEFF] = broad_now[6];
    }
  }
  if (k == 1) { out[TBA_STATUS] = TBA_FORCED; return TBA_FORCED; }

  int32_t cand[TBA_MAX_CAND]; int flags[TBA_MAX_CAND], n = 0, status;
  double prior[TC_NUM_ACTIONS_V2];
  if (!card_play) {
    if (phase == TC_PH_SOOLI_OFFER && sooli_delta[0] > 0) {
      /* Heidi 1.7's offer search: the other answer minus the heuristic's, over its own worlds. */
      out[TBA_SOOLI_SEARCHED] = 1;
      const int switched = sooli_delta[1] + sooli_delta[2] > 0;
      const int other = chosen == TC_ACT_SOOLI_ACCEPT ? TC_ACT_SOOLI_DECLINE : TC_ACT_SOOLI_ACCEPT;
      if (sooli_delta[3] == 0) {
        const double other_gain = switched ? -sooli_gain : sooli_gain;  /* other minus chosen */
        out[TBA_SOOLI_GAIN] = played < 0 ? other_gain : played == chosen ? 0.0 : other_gain;
        out[TBA_SOOLI_SE] = played == chosen ? 0.0 : sooli_se;
      }
      n = coach_add(cand, flags, n, chosen, TBA_IS_CHOSEN);
      n = coach_add(cand, flags, n, other, 0);
      if (played >= 0) n = coach_add(cand, flags, n, played, TBA_IS_PLAYED);
      for (int i = 0; i < k; ++i) prior[i] = nan;
      status = sooli_delta[3] > 0 ? TBA_NO_WORLD : TBA_SOOLI_OFFER;
    } else {
      status = TBA_SOOLI_HEURISTIC;
      if (phase > TC_PH_SOOLI_OFFER && splay_delta[0] > 0) {
        status = splay_delta[2] > 0 ? TBA_NO_WORLD : TBA_SOOLI_PLAY;
        out[TBA_SOOLI_SEARCHED] = 1;
        out[TBA_SPLAY] = splay_last[0]; out[TBA_SPLAY + 1] = splay_last[1]; out[TBA_SPLAY + 2] = splay_last[2];
      }
      out[TBA_STATUS] = status;
      return status;
    }
  } else {
    /* Card play and bids: the trace. */
    out[TBA_ANCHOR] = shortlist[0];
    double top = -INFINITY, sum = 0;
    for (int i = 0; i < k; ++i) if (logits[ids[i]] > top) top = logits[ids[i]];
    for (int i = 0; i < k; ++i) sum += (prior[i] = exp((double)logits[ids[i]] - top));
    for (int i = 0; i < k; ++i) prior[i] /= sum;
    for (int j = 0; j < ncand && j < SYM_TOP; ++j) {
      double *row = out + TBA_SHORT + TBA_SHORT_STRIDE * j;
      row[0] = shortlist[j]; row[1] = coach_prior(ids, prior, k, shortlist[j]);
      row[2] = first_mean[j]; row[3] = first_gain[j]; row[4] = first_se[j];
    }
    /* Mode 5's winner: the shortlist candidate the first search's rule picks. */
    if (nsearched > 0) {
      static const double z_by_mode[2][4] = {{2, 2, 2, 2}, {2, 2, 1, 0}};
      const double z = z_by_mode[bot_mode == 6][sym_phase(obs)];
      int first = 0;
      for (int j = 1; j < nsearched; ++j)
        if (first_gain[j] > 0.003 && first_gain[j] > z * first_se[j] && (first == 0 || first_gain[j] > first_gain[first])) first = j;
      out[TBA_FIRST_WINNER] = shortlist[first];
    } else out[TBA_FIRST_WINNER] = shortlist[0];
    if (rc_trace.h5_ran) {
      out[TBA_H5_N] = rc_trace.h5_n;
      out[TBA_H5_WINNER] = rc_trace.h5_choice >= 0 ? rc_trace.h5_actions[rc_trace.h5_choice] : nan;
      for (int j = 0; j < rc_trace.h5_n && j < SYM_TOP; ++j) {
        double *row = out + TBA_H5 + TBA_TRACE_STRIDE * j;
        row[0] = rc_trace.h5_actions[j]; row[1] = rc_trace.h5_gain[j]; row[2] = rc_trace.h5_se[j];
      }
    }
    if (rc_trace.recheck_ran) {
      out[TBA_RECHECK_WINNER] = rc_trace.recheck_choice >= 0 ? shortlist[rc_trace.recheck_choice] : nan;
      for (int j = 0; j < nsearched && j < SYM_TOP; ++j) {
        double *row = out + TBA_RECHECK + TBA_TRACE_STRIDE * j;
        row[0] = shortlist[j]; row[1] = rc_trace.recheck_gain[j]; row[2] = rc_trace.recheck_se[j];
      }
    }
    n = coach_add(cand, flags, n, chosen, TBA_IS_CHOSEN);
    if (played >= 0) n = coach_add(cand, flags, n, played, TBA_IS_PLAYED);
    for (int j = 0; j < ncand && j < SYM_TOP; ++j)
      n = coach_add(cand, flags, n, shortlist[j], TBA_IN_SHORTLIST | (j == 0 ? TBA_IS_ANCHOR : 0));
    if (rc_trace.h5_ran)
      for (int j = 1; j < rc_trace.h5_n && j < SYM_TOP; ++j) n = coach_add(cand, flags, n, rc_trace.h5_actions[j], TBA_IS_H5);
    if (broad && bot_mode == 7) {
      /* Heidi 2.0: mode 7's own card (the broad search's reference) and the broad search's best card. */
      n = coach_add(cand, flags, n, base_action, TBA_IS_BASE);
      if (out[TBA_BROAD_BEST] == out[TBA_BROAD_BEST]) n = coach_add(cand, flags, n, (int)out[TBA_BROAD_BEST], TBA_IS_BROAD);
    }
    /* Searched when any of the bot's searches ran (mode 5's shortlist, mode 7's class representatives or
     * re-check); single when none did (one shortlist candidate, the anchor played without a search). */
    status = ncand > 1 && nsearched == 0 ? TBA_NO_WORLD : ncand <= 1 && !rc_trace.h5_ran && !broad ? TBA_SINGLE : TBA_SEARCHED;
  }

  /* 2. The candidates and the fresh-world valuation. */
  out[TBA_NCAND] = n;
  out[TBA_PLAYED_INDEX] = -1;
  for (int j = 0; j < n; ++j) {
    double *row = out + TBA_CAND + TBA_CAND_STRIDE * j;
    row[0] = cand[j]; row[1] = coach_prior(ids, prior, k, cand[j]); row[2] = flags[j];
    if (card_play)
      for (int s = 0; s < ncand && s < SYM_TOP; ++s)
        if (shortlist[s] == cand[j]) { row[6] = first_mean[s]; row[7] = first_gain[s]; }
    if (flags[j] & TBA_IS_PLAYED) out[TBA_PLAYED_INDEX] = j;
  }
  if (n < 2) { out[TBA_STATUS] = status; return status; }

  const int slots = n_worlds * TBA_MAX_CAND;
  if (!coach_env || coach_slots < slots) {
    if (coach_env) tc_env_free(coach_env);
    coach_env = tc_env_new(slots, 0); coach_slots = coach_env ? slots : 0;
    if (!coach_env) return -3;
  }
  if (coach_world_cap < n_worlds) {
    free(coach_worlds);
    coach_worlds = malloc(sizeof(TcDeal) * (size_t)n_worlds); coach_world_cap = coach_worlds ? n_worlds : 0;
    if (!coach_worlds) return -3;
  }
  if (tc_env_copy_settings(coach_env, envs[seat])) return -3;
  uint64_t stream = 0xC0AC4A11A1715E5DULL;
  stream = coach_mix(stream ^ saved.rngs[seat]);
  stream = coach_mix(stream ^ saved.gate[seat]);
  stream = coach_mix(stream ^ saved.belief[seat]);
  stream = coach_mix(stream ^ saved.look[seat]);
  stream = coach_mix(stream ^ ((uint64_t)saved.sooli_modes[seat] | (uint64_t)seat << 8 | (uint64_t)phase << 16 |
                               (uint64_t)obs->n_shows << 24 | (uint64_t)obs->n_played << 32 |
                               (uint64_t)obs->n_decisions << 40 | (uint64_t)(uint8_t)obs->known_given << 48 |
                               (uint64_t)(uint8_t)obs->known_returned << 56));
  out[TBA_SEED_LO] = (double)(uint32_t)stream; out[TBA_SEED_HI] = (double)(uint32_t)(stream >> 32);
  double means[TBA_MAX_CAND], *per_world = malloc(sizeof(double) * (size_t)n_worlds * n);
  int *group = malloc(sizeof(int) * (size_t)n_worlds);
  if (!per_world || !group) { free(per_world); free(group); return -3; }
  tc_set_world_capture(coach_worlds, n_worlds);
  const int searched = tc_search_world_values(coach_env, models[0], obs, cand, n, n_worlds, 0, &stream, means, per_world);
  tc_set_world_capture(NULL, 0);
  if (searched) {
    free(per_world); free(group);
    if (searched != -1) return -3;
    out[TBA_STATUS] = TBA_NO_WORLD;
    return TBA_NO_WORLD;
  }
  /* Distinct worlds: runs of equal adjacent worlds (resampled copies are adjacent). */
  int distinct = 0;
  for (int r = 0; r < n_worlds; ++r) {
    if (r == 0 || memcmp(coach_worlds[r].hand, coach_worlds[r - 1].hand, sizeof coach_worlds[r].hand)) ++distinct;
    group[r] = distinct - 1;
  }
  double gain[TBA_MAX_CAND], se[TBA_MAX_CAND];
  paired_stats(per_world, n_worlds, n, gain, se);  /* per-world SE (copies counted as independent) */
  const double se_per_world = out[TBA_PLAYED_INDEX] >= 0 ? se[(int)out[TBA_PLAYED_INDEX]] : nan;
  double sum_m2 = 0;
  for (int r = 0, start = 0; r <= n_worlds; ++r)
    if (r == n_worlds || group[r] != group[start]) { sum_m2 += (double)(r - start) * (r - start); start = r; }
  for (int j = 1; j < n; ++j) {
    double acc = 0;
    for (int r = 0, start = 0; r <= n_worlds; ++r) {
      if (r < n_worlds && group[r] == group[start]) continue;
      const int m = r - start;
      double dbar = 0;
      for (int t = start; t < r; ++t) dbar += per_world[t * n + j] - per_world[t * n];
      dbar /= m;
      const double x = (double)m / n_worlds * (dbar - gain[j]);
      acc += x * x;
      start = r;
    }
    se[j] = distinct > 1 ? sqrt(acc * distinct / (distinct - 1)) : 0.0;
  }
  free(per_world); free(group);
  for (int j = 0; j < n; ++j) {
    double *row = out + TBA_CAND + TBA_CAND_STRIDE * j;
    row[3] = means[j]; row[4] = gain[j]; row[5] = se[j];
  }
  const int pi = (int)out[TBA_PLAYED_INDEX];
  if (pi >= 0) { out[TBA_GAIN] = gain[pi]; out[TBA_GAIN_SE] = se[pi]; out[TBA_GAIN_SE_PER_WORLD] = pi ? se_per_world : 0.0; }
  out[TBA_WORLDS_USED] = n_worlds;
  out[TBA_DISTINCT] = distinct;
  out[TBA_ESS] = (double)n_worlds * n_worlds / sum_m2;
  /* Where the unseen cards lie in the analysis worlds (seats seat+1, seat+2, seat+3). */
  for (int r = 0; r < n_worlds; ++r)
    for (int j = 1; j < 4; ++j) {
      const uint64_t hand = coach_worlds[r].hand[(seat + j) & 3];
      for (int c = 0; c < 52; ++c) if (hand >> c & 1ULL) out[TBA_LOC + 3 * c + j - 1] += 1.0;
    }
  for (int i = TBA_LOC; i < TBA_LOC + 156; ++i) out[i] /= n_worlds;
  out[TBA_STATUS] = status;
  return status;
}

/* The game's seat to act (as tb_choose; bids in turn order). played: a legal action, or -1. */
int tb_analyse(int seat, int played, int n_worlds, double *out) {
  if (seat < 0 || seat > 3 || seat != game.cur || game.phase == TC_PH_DONE || !envs[seat]) return -1;
  TcObs obs; tc_observe(&game, seat, &obs);
  int ids[TC_NUM_ACTIONS_V2], k = tb_legal(seat, ids);
  if (k < 1) return -1;
  return coach_analyse(seat, &obs, ids, k, played, n_worlds, out);
}

/* Trusted adapter (as tb_choose_observation): the acting seat's observation and legal order. */
int tb_analyse_observation(const TcObs *obs, const int32_t *ids, int k, int played, int n_worlds, double *out) {
  if (!obs || !ids || obs->seat > 3 || !envs[obs->seat] || !mode_ready(bot_mode) || k < 1 || k > TC_NUM_ACTIONS_V2 ||
      obs->phase == TC_PH_DONE || obs->phase > TC_PH_SOOLI_PLAY || obs->dealer > 3 ||
      obs->n_shows > 4 || obs->n_played > 52 || obs->n_decisions > 2 ||
      (obs->hand >> 52) || obs->ruleset != 3) return -1;
  int canonical[TC_NUM_ACTIONS_V2], count = tc_legal_obs(obs, canonical);
  if (count != k) return -2;
  for (int i = 0; i < k; ++i) {
    int found = 0;
    for (int j = 0; j < count; ++j) if (ids[i] == canonical[j]) ++found;
    for (int j = 0; j < i; ++j) if (ids[i] == ids[j]) return -2;
    if (found != 1) return -2;
  }
  return coach_analyse(obs->seat, obs, ids, k, played, n_worlds, out);
}
