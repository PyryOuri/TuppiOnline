// Batched self-play environment: N independent matches stepped in lockstep.
// Every live game always has exactly one actor waiting, so one call observes N
// decisions and one call applies N actions.
#include "tuppi_parallel.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "tuppi_core.h"
#include "tuppi_prof.h"
#include "tuppi_hot.h"

typedef uint64_t u64;
#ifdef TC_SPEED_PROF
double tc_sp_s[SPT_NTAGS][SPC_N];
long tc_sp_k[SPT_NTAGS][SPK_N];
int tc_sp_tag, tc_sp_net;
// Research profile (tools/speedcore): copies the tables (tags x components, tags x counters) and resets them.
int tc_speed_prof(double *s, long *k, int reset) {
  if (s) memcpy(s, tc_sp_s, sizeof tc_sp_s);
  if (k) memcpy(k, tc_sp_k, sizeof tc_sp_k);
  if (reset) { memset(tc_sp_s, 0, sizeof tc_sp_s); memset(tc_sp_k, 0, sizeof tc_sp_k); }
  return SPT_NTAGS * 1000000 + SPC_N * 1000 + SPK_N;
}
// Flat-payoff maps of the current trick-play search (C4 counter only).
static const float (*sp_flat_maps)[2][14];
static int sp_flat(const TcDeal *d) {
  if (!sp_flat_maps || d->phase != TC_PH_PLAY) return 0;
  const int decl = d->contract == TC_RAMI ? (d->declarer & 1) : 0, base = d->team_tricks[0];
  const int remaining = 13 - (d->n_played >> 2);
  const float *p = sp_flat_maps[d->contract][decl];
  for (int i = 1; i <= remaining; i++) if (p[base + i] != p[base]) return 0;
  return 1;
}
#endif

typedef struct {
  TcDeal d;
  u64 rng;
  int32_t deals_in_match;
  int32_t live;
} TcGame;

typedef struct {
  int n;
  TcGame *g;
  double eq[25][2];      // team-0 match equity; [state][team 0 deals this deal]
  double p_random_start; // probability a new match starts from a random score
  int single_deal;       // if set, a finished deal is left finished
  int encoder;           // feature encoder version (1 or 2)
  int sooli_belief;      // tc_sample_world_sooli mode for searches in sooli phases
  int sooli_return_pi;   // rollouts: the partner returns the perfect-information best card
  int sooli_play_heur;   // rollouts: sooli trick play by the heuristics instead of the solver
  double sooli_lambda;   // exposure tilt of sooli beliefs (mode bit 2)
  // Value leaf (docs/VALUE_NET_PLAN.md): NULL = off. Rollouts of bid searches
  // stop at the first trick boundary with at least leaf_bid completed tricks,
  // rollouts of card-play searches leaf_play complete tricks after the
  // decision's trick; -1 disables either. value_bot_bit: the net's bot-side
  // input is set for the searching team (VN2) or always clear (VN1).
  const struct TcMlpS *vnet;
  int leaf_bid, leaf_play, value_bot_bit;
  // Incremental first layer for self-play (tc_env_set_incremental; off by
  // default): per game and seat, the first-layer pre-activation and the sorted
  // list of active features it was built from (inc_len -1 = rebuild).
  // Rollout roles (tc_env_set_team_rollout): if set, the searching team's own
  // seats play team_net in rollouts and the other seats the search's network.
  // team_side is the searching team, set by search_core for each search.
  const struct TcMlpS *team_net;
  int team_side;
  int inc_on, inc_width;
  float *inc_acc;
  uint16_t *inc_list;
  int16_t *inc_len;
  int exact_speed;       // per-controller compact128 settings; calloc defaults off
  // Play inference (tc_env_set_belief; NULL = off): this controller's searches
  // resample their worlds by belief_net's likelihood of the other seats' play.
  const struct TcMlpS *belief_net;
  int belief_mult, belief_all;
  double belief_inv_t, belief_eps;
  // Seats played by people (tc_env_set_belief_humans; 0 = none, the default):
  // their past moves are read with their own temperature and eps.
  int belief_humans;
  double belief_h_inv_t, belief_h_eps;
} TcEnv;
#define INC_MAXA 320

void tc_env_set_exact_speed(TcEnv *e, int enabled) { e->exact_speed = enabled != 0; }

// Parallel loops (every iteration touches only its own game, so the results
// do not depend on the order); tc_set_parallel(0) in tuppi_parallel.c turns
// them off.
#ifndef TC_PORTABLE
static void par_apply(size_t n, void (^block)(size_t)) {
  if (!tc_parallel_loops) {
    for (size_t i = 0; i < n; i++) block(i);
    return;
  }
  dispatch_apply(n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), block);
}

#endif

static inline u64 splitmix(u64 *x) {
  u64 z = (*x += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

static inline double unit(u64 *x) { return (splitmix(x) >> 11) * (1.0 / 9007199254740992.0); }

static void deal_random(TcGame *g, int dealer, int s0, int s1) {
  int deck[52];
  for (int i = 0; i < 52; i++) deck[i] = i;
  for (int i = 51; i > 0; i--) {
    int j = (int)(splitmix(&g->rng) % (u64)(i + 1));
    int t = deck[i]; deck[i] = deck[j]; deck[j] = t;
  }
  u64 hands[4] = {0, 0, 0, 0};
  for (int i = 0; i < 52; i++) hands[i / 13] |= 1ULL << deck[i];
  tc_deal_init(&g->d, hands, dealer, s0, s1);
}

static void new_match(TcEnv *e, TcGame *g) {
  int dealer = (int)(splitmix(&g->rng) & 3);
  int s0 = 0, s1 = 0;
  if (e->p_random_start > 0 && unit(&g->rng) < e->p_random_start) {
    int level = (int)(splitmix(&g->rng) % 13);  // 0..12
    if (level) { if (splitmix(&g->rng) & 1) s0 = 4 * level; else s1 = 4 * level; }
  }
  g->deals_in_match = 0;
  g->live = 1;
  deal_random(g, dealer, s0, s1);
}

static int eq_index(int s0, int s1) {
  if (s0 == 0 && s1 == 0) return 0;
  if (s0 > 0) return s0 / 4;
  return 12 + s1 / 4;
}

// Team-0 equity of a score about to be played with the given dealer.
static double equity0(const TcEnv *e, int s0, int s1, int dealer) {
  if (s0 >= TC_TARGET) return 1.0;
  if (s1 >= TC_TARGET) return 0.0;
  return e->eq[eq_index(s0, s1)][(dealer & 1) == 0];
}

TcEnv *tc_env_new(int n, uint64_t seed) {
  TcEnv *e = calloc(1, sizeof *e);
  e->n = n;
  e->encoder = 1;
  e->g = calloc((size_t)n, sizeof(TcGame));
  for (int s = 0; s < 25; s++) e->eq[s][0] = e->eq[s][1] = 0.5;
  for (int i = 0; i < n; i++) {
    e->g[i].rng = seed * 0x100000001B3ULL + (u64)i * 0x9E3779B97F4A7C15ULL + 1;
    splitmix(&e->g[i].rng);
    new_match(e, &e->g[i]);
  }
  return e;
}

// NULL is allowed (tb_configure frees envs that may not exist yet; in WASM the
// read through NULL happened to land on zeroed memory, natively it crashes).
void tc_env_free(TcEnv *e) {
  if (!e) return;
  free(e->inc_acc); free(e->inc_list); free(e->inc_len); free(e->g); free(e);
}

void tc_env_set_team_rollout(TcEnv *e, const struct TcMlpS *team_net) { e->team_net = team_net; e->team_side = -1; }

// Self-play rollouts only: networks of first-layer width `width` update each
// seat's first layer by the features that changed since its last decision
// instead of summing all active columns. Not bitwise equal to the exact path
// (the search keeps it off). on = 0 frees the buffers.
void tc_env_set_incremental(TcEnv *e, int on, int width) {
  free(e->inc_acc); free(e->inc_list); free(e->inc_len);
  e->inc_acc = NULL; e->inc_list = NULL; e->inc_len = NULL; e->inc_on = 0;
  if (!on) return;
  e->inc_width = width;
  e->inc_acc = malloc(sizeof(float) * (size_t)e->n * 4 * width);
  e->inc_list = malloc(sizeof(uint16_t) * (size_t)e->n * 4 * INC_MAXA);
  e->inc_len = malloc(sizeof(int16_t) * (size_t)e->n * 4);
  for (size_t i = 0; i < (size_t)e->n * 4; i++) e->inc_len[i] = -1;
  e->inc_on = 1;
}
int tc_env_size(const TcEnv *e) { return e->n; }
void tc_env_set_equity(TcEnv *e, const double *eq) { memcpy(e->eq, eq, sizeof e->eq); }
void tc_env_set_options(TcEnv *e, double p_random_start, int single_deal) {
  e->p_random_start = p_random_start;
  e->single_deal = single_deal;
}
void tc_env_set_encoder(TcEnv *e, int version) { e->encoder = version; }
void tc_env_set_sooli(TcEnv *e, int belief, int return_pi, int play_heur, double lambda) {
  e->sooli_lambda = lambda;
  e->sooli_belief = belief;
  e->sooli_return_pi = return_pi;
  e->sooli_play_heur = play_heur;
}
void tc_env_reset_all(TcEnv *e) { for (int i = 0; i < e->n; i++) new_match(e, &e->g[i]); }

// Explicit deal for duplicate evaluation (single-deal mode).
void tc_env_set_deal(TcEnv *e, int i, const uint64_t *hands, int dealer, int s0, int s1) {
  tc_deal_init(&e->g[i].d, hands, dealer, s0, s1);
  e->g[i].live = 1;
}

TcDeal *tc_env_deal(TcEnv *e, int i) { return &e->g[i].d; }

// Features and legal-action masks for every game's current actor.
void tc_env_observe(TcEnv *e, uint8_t *feat, uint8_t *mask, int32_t *seat, int32_t *phase) {
  int dim = tc_feature_dim_v(e->encoder);
  int acts[TC_NUM_ACTIONS_V2];
  TcObs o;
  memset(mask, 0, (size_t)e->n * TC_NUM_ACTIONS);
  for (int i = 0; i < e->n; i++) {
    TcGame *g = &e->g[i];
    if (!g->live || g->d.phase == TC_PH_DONE) {
      memset(feat + (size_t)i * dim, 0, (size_t)dim);
      seat[i] = -1;
      phase[i] = TC_PH_DONE;
      continue;
    }
    int s = g->d.cur;
    tc_observe(&g->d, s, &o);
    tc_encode_v(&o, feat + (size_t)i * dim, e->encoder);
    int k = tc_legal(&g->d, acts);
    for (int j = 0; j < k; j++) if (acts[j] < TC_NUM_ACTIONS) mask[(size_t)i * TC_NUM_ACTIONS + acts[j]] = 1;
    seat[i] = s;
    phase[i] = g->d.phase;
  }
}

// Applies one action per live game. For every game whose deal ended, sets
// done[i] = 1 and delta0[i] = team 0's match-equity change, and fills
// info[i*8..]: winner, points, contract, declarer, team-0 tricks, match over,
// score before (team 0), score before (team 1).
// Returns the number of illegal actions (which are not applied).
int tc_env_step(TcEnv *e, const int32_t *actions, int32_t *done, float *delta0, int32_t *info) {
  int illegal = 0;
  for (int i = 0; i < e->n; i++) {
    TcGame *g = &e->g[i];
    done[i] = 0;
    delta0[i] = 0.f;
    if (!g->live || g->d.phase == TC_PH_DONE) continue;
    if (tc_apply(&g->d, actions[i]) != 0) { illegal++; continue; }
    if (g->d.phase != TC_PH_DONE) continue;
    TcDeal *d = &g->d;
    uint8_t after[2];
    int over = tc_next_score(d->score, d->winner_team, d->points, after);
    double before_eq = equity0(e, d->score[0], d->score[1], d->dealer);
    double after_eq = equity0(e, after[0], after[1], d->dealer + 1);
    done[i] = 1;
    delta0[i] = (float)(after_eq - before_eq);
    int32_t *f = info + (size_t)i * 8;
    f[0] = d->winner_team; f[1] = d->points; f[2] = d->contract; f[3] = d->declarer;
    f[4] = d->team_tricks[0]; f[5] = over; f[6] = d->score[0]; f[7] = d->score[1];
    if (e->single_deal) continue;
    g->deals_in_match++;
    if (over) new_match(e, g);
    else deal_random(g, (d->dealer + 1) & 3, after[0], after[1]);
  }
  return illegal;
}

// Loads an arbitrary full deal state into game i (used by search rollouts).
void tc_env_set_state(TcEnv *e, int i, const TcDeal *d) {
  e->g[i].d = *d;
  e->g[i].live = 1;
}

// Solver tail: every live game in trick play with at most `dd_left` tricks
// remaining is finished with its perfect-information result. Same outputs as
// tc_env_step for the games it finishes. Returns how many it finished.
int tc_env_dd_finish(TcEnv *e, int dd_left, int32_t *done, float *delta0) {
  int *todo = malloc(sizeof(int) * (size_t)e->n), k = 0;
  for (int i = 0; i < e->n; i++) {
    done[i] = 0;
    delta0[i] = 0.f;
    TcGame *g = &e->g[i];
    if (!g->live || g->d.phase != TC_PH_PLAY) continue;
    if (13 - (g->d.n_played >> 2) > dd_left) continue;
    todo[k++] = i;
  }
  if (k) {
    // Solves are independent and each game is touched by one worker only.
    const size_t chunk = 64, chunks = ((size_t)k + chunk - 1) / chunk;
    TC_PARALLEL_BEGIN(chunks, c)
      size_t lo = c * chunk, hi = lo + chunk < (size_t)k ? lo + chunk : (size_t)k;
      for (size_t j = lo; j < hi; j++) {
        int i = todo[j];
        TcDeal *d = &e->g[i].d;
        tc_finish_with_tricks(d, tc_dd_team0_tricks(d));
        uint8_t after[2];
        tc_next_score(d->score, d->winner_team, d->points, after);
        done[i] = 1;
        delta0[i] = (float)(equity0(e, after[0], after[1], d->dealer + 1) - equity0(e, d->score[0], d->score[1], d->dealer));
      }
    TC_PARALLEL_END
  }
  free(todo);
  return k;
}

// Compact observation of live games only: writes rows for games still in play
// into feat/mask consecutively and their indices into idx. Returns the count.
int tc_env_observe_live(TcEnv *e, uint8_t *feat, uint8_t *mask, int32_t *idx) {
  int dim = tc_feature_dim_v(e->encoder), k = 0;
  int acts[TC_NUM_ACTIONS_V2];
  TcObs o;
  for (int i = 0; i < e->n; i++) {
    TcGame *g = &e->g[i];
    if (!g->live || g->d.phase == TC_PH_DONE) continue;
    tc_observe(&g->d, g->d.cur, &o);
    tc_encode_v(&o, feat + (size_t)k * dim, e->encoder);
    uint8_t *mk = mask + (size_t)k * TC_NUM_ACTIONS;
    memset(mk, 0, TC_NUM_ACTIONS);
    int n = tc_legal(&g->d, acts);
    for (int j = 0; j < n; j++) if (acts[j] < TC_NUM_ACTIONS) mk[acts[j]] = 1;
    idx[k++] = i;
  }
  return k;
}

// Applies actions only to the listed games (idx[0..k)).
void tc_env_step_live(TcEnv *e, const int32_t *idx, const int32_t *actions, int k, int32_t *done, float *delta0) {
  for (int j = 0; j < k; j++) {
    int i = idx[j];
    TcGame *g = &e->g[i];
    done[i] = 0;
    if (!g->live || g->d.phase == TC_PH_DONE) continue;
    if (tc_apply(&g->d, actions[j]) != 0) continue;
    if (g->d.phase != TC_PH_DONE) continue;
    TcDeal *d = &g->d;
    uint8_t after[2];
    tc_next_score(d->score, d->winner_team, d->points, after);
    done[i] = 1;
    delta0[i] = (float)(equity0(e, after[0], after[1], d->dealer + 1) - equity0(e, d->score[0], d->score[1], d->dealer));
  }
}

// Clones one game's state from another environment into slot j.
void tc_env_clone_from(TcEnv *dst, int j, const TcEnv *src, int i) {
  dst->g[j].d = src->g[i].d;
  dst->g[j].live = 1;
}

// Loads a sampled world `count` times into consecutive slots starting at j.
void tc_env_set_state_repeat(TcEnv *e, int j, const TcDeal *d, int count) {
  for (int k = 0; k < count; k++) { e->g[j + k].d = *d; e->g[j + k].live = 1; }
}

void tc_env_park_all(TcEnv *e) { for (int i = 0; i < e->n; i++) e->g[i].d.phase = TC_PH_DONE; }

// All current hands and actors, for labelling (research data only; never
// reachable from a policy).
void tc_env_hands(const TcEnv *e, uint64_t *hands, int32_t *actor) {
  for (int i = 0; i < e->n; i++) {
    for (int s = 0; s < 4; s++) hands[4 * i + s] = e->g[i].d.hand[s];
    actor[i] = e->g[i].d.cur;
  }
}

// ------------------------------------------------------------ native search
#include "tuppi_mlp.h"
int tc_sample_world(const TcObs *o, uint64_t *rng, TcDeal *out);


// One root's read-only table, built from the actual loaded environment equity.
// All sampled rows of a root search share the root's score and dealer.
float tc_dd_reward_bucket(const TcDeal *d, const float payoff[14]);
static void reward_maps(const TcEnv *e, const TcObs *o, float out[2][2][14]) {
  TcDeal d; memset(&d, 0, sizeof d);
  d.dealer = o->dealer; d.score[0] = o->score[0]; d.score[1] = o->score[1];
  for (int contract = 0; contract < 2; contract++) for (int declarer = 0; declarer < 2; declarer++) {
    d.contract = contract; d.declarer = declarer;
    for (int t = 0; t < 14; t++) {
      tc_finish_with_tricks(&d, t);
      uint8_t after[2]; tc_next_score(d.score, d.winner_team, d.points, after);
      out[contract][declarer][t] = (float)(equity0(e, after[0], after[1], d.dealer+1)
                                           - equity0(e, d.score[0], d.score[1], d.dealer));
    }
  }
}

static void record_if_done(TcEnv *e, int i, double *total) {
  TcDeal *d = &e->g[i].d;
  if (d->phase != TC_PH_DONE) return;
  uint8_t after[2];
  tc_next_score(d->score, d->winner_team, d->points, after);
  float delta = (float)(equity0(e, after[0], after[1], d->dealer + 1) - equity0(e, d->score[0], d->score[1], d->dealer));
  total[i] += (double)delta;
}

int tc_sooli_policy(const TcObs *o, uint64_t *rng);
int tc_sample_world_sooli(const TcObs *o, uint64_t *rng, TcDeal *out, int mode, double lambda);

// The returned card that keeps the soolaaja alive under perfect information
// (the first in id order), or the heuristic's if none does.
static int pi_return(const TcDeal *d, uint64_t *rng) {
  int acts[TC_NUM_ACTIONS_V2], k = tc_legal(d, acts);
  for (int j = 0; j < k; j++) {
    TcDeal c = *d;
    if (tc_apply(&c, acts[j]) == 0 && tc_sooli_solve(&c) == 1) return acts[j];
  }
  TcObs ob;
  tc_observe(d, d->cur, &ob);
  return tc_sooli_policy(&ob, rng);
}

// project_target_v2: sooli decisions inside rollouts are taken by the
// observation-only heuristics (tuppi_sooli_policy.c) and sooli trick play is
// finished by the perfect-information solver. One game at a time with its own
// rng; search_core runs the games in parallel (the solvers' tables are
// per-thread).
static void resolve_sooli(TcEnv *e, int i, uint64_t *rng, double *total) {
  TcDeal *d = &e->g[i].d;
  HOT_CNT(HK_RES_GAMES, 1);
  while (d->phase == TC_PH_SOOLI_OFFER || d->phase == TC_PH_SOOLI_GIVE || d->phase == TC_PH_SOOLI_RETURN) {
#ifdef TC_HOT_PROF
    const int hph = d->phase;
    HOT_T(hr0);
#endif
    TcObs ob;
    tc_observe(d, d->cur, &ob);
    int a = d->phase == TC_PH_SOOLI_RETURN && e->sooli_return_pi ? pi_return(d, rng) : tc_sooli_policy(&ob, rng);
#ifdef TC_HOT_PROF
    const int hc = hph == TC_PH_SOOLI_OFFER ? HS_RES_OFFER : hph == TC_PH_SOOLI_GIVE ? HS_RES_GIVE : HS_RES_RETURN;
    HOT_ADD(hc, hr0);
    HOT_CNT(hph == TC_PH_SOOLI_OFFER ? HK_RES_OFFERS : hph == TC_PH_SOOLI_GIVE ? HK_RES_GIVES : HK_RES_RETURNS, 1);
#endif
    if (tc_apply(d, a) != 0) { d->phase = TC_PH_DONE; return; }
  }
  if (d->phase == TC_PH_SOOLI_PLAY) {
    if (e->sooli_play_heur) {
      HOT_T(hp0);
      HOT_CNT(HK_RES_PLAYS, 1);
      while (d->phase == TC_PH_SOOLI_PLAY) {
        TcObs ob;
        tc_observe(d, d->cur, &ob);
        HOT_CNT(HK_RES_PLAYMOVES, 1);
        if (tc_apply(d, tc_sooli_policy(&ob, rng)) != 0) { d->phase = TC_PH_DONE; return; }
      }
      HOT_ADD(HS_RES_PLAY, hp0);
    } else {
      HOT_T(hf0);
      tc_sooli_finish(d);
      HOT_ADD(HS_RES_FINISH, hf0);
    }
    record_if_done(e, i, total);
  }
}

// Values of `k` candidate actions for the observer of `o`: `w` uniform
// hard-feasible worlds, every candidate played out in each world greedily by
// the network for all four seats (each from its own observation), the last
// `dd_left` tricks solved exactly if dd_left > 0; team-0 equity changes are
// averaged over worlds and signed for the observer's team. The same steps, in
// the same order and with the same rounding, as tuppi_ai.search.Searcher.
// Returns 0, -1 if no world exists, -2 if the environment is too small.
static int search_core(TcEnv *e, const TcMlp *m, const TcObs *o, const int32_t *actions, int k, int w,
                       int dd_left, uint64_t *rng, double *values, double *per_world);

// Rollouts per network batch in the search. 32 spreads one search over the
// most cores (lowest latency, for live play); 128 does about 7% less work in
// total (larger matrix products), for batch jobs that already run several
// processes. The moves are the same either way.
// Extra solver-tail tricks in NOLO contracts for the rollouts (play_out; 0 =
// the same tail as RAMI, the default). NOLO solves fast enough at 7 tricks.
static int dd_extra_nolo = 0;
void tc_set_dd_extra_nolo(int extra) { dd_extra_nolo = extra; }
static int rollout_chunk = 32;
void tc_set_rollout_chunk(int chunk) { rollout_chunk = chunk < 8 ? 8 : chunk > 512 ? 512 : chunk; }

int tc_search_values(TcEnv *e, const TcMlp *m, const TcObs *o, const int32_t *actions, int k, int w,
                     int dd_left, uint64_t *rng, double *values) {
  return search_core(e, m, o, actions, k, w, dd_left, rng, values, NULL);
}

// As tc_search_values, and also every world's value of every action in
// per_world[wi * k + ai] (observer's sign). The worlds are shared by all
// actions, so per-world differences give the paired standard error of a gap.
int tc_search_world_values(TcEnv *e, const TcMlp *m, const TcObs *o, const int32_t *actions, int k, int w,
                           int dd_left, uint64_t *rng, double *values, double *per_world) {
  return search_core(e, m, o, actions, k, w, dd_left, rng, values, per_world);
}

// ------------------------------------------------------------ value leaf
// Full-information features of a trick-play position at a trick boundary, from
// the side of the seat to move (relative seats; team = that seat's team):
// four hands, tricks per team, contract, declarer, score levels, dealer, trick
// index, one bit for "the side to move is the bot pair" (VN2 only) and one for
// "a RAMI was just declared and the sooli offers are still to come" (the end of
// bidding under project_target_v2/v3; the side to move is the first defender).
enum {
  P_HANDS = 0, P_TRICKS = P_HANDS + 208, P_CONTRACT = P_TRICKS + 28, P_DECLARER = P_CONTRACT + 2,
  P_SCORE = P_DECLARER + 5, P_DEALER = P_SCORE + 26, P_TRICK_INDEX = P_DEALER + 4, P_BOT = P_TRICK_INDEX + 13,
  P_PRE_OFFER = P_BOT + 1, P_DIM = P_PRE_OFFER + 1
};
int tc_pi_feature_dim(void) { return P_DIM; }

void tc_encode_pi(const TcDeal *d, int bot_side, uint8_t *out) {
  memset(out, 0, P_DIM);
  const int s = d->cur, own = s & 1;
  for (int q = 0; q < 4; q++)
    for (u64 m = d->hand[q]; m; m &= m - 1) out[P_HANDS + 52 * ((q - s) & 3) + __builtin_ctzll(m)] = 1;
  out[P_TRICKS + d->team_tricks[own]] = 1;
  out[P_TRICKS + 14 + d->team_tricks[own ^ 1]] = 1;
  out[P_CONTRACT + (d->contract == TC_RAMI)] = 1;
  out[P_DECLARER + (d->declarer < 0 ? 4 : ((d->declarer - s) & 3))] = 1;
  int lo = d->score[own] / 4, lt = d->score[own ^ 1] / 4;
  out[P_SCORE + (lo > 12 ? 12 : lo)] = 1;
  out[P_SCORE + 13 + (lt > 12 ? 12 : lt)] = 1;
  out[P_DEALER + ((d->dealer - s) & 3)] = 1;
  int t = d->n_played / 4;
  out[P_TRICK_INDEX + (t > 12 ? 12 : t)] = 1;
  out[P_BOT] = (uint8_t)(bot_side != 0);
  out[P_PRE_OFFER] = (uint8_t)(d->phase == TC_PH_SOOLI_OFFER);
}

void tc_env_set_value(TcEnv *e, const TcMlp *v, int leaf_bid, int leaf_play, int bot_bit) {
  e->vnet = v;
  e->leaf_bid = leaf_bid;
  e->leaf_play = leaf_play;
  e->value_bot_bit = bot_bit;
}

typedef struct {
  const TcMlp *v;
  int min_completed;  // leaf at a trick boundary with at least this many completed tricks
  int bot_team;       // team whose side-to-move gets the bot bit, or -1
} Leaf;

// Training capture: full-information rows of trick-boundary positions.
typedef struct {
  int max_rows, rows;
  uint8_t *feat;
  int32_t *game;
  int8_t *team;
  int8_t *last;  // per game: completed tricks of its last captured row
} Capture;

// A leaf point: an ordinary trick-play trick boundary with at least
// min_completed tricks done and more than dd_left left, or, for bid searches
// (min_completed == 0), the end of bidding before any sooli offer.
static inline int at_leaf_point(const TcDeal *d, int dd_left, int min_completed) {
  if (d->phase == TC_PH_SOOLI_OFFER) return min_completed == 0 && d->n_decisions == 0;
  if (d->phase != TC_PH_PLAY || (d->n_played & 3)) return 0;
  int done = d->n_played >> 2;
  return done >= min_completed && 13 - done > dd_left;
}

static void inc_reset(TcEnv *e, int n) {
  if (e->inc_on) for (size_t i = 0; i < (size_t)n * 4; i++) e->inc_len[i] = -1;
}

// Network outputs for `rows` games (their current actors), from dense
// features: exact (tc_mlp_forward), or incremental when the environment has
// it on for this network's width. Each game appears at most once per call.
static void forward_games(TcEnv *e, const TcMlp *m, const int *games, int rows, const uint8_t *feat, int dim,
                          float *q) {
  if (!e->inc_on || tc_mlp_width(m) != e->inc_width) { tc_mlp_forward(m, feat, rows, q); return; }
  const int W = e->inc_width;
  float *h0 = malloc(sizeof(float) * (size_t)rows * W);
  uint16_t fresh[INC_MAXA];
  for (int r = 0; r < rows; r++) {
    const int i = games[r], slot = i * 4 + e->g[i].d.cur;
    const uint8_t *fr = feat + (size_t)r * dim;
    int nf = 0, overflow = 0;
    for (int j = 0; j < dim; j++) {
      if (!fr[j]) continue;
      if (nf == INC_MAXA) { overflow = 1; break; }
      fresh[nf++] = (uint16_t)j;
    }
    float *acc = e->inc_acc + (size_t)slot * W;
    uint16_t *old = e->inc_list + (size_t)slot * INC_MAXA;
    const int no = e->inc_len[slot];
    if (overflow) {  // too many active features to track: exact sum, no reuse
      tc_mlp_h0_init(m, acc);
      for (int j = 0; j < dim; j++) if (fr[j]) tc_mlp_h0_add(m, acc, j, 1.0f);
      e->inc_len[slot] = -1;
    } else {
      if (no < 0) {
        tc_mlp_h0_init(m, acc);
        for (int a = 0; a < nf; a++) tc_mlp_h0_add(m, acc, fresh[a], 1.0f);
      } else {  // merge the two sorted lists: subtract what left, add what came
        int a = 0, b = 0;
        while (a < no || b < nf) {
          if (b == nf || (a < no && old[a] < fresh[b])) tc_mlp_h0_add(m, acc, old[a++], -1.0f);
          else if (a == no || fresh[b] < old[a]) tc_mlp_h0_add(m, acc, fresh[b++], 1.0f);
          else { a++; b++; }
        }
      }
      memcpy(old, fresh, sizeof(uint16_t) * (size_t)nf);
      e->inc_len[slot] = (int16_t)nf;
    }
    memcpy(h0 + (size_t)r * W, acc, sizeof(float) * (size_t)W);
  }
  tc_mlp_forward_h0(m, h0, rows, q);
  free(h0);
}

// The four parallel regions of play_out, one index each (tc_parallel_for):
// value-leaf chunks, sooli resolutions, solver-tail chunks and rollout chunks.
// Each index touches only its own games and its own slots of total[].
typedef struct { TcEnv *e; const Leaf *leaf; const int *idx; int todo, chunk; double *total; } LeafWork;
static void leaf_chunk(void *argument, size_t c) {
  const LeafWork *w = argument;
  const Leaf *leaf = w->leaf;
  int lo = (int)c * w->chunk, hi = lo + w->chunk < w->todo ? lo + w->chunk : w->todo, rows = hi - lo;
  uint8_t *feat = malloc((size_t)rows * P_DIM);
  float *v = malloc(sizeof(float) * (size_t)rows);
  for (int r = 0; r < rows; r++) {
    const TcDeal *d = &w->e->g[w->idx[lo + r]].d;
    tc_encode_pi(d, leaf->bot_team >= 0 && (d->cur & 1) == leaf->bot_team, feat + (size_t)r * P_DIM);
  }
  tc_mlp_forward(leaf->v, feat, rows, v);
  for (int r = 0; r < rows; r++) {
    int i = w->idx[lo + r];
    TcDeal *d = &w->e->g[i].d;
    w->total[i] += (d->cur & 1) == 0 ? (double)v[r] : -(double)v[r];  // v: side to move
    d->phase = TC_PH_DONE;  // valued; no deal result is recorded
  }
  free(feat);
  free(v);
}

typedef struct { TcEnv *e; const int *idx; u64 base; double *total; } SooliWork;
static void sooli_game(void *argument, size_t j) {
  const SooliWork *w = argument;
  u64 local = w->base ^ (0x9E3779B97F4A7C15ULL * (u64)(w->idx[j] + 1));
  splitmix(&local);
  resolve_sooli(w->e, w->idx[j], &local, w->total);
}

typedef struct { TcEnv *e; const int *idx; int todo; const float (*buckets)[2][14]; uint8_t *utility_done; double *total; } TailWork;
static void tail_chunk(void *argument, size_t c) {
  const TailWork *w = argument;
  int lo = (int)c * 32, hi = lo + 32 < w->todo ? lo + 32 : w->todo;
  for (int j = lo; j < hi; j++) {
    TcDeal *d = &w->e->g[w->idx[j]].d;
    if (w->buckets) {
      const int row = w->idx[j], decl = d->contract == TC_RAMI ? (d->declarer & 1) : 0;
      w->total[row] += (double)tc_dd_reward_bucket(d, w->buckets[d->contract][decl]);
      w->utility_done[row] = 1;
    } else {
      tc_finish_with_tricks(d, tc_dd_team0_tricks(d));
      record_if_done(w->e, w->idx[j], w->total);
    }
  }
}

typedef struct { TcEnv *e; const TcMlp *m; const int *idx; int live, chunk, enc, dim, pad; double *total; } RolloutWork;
static void rollout_step(void *argument, size_t c) {
  const RolloutWork *w = argument;
  TcEnv *e = w->e;
  const TcMlp *m = w->m;
  const int *idx = w->idx, enc = w->enc, dim = w->dim;
  double *total = w->total;
  int lo = (int)c * w->chunk, hi = lo + w->chunk < w->live ? lo + w->chunk : w->live, rows = hi - lo;
  uint8_t *feat = malloc((size_t)(rows < 2 ? 2 : rows) * dim);
  float *q = malloc(sizeof(float) * (size_t)(rows < 2 ? 2 : rows) * TC_NUM_ACTIONS);
  int legal_ids[rows][TC_NUM_ACTIONS], legal_count[rows], feature_slot[rows], nforced = 0, network_rows = 0;
  const int compact = e->exact_speed && !e->team_net && !e->inc_on;
  TcObs ob;
  SP_T(sp_enc);
  for (int r = 0; r < rows; r++) {
    TcDeal *d = &e->g[idx[lo + r]].d;
    legal_count[r] = tc_legal(d, legal_ids[r]);
    const int forced = legal_count[r] == 1;
    nforced += forced;
    feature_slot[r] = compact && forced ? -1 : compact ? network_rows++ : r;
    if (feature_slot[r] >= 0) {
      tc_observe(d, d->cur, &ob);
      tc_encode_v(&ob, feat + (size_t)feature_slot[r] * dim, enc);
    }
  }
  SP_ADD(SPC_ENC, sp_enc);
  SP_CNT(SPK_NETROWS, rows - nforced); SP_CNT(SPK_FORCED, nforced);
#ifdef TC_SPEED_PROF
  for (int r = 0; r < rows; r++)
    if (sp_flat(&e->g[idx[lo + r]].d)) SP_CNT(legal_count[r] == 1 ? SPK_FLATFORCED : SPK_FLATROWS, 1);
#endif
  SP_NET(2);
  if (!e->exact_speed || nforced < rows) {
    if (e->team_net && e->team_side >= 0) {
      // Rows of the searching team's seats go to team_net, the rest to m.
      uint8_t *ft = malloc((size_t)rows * dim), *fo = malloc((size_t)rows * dim);
      float *qt = malloc(sizeof(float) * (size_t)rows * TC_NUM_ACTIONS);
      float *qo = malloc(sizeof(float) * (size_t)rows * TC_NUM_ACTIONS);
      int *which = malloc(sizeof(int) * (size_t)rows), nt = 0, no = 0;
      for (int r = 0; r < rows; r++) {
        int own = (e->g[idx[lo + r]].d.cur & 1) == e->team_side;
        memcpy((own ? ft + (size_t)nt * dim : fo + (size_t)no * dim), feat + (size_t)r * dim, (size_t)dim);
        which[r] = own ? nt++ : -1 - no++;
      }
      if (nt) tc_mlp_forward(e->team_net, ft, nt, qt);
      if (no) tc_mlp_forward(m, fo, no, qo);
      for (int r = 0; r < rows; r++) {
        const float *src = which[r] >= 0 ? qt + (size_t)which[r] * TC_NUM_ACTIONS
                                         : qo + (size_t)(-1 - which[r]) * TC_NUM_ACTIONS;
        memcpy(q + (size_t)r * TC_NUM_ACTIONS, src, sizeof(float) * TC_NUM_ACTIONS);
      }
      free(ft); free(fo); free(qt); free(qo); free(which);
    } else {
      if (compact && network_rows == 1 && w->pad) {  // see play_out's flat retirement
        memcpy(feat + dim, feat, (size_t)dim);
        tc_mlp_forward(m, feat, 2, q);
      } else if (compact) tc_mlp_forward(m, feat, network_rows, q);
      else forward_games(e, m, idx + lo, rows, feat, dim, q);
    }
  }
  SP_NET(0);
  SP_T(sp_apply);
  for (int r = 0; r < rows; r++) {
    int i = idx[lo + r];
    TcDeal *d = &e->g[i].d;
    // tc_legal lists actions in increasing id order, so scanning it keeps
    // numpy's "first maximum" tie-break over the masked row.
    const int *legal = legal_ids[r];
    int nl = legal_count[r], best = legal[0];
    if (!e->exact_speed || nl > 1) {
      const float *qr = q + (size_t)feature_slot[r] * TC_NUM_ACTIONS;
      for (int t = 1; t < nl; t++) if (qr[legal[t]] > qr[best]) best = legal[t];
    }
    tc_apply(d, best);
    record_if_done(e, i, total);
  }
  SP_ADD(SPC_APPLY, sp_apply);
  free(feat);
  free(q);
}

// Plays every live game of e->g[0..n) to its end (or its value leaf) exactly as
// the search's rollouts do: sooli phases by the heuristics (resolved in
// parallel from one draw of rng), the solver tail for the last dd_left tricks,
// everything else greedily by the network. Deal results go to total[] (team 0).
//
// Flat retirement (speed work 2026-12-11, code audit C4; `flat`: the search's reward_maps, or NULL): a trick-play
// game whose deal result no longer depends on the tricks still to come (every count team 0 can end with gives the
// same equity change) gets that value now, the one record_if_done would add at its end, and leaves the play-outs.
// Its value is exact; the other games' network batches change, which keeps every move only where a row's network
// output does not depend on its batch (portable/WASM; Accelerate for two or more rows: once a game has retired, a
// chunk with one network row runs as two). Not used with OpenBLAS (search_core passes NULL in --blas builds).
static void play_out(TcEnv *e, const TcMlp *m, int n, int dd_left, uint64_t *rng, double *total, int *idx,
                     const Leaf *leaf, Capture *cap, const float (*buckets)[2][14], const float (*flat)[2][14]) {
  // Certified rows have an abstract utility, not a fabricated terminal deal.
  SP_T(sp_po);
  uint8_t *utility_done = buckets || flat ? calloc((size_t)n, 1) : NULL;
  // flat_span[c][d][b]: how many more team-0 tricks after b keep the payoff of b (contract c, declarer parity d).
  int8_t flat_span[2][2][14];
  int retired = 0;
  if (flat)
    for (int c = 0; c < 2; c++) for (int dl = 0; dl < 2; dl++) for (int b = 0; b < 14; b++) {
      int r = 0;
      while (b + r + 1 < 14 && flat[c][dl][b + r + 1] == flat[c][dl][b]) r++;
      flat_span[c][dl][b] = (int8_t)r;
    }
  const int enc = tc_mlp_encoder(m), dim = tc_feature_dim_v(enc);
  inc_reset(e, n);
  for (;;) {
    if (cap) {
      for (int i = 0; i < n; i++) {
        const TcDeal *d = &e->g[i].d;
        if (!at_leaf_point(d, dd_left, 0) || cap->last[i] == (int8_t)(d->n_played >> 2) || cap->rows >= cap->max_rows) continue;
        cap->last[i] = (int8_t)(d->n_played >> 2);
        tc_encode_pi(d, 0, cap->feat + (size_t)cap->rows * P_DIM);
        cap->game[cap->rows] = i;
        cap->team[cap->rows] = (int8_t)(d->cur & 1);
        cap->rows++;
      }
    }
    if (leaf) {
      int todo = 0;
      for (int i = 0; i < n; i++)
        if (at_leaf_point(&e->g[i].d, dd_left, leaf->min_completed)) idx[todo++] = i;
      if (todo) {
        LeafWork work = {e, leaf, idx, todo, 256, total};
        tc_parallel_for((size_t)(todo + work.chunk - 1) / work.chunk, leaf_chunk, &work);
      }
    }
    // Rollouts that reached a sooli (most RAMI rollouts of a bid search pass
    // an offer, which the heuristic answers with the exact solver on sampled
    // worlds): resolved in parallel, each game with its own stream seeded from
    // one draw of the shared rng, so a search stays reproducible.
    int ns = 0;
    for (int i = 0; i < n; i++)
      if (e->g[i].d.phase >= TC_PH_SOOLI_OFFER) idx[ns++] = i;
    if (ns) {
      SP_T(sp_so);
      SooliWork work = {e, idx, splitmix(rng), total};
      tc_parallel_for((size_t)ns, sooli_game, &work);
      SP_ADD(SPC_SOOLI, sp_so);
    }
    if (flat)
      for (int i = 0; i < n; i++) {
        const TcDeal *d = &e->g[i].d;
        if (utility_done[i] || d->phase != TC_PH_PLAY) continue;
        const int decl = d->contract == TC_RAMI ? (d->declarer & 1) : 0, base = d->team_tricks[0];
        if (13 - (d->n_played >> 2) > flat_span[d->contract][decl][base]) continue;
        total[i] += (double)flat[d->contract][decl][base];
        utility_done[i] = 1;
        retired = 1;
      }
    if (dd_left > 0) {
      int todo = 0;
      for (int i = 0; i < n; i++) {
        TcDeal *d = &e->g[i].d;
        if ((!utility_done || !utility_done[i]) && d->phase == TC_PH_PLAY && 13 - (d->n_played >> 2) <= dd_left + (d->contract == TC_NOLO ? dd_extra_nolo : 0))
          idx[todo++] = i;
      }
      if (todo) {
        SP_T(sp_tail);
        TailWork work = {e, idx, todo, buckets, utility_done, total};
        tc_parallel_for((size_t)(todo + 31) / 32, tail_chunk, &work);
        SP_ADD(SPC_TAIL, sp_tail);
      }
    }
    int live = 0;
    for (int i = 0; i < n; i++) if ((!utility_done || !utility_done[i]) && e->g[i].d.phase != TC_PH_DONE) idx[live++] = i;
    if (!live) break;
    RolloutWork work = {e, m, idx, live, e->exact_speed ? 128 : rollout_chunk, enc, dim, retired, total};
    tc_parallel_for((size_t)(live + work.chunk - 1) / work.chunk, rollout_step, &work);
  }
  free(utility_done);
  SP_ADD(SPC_PLAYOUT, sp_po);
}

// ------------------------------------------------------ play inference
// research/play-inference-20261016 (strength step 2). When an action model is
// set, the search draws mult * w worlds as usual and resamples w of them by the
// model's likelihood of the other seats' past unforced choices, replayed in each
// world under its own rules: prod_t [(1 - eps) softmax(logits_t / T)[a_t] +
// eps / k_t]. Only after the bidding (a locked showing reveals nothing while it
// runs) and not in sooli play. Per controller: off unless tc_env_set_belief.
int tc_history_rows(const TcDeal *world, int seat_mask, int encoder, int max_rows,
                    uint8_t *feat, uint8_t *mask, int32_t *action);
int tc_history_rows_when(const TcDeal *world, int seat_mask, int encoder, int max_rows,
                         uint8_t *feat, uint8_t *mask, int32_t *action, uint8_t *when);
#include <time.h>
// Profiling (tc_belief_profile): seconds in [drawing candidates, history
// replay + network (parallel), resampling, rollouts of belief searches, rollouts of uniform searches], and
// counts [belief searches, uniform searches]. Process-wide, for measurement only.
static double prof_s[5];
static long prof_n[2];
// Work counters (tc_belief_counters), summed on the calling thread after the
// lanes join: [candidates drawn, network rows scored, distinct (seat, hand)
// keys scored, uniform fallbacks, candidates whose history cannot be
// replayed, belief searches, history replays, rows the per-candidate method
// scores, searches scored by distinct keys]. Counting never touches results.
enum { BC_CANDIDATES, BC_ROWS, BC_KEYS, BC_UNIFORM, BC_FAILED, BC_SEARCHES, BC_REPLAYS, BC_ROWS_PLAIN,
       BC_KEY_SEARCHES, BC_COUNT };
static long prof_c[BC_COUNT];
static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
void tc_belief_profile(double *seconds, long *counts, int reset) {
  for (int i = 0; i < 5; i++) seconds[i] = prof_s[i];
  for (int i = 0; i < 2; i++) counts[i] = prof_n[i];
  if (reset) { memset(prof_s, 0, sizeof prof_s); memset(prof_n, 0, sizeof prof_n); }
}
int tc_belief_counters(double *out, int reset) {
  for (int i = 0; i < BC_COUNT; i++) out[i] = (double)prof_c[i];
  if (reset) memset(prof_c, 0, sizeof prof_c);
  return BC_COUNT;
}
// Threads that score candidates (tc_set_belief_lanes). The scores do not
// depend on it; more lanes finish sooner but contend for the matrix units.
static int belief_lanes = 1 << 20;
void tc_set_belief_lanes(int lanes) { belief_lanes = lanes < 1 ? 1 : lanes; }
void tc_env_set_belief(TcEnv *e, const TcMlp *m, int mult, double temperature, double eps, int all_seats) {
  e->belief_net = mult > 1 ? m : NULL;
  e->belief_mult = mult;
  e->belief_inv_t = temperature > 0 ? 1.0 / temperature : 1.0;
  e->belief_eps = eps;
  e->belief_all = all_seats;
}

// The seats people play (bit s = seat s) and how loosely to read their moves
// (people's games: temperature 4, eps 0.8 predicted the cards best;
// audit_deliverables/tuppi_human_games). mask 0 reads every seat as before.
void tc_env_set_belief_humans(TcEnv *e, int mask, double temperature, double eps) {
  e->belief_humans = mask & 0xF;
  e->belief_h_inv_t = temperature > 0 ? 1.0 / temperature : 1.0;
  e->belief_h_eps = eps;
}

static int belief_applies(const TcEnv *e, const TcObs *o) {
  return e->belief_net && o->soolaaja < 0 && (o->phase == TC_PH_PLAY || o->phase == TC_PH_SOOLI_OFFER);
}

// Fills out[0..w) with worlds resampled by likelihood, and src[j] the
// candidate each came from (non-decreasing: equal sources are adjacent, the
// same world); -1 if no world can be drawn. The candidates are drawn in order
// from rng, then scored in fixed blocks of BLOCK candidates in parallel (each
// block's rows in one network call), so the result does not depend on the
// number of cores and memory stays bounded at any world count.
// Each lane owns disjoint candidates. Preserve the original block size,
// history-row order, per-candidate log additions and final ordered resampling.
// Drawing and RNG remain on the calling thread.
typedef struct {
  const TcMlp *net;
  int M, enc, dim, blocks, bot_seats, people, npass;
  double inv_t, eps, h_inv_t, h_eps;
  TcDeal *cand;
  double *logw;
  long *block_rows, *block_replays;  // per block, summed by the caller
} BeliefWork;

// One history row's log factor: log((1 - eps) softmax(q / T)[action] + eps / k)
// over the row's legal mask. Both scoring paths call this one function.
static double row_factor(const float *qr, const uint8_t *mr, int action, double pinv_t, double peps) {
  double top = -1e300, sum = 0.0;
  int legal = 0;
  for (int a = 0; a < TC_NUM_ACTIONS; a++) if (mr[a] && qr[a] > top) top = qr[a];
  for (int a = 0; a < TC_NUM_ACTIONS; a++) if (mr[a]) { sum += exp((qr[a] - top) * pinv_t); legal++; }
  double p = exp((qr[action] - top) * pinv_t) / sum;
  return log((1.0 - peps) * p + peps / legal);
}

static void belief_score_lane(const void *argument, int lane, int lanes) {
  enum { MAXR = 64, BLOCK = 32 };
  const BeliefWork *work = argument;
  const TcMlp *net = work->net;
  const int M = work->M, enc = work->enc, dim = work->dim, blocks = work->blocks;
  const int bot_seats = work->bot_seats, people = work->people, npass = work->npass;
  const double inv_t = work->inv_t, eps = work->eps;
  const double h_inv_t = work->h_inv_t, h_eps = work->h_eps;
  TcDeal *cand = work->cand;
  double *logw = work->logw;
  // One set of block buffers per lane; every block writes its rows before reading them.
  uint8_t *feat = malloc((size_t)BLOCK * MAXR * dim), *mask = malloc((size_t)BLOCK * MAXR * TC_NUM_ACTIONS);
  int32_t *act = malloc(sizeof(int32_t) * (size_t)BLOCK * MAXR), *owner = malloc(sizeof(int32_t) * (size_t)BLOCK * MAXR);
  float *q = malloc(sizeof(float) * (size_t)BLOCK * MAXR * TC_NUM_ACTIONS);
  for (int b = (int)lane; b < blocks; b += lanes) {
    const int first = b * BLOCK, last = first + BLOCK < M ? first + BLOCK : M;
    for (int pass = 0; pass < npass; pass++) {
      const int pseats = pass == 0 ? bot_seats : people;
      const double pinv_t = pass == 0 ? inv_t : h_inv_t, peps = pass == 0 ? eps : h_eps;
      if (!pseats) continue;
      int rows = 0;
      for (int i = first; i < last; i++) {
        if (logw[i] < -1e299) continue;
        SP_T(sp_rp);
        int r = tc_history_rows(&cand[i], pseats, enc, MAXR, feat + (size_t)rows * dim,
                                mask + (size_t)rows * TC_NUM_ACTIONS, act + rows);
        SP_ADD(SPC_REPLAY, sp_rp);
        work->block_replays[b]++;
        if (r < 0) { logw[i] = -1e300; continue; }  // the history cannot be replayed in this world
        for (int j = 0; j < r; j++) owner[rows + j] = i;
        rows += r;
      }
      SP_NET(1);
      if (rows) tc_mlp_forward(net, feat, rows, q);
      SP_NET(0);
      work->block_rows[b] += rows;
      for (int r = 0; r < rows; r++)
        logw[owner[r]] += row_factor(q + (size_t)r * TC_NUM_ACTIONS, mask + (size_t)r * TC_NUM_ACTIONS,
                                     act[r], pinv_t, peps);
    }
  }
  free(feat); free(mask); free(act); free(owner); free(q);
}

// Runs fn(work, lane, lanes) for every lane on tc_parallel_for (the pthread
// build's pool: at most four lanes including the caller; an unavailable
// worker's lanes run on the others). Every use partitions its work by lane
// into disjoint outputs, so no result depends on the number of lanes.
typedef void (*LaneFn)(const void *work, int lane, int lanes);
typedef struct { LaneFn fn; const void *work; int lanes; } LaneCall;
static void lane_index(void *argument, size_t lane) {
  const LaneCall *call = argument;
  call->fn(call->work, (int)lane, call->lanes);
}
static void run_lanes(LaneFn fn, const void *work, int lanes) {
  LaneCall call = {fn, work, lanes};
  tc_parallel_for((size_t)lanes, lane_index, &call);
}

// Distinct-key scoring (Heidi fast plan, Stage 1; exact). A candidate's rows
// for seat s (the observation, legal mask and action of each of s's unforced
// past decisions) depend only on s and the candidate's current hand of s: the
// public history is the same in every candidate, s's hand at each past
// decision is its current hand plus the cards it played since, and
// tc_observe/tc_legal read no other hand. Likewise whether a world replays:
// tc_apply checks only the actor's own hand against public state, so a world
// replays exactly when every seat's past actions are legal for that seat's
// hand. So each distinct (s, hand) of every other seat is replayed once, from
// its first candidate: if that replay succeeds, the hand is consistent and
// (for a scored seat) its rows go through the same network and the same
// row_factor; every candidate then adds its scored seats' factors in the
// original order (by pass, then by history index). Off with
// tc_set_belief_keys(0): the per-candidate path above, the reference.
enum { KEY_ROWS = 16, KEY_BLOCK = 32 };
// A seat has at most 14 unforced decisions (one show, thirteen cards), so a
// pass over at most three seats stays below the per-candidate cap of 64 rows
// and that cap never truncates a candidate the keys score.
_Static_assert(3 * KEY_ROWS < 64, "per-candidate history rows are never truncated");
static int belief_keys = 1;
void tc_set_belief_keys(int on) { belief_keys = on != 0; }

typedef struct {
  const TcMlp *net;
  int enc, dim, nkeys, kblocks, scored;
  const int *todo;           // the keys to score (NULL: all, in order) and how many
  int ntodo, pad;            // pad: a one-row network call runs as two rows (the key cache's subsets)
  const TcDeal *cand;
  const int *rep;            // the key's first candidate
  const uint8_t *seat;       // the key's seat
  const double *inv_t, *eps; // per seat: its pass's temperature and eps
  int *nrows;                // rows per key; -1 if its world does not replay
  uint8_t *when;             // [key * KEY_ROWS + j]: history index of the key's row j
  double *factor;            // [key * KEY_ROWS + j]: its log factor
  long *block_rows;          // per key block, summed by the caller
} KeyWork;

static void key_score_lane(const void *argument, int lane, int lanes) {
  const KeyWork *work = argument;
  const int dim = work->dim, cap = KEY_BLOCK * (KEY_ROWS + 1);
  uint8_t *feat = malloc((size_t)cap * dim), *mask = malloc((size_t)cap * TC_NUM_ACTIONS), *when = malloc((size_t)cap);
  int32_t *act = malloc(sizeof(int32_t) * (size_t)cap), *owner = malloc(sizeof(int32_t) * (size_t)cap);
  float *q = malloc(sizeof(float) * (size_t)cap * TC_NUM_ACTIONS);
  for (int b = lane; b < work->kblocks; b += lanes) {
    const int first = b * KEY_BLOCK, last = first + KEY_BLOCK < work->ntodo ? first + KEY_BLOCK : work->ntodo;
    int rows = 0;
    for (int t = first; t < last; t++) {
      const int k = work->todo ? work->todo[t] : t;
      // An unscored seat (the partner unless every seat is read) is only checked.
      const int s = work->seat[k], emit = work->scored >> s & 1;
      SP_T(sp_rp);
      int r = tc_history_rows_when(&work->cand[work->rep[k]], emit << s, work->enc, KEY_ROWS + 1,
                                   feat + (size_t)rows * dim, mask + (size_t)rows * TC_NUM_ACTIONS, act + rows,
                                   when + rows);
      SP_ADD(SPC_REPLAY, sp_rp);
      if (r < 0 || r > KEY_ROWS) { work->nrows[k] = -1; continue; }
      work->nrows[k] = r;
      for (int j = 0; j < r; j++) owner[rows + j] = k;
      rows += r;
    }
    SP_NET(1);
    if (rows == 1 && work->pad) {  // as in a block of two or more rows (Accelerate's one-row kernel rounds otherwise)
      memcpy(feat + dim, feat, (size_t)dim);
      tc_mlp_forward(work->net, feat, 2, q);
    } else if (rows) tc_mlp_forward(work->net, feat, rows, q);
    SP_NET(0);
    work->block_rows[b] = rows;
    for (int r = 0, j = 0; r < rows; r++) {
      const int k = owner[r], s = work->seat[k];
      j = r > 0 && owner[r - 1] == k ? j + 1 : 0;
      work->when[(size_t)k * KEY_ROWS + j] = when[r];
      work->factor[(size_t)k * KEY_ROWS + j] = row_factor(q + (size_t)r * TC_NUM_ACTIONS,
          mask + (size_t)r * TC_NUM_ACTIONS, act[r], work->inv_t[s], work->eps[s]);
    }
  }
  free(feat); free(mask); free(when); free(act); free(owner); free(q);
}

// Key cache (speed work 2026-12-11, code audit G4; exact given row-independent network outputs). Mode 7's W256
// recheck scores the play-inference keys of 1,024 candidates; the first 256 are choose_sym's own candidates (the
// same cursor), and about a quarter of its distinct (seat, hand) keys were already scored by choose_sym's search.
// A key's rows, their history indices and log factors depend only on the seat, its hand, the observation and the
// environment's play-inference settings, so tc_key_cache(1) records them in the next key-scored searches
// (each starts the table afresh), 2 uses them (only keys not in the table go through the network, in blocks of the
// same size; a block that would be a single row is run as two), 3 holds the table, 0 clears it. The caller keeps
// recording and use within one decision (one observation, one environment). The scores equal the uncached ones
// exactly where every network row's output does not depend on the batch around it: the portable/WASM kernels,
// Accelerate in batches of two or more rows (tuppi_speed_differential_20261014). Not with OpenBLAS (hosted
// --blas builds): there tc_key_cache is a no-op.
enum { KC_OFF = 0, KC_RECORD = 1, KC_USE = 2, KC_HOLD = 3, KC_BITS = 12 };
typedef struct { uint64_t key; int nrows; uint8_t when[KEY_ROWS]; double factor[KEY_ROWS]; } KcEntry;
static KcEntry kc_table[1 << KC_BITS];
static uint8_t kc_used[1 << KC_BITS];
static int kc_mode, kc_count;
void tc_key_cache(int mode) {
#if defined(TC_HOSTED_BLAS)
  (void)mode;
#else
  if (mode == KC_OFF || mode == KC_RECORD) { memset(kc_used, 0, sizeof kc_used); kc_count = 0; }
  kc_mode = mode >= KC_OFF && mode <= KC_HOLD ? mode : KC_OFF;
#endif
}
static inline size_t kc_slot(uint64_t key) { return (size_t)((key * 0x9E3779B97F4A7C15ULL) >> (64 - KC_BITS)); }
static const KcEntry *kc_find(uint64_t key) {
  for (size_t x = kc_slot(key); kc_used[x]; x = (x + 1) & ((1 << KC_BITS) - 1))
    if (kc_table[x].key == key) return &kc_table[x];
  return NULL;
}

// Fills logw as belief_score_lane would (callers pass it zeroed) and returns 0,
// or returns -1 with logw untouched; the caller then scores every candidate on
// the plain path. That happens when a key's first candidate does not replay
// (one of its seats is inconsistent and the keys cannot say which; the
// sampler's worlds always replay) and when nearly every key is distinct
// (early in a deal), where the keys would only add replays.
static int belief_score_keys(const TcMlp *net, int M, int enc, int dim, int observer, int bot_seats, int people,
                             int npass, const double inv_t[4], const double eps[4], const TcDeal *cand, double *logw) {
  const int scored = bot_seats | people, others = 0xF & ~(1 << observer);
  // Keys of each other seat in first-occurrence order.
  int bits = 1;
  while ((1 << bits) < 2 * M) bits++;
  const size_t cap = (size_t)1 << bits;
  uint64_t *slot_hand = malloc(sizeof(uint64_t) * cap);
  int *slot_key = malloc(sizeof(int) * cap), *cand_key = malloc(sizeof(int) * 4 * (size_t)M);
  int *rep = malloc(sizeof(int) * 3 * (size_t)M), nkeys = 0, nscored = 0;
  uint8_t *kseat = malloc(3 * (size_t)M);
  for (int s = 0; s < 4; s++) {
    if (!(others >> s & 1)) continue;
    memset(slot_key, 0xFF, sizeof(int) * cap);
    for (int i = 0; i < M; i++) {
      const uint64_t h = cand[i].hand[s];
      size_t x = (size_t)((h * 0x9E3779B97F4A7C15ULL) >> (64 - bits));
      while (slot_key[x] >= 0 && slot_hand[x] != h) x = (x + 1) & (cap - 1);
      if (slot_key[x] < 0) {
        slot_key[x] = nkeys; slot_hand[x] = h; rep[nkeys] = i; kseat[nkeys] = (uint8_t)s; nkeys++;
        nscored += scored >> s & 1;
      }
      cand_key[(size_t)s * M + i] = slot_key[x];
    }
  }
  free(slot_hand); free(slot_key);
  int ok = (long)nscored * 16 <= (long)__builtin_popcount((unsigned)scored) * M * 15;
  int kblocks = (nkeys + KEY_BLOCK - 1) / KEY_BLOCK;
  int *nrows = NULL, *todo = NULL, ntodo = nkeys;
  uint8_t *when = NULL;
  double *factor = NULL;
  long *block_rows = NULL;
  if (ok) {
    nrows = malloc(sizeof(int) * (size_t)nkeys);
    when = malloc((size_t)nkeys * KEY_ROWS);
    factor = malloc(sizeof(double) * (size_t)nkeys * KEY_ROWS);
    SP_CNT(SPK_KPATH, 1); SP_CNT(SPK_KPATHKEYS, nkeys);
    if (kc_mode == KC_USE && kc_count > 0) {
      SP_CNT(SPK_KCUSE, 1);
      todo = malloc(sizeof(int) * (size_t)nkeys);
      ntodo = 0;
      for (int k = 0; k < nkeys; k++) {
        const KcEntry *c = kc_find(cand[rep[k]].hand[kseat[k]] << 2 | kseat[k]);
        if (!c) { todo[ntodo++] = k; continue; }
        nrows[k] = c->nrows;
        memcpy(when + (size_t)k * KEY_ROWS, c->when, KEY_ROWS);
        memcpy(factor + (size_t)k * KEY_ROWS, c->factor, sizeof(double) * KEY_ROWS);
      }
      kblocks = (ntodo + KEY_BLOCK - 1) / KEY_BLOCK;
      SP_CNT(SPK_KCHIT, nkeys - ntodo);
    }
    block_rows = calloc((size_t)(kblocks ? kblocks : 1), sizeof(long));
    const KeyWork work = {net, enc, dim, nkeys, kblocks, scored, todo, ntodo, todo != NULL, cand, rep, kseat, inv_t,
                          eps, nrows, when, factor, block_rows};
    if (kblocks) run_lanes(key_score_lane, &work, belief_lanes < kblocks ? belief_lanes : kblocks);
    for (int k = 0; k < nkeys; k++) ok &= nrows[k] >= 0;
  }
  if (ok && kc_mode == KC_RECORD) {
    memset(kc_used, 0, sizeof kc_used);
    kc_count = 0;
    if (2 * nkeys <= (1 << KC_BITS)) {
      for (int k = 0; k < nkeys; k++) {
        const uint64_t key = cand[rep[k]].hand[kseat[k]] << 2 | kseat[k];
        size_t x = kc_slot(key);
        while (kc_used[x]) x = (x + 1) & ((1 << KC_BITS) - 1);
        kc_used[x] = 1;
        kc_table[x].key = key; kc_table[x].nrows = nrows[k];
        memcpy(kc_table[x].when, when + (size_t)k * KEY_ROWS, KEY_ROWS);
        memcpy(kc_table[x].factor, factor + (size_t)k * KEY_ROWS, sizeof(double) * KEY_ROWS);
      }
      kc_count = nkeys;
    }
  }
  if (ok) {
    long rows_plain = 0;
    for (int i = 0; i < M; i++)
      for (int pass = 0; pass < npass; pass++) {
        const int pseats = pass == 0 ? bot_seats : people;
        if (!pseats) continue;
        int ks[3], pos[3] = {0, 0, 0}, n = 0, total = 0;
        for (int s = 0; s < 4; s++)
          if (pseats >> s & 1) { ks[n] = cand_key[(size_t)s * M + i]; total += nrows[ks[n]]; n++; }
        // The pass's rows in history order, as tc_history_rows emits them.
        for (int r = 0; r < total; r++) {
          int best = -1;
          for (int j = 0; j < n; j++)
            if (pos[j] < nrows[ks[j]] && (best < 0 ||
                when[(size_t)ks[j] * KEY_ROWS + pos[j]] < when[(size_t)ks[best] * KEY_ROWS + pos[best]])) best = j;
          logw[i] += factor[(size_t)ks[best] * KEY_ROWS + pos[best]++];
        }
        rows_plain += total;
      }
    for (int b = 0; b < kblocks; b++) prof_c[BC_ROWS] += block_rows[b];
    prof_c[BC_ROWS_PLAIN] += rows_plain;
    prof_c[BC_KEYS] += nkeys;
    prof_c[BC_REPLAYS] += nkeys;
    prof_c[BC_KEY_SEARCHES]++;
  }
  free(cand_key); free(rep); free(kseat); free(nrows); free(when); free(factor); free(block_rows); free(todo);
  return ok ? 0 : -1;
}

// Log-weight reuse (speed work 2026-12-11, code audit G4). A candidate's log-weight depends only on the candidate,
// the observation and the play-inference settings. Mode 7's W256 recheck draws 1,024 candidates from the cursor
// choose_sym's search started at, so its first 256 are choose_sym's candidates. tc_keep_log_weights(buf, hands,
// cap): the next searches keep their candidates' log-weights and hands (when at most cap); tc_kept_log_weights() =
// how many the last one kept (-1: none); NULL stops keeping. tc_give_log_weights(lw, hands, n): the next searches
// whose first n candidates have these hands take these log-weights and score only the rest (n a multiple of 32);
// else they score all; NULL stops. Exact where a candidate's log-weight
// does not depend on the network batch around its rows: when both searches score on the plain path the batches
// are the same (blocks of 32 candidates; 256 is a multiple), and otherwise the keys and the plain path agree with
// row-independent kernels (portable/WASM; Accelerate for two or more rows). Off with OpenBLAS (--blas builds).
static double *lw_keep;
static uint64_t (*lw_keep_hands)[4];
static int lw_keep_cap, lw_keep_count = -1;
static const double *lw_given;
static const uint64_t (*lw_given_hands)[4];
static int lw_given_n;
void tc_keep_log_weights(double *buf, uint64_t (*hands)[4], int cap) {
#if defined(TC_HOSTED_BLAS)
  (void)buf; (void)hands; (void)cap;
#else
  lw_keep = buf && hands && cap > 0 ? buf : NULL; lw_keep_hands = hands; lw_keep_cap = cap;
  if (lw_keep) lw_keep_count = -1;
#endif
}
int tc_kept_log_weights(void) { return lw_keep_count; }
void tc_give_log_weights(const double *lw, const uint64_t (*hands)[4], int n) {
#if defined(TC_HOSTED_BLAS)
  (void)lw; (void)hands; (void)n;
#else
  lw_given = lw && hands && n > 0 ? lw : NULL; lw_given_hands = hands; lw_given_n = n;
#endif
}

// Draws the M = w * mult candidates into cand and their log-weights into logw
// (zeroed by the caller); 0, or -1 if a candidate cannot be drawn.
static int belief_draw_score(const TcEnv *e, const TcObs *o, int w, uint64_t *rng, TcDeal *cand, double *logw) {
  enum { MAXR = 64, BLOCK = 32 };
  const TcMlp *net = e->belief_net;
  const double inv_t = e->belief_inv_t, eps = e->belief_eps;
  const int M = w * e->belief_mult, enc = tc_mlp_encoder(net), dim = tc_feature_dim_v(enc);
  const int opp = (1 << ((o->seat + 1) & 3)) | (1 << ((o->seat + 3) & 3));
  const int seats = e->belief_all ? (0xF & ~(1 << o->seat)) : opp;
  // People's moves get their own pass and setting; with none at the table
  // this is the single pass over all seats, as before.
  const int people = e->belief_humans & seats, npass = people ? 2 : 1;
  // (Plain variables: the parallel block cannot capture arrays.)
  const int bot_seats = people ? seats & ~people : seats;
  const double h_inv_t = e->belief_h_inv_t, h_eps = e->belief_h_eps;
  SP_T(sp_dr);
  double t0 = now_s();
  for (int i = 0; i < M; i++)
    if (tc_sample_world_sooli(o, rng, &cand[i], e->sooli_belief, e->sooli_lambda) != 0) return -1;
  double t1 = now_s(); prof_s[0] += t1 - t0;
  SP_ADD(SPC_DRAW, sp_dr);
  SP_T(sp_bs);
#ifdef TC_SPEED_PROF
  {  // G4 measurement: (seat, hand) keys of the other seats shared with the last choose_sym search
    enum { HB = 14 };
    static uint64_t prev_hand[1 << HB]; static uint8_t prev_used[1 << HB]; static uint32_t prev_gen = 1;
    static uint32_t gen_of[1 << HB];
    static uint64_t cur_hand[1 << HB]; static uint32_t cur_gen[1 << HB]; static uint32_t cgen = 1;
    const int sym = tc_sp_tag == SPT_SYM1 || tc_sp_tag == SPT_SYM2 || tc_sp_tag == SPT_SYM3;
    if (sym) prev_gen++;
    cgen++;
    for (int i = 0; i < M; i++) for (int s = 0; s < 4; s++) {
      if (s == o->seat) continue;
      const uint64_t key = cand[i].hand[s] * 4 + (uint64_t)s, h = (key * 0x9E3779B97F4A7C15ULL) >> (64 - HB);
      if (sym) {
        size_t x = h;
        while (gen_of[x] == prev_gen && prev_hand[x] != key) x = (x + 1) & ((1 << HB) - 1);
        gen_of[x] = prev_gen; prev_hand[x] = key; prev_used[x] = 1;
      } else if (tc_sp_tag == SPT_W256) {
        size_t x = h;
        while (cur_gen[x] == cgen && cur_hand[x] != key) x = (x + 1) & ((1 << HB) - 1);
        if (cur_gen[x] == cgen) continue;  // already counted in this search
        cur_gen[x] = cgen; cur_hand[x] = key;
        SP_CNT(SPK_KEYS, 1);
        size_t y = h;
        while (gen_of[y] == prev_gen && prev_hand[y] != key) y = (y + 1) & ((1 << HB) - 1);
        if (gen_of[y] == prev_gen) SP_CNT(SPK_KEYHITS, 1);
      }
    }
  }
#endif
  const double seat_inv_t[4] = {(people & 1) ? h_inv_t : inv_t, (people & 2) ? h_inv_t : inv_t,
                                 (people & 4) ? h_inv_t : inv_t, (people & 8) ? h_inv_t : inv_t};
  const double seat_eps[4] = {(people & 1) ? h_eps : eps, (people & 2) ? h_eps : eps,
                              (people & 4) ? h_eps : eps, (people & 8) ? h_eps : eps};
  // Given log-weights for the first M0 candidates (a multiple of BLOCK; see tc_give_log_weights).
  int M0 = 0;
  if (lw_given && lw_given_n <= M && lw_given_n % BLOCK == 0) {
    M0 = lw_given_n;
    for (int i = 0; i < M0 && M0; i++)
      for (int s = 0; s < 4; s++) if (cand[i].hand[s] != lw_given_hands[i][s]) { M0 = 0; break; }
    if (M0) memcpy(logw, lw_given, sizeof(double) * (size_t)M0);
  }
  const int Ms = M - M0;
  if (Ms > 0 && (!belief_keys ||
      belief_score_keys(net, Ms, enc, dim, o->seat, bot_seats, people, npass, seat_inv_t, seat_eps, cand + M0,
                        logw + M0))) {
    const int blocks = (Ms + BLOCK - 1) / BLOCK, lanes = belief_lanes < blocks ? belief_lanes : blocks;
    long *block_counts = calloc((size_t)blocks * 2, sizeof(long));
    const BeliefWork work = {net, Ms, enc, dim, blocks, bot_seats, people, npass,
                             inv_t, eps, h_inv_t, h_eps, cand + M0, logw + M0, block_counts, block_counts + blocks};
    run_lanes(belief_score_lane, &work, lanes);
    for (int b = 0; b < blocks; b++) {
      prof_c[BC_ROWS] += block_counts[b]; prof_c[BC_ROWS_PLAIN] += block_counts[b];
      prof_c[BC_REPLAYS] += block_counts[blocks + b];
    }
    free(block_counts);
  }
  SP_CNT(SPK_BROWS, M0);
  if (lw_keep && M <= lw_keep_cap) {
    memcpy(lw_keep, logw, sizeof(double) * (size_t)M);
    for (int i = 0; i < M; i++) for (int s = 0; s < 4; s++) lw_keep_hands[i][s] = cand[i].hand[s];
    lw_keep_count = M;
  }
  prof_s[1] += now_s() - t1;
  SP_ADD(SPC_BSCORE, sp_bs);
  prof_c[BC_CANDIDATES] += M; prof_c[BC_SEARCHES]++;
  for (int i = 0; i < M; i++) prof_c[BC_FAILED] += logw[i] < -1e299;
  return 0;
}

// Test hook: the candidates the search draws at this observation and their
// log-weights before normalization (w * mult of each). Returns 0, or -1.
int tc_belief_log_weights(const TcEnv *e, const TcObs *o, int w, uint64_t *rng, TcDeal *cand, double *logw) {
  if (!belief_applies(e, o)) return -1;
  memset(logw, 0, sizeof(double) * (size_t)w * e->belief_mult);
  return belief_draw_score(e, o, w, rng, cand, logw);
}

static int belief_worlds(const TcEnv *e, const TcObs *o, int w, uint64_t *rng, TcDeal *out, int *src) {
  const int M = w * e->belief_mult;
  TcDeal *cand = malloc(sizeof(TcDeal) * (size_t)M);
  double *logw = calloc((size_t)M, sizeof(double));
  if (belief_draw_score(e, o, w, rng, cand, logw) != 0) { free(cand); free(logw); return -1; }
  SP_T(sp_rs);
  double t2 = now_s();
  double top = -1e300, total = 0.0;
  for (int i = 0; i < M; i++) if (logw[i] > top) top = logw[i];
  for (int i = 0; i < M; i++) { logw[i] = logw[i] < -1e299 ? 0.0 : exp(logw[i] - top); total += logw[i]; }
  // Every candidate failed replay: uniform resampling (counted; never seen on the fixtures).
  if (total <= 0) { for (int i = 0; i < M; i++) logw[i] = 1.0; total = M; prof_c[BC_UNIFORM]++; }
  // Systematic resampling: as few duplicates as the weights force.
  double u = unit(rng) / w * total, cum = logw[0];
  for (int j = 0, i = 0; j < w; j++) {
    double target = u + j * (total / w);
    while (cum < target && i < M - 1) cum += logw[++i];
    out[j] = cand[i];
    src[j] = i;
  }
  free(cand); free(logw);
  prof_s[2] += now_s() - t2;
  SP_ADD(SPC_RESAMPLE, sp_rs);
  return 0;
}

// Test hook: the w worlds the search would use at this observation (with the
// belief when it applies, else uniform). Returns 0, or -1.
int tc_search_worlds(TcEnv *e, const TcObs *o, int w, uint64_t *rng, TcDeal *out) {
  if (belief_applies(e, o)) {
    int *src = malloc(sizeof(int) * (size_t)w), status = belief_worlds(e, o, w, rng, out, src);
    free(src);
    return status;
  }
  for (int i = 0; i < w; i++)
    if (tc_sample_world_sooli(o, rng, &out[i], e->sooli_belief, e->sooli_lambda) != 0) return -1;
  return 0;
}

// Repeated-world reuse (tc_set_dedup_worlds; Heidi fast plan, Stage 4). Off
// natively: with OpenBLAS (the hosted library) fewer rollouts change the
// matrix batches, so values are not bit-exact there and the hosted
// qualification covers the library without it. The browser turns it on
// (tb_configure), where the kernel is row-independent and it is exact.
static int dedup_worlds = 0;
void tc_set_dedup_worlds(int on) { dedup_worlds = on != 0; }
int tc_get_dedup_worlds(void) { return dedup_worlds; }

// Coach analysis (tb_analyse, 10 December 2026; off unless set): the next searches copy the
// first `cap` worlds they draw (after play-inference resampling, before repeated-world reuse)
// into buf, in drawn order. Never changes a search. NULL turns it off.
static TcDeal *capture_buf;
static int capture_cap;
void tc_set_world_capture(TcDeal *buf, int cap) { capture_buf = cap > 0 ? buf : NULL; capture_cap = buf ? cap : 0; }

// Coach analysis: every search setting of src (encoder, equity, options, sooli, play inference,
// people, exact speed, rollout roles, value leaf) on dst, which keeps its own game slots. The
// slots' contents never carry from one search to the next (search_core overwrites them), so dst
// searches exactly as src would with as many slots. -1 if src keeps incremental buffers.
int tc_env_copy_settings(TcEnv *dst, const TcEnv *src) {
  if (!dst || !src || src->inc_on || dst->inc_on) return -1;
  const int n = dst->n;
  TcGame *g = dst->g;
  *dst = *src;
  dst->n = n; dst->g = g;
  dst->inc_acc = NULL; dst->inc_list = NULL; dst->inc_len = NULL; dst->inc_on = 0; dst->inc_width = 0;
  return 0;
}
#ifdef TC_DEDUP_COUNT
// Measurement only (dedup check 2026-12-10, research build libtuppi_count.dylib): per trick (0-12) of trick-play
// searches with play inference, the searches, the drawn worlds and the distinct resampled candidates among them
// (src is non-decreasing: systematic resampling). Counted with reuse on or off; never changes a value.
static unsigned long long dd_count[3][13];
void tc_dedup_counts(unsigned long long *out) { memcpy(out, dd_count, sizeof(dd_count)); }
void tc_dedup_counts_reset(void) { memset(dd_count, 0, sizeof(dd_count)); }
#endif
// ------------------------------------------------- exact search short-cuts
// Speed work 2026-12-11 (audit_deliverables/tuppi_speed_20261211/core; code audit C4 and G4). Both keep every
// value, every per-world value and the rng cursor bit for bit, on every backend: neither changes a network batch.
//
// Flat root (C4). In trick play the deal always runs to 52 cards, and team 0 ends with between the tricks it has
// now and those plus the tricks not yet completed. When the deal's equity change (reward_maps: the same float
// expression record_if_done evaluates) is the same for every such count, every play-out of every candidate in
// every world ends with that one value, so the search needs no play-outs and no play-inference scores. Its draws
// still advance rng exactly as the full search's do: the w (or w * mult) candidate worlds in order, then the
// resampling's one uniform; a draw that fails returns -1 as before. Not with value leaves (they stop play-outs
// early) or when the coach captures worlds (tc_set_world_capture), and only for legal candidates (an illegal
// one gives -3 on the full path).
static int obs_team0_tricks(const TcObs *o) {
  int t0 = 0;
  for (int t = 0; t + 4 <= o->n_played; t += 4) {
    int led = o->play_card[t] / 13, best = t;
    for (int i = t + 1; i < t + 4; i++)
      if (o->play_card[i] / 13 == led && o->play_card[i] % 13 > o->play_card[best] % 13) best = i;
    t0 += (o->play_seat[best] & 1) == 0;
  }
  return t0;
}

static int root_flat(const TcEnv *e, const TcObs *o, const int32_t *actions, int k, float *value) {
  if (o->phase != TC_PH_PLAY || o->soolaaja >= 0 || o->trick_size == 3 || (e->vnet && e->leaf_play >= 0)) return 0;
  if (o->contract != TC_NOLO && o->contract != TC_RAMI) return 0;
  int legal[TC_NUM_ACTIONS_V2], nl = tc_legal_obs(o, legal);
  for (int a = 0; a < k; a++) {
    int ok = 0;
    for (int j = 0; j < nl; j++) ok |= legal[j] == actions[a];
    if (!ok) return 0;
  }
  float maps[2][2][14];
  reward_maps(e, o, maps);
  const float *p = maps[o->contract][o->contract == TC_RAMI ? (o->declarer & 1) : 0];
  const int base = obs_team0_tricks(o), remaining = 13 - o->n_played / 4;
  if (base + remaining > 13) return 0;
  for (int i = 1; i <= remaining; i++) if (p[base + i] != p[base]) return 0;
  *value = p[base];
  return 1;
}

static int flat_search(const TcEnv *e, const TcObs *o, int k, int w, uint64_t *rng, float flat, double *values,
                       double *per_world) {
  TcDeal world;
  const int belief = belief_applies(e, o), draws = belief ? w * e->belief_mult : w;
  for (int i = 0; i < draws; i++)
    if (tc_sample_world_sooli(o, rng, &world, e->sooli_belief, e->sooli_lambda) != 0) return -1;
  if (belief) (void)unit(rng);  // belief_worlds' systematic resampling draw
  // As the full path: total = 0.0 + (double)delta per row, s = the w totals in drawn order, values = sign * s / w.
  const double sign = (o->seat & 1) == 0 ? 1.0 : -1.0, total = 0.0 + (double)flat;
  double s = 0.0;
  for (int wi = 0; wi < w; wi++) s += total;
  for (int a = 0; a < k; a++) values[a] = sign * (s / w);
  if (per_world) for (int i = 0; i < w * k; i++) per_world[i] = sign * total;
  return 0;
}

static int flat_retire = 1;
void tc_set_flat_retire(int on) { flat_retire = on != 0; }

// Play-out reuse (G4). With repeated-world reuse on, a search plays each distinct resampled world once per
// candidate. tc_rollout_cache(1) makes the next searches record, per resampled candidate index below RV_MAX, the
// world's hands and its team-0 totals for every candidate action; 2 makes a search with the same candidate actions
// take the totals of every distinct world whose candidate index and hands match a recorded one, and play out only
// the others; 3 holds; 0 clears. Mode 7's W256 recheck searches choose_sym's shortlist from choose_sym's cursor, so a
// world both resample from one of the first 256 candidates is the same deal with the same candidates. Exact where
// a play-out does not depend on the network batches around it (as the flat retirement); a no-op with OpenBLAS.
enum { RV_MAX = 256, RV_K = 16 };
static int rv_mode, rv_k;
static int32_t rv_actions[RV_K];
static uint8_t rv_have[RV_MAX];
static uint64_t rv_hands[RV_MAX][4];
static double rv_total[RV_MAX][RV_K];
void tc_rollout_cache(int mode) {
#if defined(TC_HOSTED_BLAS)
  (void)mode;
#else
  if (mode == 0 || mode == 1) { memset(rv_have, 0, sizeof rv_have); rv_k = 0; }
  rv_mode = mode >= 0 && mode <= 3 ? mode : 0;
#endif
}

// World reuse between the searches of one decision (G4). tc_keep_worlds(buf, src, cap): the next searches with
// play inference copy their resampled worlds and sources (before repeated-world reuse) into buf/src when w <= cap,
// and tc_kept_worlds() returns how many the last one kept (-1: none). tc_give_worlds(worlds, src, w): the next
// searches with play inference and exactly w worlds use these worlds instead of drawing and scoring them (rng is
// not read). Mode 7's H5 search draws from the cursor choose_sym's search started at, with the same environment,
// observation and world count, so it would draw exactly the worlds choose_sym kept (the worlds never depend on the
// candidates). NULL turns either off.
static TcDeal *keep_worlds;
static int *keep_src, keep_cap, keep_count = -1;
static const TcDeal *given_worlds;
static const int *given_src;
static int given_count;
void tc_keep_worlds(TcDeal *buf, int *src, int cap) {
  keep_worlds = buf && src && cap > 0 ? buf : NULL; keep_src = src; keep_cap = cap; keep_count = -1;
}
int tc_kept_worlds(void) { return keep_count; }
void tc_give_worlds(const TcDeal *worlds, const int *src, int w) {
  given_worlds = worlds && src && w > 0 ? worlds : NULL; given_src = src; given_count = w;
}

#ifdef TC_SPEED_PROF
#define search_core search_core_body
#endif
static int search_core(TcEnv *e, const TcMlp *m, const TcObs *o, const int32_t *actions, int k, int w,
                       int dd_left, uint64_t *rng, double *values, double *per_world) {
  if (w * k > e->n) return -2;
  float flat;
  if (!capture_buf && root_flat(e, o, actions, k, &flat)) return flat_search(e, o, k, w, rng, flat, values, per_world);
  TcDeal world, *picked = NULL;
  // With play inference, resampling repeats worlds. In trick play the rollouts
  // are deterministic in their world, so each distinct world is played once and
  // its value is added once per drawn copy, in the drawn order: the same sums,
  // bit for bit, as playing every copy (the earlier copies * value rounded
  // differently). The memory growth once blamed on it (about 90 MB a minute per
  // process in 12-process evaluations, 2026-10-17) came from worker threads'
  // solver tables, never freed when the system retired an idle thread; they
  // are now (tc_thread_owns), and the growth appears with or without reuse.
  int *src = NULL, *slot = NULL, *usrc = NULL, u = w;
  const int belief = belief_applies(e, o);
  if (belief) {
    picked = malloc(sizeof(TcDeal) * (size_t)w);
    src = malloc(sizeof(int) * (size_t)w);
    if (given_worlds && given_count == w) {
      memcpy(picked, given_worlds, sizeof(TcDeal) * (size_t)w);
      memcpy(src, given_src, sizeof(int) * (size_t)w);
    } else if (belief_worlds(e, o, w, rng, picked, src) != 0) { free(picked); free(src); return -1; }
    if (keep_worlds && w <= keep_cap) {
      memcpy(keep_worlds, picked, sizeof(TcDeal) * (size_t)w);
      memcpy(keep_src, src, sizeof(int) * (size_t)w);
      keep_count = w;
    }
#ifdef TC_SPEED_PROF
    {  // G4 measurement: distinct resampled candidates of a W256 search also picked by the last choose_sym search
      static uint8_t prev_src[4096];
      const int sym = tc_sp_tag == SPT_SYM1 || tc_sp_tag == SPT_SYM2 || tc_sp_tag == SPT_SYM3;
      if (sym) { memset(prev_src, 0, sizeof prev_src); for (int j = 0; j < w; j++) if (src[j] < 4096) prev_src[src[j]] = 1; }
      else if (tc_sp_tag == SPT_W256)
        for (int j = 0; j < w; j++) if ((j == 0 || src[j] != src[j - 1]) && src[j] < 4096 && prev_src[src[j]]) SP_CNT(SPK_SRCHITS, 1);
    }
#endif
    if (capture_buf) memcpy(capture_buf, picked, sizeof(TcDeal) * (size_t)(w < capture_cap ? w : capture_cap));
#ifdef TC_DEDUP_COUNT
    if (o->phase == TC_PH_PLAY) {
      int t = o->n_played / 4, d = 0;
      if (t > 12) t = 12;
      for (int j = 0; j < w; j++) d += j == 0 || src[j] != src[j - 1];
      dd_count[0][t]++; dd_count[1][t] += (unsigned long long)w; dd_count[2][t] += (unsigned long long)d;
    }
#endif
    if (dedup_worlds && o->phase == TC_PH_PLAY) {
      slot = malloc(sizeof(int) * (size_t)w);
      usrc = malloc(sizeof(int) * (size_t)w);
      u = 0;
      for (int j = 0; j < w; j++) {
        if (j == 0 || src[j] != src[j - 1]) { usrc[u] = src[j]; picked[u++] = picked[j]; }
        slot[j] = u - 1;
      }
    }
  }
  // Play-out reuse (tc_rollout_cache): distinct worlds whose totals are taken from the record get no game slots;
  // gslot[wi] = the world's slot among the played ones, or -1.
  int *gslot = NULL, gu = u;
  const int rv_use = rv_mode == 2 && usrc && rv_k == k && k <= RV_K && !memcmp(rv_actions, actions, sizeof(int32_t) * (size_t)k);
  if (rv_use) {
    gslot = malloc(sizeof(int) * (size_t)u);
    gu = 0;
    for (int wi = 0; wi < u; wi++) {
      const int c = usrc[wi];
      int hit = c >= 0 && c < RV_MAX && rv_have[c];
      for (int s4 = 0; s4 < 4 && hit; s4++) hit = rv_hands[c][s4] == picked[wi].hand[s4];
      if (hit) { gslot[wi] = -1; continue; }
      gslot[wi] = gu;
      if (gu != wi) picked[gu] = picked[wi];
      gu++;
    }
  }
  const int n = gu * k;
  SP_CNT(SPK_DRAWN, w); SP_CNT(SPK_DISTINCT, u); SP_CNT(SPK_SLOTS, n); SP_CNT(SPK_CAND, k);
  SP_T(sp_setup);
#ifdef TC_SPEED_PROF
  double sp_draw = 0;
#endif
  for (int wi = 0; wi < gu; wi++) {
    if (picked) world = picked[wi];
#ifdef TC_SPEED_PROF
    else if ((sp_draw -= tc_sp_now(), tc_sample_world_sooli(o, rng, &world, e->sooli_belief, e->sooli_lambda) != 0)) return -1;
    else if ((sp_draw += tc_sp_now(), 0)) {}
#else
    else if (tc_sample_world_sooli(o, rng, &world, e->sooli_belief, e->sooli_lambda) != 0) return -1;
#endif
    else if (capture_buf && wi < capture_cap) capture_buf[wi] = world;
    for (int ai = 0; ai < k; ai++) { e->g[wi * k + ai].d = world; e->g[wi * k + ai].live = 1; }
  }
  uint64_t (*rv_world_hands)[4] = NULL;
  if (rv_mode == 1 && usrc && k <= RV_K) {
    rv_world_hands = malloc(sizeof(uint64_t[4]) * (size_t)u);
    for (int wi = 0; wi < u; wi++) for (int s4 = 0; s4 < 4; s4++) rv_world_hands[wi][s4] = picked[wi].hand[s4];
  }
  free(picked); free(src);
  double *total = calloc((size_t)n, sizeof(double));
  int *idx = malloc(sizeof(int) * (size_t)n);
  for (int i = 0; i < n; i++) {
    if (tc_apply(&e->g[i].d, actions[i % k]) != 0) {
      free(total); free(idx); free(slot); free(usrc); free(gslot); free(rv_world_hands); return -3;
    }
    record_if_done(e, i, total);
  }
  e->team_side = e->team_net ? (o->seat & 1) : -1;
  Leaf leaf = {e->vnet, 0, e->value_bot_bit ? (o->seat & 1) : -1};
  int use_leaf = 0;
  if (e->vnet && o->phase == TC_PH_SHOW && e->leaf_bid >= 0) { use_leaf = 1; leaf.min_completed = e->leaf_bid; }
  if (e->vnet && o->phase == TC_PH_PLAY && e->leaf_play >= 0) {
    use_leaf = 1;
    leaf.min_completed = o->n_played / 4 + 1 + e->leaf_play;
  }
  float maps[2][2][14];
  const float (*bucket_maps)[2][14] = NULL;
  if (e->exact_speed && !use_leaf && dd_left > 0) { reward_maps(e, o, maps); bucket_maps = maps; }
#ifdef TC_SPEED_PROF
  tc_sp_s[tc_sp_tag][SPC_DRAW] += sp_draw;
  SP_ADD(SPC_SETUP, sp_setup);
  tc_sp_s[tc_sp_tag][SPC_SETUP] -= sp_draw;
  float sp_maps[2][2][14];
  sp_flat_maps = NULL;
  if (o->phase == TC_PH_PLAY && !use_leaf && !bucket_maps) {
    reward_maps(e, o, sp_maps); sp_flat_maps = sp_maps;
    for (int i = 0; i < n; i++) if (sp_flat(&e->g[i].d)) SP_CNT(SPK_FLATROOT, 1);
  }
#endif
  double t_roll = now_s();
  // Flat retirement (play_out): trick play without value leaves; off with OpenBLAS (hosted) and tc_set_flat_retire(0).
  const float (*flat_maps)[2][14] = NULL;
#if !defined(TC_HOSTED_BLAS)
  float flat_buf[2][2][14];
  // Also when the root is a bid or a sooli offer (hot-path investigation 2026-12-11, X1): reward_maps depends only on
  // the root's score and dealer, and play_out retires only games in trick play (contract, declarer and trick count
  // set), whatever the root's phase; a game in sooli is never retired (its phase is not TC_PH_PLAY).
  if (flat_retire && (o->phase == TC_PH_PLAY || o->phase == TC_PH_SHOW || o->phase == TC_PH_SOOLI_OFFER) &&
      o->soolaaja < 0 && !use_leaf) {
    if (bucket_maps) flat_maps = bucket_maps;
    else { reward_maps(e, o, flat_buf); flat_maps = flat_buf; }
  }
#endif
  play_out(e, m, n, dd_left, rng, total, idx, use_leaf ? &leaf : NULL, NULL, bucket_maps, flat_maps);
  if (rv_use) {  // every distinct world's totals: recorded or just played
    double *full = malloc(sizeof(double) * (size_t)u * k);
    for (int wi = 0; wi < u; wi++)
      memcpy(full + (size_t)wi * k, gslot[wi] < 0 ? rv_total[usrc[wi]] : total + (size_t)gslot[wi] * k,
             sizeof(double) * (size_t)k);
    free(total);
    total = full;
  }
#ifdef TC_SPEED_PROF
  sp_flat_maps = NULL;
#endif
  prof_s[belief ? 3 : 4] += now_s() - t_roll; prof_n[belief ? 0 : 1]++;
  const double sign = (o->seat & 1) == 0 ? 1.0 : -1.0;
  for (int a = 0; a < k; a++) {
    double s = 0.0;
    if (slot) for (int wi = 0; wi < w; wi++) s += total[slot[wi] * k + a];
    else for (int wi = 0; wi < w; wi++) s += total[wi * k + a];
    values[a] = sign * (s / w);
  }
  if (per_world)
    for (int i = 0; i < w * k; i++) per_world[i] = sign * total[(slot ? slot[i / k] : i / k) * k + i % k];
  if (rv_mode == 1 && usrc && k <= RV_K) {
    for (int wi = 0; wi < u; wi++) {
      const int c = usrc[wi];
      if (c < 0 || c >= RV_MAX) continue;
      rv_have[c] = 1;
      for (int s4 = 0; s4 < 4; s4++) rv_hands[c][s4] = rv_world_hands[wi][s4];
      memcpy(rv_total[c], total + (size_t)wi * k, sizeof(double) * (size_t)k);
    }
    rv_k = k;
    memcpy(rv_actions, actions, sizeof(int32_t) * (size_t)k);
  }
  free(total);
  free(idx); free(slot); free(usrc); free(gslot); free(rv_world_hands);
  return 0;
}
#ifdef TC_SPEED_PROF
#undef search_core
static int search_core(TcEnv *e, const TcMlp *m, const TcObs *o, const int32_t *actions, int k, int w,
                       int dd_left, uint64_t *rng, double *values, double *per_world) {
  SP_T(t);
  int r = search_core_body(e, m, o, actions, k, w, dd_left, rng, values, per_world);
  SP_ADD(SPC_SEARCH, t); SP_CNT(SPK_SEARCHES, 1);
  return r;
}
#endif

// Value training data (VN1): n games from random deals under `ruleset` (score
// 0-0 half the time, else a random reachable score; random dealer), played to
// the end exactly as the search's rollouts are. Every trick-boundary position
// with more than dd_left tricks left is written as a full-information row
// (tc_encode_pi, bot bit clear); target[row] is the deal's match-equity change
// for the side to move at that row. Returns the number of rows (<= max_rows).
int tc_value_rollouts(TcEnv *e, const TcMlp *m, int n, int ruleset, int dd_left, uint64_t *rng, int max_rows,
                      uint8_t *feat, float *target) {
  if (n > e->n) return -2;
  for (int i = 0; i < n; i++) {
    uint64_t hands[4] = {0, 0, 0, 0};
    int deck[52];
    for (int c = 0; c < 52; c++) deck[c] = c;
    for (int c = 51; c > 0; c--) { int j = (int)(splitmix(rng) % (u64)(c + 1)); int t = deck[c]; deck[c] = deck[j]; deck[j] = t; }
    for (int c = 0; c < 52; c++) hands[c / 13] |= 1ULL << deck[c];
    int dealer = (int)(splitmix(rng) & 3), s0 = 0, s1 = 0;
    if (splitmix(rng) & 1) {
      int level = 1 + (int)(splitmix(rng) % 12);
      if (splitmix(rng) & 1) s0 = 4 * level; else s1 = 4 * level;
    }
    tc_deal_init_v(&e->g[i].d, hands, dealer, s0, s1, ruleset);
    e->g[i].live = 1;
  }
  double *total = calloc((size_t)n, sizeof(double));
  int *idx = malloc(sizeof(int) * (size_t)n);
  int32_t *game = malloc(sizeof(int32_t) * (size_t)max_rows);
  int8_t *team = malloc((size_t)max_rows), *last = malloc((size_t)n);
  memset(last, -1, (size_t)n);
  Capture cap = {max_rows, 0, feat, game, team, last};
  play_out(e, m, n, dd_left, rng, total, idx, NULL, &cap, NULL, NULL);
  for (int r = 0; r < cap.rows; r++) {
    double t0 = total[game[r]];
    target[r] = (float)(team[r] == 0 ? t0 : -t0);
  }
  int rows = cap.rows;
  free(total); free(idx); free(game); free(team); free(last);
  return rows;
}

// ------------------------------------------------------ self-play learning
// docs/SELFPLAY_PLAN.md. Random v3-style deals (random dealer; score 0-0 half
// the time, else a random reachable score), every game with its own rng stream.
static void random_deals(TcEnv *e, int n, int ruleset, uint64_t *rng) {
  for (int i = 0; i < n; i++) {
    uint64_t hands[4] = {0, 0, 0, 0};
    int deck[52];
    for (int c = 0; c < 52; c++) deck[c] = c;
    for (int c = 51; c > 0; c--) { int j = (int)(splitmix(rng) % (u64)(c + 1)); int t = deck[c]; deck[c] = deck[j]; deck[j] = t; }
    for (int c = 0; c < 52; c++) hands[c / 13] |= 1ULL << deck[c];
    int dealer = (int)(splitmix(rng) & 3), s0 = 0, s1 = 0;
    if (splitmix(rng) & 1) {
      int level = 1 + (int)(splitmix(rng) % 12);
      if (splitmix(rng) & 1) s0 = 4 * level; else s1 = 4 * level;
    }
    tc_deal_init_v(&e->g[i].d, hands, dealer, s0, s1, ruleset);
    e->g[i].live = 1;
    e->g[i].rng = splitmix(rng) | 1;
  }
}

// Self-play with the policy network on all seats and no solver tail. At each
// unforced decision the full state is recorded with probability p_record
// (before the action); a decision is played uniformly at random with
// probability p_random, else greedily. Sooli phases by the heuristics (and the
// fast offer model if one is set). Returns the number of states recorded.
// Position classes for importance-weighted recording: 0 showing, 1 + trick
// for NOLO trick play, 14 + trick for RAMI trick play (27 classes).
static inline int record_class(const TcDeal *d) {
  if (d->phase == TC_PH_SHOW) return 0;
  int t = d->n_played / 4;
  return (d->contract == TC_RAMI ? 14 : 1) + (t > 12 ? 12 : t);
}
int tc_record_class(const TcDeal *d) { return record_class(d); }

// class_mult (27 entries, or NULL for 1): the recording probability of an
// unforced decision is p_record * class_mult[class] (capped at 1).
int tc_selfplay_states_w(TcEnv *e, const TcMlp *m, int n, int ruleset, uint64_t *rng, double p_record,
                         double p_random, const double *class_mult, int max_states, TcDeal *out);
int tc_selfplay_states(TcEnv *e, const TcMlp *m, int n, int ruleset, uint64_t *rng, double p_record,
                       double p_random, int max_states, TcDeal *out) {
  return tc_selfplay_states_w(e, m, n, ruleset, rng, p_record, p_random, NULL, max_states, out);
}

int tc_selfplay_states_w(TcEnv *e, const TcMlp *m, int n, int ruleset, uint64_t *rng, double p_record,
                         double p_random, const double *class_mult, int max_states, TcDeal *out) {
  if (n > e->n) return -2;
  random_deals(e, n, ruleset, rng);
  inc_reset(e, n);
  double *total = calloc((size_t)n, sizeof(double));
  int *idx = malloc(sizeof(int) * (size_t)n);
  const int enc = tc_mlp_encoder(m), dim = tc_feature_dim_v(enc);
  TC_BLOCK int recorded = 0;
  int *counter = &recorded;
  for (;;) {
    int ns = 0;
    for (int i = 0; i < n; i++)
      if (e->g[i].d.phase >= TC_PH_SOOLI_OFFER) idx[ns++] = i;
    if (ns) TC_PARALLEL_BEGIN((size_t)ns, j) resolve_sooli(e, idx[j], &e->g[idx[j]].rng, total); TC_PARALLEL_END
    int live = 0;
    for (int i = 0; i < n; i++) if (e->g[i].d.phase != TC_PH_DONE) idx[live++] = i;
    if (!live) break;
    const int chunk = rollout_chunk;
    TC_PARALLEL_BEGIN((size_t)(live + chunk - 1) / chunk, c)
      int lo = (int)c * chunk, hi = lo + chunk < live ? lo + chunk : live, rows = hi - lo;
      uint8_t *feat = malloc((size_t)rows * dim);
      float *q = malloc(sizeof(float) * (size_t)rows * TC_NUM_ACTIONS);
      int legal[TC_NUM_ACTIONS_V2];
      TcObs ob;
      for (int r = 0; r < rows; r++) {
        TcDeal *d = &e->g[idx[lo + r]].d;
        tc_observe(d, d->cur, &ob);
        tc_encode_v(&ob, feat + (size_t)r * dim, enc);
      }
      forward_games(e, m, idx + lo, rows, feat, dim, q);
      for (int r = 0; r < rows; r++) {
        TcGame *g = &e->g[idx[lo + r]];
        TcDeal *d = &g->d;
        int nl = tc_legal(d, legal), best = legal[0];
        if (nl > 1) {
          const double pr = class_mult ? p_record * class_mult[record_class(d)] : p_record;
          if (unit(&g->rng) < pr) {
            int slot = __atomic_fetch_add(counter, 1, __ATOMIC_RELAXED);
            if (slot < max_states) out[slot] = *d;
          }
          if (unit(&g->rng) < p_random) {
            best = legal[splitmix(&g->rng) % (u64)nl];
          } else {
            const float *qr = q + (size_t)r * TC_NUM_ACTIONS;
            for (int t = 1; t < nl; t++) if (qr[legal[t]] > qr[best]) best = legal[t];
          }
        }
        tc_apply(d, best);
      }
      free(feat);
      free(q);
    TC_PARALLEL_END
  }
  free(total);
  free(idx);
  return recorded < max_states ? recorded : max_states;
}

// Branch labels: for each state, every legal action (network ids, at most
// max_k) is applied to a copy and played out to the end with the policy on all
// seats (solver tail of dd_left tricks if > 0). q[s * max_k + j] is the acting
// team's match-equity change after actions[s * max_k + j]; k[s] actions are
// valid. e must hold at least the total number of actions. Returns 0, or -2
// if e is too small.
// Label sharing (tc_set_branch_share): in trick play, a legal card whose next
// lower live card of its suit (any hand, or the current trick) is also legal
// for the mover takes the same tricks under every continuation; only the
// lowest card of each such run is played out and the others copy its value
// (measured: identical labels for 95.7% of such pairs under the clone, which
// reads the exact card; they are 24% of card-play rollouts).
static int branch_share = 0;
void tc_set_branch_share(int on) { branch_share = on != 0; }

static int share_rep(const TcDeal *d, int card) {
  if (!branch_share || d->phase != TC_PH_PLAY || card >= 52) return card;
  u64 live = d->hand[0] | d->hand[1] | d->hand[2] | d->hand[3];
  int pos = d->n_played & 3;
  for (int i = d->n_played - pos; i < d->n_played; i++) live |= 1ULL << d->play_card[i];
  const u64 own = d->hand[d->cur], sm = 0x1FFFULL << (13 * (card / 13));
  int c = card;
  for (;;) {  // walk down while the next lower live card is also the mover's
    u64 below = live & sm & ((1ULL << c) - 1);
    if (!below) return c;
    int nb = 63 - __builtin_clzll(below);
    if (!(own >> nb & 1ULL)) return c;
    c = nb;
  }
}

int tc_branch_values(TcEnv *e, const TcMlp *m, const TcDeal *states, int n_states, int max_k, int dd_left,
                     uint64_t *rng, int32_t *actions, int32_t *k, float *q) {
  int total_games = 0, legal[TC_NUM_ACTIONS_V2];
  for (int s = 0; s < n_states; s++) {
    int nl = tc_legal(&states[s], legal), kk = 0;
    for (int j = 0; j < nl && kk < max_k; j++) if (legal[j] < TC_NUM_ACTIONS) actions[s * max_k + kk++] = legal[j];
    k[s] = kk;
    for (int j = 0; j < kk; j++) total_games += share_rep(&states[s], actions[s * max_k + j]) == actions[s * max_k + j];
  }
  if (total_games > e->n) return -2;
  double *total = calloc((size_t)total_games, sizeof(double));
  int *idx = malloc(sizeof(int) * (size_t)total_games);
  int *slot = malloc(sizeof(int) * (size_t)n_states * max_k);  // game index of each (state, action)'s rollout
  int g = 0;
  for (int s = 0; s < n_states; s++)
    for (int j = 0; j < k[s]; j++) {
      int a = actions[s * max_k + j];
      if (share_rep(&states[s], a) != a) continue;
      slot[s * max_k + j] = g;
      e->g[g].d = states[s];
      e->g[g].live = 1;
      tc_apply(&e->g[g].d, a);
      record_if_done(e, g, total);
      g++;
    }
  for (int s = 0; s < n_states; s++)  // copies point at their representative's rollout
    for (int j = 0; j < k[s]; j++) {
      int a = actions[s * max_k + j], rep = share_rep(&states[s], a);
      if (rep == a) continue;
      for (int r = 0; r < k[s]; r++) if (actions[s * max_k + r] == rep) { slot[s * max_k + j] = slot[s * max_k + r]; break; }
    }
  play_out(e, m, total_games, dd_left, rng, total, idx, NULL, NULL, NULL, NULL);
  for (int s = 0; s < n_states; s++) {
    const double sign = (states[s].cur & 1) == 0 ? 1.0 : -1.0;
    for (int j = 0; j < k[s]; j++) q[s * max_k + j] = (float)(sign * total[slot[s * max_k + j]]);
  }
  free(total);
  free(idx);
  free(slot);
  return 0;
}

// Observation features (encoder) and legal-action masks of the acting seat for
// a batch of states, in parallel.
void tc_encode_states(const TcDeal *states, int n, int encoder, uint8_t *feat, uint8_t *mask) {
  const int dim = tc_feature_dim_v(encoder);
  TC_PARALLEL_BEGIN((size_t)(n + 255) / 256, c)
    int lo = (int)c * 256, hi = lo + 256 < n ? lo + 256 : n, legal[TC_NUM_ACTIONS_V2];
    TcObs ob;
    for (int s = lo; s < hi; s++) {
      tc_observe(&states[s], states[s].cur, &ob);
      tc_encode_v(&ob, feat + (size_t)s * dim, encoder);
      uint8_t *mk = mask + (size_t)s * TC_NUM_ACTIONS;
      memset(mk, 0, TC_NUM_ACTIONS);
      int nl = tc_legal(&states[s], legal);
      for (int j = 0; j < nl; j++) if (legal[j] < TC_NUM_ACTIONS) mk[legal[j]] = 1;
    }
  TC_PARALLEL_END
}

// Duplicate evaluation of two policy networks under `ruleset`, all in native
// code (the design of tuppi_ai/evaluate.py: every base deal is played 4
// rotations x 2 team assignments, dealer 0, from the given score). Seats of
// team A play mA, the others mB; sooli phases by the heuristics; the solver
// tail for the last dd_left tricks if > 0. value[b] is team A's mean
// match-equity change over base deal b's 8 games. e must hold 8 * n_base games.
static double dup_temperature = 0.0;  // > 0: both sides sample from softmax(logits / T) (tc_set_eval_temperature)
void tc_set_eval_temperature(double t) { dup_temperature = t; }

int tc_duplicate_eval(TcEnv *e, const TcMlp *mA, const TcMlp *mB, int n_base, int ruleset, int score0,
                      int score1, int dd_left, uint64_t *rng, double *value) {
  const int n = 8 * n_base;
  if (n > e->n) return -2;
  if (tc_mlp_encoder(mA) != tc_mlp_encoder(mB)) return -3;
  int *a_team = malloc(sizeof(int) * (size_t)n);
  for (int b = 0; b < n_base; b++) {
    int deck[52];
    for (int c = 0; c < 52; c++) deck[c] = c;
    for (int c = 51; c > 0; c--) { int j = (int)(splitmix(rng) % (u64)(c + 1)); int t = deck[c]; deck[c] = deck[j]; deck[j] = t; }
    uint64_t base[4] = {0, 0, 0, 0};
    for (int c = 0; c < 52; c++) base[c / 13] |= 1ULL << deck[c];
    for (int r = 0; r < 4; r++)
      for (int t = 0; t < 2; t++) {
        int g = 8 * b + 2 * r + t;
        uint64_t hands[4];
        for (int s = 0; s < 4; s++) hands[s] = base[(s + r) & 3];
        tc_deal_init_v(&e->g[g].d, hands, 0, score0, score1, ruleset);
        e->g[g].live = 1;
        e->g[g].rng = splitmix(rng) | 1;
        a_team[g] = t;
      }
  }
  double *total = calloc((size_t)n, sizeof(double));
  int *idx = malloc(sizeof(int) * (size_t)n);
  const int dim = tc_feature_dim_v(tc_mlp_encoder(mA));
  for (;;) {
    int ns = 0;
    for (int i = 0; i < n; i++)
      if (e->g[i].d.phase >= TC_PH_SOOLI_OFFER) idx[ns++] = i;
    if (ns) TC_PARALLEL_BEGIN((size_t)ns, j) resolve_sooli(e, idx[j], &e->g[idx[j]].rng, total); TC_PARALLEL_END
    if (dd_left > 0) {
      int todo = 0;
      for (int i = 0; i < n; i++) {
        TcDeal *d = &e->g[i].d;
        if (d->phase == TC_PH_PLAY && 13 - (d->n_played >> 2) <= dd_left) idx[todo++] = i;
      }
      if (todo)
        TC_PARALLEL_BEGIN((size_t)(todo + 31) / 32, c)
          int lo = (int)c * 32, hi = lo + 32 < todo ? lo + 32 : todo;
          for (int j = lo; j < hi; j++) {
            TcDeal *d = &e->g[idx[j]].d;
            tc_finish_with_tricks(d, tc_dd_team0_tricks(d));
            record_if_done(e, idx[j], total);
          }
        TC_PARALLEL_END
    }
    int live = 0;
    for (int i = 0; i < n; i++) if (e->g[i].d.phase != TC_PH_DONE) idx[live++] = i;
    if (!live) break;
    const int chunk = rollout_chunk;
    TC_PARALLEL_BEGIN((size_t)(live + chunk - 1) / chunk, c)
      int lo = (int)c * chunk, hi = lo + chunk < live ? lo + chunk : live, rows = hi - lo;
      uint8_t *feat = malloc((size_t)rows * dim);
      float *qa = malloc(sizeof(float) * (size_t)rows * TC_NUM_ACTIONS);
      float *qb = malloc(sizeof(float) * (size_t)rows * TC_NUM_ACTIONS);
      int legal[TC_NUM_ACTIONS_V2];
      TcObs ob;
      for (int r = 0; r < rows; r++) {
        TcDeal *d = &e->g[idx[lo + r]].d;
        tc_observe(d, d->cur, &ob);
        tc_encode_v(&ob, feat + (size_t)r * dim, tc_mlp_encoder(mA));
      }
      tc_mlp_forward(mA, feat, rows, qa);
      tc_mlp_forward(mB, feat, rows, qb);
      for (int r = 0; r < rows; r++) {
        int i = idx[lo + r];
        TcDeal *d = &e->g[i].d;
        const float *qr = ((d->cur & 1) == a_team[i] ? qa : qb) + (size_t)r * TC_NUM_ACTIONS;
        int nl = tc_legal(d, legal), best = legal[0];
        if (dup_temperature > 0.0 && nl > 1) {
          double mx = -1e300, z = 0.0, p[TC_NUM_ACTIONS];
          for (int t = 0; t < nl; t++) if (qr[legal[t]] > mx) mx = qr[legal[t]];
          for (int t = 0; t < nl; t++) { p[t] = exp((qr[legal[t]] - mx) / dup_temperature); z += p[t]; }
          double u = unit(&e->g[i].rng) * z, acc = 0.0;
          best = legal[nl - 1];
          for (int t = 0; t < nl; t++) { acc += p[t]; if (u < acc) { best = legal[t]; break; } }
        } else {
          for (int t = 1; t < nl; t++) if (qr[legal[t]] > qr[best]) best = legal[t];
        }
        tc_apply(d, best);
        record_if_done(e, i, total);
      }
      free(feat); free(qa); free(qb);
    TC_PARALLEL_END
  }
  for (int b = 0; b < n_base; b++) {
    double s = 0.0;
    for (int j = 0; j < 8; j++) { int g = 8 * b + j; s += a_team[g] == 0 ? total[g] : -total[g]; }
    value[b] = s / 8.0;
  }
  free(total); free(idx); free(a_team);
  return 0;
}

// Search-value labels (SP3): for each state, every legal action (network ids,
// at most max_k) is played out with the policy on all seats in W worlds: the
// true state (if include_true) and worlds sampled from the acting seat's
// observation (tc_sample_world, with the showing-fallback restrictions),
// finishing the last dd_left tricks exactly. q[s * max_k + j] is the acting
// team's mean match-equity change over the worlds; q_true the value in the
// true world alone (0 if include_true is off). e must hold the sum over states
// of W * k[s] games (with label sharing, fewer). Returns 0, -1 if some state
// admits no world, -2 if e is too small.
int tc_world_values(TcEnv *e, const TcMlp *m, const TcDeal *states, int n_states, int max_k, int W, int include_true,
                    int dd_left, uint64_t *rng, int32_t *actions, int32_t *k, float *q, float *q_true) {
  int legal[TC_NUM_ACTIONS_V2];
  for (int s = 0; s < n_states; s++) {
    int nl = tc_legal(&states[s], legal), kk = 0;
    for (int j = 0; j < nl && kk < max_k; j++) if (legal[j] < TC_NUM_ACTIONS) actions[s * max_k + kk++] = legal[j];
    k[s] = kk;
  }
  // Worlds first (sampling draws from rng, sequentially, so labels are reproducible).
  TcDeal *worlds = malloc(sizeof(TcDeal) * (size_t)n_states * W);
  for (int s = 0; s < n_states; s++) {
    TcObs ob;
    tc_observe(&states[s], states[s].cur, &ob);
    for (int w = 0; w < W; w++) {
      TcDeal *dst = &worlds[(size_t)s * W + w];
      if (include_true && w == 0) { *dst = states[s]; continue; }
      if (tc_sample_world(&ob, rng, dst) != 0) { free(worlds); return -1; }
    }
  }
  int total_games = 0;
  for (int s = 0; s < n_states; s++)
    for (int w = 0; w < W; w++)
      for (int j = 0; j < k[s]; j++) {
        const TcDeal *d = &worlds[(size_t)s * W + w];
        total_games += share_rep(d, actions[s * max_k + j]) == actions[s * max_k + j];
      }
  if (total_games > e->n) { free(worlds); return -2; }
  double *total = calloc((size_t)total_games, sizeof(double));
  int *idx = malloc(sizeof(int) * (size_t)total_games);
  int *slot = malloc(sizeof(int) * (size_t)n_states * W * max_k);
  int g = 0;
  for (int s = 0; s < n_states; s++)
    for (int w = 0; w < W; w++) {
      const TcDeal *d = &worlds[(size_t)s * W + w];
      int *sl = slot + ((size_t)s * W + w) * max_k;
      for (int j = 0; j < k[s]; j++) {
        int a = actions[s * max_k + j];
        if (share_rep(d, a) != a) continue;
        sl[j] = g;
        e->g[g].d = *d;
        e->g[g].live = 1;
        tc_apply(&e->g[g].d, a);
        record_if_done(e, g, total);
        g++;
      }
      for (int j = 0; j < k[s]; j++) {
        int a = actions[s * max_k + j], rep = share_rep(d, a);
        if (rep == a) continue;
        for (int r = 0; r < k[s]; r++) if (actions[s * max_k + r] == rep) { sl[j] = sl[r]; break; }
      }
    }
  play_out(e, m, total_games, dd_left, rng, total, idx, NULL, NULL, NULL, NULL);
  for (int s = 0; s < n_states; s++) {
    const double sign = (states[s].cur & 1) == 0 ? 1.0 : -1.0;
    for (int j = 0; j < k[s]; j++) {
      double sum = 0.0;
      for (int w = 0; w < W; w++) sum += total[slot[((size_t)s * W + w) * max_k + j]];
      q[s * max_k + j] = (float)(sign * sum / W);
      q_true[s * max_k + j] = include_true ? (float)(sign * total[slot[(size_t)s * W * max_k + j]]) : 0.0f;
    }
  }
  free(worlds); free(total); free(idx); free(slot);
  return 0;
}

// ------------------------------------------------------------- VRPO data
// On-policy trajectories for policy-gradient self-play (tuppi_ai/vrpo.py): n
// random deals, every network decision (showing and trick play) of all four
// seats sampled from softmax(logits / temperature) over the legal actions;
// sooli phases by the heuristics; no solver tail. Per recorded decision:
// packed actor features (big-endian bits, as numpy.packbits), the other three
// hands (relative seats 1..3, for the training-only critic), the packed legal
// mask, the action, its log-probability under the behaviour policy, the acting
// team, the deal index and the decision's step within its deal. reward[i] is
// deal i's team-0 match-equity change. Returns the number of rows.
int tc_ppo_rollouts(TcEnv *e, const TcMlp *m, int n, int ruleset, uint64_t *rng, double temperature, int max_rows,
                    uint8_t *feat_packed, uint64_t *hidden, uint8_t *mask_packed, uint8_t *action, float *logp,
                    int8_t *team, int32_t *deal, int16_t *step, float *reward) {
  if (n > e->n) return -2;
  random_deals(e, n, ruleset, rng);
  inc_reset(e, n);
  double *total = calloc((size_t)n, sizeof(double));
  int *idx = malloc(sizeof(int) * (size_t)n);
  int16_t *steps = calloc((size_t)n, sizeof(int16_t));
  const int enc = tc_mlp_encoder(m), dim = tc_feature_dim_v(enc), fb = (dim + 7) / 8, mb = (TC_NUM_ACTIONS + 7) / 8;
  TC_BLOCK int rows = 0;
  int *counter = &rows;
  for (;;) {
    int ns = 0;
    for (int i = 0; i < n; i++)
      if (e->g[i].d.phase >= TC_PH_SOOLI_OFFER) idx[ns++] = i;
    if (ns) TC_PARALLEL_BEGIN((size_t)ns, j) resolve_sooli(e, idx[j], &e->g[idx[j]].rng, total); TC_PARALLEL_END
    int live = 0;
    for (int i = 0; i < n; i++) if (e->g[i].d.phase != TC_PH_DONE) idx[live++] = i;
    if (!live) break;
    const int chunk = rollout_chunk;
    TC_PARALLEL_BEGIN((size_t)(live + chunk - 1) / chunk, c)
      int lo = (int)c * chunk, hi = lo + chunk < live ? lo + chunk : live, nrow = hi - lo;
      uint8_t *feat = malloc((size_t)nrow * dim);
      float *q = malloc(sizeof(float) * (size_t)nrow * TC_NUM_ACTIONS);
      int legal[TC_NUM_ACTIONS_V2];
      double p[TC_NUM_ACTIONS];
      TcObs ob;
      for (int r = 0; r < nrow; r++) {
        TcDeal *d = &e->g[idx[lo + r]].d;
        tc_observe(d, d->cur, &ob);
        tc_encode_v(&ob, feat + (size_t)r * dim, enc);
      }
      forward_games(e, m, idx + lo, nrow, feat, dim, q);
      for (int r = 0; r < nrow; r++) {
        const int i = idx[lo + r];
        TcGame *g = &e->g[i];
        TcDeal *d = &g->d;
        const float *qr = q + (size_t)r * TC_NUM_ACTIONS;
        int nl = tc_legal(d, legal);
        double mx = -1e300, z = 0.0;
        for (int t = 0; t < nl; t++) if (qr[legal[t]] > mx) mx = qr[legal[t]];
        for (int t = 0; t < nl; t++) { p[t] = exp((qr[legal[t]] - mx) / temperature); z += p[t]; }
        double u = unit(&g->rng) * z, acc = 0.0;
        int pick = nl - 1;
        for (int t = 0; t < nl; t++) { acc += p[t]; if (u < acc) { pick = t; break; } }
        const int slot = __atomic_fetch_add(counter, 1, __ATOMIC_RELAXED);
        if (slot < max_rows) {
          uint8_t *fp = feat_packed + (size_t)slot * fb, *mp = mask_packed + (size_t)slot * mb;
          memset(fp, 0, (size_t)fb);
          memset(mp, 0, (size_t)mb);
          const uint8_t *fr = feat + (size_t)r * dim;
          for (int j = 0; j < dim; j++) if (fr[j]) fp[j >> 3] |= (uint8_t)(0x80 >> (j & 7));
          for (int t = 0; t < nl; t++) mp[legal[t] >> 3] |= (uint8_t)(0x80 >> (legal[t] & 7));
          for (int k = 1; k < 4; k++) hidden[(size_t)slot * 3 + k - 1] = d->hand[(d->cur + k) & 3];
          action[slot] = (uint8_t)legal[pick];
          logp[slot] = (float)log(p[pick] / z);
          team[slot] = (int8_t)(d->cur & 1);
          deal[slot] = i;
          step[slot] = steps[i];
        }
        steps[i]++;
        tc_apply(d, legal[pick]);
        record_if_done(e, i, total);
      }
      free(feat);
      free(q);
    TC_PARALLEL_END
  }
  for (int i = 0; i < n; i++) reward[i] = (float)total[i];
  free(total); free(idx); free(steps);
  return rows < max_rows ? rows : max_rows;
}

// ------------------------------------------------------ paired settings on the same worlds
// Research (speed work 2026-12-11, audit C1/G1; audit_deliverables/tuppi_speed_20261211): the values of
// tc_search_world_values for two solver tails dd_a and dd_b on the SAME worlds in one pass. The worlds are
// drawn once (identical to either separate call: the draws are the only use of rng in trick play), every
// world is played out once, and the arm with the longer exact tail (hi) takes its solver value when its
// tail starts, while the play-out continues for the other arm (lo). Both arms' network batches before the
// split equal the separate calls' batches (the games run in lockstep), and lo's batches after it as well,
// so the per-world values equal the separate calls bit for bit (checked by tools/speed/pair_check.py).
// Only for ordinary trick play (no sooli, no value leaf) with exact speed on (reward buckets); otherwise
// returns -4 and the caller searches the two settings separately. Additive: search_core is unchanged.
typedef struct { int dd; double *total; const float (*buckets)[2][14]; uint8_t *done; } PairSplit;

static void play_out_pair(TcEnv *e, const TcMlp *m, int n, int dd_left, double *total, int *idx,
                          const float (*buckets)[2][14], const PairSplit *split) {
  uint8_t *utility_done = buckets ? calloc((size_t)n, 1) : NULL;
  const int enc = tc_mlp_encoder(m), dim = tc_feature_dim_v(enc);
  inc_reset(e, n);
  for (;;) {
    {  // the longer tail first: its value is taken when its tail starts; the game plays on for the lo arm
      int todo = 0;
      for (int i = 0; i < n; i++) {
        const TcDeal *d = &e->g[i].d;
        if (!split->done[i] && d->phase == TC_PH_PLAY &&
            13 - (d->n_played >> 2) <= split->dd + (d->contract == TC_NOLO ? dd_extra_nolo : 0)) {
          split->total[i] = total[i];
          idx[todo++] = i;
        }
      }
      if (todo) {
        TailWork work = {e, idx, todo, split->buckets, split->done, split->total};
        tc_parallel_for((size_t)(todo + 31) / 32, tail_chunk, &work);
      }
    }
    if (dd_left > 0) {
      int todo = 0;
      for (int i = 0; i < n; i++) {
        TcDeal *d = &e->g[i].d;
        if ((!utility_done || !utility_done[i]) && d->phase == TC_PH_PLAY && 13 - (d->n_played >> 2) <= dd_left + (d->contract == TC_NOLO ? dd_extra_nolo : 0))
          idx[todo++] = i;
      }
      if (todo) {
        TailWork work = {e, idx, todo, buckets, utility_done, total};
        tc_parallel_for((size_t)(todo + 31) / 32, tail_chunk, &work);
      }
    }
    int live = 0;
    for (int i = 0; i < n; i++) if ((!utility_done || !utility_done[i]) && e->g[i].d.phase != TC_PH_DONE) idx[live++] = i;
    if (!live) break;
    RolloutWork work = {e, m, idx, live, e->exact_speed ? 128 : rollout_chunk, enc, dim, 0, total};  // pad 0: no flat retirement here
    tc_parallel_for((size_t)(live + work.chunk - 1) / work.chunk, rollout_step, &work);
  }
  free(utility_done);
}

int tc_search_world_values_pair(TcEnv *e, const TcMlp *m, const TcObs *o, const int32_t *actions, int k, int w,
                                int dd_a, int dd_b, uint64_t *rng, double *values_a, double *per_world_a,
                                double *values_b, double *per_world_b) {
  if (w * k > e->n || dd_a < 0 || dd_b < 0) return -2;
  if (o->phase != TC_PH_PLAY || o->soolaaja >= 0 || !e->exact_speed || (e->vnet && e->leaf_play >= 0)) return -4;
  if (dd_a == dd_b) {
    int status = search_core(e, m, o, actions, k, w, dd_a, rng, values_a, per_world_a);
    if (status == 0) {
      memcpy(values_b, values_a, sizeof(double) * (size_t)k);
      if (per_world_a && per_world_b) memcpy(per_world_b, per_world_a, sizeof(double) * (size_t)w * k);
    }
    return status;
  }
  const int a_is_hi = dd_a > dd_b, dd_hi = a_is_hi ? dd_a : dd_b, dd_lo = a_is_hi ? dd_b : dd_a;
  TcDeal world, *picked = NULL;
  int *src = NULL, *slot = NULL, u = w;
  const int belief = belief_applies(e, o);
  if (belief) {
    picked = malloc(sizeof(TcDeal) * (size_t)w);
    src = malloc(sizeof(int) * (size_t)w);
    if (belief_worlds(e, o, w, rng, picked, src) != 0) { free(picked); free(src); return -1; }
    if (dedup_worlds) {
      slot = malloc(sizeof(int) * (size_t)w);
      u = 0;
      for (int j = 0; j < w; j++) {
        if (j == 0 || src[j] != src[j - 1]) picked[u++] = picked[j];
        slot[j] = u - 1;
      }
    }
  }
  const int n = u * k;
  for (int wi = 0; wi < u; wi++) {
    if (picked) world = picked[wi];
    else if (tc_sample_world_sooli(o, rng, &world, e->sooli_belief, e->sooli_lambda) != 0) {
      free(picked); free(src); free(slot); return -1;
    }
    for (int ai = 0; ai < k; ai++) { e->g[wi * k + ai].d = world; e->g[wi * k + ai].live = 1; }
  }
  free(picked); free(src);
  double *tot_lo = calloc((size_t)n, sizeof(double)), *tot_hi = calloc((size_t)n, sizeof(double));
  uint8_t *done_hi = calloc((size_t)n, 1);
  int *idx = malloc(sizeof(int) * (size_t)n);
  for (int i = 0; i < n; i++) {
    if (tc_apply(&e->g[i].d, actions[i % k]) != 0) {
      free(tot_lo); free(tot_hi); free(done_hi); free(idx); free(slot); return -3;
    }
    record_if_done(e, i, tot_lo);
  }
  e->team_side = e->team_net ? (o->seat & 1) : -1;
  float maps[2][2][14];
  reward_maps(e, o, maps);
  const PairSplit split = {dd_hi, tot_hi, maps, done_hi};
  double t_roll = now_s();
  play_out_pair(e, m, n, dd_lo, tot_lo, idx, dd_lo > 0 ? maps : NULL, &split);
  prof_s[belief ? 3 : 4] += now_s() - t_roll; prof_n[belief ? 0 : 1]++;
  for (int i = 0; i < n; i++) if (!done_hi[i]) tot_hi[i] = tot_lo[i];  // never reached the longer tail
  const double sign = (o->seat & 1) == 0 ? 1.0 : -1.0;
  for (int arm = 0; arm < 2; arm++) {
    const double *total = (arm == 0) == a_is_hi ? tot_hi : tot_lo;
    double *values = arm == 0 ? values_a : values_b, *per_world = arm == 0 ? per_world_a : per_world_b;
    for (int a = 0; a < k; a++) {
      double s = 0.0;
      if (slot) for (int wi = 0; wi < w; wi++) s += total[slot[wi] * k + a];
      else for (int wi = 0; wi < w; wi++) s += total[wi * k + a];
      values[a] = sign * (s / w);
    }
    if (per_world)
      for (int i = 0; i < w * k; i++) per_world[i] = sign * total[(slot ? slot[i / k] : i / k) * k + i % k];
  }
  free(tot_lo); free(tot_hi); free(done_hi); free(idx); free(slot);
  return 0;
}
