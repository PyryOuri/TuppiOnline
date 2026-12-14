// Observation-only sooli heuristics (project_target_v2).
//
// Used as the rollout policy for sooli decisions inside search, and as the
// sooli behaviour of baseline players. Everything here reads a TcObs only.
//
//  - Offer: decline unless every suit held has a low card (at most one suit,
//    a singleton that can be given away, may not); otherwise a small Monte
//    Carlo: in `OFFER_WORLDS` worlds drawn from the observation, exchange with
//    these heuristics and solve the play with perfect information; accept if
//    the soolaaja survives in at least half of them.
//  - Give: the card whose removal leaves the least exposed hand.
//  - Return: the lowest card, preferring other suits than the received card's
//    and suits the partner is short in (where the soolaaja is likely long).
//  - Play: the soolaaja ducks as high as it can and discards to reduce
//    exposure; RAMI players lead their lowest cards where the soolaaja may
//    still follow, follow under the leader's card and discard high.
#include <math.h>
#include <string.h>

#include "tuppi_core.h"
#include "tuppi_mlp.h"
#include "tuppi_hot.h"
#ifdef TC_HOT_PROF
#include <stdio.h>
#include <stdlib.h>
extern long tc_hot_solve_nodes;
static void *hot_shadow;
static FILE *hot_slog, *hot_sdeals;
static int hot_slog_init;
#endif

typedef uint64_t u64;
#define SM 0x1FFFULL
#define FULL_DECK ((1ULL << 52) - 1)
#define OFFER_WORLDS 8

int tc_sample_world(const TcObs *o, uint64_t *rng, TcDeal *out);
int tc_sample_world_tilted(const TcObs *o, uint64_t *rng, TcDeal *out, double lambda);

static inline u64 splitmix_(u64 *x) {
  u64 z = (*x += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

static inline u64 to_low(u64 h) {
  u64 out = 0;
  for (int s = 0; s < 4; s++) {
    u64 m = (h >> (13 * s)) & SM;
    out |= (((m & 0xFFFULL) << 1) | (m >> 12)) << (13 * s);
  }
  return out;
}
static inline int low_of(int c) { int s = c / 13, r = c % 13; return s * 13 + (r == 12 ? 0 : r + 1); }
static inline int high_of(int p) { int s = p / 13, r = p % 13; return s * 13 + (r == 0 ? 12 : r - 1); }

// Exposure of a soolaaja hand (low layout): in each suit, with own cards
// m_1 < ... < m_k, the sum over i of how many other live cards lie below m_i
// beyond the i - 1 rounds already survived.
static int exposure(u64 mine, u64 others) {
  int d = 0;
  for (int s = 0; s < 4; s++) {
    u64 M = (mine >> (13 * s)) & SM, O = (others >> (13 * s)) & SM;
    int i = 0;
    while (M) {
      int c = __builtin_ctzll(M);
      M &= M - 1;
      int below = __builtin_popcountll(O & ((1ULL << c) - 1));
      if (below > i) d += below - i;
      i++;
    }
  }
  return d;
}

static u64 played_mask(const TcObs *o) {
  u64 m = 0;
  for (int i = 0; i < o->n_played; i++) m |= 1ULL << o->play_card[i];
  return m;
}

// The card (ace-high index) of `hand` whose removal minimises exposure; ties
// go to the higher card.
static int least_exposed_without(u64 hand, u64 others_high) {
  u64 mine = to_low(hand), others = to_low(others_high);
  int best = -1, best_d = 1 << 30, best_r = -1;
  for (u64 m = hand; m; m &= m - 1) {
    int c = __builtin_ctzll(m), p = low_of(c);
    int d = exposure(mine & ~(1ULL << p), others);
    if (d < best_d || (d == best_d && p % 13 > best_r)) { best = c; best_d = d; best_r = p % 13; }
  }
  return best;
}

static int give_card(const TcObs *o) {
  u64 others = FULL_DECK & ~o->hand & ~played_mask(o);
  return least_exposed_without(o->hand, others);
}

static int return_card(const TcObs *o) {
  int g = o->known_given, best = -1;
  int64_t best_key = INT64_C(1) << 40;
  for (u64 m = o->hand; m; m &= m - 1) {
    int c = __builtin_ctzll(m);
    if (c == g) continue;
    int p = low_of(c), suit = c / 13;
    int held = __builtin_popcountll(o->hand & (SM << (13 * suit)));
    int64_t key = (int64_t)(p % 13) * 1000 + (g >= 0 && suit == g / 13 ? 100 : 0) + held;
    if (key < best_key) { best_key = key; best = c; }
  }
  return best;
}

static int play_card(const TcObs *o) {
  const int me = o->seat, S = o->soolaaja;
  int n = o->n_played, pos = n % 3;
  u64 hand = o->hand, played = played_mask(o);
  if (me == S) {
    int start = n - pos, led = o->play_card[start] / 13, hi = -1;
    for (int i = start; i < n; i++)
      if (o->play_card[i] / 13 == led && low_of(o->play_card[i]) > hi) hi = low_of(o->play_card[i]);
    u64 follow = to_low(hand) & (SM << (13 * led));
    if (follow) {
      u64 safe = follow & ((1ULL << hi) - 1);
      u64 pick = safe ? safe : follow;
      return high_of(63 - __builtin_clzll(pick));
    }
    return least_exposed_without(hand, FULL_DECK & ~hand & ~played);
  }
  // RAMI players. Voids the soolaaja has shown in sooli play:
  int s_void = 0;
  for (int t = 0; t + 3 <= n; t += 3) {
    int led = o->play_card[t] / 13;
    for (int i = t; i < t + 3; i++)
      if (o->play_seat[i] == S && o->play_card[i] / 13 != led) s_void |= 1 << led;
  }
  if (pos == 1 && n % 3 == 1) {
    int a = o->play_card[n - 1], led = a / 13;
    u64 follow = to_low(hand) & (SM << (13 * led));
    if (follow) {
      u64 under = follow & ((1ULL << low_of(a)) - 1);
      if (under) return high_of(63 - __builtin_clzll(under));  // keep the lowest for later leads
      return high_of(__builtin_ctzll(follow));
    }
    return high_of(63 - __builtin_clzll(to_low(hand)));  // discard the highest
  }
  // Leader: the card with the fewest unseen cards below it in a suit the
  // soolaaja may still hold; then suits with more unseen cards; then lowest.
  u64 unseen = to_low(FULL_DECK & ~hand & ~played);
  int best = -1;
  int64_t best_key = INT64_C(1) << 40;
  for (u64 m = to_low(hand); m; m &= m - 1) {
    int p = __builtin_ctzll(m), suit = p / 13;
    u64 us = unseen & (SM << (13 * suit));
    int below = __builtin_popcountll(us & ((1ULL << p) - 1));
    int64_t key = (int64_t)((s_void >> suit & 1) || !us) * 100000 + below * 1000 + (13 - __builtin_popcountll(us)) * 20 + p % 13;
    if (key < best_key) { best_key = key; best = p; }
  }
  return high_of(best);
}

static int offer_prefilter(u64 hand) {
  u64 low = to_low(hand);
  int lethal = 0, lethal_single = 1;
  for (int s = 0; s < 4; s++) {
    u64 m = (low >> (13 * s)) & SM;
    if (!m) continue;
    if (__builtin_ctzll(m) >= 4) {
      lethal++;
      if (__builtin_popcountll(m) > 1) lethal_single = 0;
    }
  }
  return lethal == 0 || (lethal == 1 && lethal_single);
}

int tc_sooli_policy(const TcObs *o, uint64_t *rng);

// One world at the offer, taken to the start of sooli play with the observer
// as soolaaja and the heuristic exchange. Returns 0, or -1 if an action was
// illegal (that world then counts as not surviving).
static int offer_world(TcDeal *w, uint64_t *rng) {
  if (tc_apply(w, TC_ACT_SOOLI_ACCEPT) != 0) return -1;
  TcObs ob;
  for (int step = 0; step < 2; step++) {
    tc_observe(w, w->cur, &ob);
    if (tc_apply(w, tc_sooli_policy(&ob, rng)) != 0) return -1;  // give / return draw nothing
  }
  return 0;
}

// Lead nodes a first-pass solve may spend. Positions the soolaaja loses are
// usually refuted within a few hundred; proving survival often takes 10^5.
#define OFFER_QUICK_BUDGET 2000
// Budget ladder of the offer's solves (hot-path investigation 2026-12-11; speed differential HANDOFF item 2): every
// undecided world gets the next level's budget in turn, the last level (0) solves in full. The answer depends only on
// how many worlds survive (each world's survival is a fixed fact; the exchange and the solver draw nothing), so any
// ladder gives the same decision and leaves the rng where it was. Sooli speed work 2026-12-11: a 100,000 level added
// (lead nodes -15.5% / -2.6% on two dumped sets of offers; audit_deliverables/tuppi_sooli_speed_20261211).
#ifndef OFFER_LADDER
#define OFFER_LADDER 200, 2000, 20000, 100000, 0
#endif

// Accept when at least half of OFFER_WORLDS sampled worlds survive under
// perfect-information play. The answer depends only on how many survive, so
// the worlds may be solved in any order and the solves stop once the count is
// settled: first every world with a small node budget, then, only while it is
// still open, the worlds that needed more, in full. All worlds are drawn
// first, as before (the exchange and the solver draw nothing), so the rng
// advances exactly as it always did and every decision is unchanged.
// Fast offer model for self-play (tuppi_ai/offer_screen.py): NULL = the exact
// heuristic below (the default). Set, a defender whose hand passes the
// prefilter accepts with the model's predicted probability of the exact
// heuristic accepting (encoder-1 observation, one logit), drawn from the
// rollout's rng: the same acceptance distribution at a fraction of the cost.
static const TcMlp *offer_model = NULL;
void tc_set_offer_model(const TcMlp *m) { offer_model = m; }

// `need` of the OFFER_WORLDS worlds must survive (the heuristic: half).
static int offer_need(const TcObs *o, uint64_t *rng, int need) {
  HOT_CNT(HK_OFF_CALLS, 1);
  HOT_T(hp0);
  const int pre = offer_prefilter(o->hand);
  HOT_ADD(HS_OFF_PRE, hp0);
  if (!pre) { HOT_CNT(HK_OFF_PREFAIL, 1); return TC_ACT_SOOLI_DECLINE; }
  if (offer_model) {
    uint8_t f[2048];
    float logit;
    tc_encode(o, f);
    tc_mlp_forward(offer_model, f, 1, &logit);
    double u = (splitmix_(rng) >> 11) * (1.0 / 9007199254740992.0);
    return u < 1.0 / (1.0 + exp(-(double)logit)) ? TC_ACT_SOOLI_ACCEPT : TC_ACT_SOOLI_DECLINE;
  }
  TcDeal w[OFFER_WORLDS];
  int state[OFFER_WORLDS];  // 1 survives, 0 does not, -2 undecided
  HOT_T(hs0);
  for (int i = 0; i < OFFER_WORLDS; i++)
    if (tc_sample_world(o, rng, &w[i]) != 0) return TC_ACT_SOOLI_DECLINE;
  HOT_ADD(HS_OFF_SAMPLE, hs0);
#ifdef TC_HOT_PROF
  {  // shadow: every world exchanged and fully solved on a private persistent table (log for offline simulation)
    if (!hot_slog_init) {
      hot_slog_init = 1;
      const char *path = getenv("TC_HOT_SOOLI_LOG");
      if (path) { hot_slog = fopen(path, "wb"); hot_shadow = tc_sooli_table_new(18); }
      const char *dpath = getenv("TC_HOT_SOOLI_DEALS");  // post-exchange worlds, raw TcDeal (solver bench input)
      if (dpath) hot_sdeals = fopen(dpath, "wb");
    }
    if (hot_slog) {
      int32_t rec[2 + 3 * OFFER_WORLDS];
      rec[0] = need; rec[1] = tc_sp_tag;
      for (int i = 0; i < OFFER_WORLDS; i++) {
        TcDeal c = w[i];
        uint64_t unused = 0;
        if (tc_apply(&c, TC_ACT_SOOLI_ACCEPT) != 0) { rec[2 + 3 * i] = -1; rec[3 + 3 * i] = 0; rec[4 + 3 * i] = 0; continue; }
        TcObs ob; int bad = 0;
        for (int step = 0; step < 2 && !bad; step++) { tc_observe(&c, c.cur, &ob); bad = tc_apply(&c, tc_sooli_policy(&ob, &unused)) != 0; }
        if (bad) { rec[2 + 3 * i] = -1; rec[3 + 3 * i] = 0; rec[4 + 3 * i] = 0; continue; }
        if (hot_sdeals) fwrite(&c, sizeof c, 1, hot_sdeals);
        int q = tc_sooli_solve_table(&c, OFFER_QUICK_BUDGET, hot_shadow, 18);
        long qn = tc_hot_solve_nodes;
        int r = tc_sooli_solve_table(&c, 0, hot_shadow, 18);
        rec[2 + 3 * i] = r; rec[3 + 3 * i] = (int32_t)(q == -2 ? -qn : qn); rec[4 + 3 * i] = (int32_t)tc_hot_solve_nodes;
      }
      fwrite(rec, sizeof rec, 1, hot_slog);
    }
  }
#endif
  int alive = 0, open = OFFER_WORLDS;
  static const long ladder[] = {OFFER_LADDER};
  const int levels = (int)(sizeof ladder / sizeof *ladder);
  for (int pass = 0; pass < levels; pass++) {
    for (int i = 0; i < OFFER_WORLDS; i++) {
      if (alive >= need) { HOT_CNT(HK_OFF_ACCEPT, 1); HOT_CNT(HK_OFF_EXITEARLY, open); return TC_ACT_SOOLI_ACCEPT; }
      if (alive + open < need) { HOT_CNT(HK_OFF_EXITEARLY, open); return TC_ACT_SOOLI_DECLINE; }
      if (pass == 0) {
        HOT_T(he0);
        const int ex = offer_world(&w[i], rng);
        HOT_ADD(HS_OFF_EXCH, he0); HOT_CNT(HK_OFF_EXCH, 1);
        HOT_T(hq0);
        const int r = ex != 0 ? 0 : tc_sooli_solve_budget(&w[i], ladder[0]);
        HOT_ADD(HS_OFF_SOLVE0, hq0);
#ifdef TC_HOT_PROF
        if (ex == 0) { HOT_CNT(HK_OFF_SOLVE0, 1); HOT_CNT(HK_OFF_NODES0, tc_hot_solve_nodes); HOT_CNT(HK_OFF_ABORT0, r == -2); }
#endif
        state[i] = r == -2 ? -2 : r == 1;
      } else if (state[i] == -2) {
        HOT_T(hq1);
        const int r = tc_sooli_solve_budget(&w[i], ladder[pass]);
        state[i] = r == -2 ? -2 : r == 1;
        HOT_ADD(HS_OFF_SOLVE1, hq1);
        HOT_CNT(HK_OFF_SOLVE1, 1);
#ifdef TC_HOT_PROF
        HOT_CNT(HK_OFF_NODES1, tc_hot_solve_nodes);
#endif
      } else {
        continue;
      }
      if (state[i] != -2) { open--; alive += state[i]; }
    }
  }
  if (alive >= need) HOT_CNT(HK_OFF_ACCEPT, 1);
  return alive >= need ? TC_ACT_SOOLI_ACCEPT : TC_ACT_SOOLI_DECLINE;
}

static int offer(const TcObs *o, uint64_t *rng) { return offer_need(o, rng, (OFFER_WORLDS + 1) / 2); }

// The offer answer with another number of surviving worlds required, out of
// OFFER_WORLDS, from the same draws (the lite bot's sooli option, A2 in
// audit_deliverables/tuppi_faceup_improvements_20261020).
int tc_sooli_offer_need(const TcObs *o, uint64_t *rng, int need) { return offer_need(o, rng, need); }

// Heuristic action for the observer in a sooli phase; -1 otherwise.
int tc_sooli_policy(const TcObs *o, uint64_t *rng) {
  switch (o->phase) {
    case TC_PH_SOOLI_OFFER: return offer(o, rng);
    case TC_PH_SOOLI_GIVE: return TC_ACT_EXCHANGE + give_card(o);
    case TC_PH_SOOLI_RETURN: return TC_ACT_EXCHANGE + return_card(o);
    case TC_PH_SOOLI_PLAY: return play_card(o);
    default: return -1;
  }
}

// Sooli-conditioned worlds. The uniform sampler ignores that the soolaaja
// chose to play sooli; these modes reject worlds whose soolaaja hand is
// implausible (up to SOOLI_TRIES draws, then the last one drawn):
//   bit 0: the soolaaja's hand passes the offer prefilter (before the
//          exchange when the observer knows it, i.e. the partner during the
//          return; the post-exchange hand, incl. cards played since, for RAMI
//          observers);
//   bit 1: the partner during the return: the heuristic give from that hand is
//          the card actually received;
//   bit 2: exposure tilt: keep a world with probability exp(-lambda * x),
//          x = exposure of that soolaaja hand against the rest of the deck;
//   bit 4: exact exposure tilt (tc_sample_world_tilted) instead of bit 2's
//          rejection: the same target distribution at the cost of one draw;
//   bit 3: RAMI observers: some exchange (given g from the dead hand, returned
//          r from the soolaaja's cards) consistent with the shown cards makes
//          a pre-exchange soolaaja hand that passes the prefilter, with g among
//          the heuristic give's EXCHANGE_TOP choices from it and r among the
//          heuristic return's EXCHANGE_TOP choices.
// Mode 0, or any other observer or phase, is tc_sample_world.
#define SOOLI_TRIES 2000
#define EXCHANGE_TOP 2

// How many cards the heuristic give prefers to c (0 = its choice).
static int give_rank(u64 hand, int c) {
  u64 mine = to_low(hand), others = to_low(FULL_DECK & ~hand);
  int pc = low_of(c), dc = exposure(mine & ~(1ULL << pc), others), rank = 0;
  for (u64 m = hand; m; m &= m - 1) {
    int x = __builtin_ctzll(m), px = low_of(x);
    if (x == c) continue;
    int dx = exposure(mine & ~(1ULL << px), others);
    if (dx < dc || (dx == dc && px % 13 > pc % 13)) rank++;
  }
  return rank;
}

static long return_key(u64 hand, int g, int c) {
  int p = low_of(c), suit = c / 13;
  int held = __builtin_popcountll(hand & (SM << (13 * suit)));
  return (long)(p % 13) * 1000 + (suit == g / 13 ? 100 : 0) + held;
}

// How many cards the heuristic return (hand holds the received g) prefers to c.
static int return_rank(u64 hand, int g, int c) {
  long kc = return_key(hand, g, c);
  int rank = 0;
  for (u64 m = hand; m; m &= m - 1) {
    int x = __builtin_ctzll(m);
    if (x == g || x == c) continue;
    if (return_key(hand, g, x) < kc) rank++;
  }
  return rank;
}

static int exchange_plausible(u64 s_now, u64 dead, int x_card, int y_card) {
  for (u64 rm = s_now; rm; rm &= rm - 1) {
    int r = __builtin_ctzll(rm);
    if (r == x_card) continue;  // X stayed with the soolaaja unless given
    for (u64 gm = dead; gm; gm &= gm - 1) {
      int g = __builtin_ctzll(gm);
      if (g == y_card) continue;
      u64 s_pre = (s_now & ~(1ULL << r)) | (1ULL << g), p14 = dead | (1ULL << r);
      if (x_card >= 0 && !(s_pre >> x_card & 1ULL)) continue;
      if (y_card >= 0 && !((p14 & ~(1ULL << g)) >> y_card & 1ULL)) continue;
      if (return_rank(p14, g, r) >= EXCHANGE_TOP) continue;
      if (!offer_prefilter(s_pre)) continue;
      if (give_rank(s_pre, g) >= EXCHANGE_TOP) continue;
      return 1;
    }
  }
  return 0;
}
int tc_sample_world_sooli(const TcObs *o, uint64_t *rng, TcDeal *out, int mode, double lambda) {
  const int S = o->soolaaja, P = (S + 2) & 3;
  int applies = mode && S >= 0 && o->seat != S &&
                ((o->phase == TC_PH_SOOLI_RETURN && o->seat == P) || (o->phase == TC_PH_SOOLI_PLAY && o->seat != P));
  if (!applies) return tc_sample_world(o, rng, out);
  u64 played = played_mask(o);
  const double tilt = (mode & 16) ? lambda : 0.0;
  if (!(mode & ~16)) return tc_sample_world_tilted(o, rng, out, tilt);
  for (int t = 0; t < SOOLI_TRIES; t++) {
    if (tc_sample_world_tilted(o, rng, out, tilt) != 0) return -1;
    u64 s_hand = out->hand[S];
    for (int i = 0; i < o->n_played; i++) if (o->play_seat[i] == S) s_hand |= 1ULL << o->play_card[i];
    if (o->phase == TC_PH_SOOLI_RETURN) s_hand |= 1ULL << o->known_given;
    if ((mode & 1) && !offer_prefilter(s_hand)) continue;
    if ((mode & 2) && o->phase == TC_PH_SOOLI_RETURN) {
      u64 others = FULL_DECK & ~s_hand & ~played;
      if (least_exposed_without(s_hand, others) != o->known_given) continue;
    }
    if ((mode & 8) && o->phase == TC_PH_SOOLI_PLAY) {
      int xc = -1, yc = -1;
      for (int i = 0; i < o->n_shows; i++) {
        if (o->show_seat[i] == S) xc = o->show_card[i];
        if (o->show_seat[i] == P) yc = o->show_card[i];
      }
      if (!exchange_plausible(s_hand, out->hand[P], xc, yc)) continue;
    }
    if (mode & 4) {
      int x = exposure(to_low(s_hand), to_low(FULL_DECK & ~s_hand));
      double u = (splitmix_(rng) >> 11) * (1.0 / 9007199254740992.0);
      if (u >= exp(-lambda * x)) continue;
    }
    return 0;
  }
  return 0;  // keep the last world drawn
}

// The offer heuristic's static test alone (exposed for tests and analysis).
int tc_sooli_offer_prefilter(uint64_t hand) { return offer_prefilter(hand); }
