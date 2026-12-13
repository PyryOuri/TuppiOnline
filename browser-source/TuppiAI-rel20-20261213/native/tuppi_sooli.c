// Perfect-information solver for sooli trick play (project_target_v2).
//
// Sooli is a boolean game: the soolaaja survives (takes no trick in the rest
// of the deal) or not. Three hands play: the leader and the other RAMI player
// (the RAMI pair, who want the soolaaja to win a trick) and the soolaaja, who
// always plays last. The dead hand never plays, so its cards are simply gone.
//
// Internally cards use an ace-low layout: bit suit * 13 + sooli rank
// (A = 0, 2 = 1, ..., K = 12), so "higher" is "higher bit" within a suit.
//
// Exact pruning, all at trick boundaries:
//  - immediate loss: the leader holds a card below the soolaaja's lowest in a
//    suit, and the other RAMI player is void there or also holds one;
//  - certain survival: in every suit the soolaaja's i-th lowest card is below
//    the RAMI pair's combined i-th lowest (playing the lowest card of the led
//    suit then always ducks, and discards never hurt the soolaaja);
//  - rank equivalence of cards adjacent among live cards;
//  - a transposition table keyed on the canonical per-suit owner sequence,
//    which describes the subgame completely, so entries stay valid across
//    solves and are never cleared.
//
// Speed work 2026-12-11 (audit_deliverables/tuppi_sooli_speed_20261211): the key by table, 16-byte table entries and
// move loops over bit masks. Same keys, table index, replacement and move order as before, so every solve visits the
// same nodes and returns the same result (budgeted solves abort at the same node).
#include <stdlib.h>
#include <string.h>

#include "tuppi_core.h"
#include "tuppi_parallel.h"
#include "tuppi_hot.h"
#include "tuppi_sooli_key.h"
#ifdef TC_HOT_PROF
long tc_hot_solve_nodes;  /* lead nodes of the last solve (measurement only) */
#endif

typedef uint64_t u64;
#define SM 0x1FFFULL
#define SUITM(s) (SM << ((s) * 13))

static inline u64 to_low(u64 h) {
  u64 out = 0;
  for (int s = 0; s < 4; s++) {
    u64 m = (h >> (13 * s)) & SM;
    out |= (((m & 0xFFFULL) << 1) | (m >> 12)) << (13 * s);
  }
  return out;
}
static inline int card_low(int c) { int s = c / 13, r = c % 13; return s * 13 + (r == 12 ? 0 : r + 1); }

// A table entry: the key's two 52-bit halves, the value in bit 62 and a used flag in bit 63 of k1.
typedef struct { u64 k0, k1; } STE;
#define STE_USED (1ULL << 63)
#define STE_VAL (1ULL << 62)
#define STBITS 18
static __thread STE *stt_tls = NULL;
static __thread long nodes_tls;
// A pool worker frees its table before it exits (tuppi_parallel.c).
void tc_sooli_release_thread(void) { free(stt_tls); stt_tls = NULL; }

// One solve's state, read through a pointer (thread-local variables in a dylib
// cost a call per access). A non-zero budget aborts the solve after that many
// lead nodes; an aborted subtree stores nothing, so the table stays exact.
// dom (hot-path investigation 2026-12-11): the soolaaja's dominated moves are skipped (see third). Values are unchanged,
// node counts are not, so budgeted callers whose decisions depend on an abort (searched sooli play's private-table
// solves) keep dom = 0.
typedef struct { STE *stt; long nodes, budget; int aborted; u64 mask; int dom; } SCtx;

// h[0], h[1]: the RAMI players (h[L] leads), h[2]: the soolaaja.
typedef struct { u64 h[3]; } SPos;

// A suit's code: the base-4 number of its live cards' owners, the lowest card first (most significant), owner 1 (leader),
// 2 (other RAMI player) or 3 (soolaaja). Owner = a + 2 b with a = leader or soolaaja, b = other RAMI player or
// soolaaja; KT (tuppi_sooli_key.h) gives a 7-card block's a (or b) bits in that order, each widened to 2 bits, and the
// low block's cards are the high-order digits. (Was a loop over the live cards; the same code.)
static void key_of(const SPos *p, int L, u64 *k0, u64 *k1) {
  const u64 live = p->h[0] | p->h[1] | p->h[2], A = p->h[L] | p->h[2], B = p->h[1 - L] | p->h[2];
  u64 part[4];
  for (int s = 0; s < 4; s++) {
    const unsigned m = (unsigned)(live >> (13 * s)) & 0x1FFFu, a = (unsigned)(A >> (13 * s)) & 0x1FFFu,
                   b = (unsigned)(B >> (13 * s)) & 0x1FFFu;
    const unsigned ml = m & 127u, mh = m >> 7, sh = 2 * (unsigned)__builtin_popcount(mh);
    const u64 ca = KT[mh << 7 | a >> 7] | (u64)KT[ml << 7 | (a & 127u)] << sh;
    const u64 cb = KT[mh << 7 | b >> 7] | (u64)KT[ml << 7 | (b & 127u)] << sh;
    part[s] = ca | cb << 1;
  }
  *k0 = part[0] | part[1] << 26;
  *k1 = part[2] | part[3] << 26;
}

static inline u64 mix(u64 x) {
  x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33; return x;
}

// Representatives: the lowest card of every run of `hand`'s cards that are
// adjacent among `live` cards (same suit), as a mask (the move loops walk its
// bits upwards or downwards; was an ascending array).
#define SUIT_BOTTOM (1ULL | 1ULL << 13 | 1ULL << 26 | 1ULL << 39)
static inline u64 reps(u64 hand, u64 live) {
  // follows[c]: the next lower live card of c's suit is in `hand`. Each hand
  // card marks the cell above it, and the marks move up through cells that
  // are not live, never across a suit boundary.
  u64 step = (hand << 1) & ~SUIT_BOTTOM, follows = step;
  for (step &= ~live; step; step &= ~live) {
    step = (step << 1) & ~SUIT_BOTTOM;
    follows |= step;
  }
  return hand & ~follows;
}
#define HIBIT(m) (63 - __builtin_clzll(m))

static int lead_node(SCtx *x, SPos *p, int L);

// Soolaaja to play last; `hi` is the highest led-suit card so far (low layout)
// and `winner` the RAMI player holding it. Returns 1 if the soolaaja survives.
// After an abort (x->aborted) every return value is meaningless.
static int third(SCtx *x, SPos *p, int L, int led, int hi, int winner, u64 trick_live) {
  u64 hs = p->h[2], follow = hs & SUITM(led);
  u64 options;
  if (follow) {
    options = follow & ((1ULL << hi) - 1);
    if (!options) return 0;  // must win the trick
  } else {
    options = hs;
  }
  if (x->dom) {
    // A lower card of a suit is never worse for the soolaaja than a higher one of the same suit (any line with the
    // higher card can be played with the lower one: it follows, ducks and discards wherever the higher one did, and
    // never wins a trick the higher one would not). So following, the highest ducking card dominates the lower ones
    // (they stay in hand), and discarding, the highest card of each suit dominates that suit's others. Skipping
    // dominated moves leaves every value unchanged.
    if (follow) {
      options = 1ULL << (63 - __builtin_clzll(options));
    } else {
      u64 top = 0;
      for (int s = 0; s < 4; s++) { const u64 m = options & SUITM(s); if (m) top |= 1ULL << (63 - __builtin_clzll(m)); }
      options = top;
    }
  }
  // Highest first: keep low cards for later. With dom the options hold at most one card per suit, each a run of its
  // own, so they are their own representatives.
  for (u64 m = x->dom ? options : reps(options, p->h[0] | p->h[1] | p->h[2] | trick_live); m;) {
    const u64 b = 1ULL << HIBIT(m);
    m ^= b;
    p->h[2] &= ~b;
    const int r = lead_node(x, p, winner);
    p->h[2] |= b;
    if (x->aborted) return 0;
    if (r) return 1;
  }
  return 0;
}

static int second(SCtx *x, SPos *p, int L, int a) {
  int O = 1 - L, led = a / 13;
  u64 ho = p->h[O], follow = ho & SUITM(led);
  u64 trick_live = 1ULL << a;
  // Follow low; discard high.
  for (u64 m = reps(follow ? follow : ho, p->h[0] | p->h[1] | p->h[2] | trick_live); m;) {
    const int b = follow ? __builtin_ctzll(m) : HIBIT(m);
    const u64 bb = 1ULL << b;
    m ^= bb;
    p->h[O] &= ~bb;
    int hi = a, winner = L;
    if (follow && b > a) { hi = b; winner = O; }
    int r = third(x, p, L, led, hi, winner, trick_live | bb);
    p->h[O] |= bb;
    if (x->aborted) return 0;
    if (!r) return 0;
  }
  return 1;
}

static int lead_node(SCtx *x, SPos *p, int L) {
  if (x->budget && x->nodes >= x->budget) { x->aborted = 1; return 0; }
  x->nodes++;
  u64 hs = p->h[2];
  if (!hs) return 1;
  const int O = 1 - L;
  int certain = 1;
  for (int s = 0; s < 4; s++) {
    u64 S = (hs >> (13 * s)) & SM;
    if (!S) continue;
    u64 Ls = (p->h[L] >> (13 * s)) & SM, Os = (p->h[O] >> (13 * s)) & SM;
    int minS = __builtin_ctzll(S);
    if (Ls && __builtin_ctzll(Ls) < minS && (!Os || __builtin_ctzll(Os) < minS)) return 0;
    if (certain) {
      u64 R = Ls | Os;
      while (S && R) {
        if (__builtin_ctzll(S) > __builtin_ctzll(R)) { certain = 0; break; }
        S &= S - 1;
        R &= R - 1;
      }
    }
  }
  if (certain) return 1;

  u64 k0, k1;
  key_of(p, L, &k0, &k1);
  STE *e = &x->stt[mix(k0 * 0x9E3779B97F4A7C15ULL ^ k1) & x->mask];
  if (e->k0 == k0 && (e->k1 | STE_VAL) == (k1 | STE_USED | STE_VAL)) return (int)(e->k1 >> 62 & 1);

  // Suits the soolaaja holds first, low cards first.
  const u64 rm = reps(p->h[L], p->h[0] | p->h[1] | p->h[2]);
  u64 held = 0;
  for (int s = 0; s < 4; s++)
    if (hs & SUITM(s)) held |= SUITM(s);
  int result = 1;
  for (int pass = 0; pass < 2 && result; pass++)
    for (u64 m = rm & (pass ? ~held : held); m && result;) {
      const int c = __builtin_ctzll(m);
      const u64 b = 1ULL << c;
      m ^= b;
      p->h[L] &= ~b;
      if (!second(x, p, L, c)) result = 0;
      p->h[L] |= b;
      if (x->aborted) return 0;
    }
  e->k0 = k0;
  e->k1 = k1 | STE_USED | (result ? STE_VAL : 0);
  return result;
}

// Position of a TcDeal in sooli play, in the solver's layout. Returns the
// number of cards already in the current trick (0..2) and fills them.
static int load(const TcDeal *d, SPos *p, int *L, int trick[2]) {
  int D = d->declarer, P = (D + 2) & 3, S = d->soolaaja;
  int pos = d->n_played % 3, leader = pos ? d->play_seat[d->n_played - pos] : d->cur;
  int seat_of[2] = {leader, leader == D ? P : D};
  p->h[0] = to_low(d->hand[seat_of[0]]);
  p->h[1] = to_low(d->hand[seat_of[1]]);
  p->h[2] = to_low(d->hand[S]);
  *L = 0;
  for (int i = 0; i < pos; i++) trick[i] = card_low(d->play_card[d->n_played - pos + i]);
  return pos;
}

static int solve_from(SCtx *x, SPos *p, int L, int pos, const int trick[2]) {
  if (pos == 0) return lead_node(x, p, L);
  if (pos == 1) return second(x, p, L, trick[0]);
  int a = trick[0], b = trick[1], led = a / 13, hi = a, winner = L;
  if (b / 13 == led && b > a) { hi = b; winner = 1 - L; }
  return third(x, p, L, led, hi, winner, (1ULL << a) | (1ULL << b));
}

// As tc_sooli_solve, but gives up after `budget` lead nodes (0 = no limit) and
// then returns -2. A result it does return is exact.
int tc_sooli_solve_budget(const TcDeal *d, long budget) {
  if (d->phase == TC_PH_DONE && d->soolaaja >= 0) return d->sooli_won;
  if (d->phase != TC_PH_SOOLI_PLAY) return -1;
  if (!stt_tls) tc_thread_owns(stt_tls = calloc((size_t)1 << STBITS, sizeof(STE)));
  SPos p;
  int L, trick[2];
  int pos = load(d, &p, &L, trick);
#ifdef TC_SOOLI_NODOM
  SCtx x = {stt_tls, 0, budget, 0, ((u64)1 << STBITS) - 1, 0};
#else
  SCtx x = {stt_tls, 0, budget, 0, ((u64)1 << STBITS) - 1, 1};
#endif
  int r = solve_from(&x, &p, L, pos, trick);
  nodes_tls += x.nodes;
#ifdef TC_HOT_PROF
  tc_hot_solve_nodes = x.nodes;
#endif
  return x.aborted ? -2 : r;
}

// Research (8 December 2026, searched sooli play; tuppi_browser.c): the same solve with a
// caller-owned table of 2^bits entries (tc_sooli_table_new / _clear), so that a budgeted
// solve's result (which depends on what the table already holds) is a function of the
// caller's own solves only, never of earlier solves on this thread.
void *tc_sooli_table_new(int bits) {
  if (bits < 8 || bits > 24) return NULL;
  return calloc((size_t)1 << bits, sizeof(STE));
}
void tc_sooli_table_clear(void *table, int bits) {
  if (table && bits >= 8 && bits <= 24) memset(table, 0, ((size_t)1 << bits) * sizeof(STE));
}
static int solve_table(const TcDeal *d, long budget, void *table, int bits, int dom) {
  if (d->phase == TC_PH_DONE && d->soolaaja >= 0) return d->sooli_won;
  if (d->phase != TC_PH_SOOLI_PLAY || !table || bits < 8 || bits > 24) return -1;
  SPos p;
  int L, trick[2];
  int pos = load(d, &p, &L, trick);
  SCtx x = {(STE *)table, 0, budget, 0, ((u64)1 << bits) - 1, dom};
  int r = solve_from(&x, &p, L, pos, trick);
#ifdef TC_HOT_PROF
  tc_hot_solve_nodes = x.nodes;
#endif
  return x.aborted ? -2 : r;
}
int tc_sooli_solve_table(const TcDeal *d, long budget, void *table, int bits) { return solve_table(d, budget, table, bits, 0); }
// Research (bench): the same with the dominance pruning on or off.
int tc_sooli_solve_table_dom(const TcDeal *d, long budget, void *table, int bits, int dom) {
  return solve_table(d, budget, table, bits, dom);
}

// 1 if the soolaaja survives the rest of the deal under perfect-information
// play, 0 if the RAMI pair can force a trick on them; -1 if not in sooli play.
int tc_sooli_solve(const TcDeal *d) { return tc_sooli_solve_budget(d, 0); }

// Solver values of the current actor's legal moves in sooli play: out[i] = 1
// if the soolaaja survives after actions[i]. Returns 0, or -1 if not in sooli
// play or an action is illegal.
int tc_sooli_move_values(const TcDeal *d, const int *actions, int k, int *out) {
  if (d->phase != TC_PH_SOOLI_PLAY) return -1;
  for (int i = 0; i < k; i++) {
    TcDeal c = *d;
    if (tc_apply(&c, actions[i]) != 0) return -1;
    out[i] = tc_sooli_solve(&c);
  }
  return 0;
}

// Finishes a deal in sooli play with its perfect-information result.
void tc_sooli_finish(TcDeal *d) {
  int safe = tc_sooli_solve(d);
  if (safe < 0 || d->phase == TC_PH_DONE) return;
  d->phase = TC_PH_DONE;
  d->sooli_won = (uint8_t)safe;
  d->winner_team = (int8_t)(safe ? (d->soolaaja & 1) : (d->declarer & 1));
  d->points = TC_SOOLI_POINTS;
  d->stolen = 0;
}

long tc_sooli_nodes(void) { long n = nodes_tls; nodes_tls = 0; return n; }
