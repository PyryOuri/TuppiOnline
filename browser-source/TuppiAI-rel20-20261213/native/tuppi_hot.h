/* Measurement-only counters for the hot-path investigation (2026-12-11,
 * audit_deliverables/tuppi_hotpath_20261211/opus). Compiled only with -DTC_HOT_PROF (which needs -DTC_SPEED_PROF
 * for the search tags) into a separate research library; every other build gets empty macros. Nothing here changes
 * a value, an rng or a batch; the shadow solves use their own table. */
#ifndef TUPPI_HOT_H
#define TUPPI_HOT_H
#include "tuppi_prof.h"

/* Seconds, per search tag. */
enum {
  HS_RES_OFFER,   /* resolve_sooli: offer decisions (observe + tc_sooli_policy) */
  HS_RES_GIVE,    /* give decisions */
  HS_RES_RETURN,  /* return decisions */
  HS_RES_PLAY,    /* heuristic sooli trick play loop */
  HS_RES_FINISH,  /* solver finish (tc_sooli_finish) */
  HS_OFF_PRE,     /* offer_need: prefilter */
  HS_OFF_SAMPLE,  /* offer_need: drawing the 8 worlds */
  HS_OFF_EXCH,    /* offer_need: offer_world (accept + give + return) */
  HS_OFF_SOLVE0,  /* offer_need: first-pass budgeted solves */
  HS_OFF_SOLVE1,  /* offer_need: second-pass full solves */
  HS_N
};
/* Counters, per search tag. Network counters per net kind k (0 other, 1 belief, 2 rollout): base + k * HN_N. */
enum {
  HK_RES_GAMES, HK_RES_OFFERS, HK_RES_GIVES, HK_RES_RETURNS, HK_RES_PLAYS, HK_RES_PLAYMOVES,
  HK_OFF_CALLS, HK_OFF_PREFAIL, HK_OFF_ACCEPT, HK_OFF_SOLVE0, HK_OFF_ABORT0, HK_OFF_SOLVE1, HK_OFF_EXCH,
  HK_OFF_NODES0, HK_OFF_NODES1, HK_OFF_DUPWORLD, HK_OFF_EXITEARLY,
  HK_SOLVE_ROOTREP,  /* solver roots (offer worlds) already seen in this game (64-bit position hash) */
  HK_N0
};
enum {
  HN_CALLS, HN_ROWS, HN_ACT, HN_DUP, HN_TRIE, HN_TRIE_PREV, HN_TRIE_PUB, HN_TRIE_PUB_PREV, HN_WIDTH_ROWS,
  HN_ROWS1, HN_PRIV, HN_N
};
#define HK_NET(k, x) (HK_N0 + (k) * HN_N + (x))
#define HK_N (HK_N0 + 3 * HN_N)

#ifdef TC_HOT_PROF
#ifndef TC_SPEED_PROF
#error "TC_HOT_PROF needs TC_SPEED_PROF (search tags)"
#endif
extern double tc_hot_s[SPT_NTAGS][HS_N];
extern long tc_hot_k[SPT_NTAGS][HK_N];
#define HOT_T(v) const double v = tc_sp_now()
#define HOT_ADD(c, v) (tc_hot_s[tc_sp_tag][c] += tc_sp_now() - (v))
#define HOT_CNT(k, n) (tc_hot_k[tc_sp_tag][k] += (long)(n))
#else
#define HOT_T(v) ((void)0)
#define HOT_ADD(c, v) ((void)0)
#define HOT_CNT(k, n) ((void)0)
#endif
#endif
