/* Measurement-only profile of the search (speed work 2026-12-11, audit_deliverables/tuppi_speed_20261211/core).
 * Compiled only with -DTC_SPEED_PROF into a separate research library (tools/speedcore/build_prof.sh,
 * libtuppi_prof.dylib); every other build gets empty macros, so the measured libraries are unchanged.
 * Timers are wall clock (CLOCK_UPTIME_RAW) and are meant for the serial research harness (parallel loops off,
 * one belief lane), where wall time of a section = its CPU time. Nested sections overlap by design (a search's
 * total contains its draw, scoring and play-outs); tables report shares of the enclosing total. Counters never
 * change a value, an rng or a batch. */
#ifndef TUPPI_PROF_H
#define TUPPI_PROF_H

/* Tags: which decision-level search the time belongs to (set by tuppi_browser.c). */
enum { SPT_OTHER, SPT_BID, SPT_SYM1, SPT_SYM2, SPT_SYM3, SPT_H5, SPT_W256, SPT_OFFER, SPT_SPLAY, SPT_EARLY,
       SPT_NTAGS };
/* Components (seconds). */
enum {
  SPC_SEARCH,    /* search_core total */
  SPC_DRAW,      /* drawing candidates / worlds (tc_sample_world_sooli loops) */
  SPC_CDRAW,     /* of which constrained (showing-fallback) draws */
  SPC_BSCORE,    /* belief scoring total (history replay + network + factors + key bookkeeping) */
  SPC_REPLAY,    /* history replay rows (tc_history_rows / _when) */
  SPC_BNET1,     /* belief network: first layer */
  SPC_BNET2,     /* belief network: blocks + head (layer norm, GEMMs) */
  SPC_RESAMPLE,  /* systematic resampling */
  SPC_SETUP,     /* world copies into the slots, root actions */
  SPC_PLAYOUT,   /* play_out total */
  SPC_ENC,       /* rollouts: legal + observe + encode */
  SPC_RNET1,     /* rollouts: first layer */
  SPC_RNET2,     /* rollouts: blocks + head */
  SPC_APPLY,     /* rollouts: argmax + apply + record */
  SPC_TAIL,      /* exact tail (buckets / DD) */
  SPC_SOOLI,     /* sooli resolution inside rollouts */
  SPC_ONET1,     /* other network calls (anchor etc.): first layer */
  SPC_ONET2,     /* other network calls: rest */
  SPC_DECIDE,    /* tb decision total (choose entry), per tag of the decision */
  SPC_SCAN,      /* first layer: finding the active features (all networks; inside the *NET1 times) */
  SPC_SCANR,     /* of which rollout rows */
  SPC_N
};
/* Counters. */
enum {
  SPK_SEARCHES, SPK_DRAWN, SPK_DISTINCT, SPK_SLOTS, SPK_NETROWS, SPK_FORCED, SPK_FLATROWS, SPK_FLATFORCED,
  SPK_FLATROOT, SPK_CDRAWS, SPK_BROWS, SPK_DECISIONS, SPK_CAND, SPK_CDEC, SPK_KEYS, SPK_KEYHITS, SPK_SRCHITS, SPK_KPATH, SPK_KPATHKEYS, SPK_KCUSE, SPK_KCHIT, SPK_N
};

#ifdef TC_SPEED_PROF
#include <time.h>
extern double tc_sp_s[SPT_NTAGS][SPC_N];
extern long tc_sp_k[SPT_NTAGS][SPK_N];
extern int tc_sp_tag, tc_sp_net;
static inline double tc_sp_now(void) { return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9; }
#define SP_T(v) const double v = tc_sp_now()
#define SP_ADD(c, v) (tc_sp_s[tc_sp_tag][c] += tc_sp_now() - (v))
#define SP_CNT(k, n) (tc_sp_k[tc_sp_tag][k] += (long)(n))
#define SP_NET(x) (tc_sp_net = (x))
#define SP_ON 1
#else
#define SP_T(v) ((void)0)
#define SP_ADD(c, v) ((void)0)
#define SP_CNT(k, n) ((void)0)
#define SP_NET(x) ((void)0)
#define SP_ON 0
#endif
#endif
