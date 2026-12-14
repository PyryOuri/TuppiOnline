// The ranked mode (Tasokoe): a personal level estimate against Heidi 2.0 with card luck removed by pre-played
// deals (audit_deliverables/tuppi_training_ranked_20261210/RANKED_MODE_PLAN_v2.md; pool and estimator:
// audit_deliverables/tuppi_ranked_pool_20261213, schema tuppi.ranked.pool.v1). Pure helpers shared by the engine
// (session.mjs RankedSession) and the client (app.mjs), so both bundles include this module.
//
// A pool deal i holds the 52 cards in dealt order, dealer, start score, score class, weight w = 1 / r_k of the
// importance-sampled start states, and K replicas: ctx[j-1] (the four seats' Heidi context words of replica j)
// and par[j-1] = [d0, pts0, score0 after, score1 after] of Heidi 2.0 in all four seats. The player gets a random
// unplayed deal and a random replica j: seats 1-3 are Heidi 2.0 from replica j's contexts (human mask {0}).
// D_i = the player's d0 - mean of par[k].d0 over k != j (IND, the pilot's selection); level = mean of w_i D_i;
// interval mean +- 1.96 sd(w D) / sqrt(n), descriptive (the player may look at any time).

// The pool shipped with this release (web/ranked/; the packager caches it for offline play). Replaced only
// together with its bot: a new pool starts a new result series (the old one is kept as the recovery copy).
// Pool: audit_deliverables/tuppi_ranked_pool_20261213 (seed 333683621, K 10, n 1,656 complete deals, verdict POOL_VALID:
// G1 replay, G2 native == WASM on runtime 02234444, G3 nulls); replayed exactly on this release's runtime by
// tests/check_pool_replay.mjs (36 games, traces / scores / contexts / d0).
export const rankedPool = {file: 'ranked/ranked_pool_heidi20_94d1f3f924e63964.json',
  sha256: '94d1f3f924e63964a69ac6c2115ae20f3f05a0676cc5712fec9dfff550fc302e', bytes: 2627855, bot: 'heidi20', test: false};
export const rankedSaveSchema = 'tuppi.browser.ranked.v1';
// Below this many deals the estimate is not shown as a level (plan section 4.3).
export const rankedMinimumDeals = 30;

// Team 0's match-win probability (tuppi_ai.equity.Equity.team0 on the runtime's equity.f64: 25 rows x 2,
// column 1 when team 0 deals) and a deal's change (Equity.delta0: the next deal is dealt by dealer + 1).
export function rankedTeam0(equity, score0, score1, dealer) {
  if (score0 >= 52) return 1;
  if (score1 >= 52) return 0;
  const row = score0 === 0 && score1 === 0 ? 0 : score0 > 0 ? Math.floor(score0 / 4) : 12 + Math.floor(score1 / 4);
  return equity[2 * row + (dealer % 2 === 0 ? 1 : 0)];
}
export function rankedDelta0(equity, before, after, dealer) {
  return rankedTeam0(equity, after[0], after[1], dealer + 1) - rankedTeam0(equity, before[0], before[1], dealer);
}

// A pool file's structural check (the engine also checks its SHA-256 against rankedPool).
export function rankedValidatePool(pool) {
  if (pool?.schema !== 'tuppi.ranked.pool.v1' || pool.bot !== 'heidi20' || !Number.isInteger(pool.K) || pool.K < 2 ||
      !Array.isArray(pool.deals) || pool.deals.length !== pool.n || pool.n < 1 || pool.config?.mode !== 7 ||
      JSON.stringify(pool.config?.humanSeats) !== '[0]')
    throw new Error('Tasokokeen jakopaketti on virheellinen.');
  pool.deals.forEach((deal, index) => {
    const cards = new Set(deal.cards);
    if (deal.i !== index || !Array.isArray(deal.cards) || deal.cards.length !== 52 || cards.size !== 52 ||
        deal.cards.some(c => !Number.isInteger(c) || c < 0 || c > 51) || ![0, 1, 2, 3].includes(deal.dealer) ||
        !Array.isArray(deal.score) || deal.score.length !== 2 || !(deal.w > 0) ||
        !Array.isArray(deal.ctx) || deal.ctx.length !== pool.K || !Array.isArray(deal.par) || deal.par.length !== pool.K ||
        deal.ctx.some(rows => rows.length !== 4 || rows.some(row => row.length !== 3)) ||
        deal.par.some(row => row.length !== 4 || !Number.isFinite(row[0])))
      throw new Error('Tasokokeen jakopaketti on virheellinen.');
  });
  return pool;
}

// The player's D on deal i with replica j (1-based) and the player's own equity change d0.
export function rankedDifference(deal, j, d0) {
  const others = deal.par.filter((_, k) => k !== j - 1).map(row => row[0]);
  const par = others.reduce((sum, value) => sum + value, 0) / others.length;
  return {par, difference: d0 - par};
}

// The running estimate over the results since the last reset (results[k].w, .difference).
export function rankedEstimate(results, since = 0) {
  const values = results.slice(since).map(result => result.w * result.difference);
  const n = values.length;
  if (!n) return {n, level: null, se: null, low: null, high: null, enough: false};
  const level = values.reduce((sum, value) => sum + value, 0) / n;
  const variance = n > 1 ? values.reduce((sum, value) => sum + (value - level) ** 2, 0) / (n - 1) : null;
  const se = variance === null ? null : Math.sqrt(variance / n);
  return {n, level, se, low: se === null ? null : level - 1.96 * se, high: se === null ? null : level + 1.96 * se,
    enough: n >= rankedMinimumDeals};
}

// Percentage points with a sign, Finnish decimal comma (estimate display).
export function rankedPoints(value) {
  if (value === null || value === undefined) return '–';
  const text = Math.abs(value * 100).toFixed(2).replace('.', ',');
  return `${value < -0.000005 ? '−' : value > 0.000005 ? '+' : '±'}${text}`;
}
