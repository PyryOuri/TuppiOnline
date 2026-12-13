// Native forward pass of tuppi_ai.model.QNet, for rollouts without Python.
//
// QNet: h = relu(W_in x + b_in); for each block: h += fc2(relu(fc1(LN(h))));
// out = W_out relu(LN(h)) + b_out. Inputs are 0/1 features, so the first layer
// is a sum of weight columns over active features. Dense layers use
// Accelerate's sgemm. Results match PyTorch to float rounding, not bitwise.
#include "tuppi_matrix.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "tuppi_core.h"
#include "tuppi_mlp.h"
#include "tuppi_prof.h"
#include "tuppi_hot.h"

#define MAX_BLOCKS 8

struct TcMlpS {
  int in_dim, width, blocks, out_dim, encoder;
  float *w_in_t;  // W_in, tile-major (see first_layer / w_in_index)
  float *b_in;
  float *ln_g[MAX_BLOCKS], *ln_b[MAX_BLOCKS];
  float *w1[MAX_BLOCKS], *b1[MAX_BLOCKS], *w2[MAX_BLOCKS], *b2[MAX_BLOCKS];
  float *lnf_g, *lnf_b, *w_out, *b_out;  // w_out: [out_dim][width]
};

#ifndef TILE
#define TILE 32
#endif
// Position of W_in[r][j] (output r, feature j) in the tile-major w_in_t.
static inline size_t w_in_index(int W, int D, int r, int j) {
  const int full = W / TILE * TILE;
  if (r < full) return ((size_t)(r / TILE) * D + j) * TILE + r % TILE;
  return (size_t)full * D + (size_t)j * (W - full) + (r - full);
}

static float *copy_floats(const float *src, size_t n) {
  float *d = malloc(sizeof(float) * n);
  memcpy(d, src, sizeof(float) * n);
  return d;
}

static float *copy_matrix(const float *src, int rows, int cols) {
#ifdef TC_PORTABLE
  /* Pack output columns contiguously for scalar and SIMD kernels. */
  float *out = malloc(sizeof(float) * (size_t)rows * cols);
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < cols; ++c) out[(size_t)c * rows + r] = src[(size_t)r * cols + c];
  return out;
#else
  return copy_floats(src, (size_t)rows * cols);
#endif
}

// `params` holds, in order: W_in [width][in_dim], b_in, then per block
// LN gamma, LN beta, W1 [width][width], b1, W2, b2, then final LN gamma, beta,
// W_out [out_dim][width], b_out - exactly the PyTorch state_dict layout.
TcMlp *tc_mlp_new(int in_dim, int width, int blocks, int out_dim, int encoder, const float *params) {
  if (blocks > MAX_BLOCKS || in_dim > 2048) return NULL;  // feature indices are listed as int16
  TcMlp *m = calloc(1, sizeof *m);
  m->in_dim = in_dim; m->width = width; m->blocks = blocks; m->out_dim = out_dim; m->encoder = encoder;
  const float *p = params;
  m->w_in_t = malloc(sizeof(float) * (size_t)in_dim * width);
  for (int r = 0; r < width; r++)
    for (int j = 0; j < in_dim; j++) m->w_in_t[w_in_index(width, in_dim, r, j)] = p[(size_t)r * in_dim + j];
  p += (size_t)width * in_dim;
  m->b_in = copy_floats(p, width); p += width;
  for (int b = 0; b < blocks; b++) {
    m->ln_g[b] = copy_floats(p, width); p += width;
    m->ln_b[b] = copy_floats(p, width); p += width;
    m->w1[b] = copy_matrix(p, width, width); p += (size_t)width * width;
    m->b1[b] = copy_floats(p, width); p += width;
    m->w2[b] = copy_matrix(p, width, width); p += (size_t)width * width;
    m->b2[b] = copy_floats(p, width); p += width;
  }
  m->lnf_g = copy_floats(p, width); p += width;
  m->lnf_b = copy_floats(p, width); p += width;
  m->w_out = copy_matrix(p, out_dim, width); p += (size_t)out_dim * width;
  m->b_out = copy_floats(p, out_dim);
  return m;
}

void tc_mlp_free(TcMlp *m) {
  if (!m) return;
  free(m->w_in_t); free(m->b_in);
  for (int b = 0; b < m->blocks; b++) {
    free(m->ln_g[b]); free(m->ln_b[b]); free(m->w1[b]); free(m->b1[b]); free(m->w2[b]); free(m->b2[b]);
  }
  free(m->lnf_g); free(m->lnf_b); free(m->w_out); free(m->b_out);
  free(m);
}

int tc_mlp_encoder(const TcMlp *m) { return m->encoder; }

static void layer_norm_row(const float *xr, float *yr, int width, const float *g, const float *b) {
  double mean = 0.0, var = 0.0;
  for (int i = 0; i < width; i++) mean += xr[i];
  mean /= width;
  for (int i = 0; i < width; i++) { double d = xr[i] - mean; var += d * d; }
  var /= width;
  float inv = (float)(1.0 / sqrt(var + 1e-5));
  float mu = (float)mean;
  for (int i = 0; i < width; i++) yr[i] = (xr[i] - mu) * inv * g[i] + b[i];
}

// Four rows at a time: each row's double-precision sums run in exactly the
// same order as layer_norm_row (so the result is bitwise the same), but the
// four independent dependency chains overlap instead of waiting on each other.
static void layer_norm(const float *x, float *y, int rows, int width, const float *g, const float *b) {
  int r = 0;
  for (; r + 4 <= rows; r += 4) {
    const float *x0 = x + (size_t)r * width, *x1 = x0 + width, *x2 = x1 + width, *x3 = x2 + width;
    double m0 = 0.0, m1 = 0.0, m2 = 0.0, m3 = 0.0;
    for (int i = 0; i < width; i++) { m0 += x0[i]; m1 += x1[i]; m2 += x2[i]; m3 += x3[i]; }
    m0 /= width; m1 /= width; m2 /= width; m3 /= width;
    double v0 = 0.0, v1 = 0.0, v2 = 0.0, v3 = 0.0;
    for (int i = 0; i < width; i++) {
      double d0 = x0[i] - m0, d1 = x1[i] - m1, d2 = x2[i] - m2, d3 = x3[i] - m3;
      v0 += d0 * d0; v1 += d1 * d1; v2 += d2 * d2; v3 += d3 * d3;
    }
    const double mean[4] = {m0, m1, m2, m3}, var[4] = {v0 / width, v1 / width, v2 / width, v3 / width};
    for (int k = 0; k < 4; k++) {
      const float *xr = x + (size_t)(r + k) * width;
      float *yr = y + (size_t)(r + k) * width;
      float inv = (float)(1.0 / sqrt(var[k] + 1e-5));
      float mu = (float)mean[k];
      for (int i = 0; i < width; i++) yr[i] = (xr[i] - mu) * inv * g[i] + b[i];
    }
  }
  for (; r < rows; r++) layer_norm_row(x + (size_t)r * width, y + (size_t)r * width, width, g, b);
}

// First layer of one row: b_in plus the weight columns of the active (1)
// features, added in increasing feature order - the order of the plain loop,
// so the sums are bitwise the same - then ReLU. The sum is kept in registers
// one 32-wide tile at a time instead of re-reading and re-writing the whole row
// per feature.
//
// The active (nonzero) features are listed without a branch per byte (speed
// work 2026-12-11; exact: the same list in the same order as testing the bytes
// one by one, so every backend gives the same bits as before): for a nonzero
// word, the high bit of every nonzero byte (no carry crosses a byte:
// (b & 0x7F) + 0x7F <= 0xFE), then those bytes in increasing order
// (little-endian load: byte t is bits 8t..8t+7). Measured in Heidi 1.7 games,
// this per-word form beat a 64-byte mask-and-flatten form on the belief rows.
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "active_features reads feature bytes as little-endian words"
#endif
// Lists the active (nonzero) features of one row in increasing order; returns the count. Two branch-light passes
// (hot-path investigation 2026-12-11; same list as the byte-by-byte test, pure integer code, so exact everywhere):
// per 64 bytes a bitset of the nonzero bytes (per 8-byte word the high bit of every nonzero byte, no carry crosses a
// byte as (b & 0x7F) + 0x7F <= 0xFE, gathered into 8 contiguous bits by one multiply), then the set bits in order.
static int active_features(const uint8_t *fr, int D, int16_t *active) {
  uint64_t bits[32];
  int nw = 0, j = 0, na = 0;
  for (; j + 64 <= D && nw < 32; j += 64) {
    uint64_t m = 0;
    for (int b = 0; b < 8; b++) {
      uint64_t word;
      memcpy(&word, fr + j + 8 * b, 8);
      const uint64_t nz = (((word & 0x7F7F7F7F7F7F7F7FULL) + 0x7F7F7F7F7F7F7F7FULL) | word) & 0x8080808080808080ULL;
      m |= ((nz >> 7) * 0x0102040810204080ULL >> 56) << (8 * b);
    }
    bits[nw++] = m;
  }
  for (int w = 0; w < nw; w++)
    for (uint64_t m = bits[w]; m; m &= m - 1) active[na++] = (int16_t)(64 * w + __builtin_ctzll(m));
  for (; j < D; j++) if (fr[j]) active[na++] = (int16_t)j;
  return na;
}

// First layer of a whole call (hot-path investigation 2026-12-11, exact on every backend): every output is still
// b_in plus the weight columns of its row's active features in increasing feature order, then ReLU - the same float
// adds in the same order as the per-row loop before, so the bits are the same. What changed is only the memory
// order: the weights are stored tile-major (w_in_t: per 32-wide output tile, a [in_dim][32] slab, 128 contiguous
// bytes per feature, instead of [in_dim][width] rows whose 1 KB stride (width 256) piles every feature's tile into
// the same few L1 sets), and the loop runs tile by tile over all rows of the call, so one tile's slab stays in cache
// while the call's rows (which share most of their active features) read it.
static void first_layer(const TcMlp *m, const uint8_t *feat, int rows, float *h) {
  const int W = m->width, D = m->in_dim, full = W / TILE * TILE;
  int16_t *act = malloc(sizeof(int16_t) * ((size_t)rows * D + 1));
  int *off = malloc(sizeof(int) * ((size_t)rows + 1));
#ifdef TC_SPEED_PROF_SCAN
  SP_T(sp_sc);
#endif
  int total = 0;
  for (int r = 0; r < rows; r++) { off[r] = total; total += active_features(feat + (size_t)r * D, D, act + total); }
  off[rows] = total;
#ifdef TC_SPEED_PROF_SCAN
  { const double sp_dt = tc_sp_now() - sp_sc; tc_sp_s[tc_sp_tag][SPC_SCAN] += sp_dt;
    if (tc_sp_net == 2) tc_sp_s[tc_sp_tag][SPC_SCANR] += sp_dt; }
#endif
  for (int i0 = 0; i0 < full; i0 += TILE) {
    const float *slab = m->w_in_t + (size_t)i0 * D;  // tile i0 / TILE: [D][TILE]
    for (int r = 0; r < rows; r++) {
      float acc[TILE];
      memcpy(acc, m->b_in + i0, sizeof acc);
      const int16_t *a = act + off[r], *e = act + off[r + 1];
      for (; a < e; a++) {
        const float *col = slab + (size_t)*a * TILE;
        for (int t = 0; t < TILE; t++) acc[t] += col[t];
      }
      float *hr = h + (size_t)r * W + i0;
      for (int t = 0; t < TILE; t++) hr[t] = acc[t] < 0 ? 0 : acc[t];
    }
  }
  if (full < W) {  // remainder outputs: a [D][W - full] block after the tiles
    const int rem = W - full;
    const float *blk = m->w_in_t + (size_t)full * D;
    for (int r = 0; r < rows; r++)
      for (int i = 0; i < rem; i++) {
        float v = m->b_in[full + i];
        for (int k = off[r]; k < off[r + 1]; k++) v += blk[(size_t)act[k] * rem + i];
        h[(size_t)r * W + full + i] = v < 0 ? 0 : v;
      }
  }
  free(act); free(off);
}

#ifdef TC_HOT_PROF
// ---------------------------------------------------------------- hot-path measurement (TC_HOT_PROF only)
#include <stdio.h>
double tc_hot_s[SPT_NTAGS][HS_N];
long tc_hot_k[SPT_NTAGS][HK_N];
int tc_hot_prof(double *s, long *k, int reset) {
  if (s) memcpy(s, tc_hot_s, sizeof tc_hot_s);
  if (k) memcpy(k, tc_hot_k, sizeof tc_hot_k);
  if (reset) { memset(tc_hot_s, 0, sizeof tc_hot_s); memset(tc_hot_k, 0, sizeof tc_hot_k); }
  return SPT_NTAGS * 1000000 + HS_N * 1000 + HK_N;
}
typedef struct { const int16_t *a; int n; } HList;
static int hl_cmp(const void *x, const void *y) {
  const HList *p = x, *q = y;
  int n = p->n < q->n ? p->n : q->n;
  for (int i = 0; i < n; i++) if (p->a[i] != q->a[i]) return p->a[i] < q->a[i] ? -1 : 1;
  return p->n < q->n ? -1 : p->n > q->n;
}
static int hl_lcp(const HList *p, const HList *q) {
  int n = p->n < q->n ? p->n : q->n, i = 0;
  while (i < n && p->a[i] == q->a[i]) i++;
  return i;
}
// Distinct prefix nodes of a set of lists (= column adds an ideal shared-prefix cache would do).
static long hl_nodes(HList *l, int n) {
  qsort(l, (size_t)n, sizeof *l, hl_cmp);
  long t = 0;
  for (int i = 0; i < n; i++) t += l[i].n - (i ? hl_lcp(&l[i], &l[i - 1]) : 0);
  return t;
}
static int hot_private(int f) { return f < 52 || (f >= 1076 && f < 1128); }
// Previous call's lists per net kind (rollout chunks: the same games' previous ply).
static int16_t *hot_prev[3][2];
static int hot_prev_rows[3], hot_prev_len[3][2];
static long hot_calls_all[3];
static FILE *hot_dump;
static int hot_dump_every = -1;
static void hot_net_stats(const TcMlp *m, const uint8_t *feat, int rows) {
  const int kind = tc_sp_net >= 0 && tc_sp_net <= 2 ? tc_sp_net : 0, D = m->in_dim, W = m->width;
  int16_t *L = malloc(sizeof(int16_t) * (size_t)rows * D), *P = malloc(sizeof(int16_t) * (size_t)rows * D);
  int *na = malloc(sizeof(int) * (size_t)rows);
  long act = 0, priv = 0;
  for (int r = 0; r < rows; r++) {
    const uint8_t *fr = feat + (size_t)r * D;
    int n = 0, np = 0;
    for (int j = 0; j < D; j++) if (fr[j]) L[(size_t)r * D + n++] = (int16_t)j;
    for (int j = 0; j < D; j++) if (fr[j] && !hot_private(j)) P[(size_t)r * D + np++] = (int16_t)j;
    for (int j = 0; j < D; j++) if (fr[j] && hot_private(j)) P[(size_t)r * D + np++] = (int16_t)j;
    na[r] = n; act += n;
    for (int j = 0; j < D; j++) priv += fr[j] && hot_private(j);
  }
  HList *h = malloc(sizeof(HList) * (size_t)(rows + hot_prev_rows[kind] + 1));
  long dup = 0;
  for (int r = 0; r < rows; r++) h[r] = (HList){L + (size_t)r * D, na[r]};
  long nodes = hl_nodes(h, rows);
  for (int r = 1; r < rows; r++) dup += hl_cmp(&h[r], &h[r - 1]) == 0;
  for (int r = 0; r < rows; r++) h[r] = (HList){P + (size_t)r * D, na[r]};
  long nodes_pub = hl_nodes(h, rows);
  long nodes_prev = nodes, nodes_pub_prev = nodes_pub;
  if (hot_prev_rows[kind] && hot_prev_len[kind][0]) {
    // union with the previous call's rows: nodes(union) - nodes(previous)
    for (int v = 0; v < 2; v++) {
      const int16_t *pb = hot_prev[kind][v];
      int n = 0, off = 0;
      HList *u = malloc(sizeof(HList) * (size_t)(rows + hot_prev_rows[kind]));
      for (int r = 0; r < rows; r++) u[n++] = (HList){(v ? P : L) + (size_t)r * D, na[r]};
      for (int r = 0; r < hot_prev_rows[kind]; r++) { int len = pb[off]; u[n++] = (HList){pb + off + 1, len}; off += len + 1; }
      long all = hl_nodes(u, n);
      long prev_only;
      HList *pu = malloc(sizeof(HList) * (size_t)hot_prev_rows[kind]);
      off = 0;
      for (int r = 0; r < hot_prev_rows[kind]; r++) { int len = pb[off]; pu[r] = (HList){pb + off + 1, len}; off += len + 1; }
      prev_only = hl_nodes(pu, hot_prev_rows[kind]);
      if (v) nodes_pub_prev = all - prev_only; else nodes_prev = all - prev_only;
      free(u); free(pu);
    }
  }
  // keep this call's lists
  for (int v = 0; v < 2; v++) {
    free(hot_prev[kind][v]);
    int16_t *b = malloc(sizeof(int16_t) * ((size_t)act + rows + 1)), *w = b;
    for (int r = 0; r < rows; r++) { *w++ = (int16_t)na[r]; memcpy(w, (v ? P : L) + (size_t)r * D, sizeof(int16_t) * na[r]); w += na[r]; }
    hot_prev[kind][v] = b; hot_prev_len[kind][v] = (int)act;
  }
  hot_prev_rows[kind] = rows;
  if (hot_dump_every < 0) {
    const char *path = getenv("TC_HOT_DUMP"), *every = getenv("TC_HOT_DUMP_EVERY");
    hot_dump_every = every ? atoi(every) : 0;
    if (path && hot_dump_every > 0) hot_dump = fopen(path, "wb");
  }
  if (hot_dump && hot_calls_all[kind] % hot_dump_every == 0) {
    int32_t hdr[5] = {0x484f5431, kind, W, D, rows};
    fwrite(hdr, sizeof hdr, 1, hot_dump);
    for (int r = 0; r < rows; r++) { int16_t n = (int16_t)na[r]; fwrite(&n, 2, 1, hot_dump); fwrite(L + (size_t)r * D, 2, (size_t)na[r], hot_dump); }
  }
  hot_calls_all[kind]++;
  long *k = tc_hot_k[tc_sp_tag];
  k[HK_NET(kind, HN_CALLS)]++; k[HK_NET(kind, HN_ROWS)] += rows; k[HK_NET(kind, HN_ACT)] += act;
  k[HK_NET(kind, HN_DUP)] += dup; k[HK_NET(kind, HN_TRIE)] += nodes; k[HK_NET(kind, HN_TRIE_PREV)] += nodes_prev;
  k[HK_NET(kind, HN_TRIE_PUB)] += nodes_pub; k[HK_NET(kind, HN_TRIE_PUB_PREV)] += nodes_pub_prev;
  k[HK_NET(kind, HN_WIDTH_ROWS)] += (long)W * rows; k[HK_NET(kind, HN_ROWS1)] += rows == 1;
  k[HK_NET(kind, HN_PRIV)] += priv;
  free(L); free(P); free(na); free(h);
}
#endif

// One-row padding (speed work 2026-12-11; tuppi_speed_differential_20261014/HANDOFF.md item 1). Accelerate
// takes another kernel for a one-row sgemm, whose rounding differs (up to 6.1e-5) from the kernel of every
// batch of 2..2048 rows, in which each row's output is bitwise a function of that row alone. A one-row call
// therefore runs as a two-row batch (the row twice) and keeps row 0, so every row's output is the same for
// any batch shape: batching changes (chunk remainders, compaction, repeated-world reuse) stay exact. The
// portable kernels (WASM, hosted --blas/--portable builds) are unchanged.
// OFF unless built with -DTC_PAD_ONE_ROW (Accelerate builds only): measured on Heidi 1.7 (null trace 0c1712cd...
// and every search value unchanged, reuse off and on), but the root's one-row anchor forward changes by up to
// 1.1e-6 (the coach's display priors, reference/coach/training-reference-*.json), so the default build keeps
// the unpadded arithmetic; audit_deliverables/tuppi_speed_20261211.
#if defined(TC_PAD_ONE_ROW) && defined(TC_PORTABLE)
#undef TC_PAD_ONE_ROW
#endif

#ifdef TC_PAD_ONE_ROW
static void mlp_forward_rows(const TcMlp *m, const uint8_t *feat, int rows, float *out);
static void mlp_forward_h0_rows(const TcMlp *m, const float *h0, int rows, float *out);

// out[rows][out_dim] for 0/1 features feat[rows][in_dim] (uint8).
void tc_mlp_forward(const TcMlp *m, const uint8_t *feat, int rows, float *out) {
  if (rows == 1) {
    uint8_t *f2 = malloc((size_t)2 * m->in_dim);
    float *o2 = malloc(sizeof(float) * (size_t)2 * m->out_dim);
    memcpy(f2, feat, (size_t)m->in_dim);
    memcpy(f2 + m->in_dim, feat, (size_t)m->in_dim);
    mlp_forward_rows(m, f2, 2, o2);
    memcpy(out, o2, sizeof(float) * (size_t)m->out_dim);
    free(f2); free(o2);
    return;
  }
  mlp_forward_rows(m, feat, rows, out);
}

// As tc_mlp_forward, from given first-layer pre-activations h0[rows][width].
void tc_mlp_forward_h0(const TcMlp *m, const float *h0, int rows, float *out) {
  if (rows == 1) {
    float *h2 = malloc(sizeof(float) * (size_t)2 * m->width);
    float *o2 = malloc(sizeof(float) * (size_t)2 * m->out_dim);
    memcpy(h2, h0, sizeof(float) * (size_t)m->width);
    memcpy(h2 + m->width, h0, sizeof(float) * (size_t)m->width);
    mlp_forward_h0_rows(m, h2, 2, o2);
    memcpy(out, o2, sizeof(float) * (size_t)m->out_dim);
    free(h2); free(o2);
    return;
  }
  mlp_forward_h0_rows(m, h0, rows, out);
}
#define TC_FORWARD static void mlp_forward_rows
#define TC_FORWARD_H0 static void mlp_forward_h0_rows
#else
// out[rows][out_dim] for 0/1 features feat[rows][in_dim] (uint8).
#define TC_FORWARD void tc_mlp_forward
// As tc_mlp_forward, from given first-layer pre-activations h0[rows][width].
#define TC_FORWARD_H0 void tc_mlp_forward_h0
#endif

TC_FORWARD(const TcMlp *m, const uint8_t *feat, int rows, float *out) {
  const int W = m->width;
  float *h = malloc(sizeof(float) * (size_t)rows * W);
  float *t = malloc(sizeof(float) * (size_t)rows * W);
  float *u = malloc(sizeof(float) * (size_t)rows * W);
#ifdef TC_HOT_PROF
  hot_net_stats(m, feat, rows);
#endif
  SP_T(sp_f1);
  first_layer(m, feat, rows, h);
#ifdef TC_SPEED_PROF
  const int sp_c1 = tc_sp_net == 1 ? SPC_BNET1 : tc_sp_net == 2 ? SPC_RNET1 : SPC_ONET1;
  SP_ADD(sp_c1, sp_f1);
  SP_T(sp_f2);
#endif
  for (int b = 0; b < m->blocks; b++) {
    layer_norm(h, t, rows, W, m->ln_g[b], m->ln_b[b]);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, W, W, 1.0f, t, W, m->w1[b], W, 0.0f, u, W);
    for (int r = 0; r < rows; r++) {
      float *ur = u + (size_t)r * W;
      for (int i = 0; i < W; i++) { float v = ur[i] + m->b1[b][i]; ur[i] = v > 0 ? v : 0; }
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, W, W, 1.0f, u, W, m->w2[b], W, 0.0f, t, W);
    for (int r = 0; r < rows; r++) {
      float *hr = h + (size_t)r * W, *tr = t + (size_t)r * W;
      for (int i = 0; i < W; i++) hr[i] += tr[i] + m->b2[b][i];
    }
  }
  layer_norm(h, t, rows, W, m->lnf_g, m->lnf_b);
  // Store every result so SIMD needs no per-lane conditional store. The
  // comparison keeps the reference's signed-zero and unordered-value semantics.
  for (size_t i = 0; i < (size_t)rows * W; i++) t[i] = t[i] < 0 ? 0 : t[i];
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, m->out_dim, W, 1.0f, t, W, m->w_out, W, 0.0f,
              out, m->out_dim);
  for (int r = 0; r < rows; r++)
    for (int i = 0; i < m->out_dim; i++) out[(size_t)r * m->out_dim + i] += m->b_out[i];
  free(h); free(t); free(u);
#ifdef TC_SPEED_PROF
  SP_ADD(sp_c1 + 1, sp_f2);
#endif
}

// ------------------------------------------------ incremental first layer
// For self-play rollouts (tuppi_env.c, tc_env_set_incremental): the caller
// keeps each seat's first-layer pre-activation and updates it by the columns
// of the features that changed. Not bitwise equal to tc_mlp_forward (the sums
// run in another order); never used by the search's exact path.
int tc_mlp_width(const TcMlp *m) { return m->width; }
int tc_mlp_in_dim(const TcMlp *m) { return m->in_dim; }
void tc_mlp_h0_init(const TcMlp *m, float *h) { memcpy(h, m->b_in, sizeof(float) * (size_t)m->width); }
void tc_mlp_h0_add(const TcMlp *m, float *h, int feature, float sign) {
  const int W = m->width, D = m->in_dim, full = W / TILE * TILE;
  for (int i0 = 0; i0 < full; i0 += TILE) {  // tile-major w_in_t: the feature's 32 contiguous weights per tile
    const float *col = m->w_in_t + (size_t)i0 * D + (size_t)feature * TILE;
    for (int t = 0; t < TILE; t++) h[i0 + t] += sign * col[t];
  }
  for (int i = full; i < W; i++) h[i] += sign * m->w_in_t[w_in_index(W, D, i, feature)];
}

TC_FORWARD_H0(const TcMlp *m, const float *h0, int rows, float *out) {
  const int W = m->width;
  float *h = malloc(sizeof(float) * (size_t)rows * W);
  float *t = malloc(sizeof(float) * (size_t)rows * W);
  float *u = malloc(sizeof(float) * (size_t)rows * W);
  for (size_t i = 0; i < (size_t)rows * W; i++) h[i] = h0[i] < 0 ? 0 : h0[i];
  for (int b = 0; b < m->blocks; b++) {
    layer_norm(h, t, rows, W, m->ln_g[b], m->ln_b[b]);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, W, W, 1.0f, t, W, m->w1[b], W, 0.0f, u, W);
    for (int r = 0; r < rows; r++) {
      float *ur = u + (size_t)r * W;
      for (int i = 0; i < W; i++) { float v = ur[i] + m->b1[b][i]; ur[i] = v > 0 ? v : 0; }
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, W, W, 1.0f, u, W, m->w2[b], W, 0.0f, t, W);
    for (int r = 0; r < rows; r++) {
      float *hr = h + (size_t)r * W, *tr = t + (size_t)r * W;
      for (int i = 0; i < W; i++) hr[i] += tr[i] + m->b2[b][i];
    }
  }
  layer_norm(h, t, rows, W, m->lnf_g, m->lnf_b);
  for (size_t i = 0; i < (size_t)rows * W; i++) if (t[i] < 0) t[i] = 0;
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, m->out_dim, W, 1.0f, t, W, m->w_out, W, 0.0f,
              out, m->out_dim);
  for (int r = 0; r < rows; r++)
    for (int i = 0; i < m->out_dim; i++) out[(size_t)r * m->out_dim + i] += m->b_out[i];
  free(h); free(t); free(u);
}
