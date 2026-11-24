/*
 * Native kernels for Laya's "native" and "accelerate" backends.
 *
 * Activations cross from Spinel as double arrays (Array<Float> storage) and
 * weights as the float32 buffers Laya::Matrix already holds. Matrix products
 * run in float32 (the precision of the weights); attention and the GELU gate
 * run in double, as the pure-Spinel kernels do.
 *
 *   impl 0  portable C: 4x4 register blocking over GCC/Clang vector types
 *           (NEON / SSE), output columns split across pthreads
 *   impl 1  Apple Accelerate cblas_sgemm (only when built with LAYA_ACCELERATE)
 *
 * Every output is one dot product summed in a fixed order inside one thread,
 * so the thread count never changes a result.
 */
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef LAYA_ACCELERATE
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#endif

typedef float v4 __attribute__((vector_size(16), aligned(4)));

static inline v4 ld(const float *p) {
  v4 v;
  memcpy(&v, p, sizeof v);
  return v;
}

static inline float hsum(v4 v) { return (v[0] + v[1]) + (v[2] + v[3]); }

long laya_kernels_version(void) { return 1; }

long laya_has_accelerate(void) {
#ifdef LAYA_ACCELERATE
  return 1;
#else
  return 0;
#endif
}

/* One output column o of row xr (tail paths). */
static float dot(const float *xr, const float *wr, long id) {
  v4 a = {0, 0, 0, 0};
  long k = 0;
  for (; k + 3 < id; k += 4) a += ld(xr + k) * ld(wr + k);
  float s = hsum(a);
  for (; k < id; k++) s += xr[k] * wr[k];
  return s;
}

/* y[r, o] for o in [o0, o1), all rows. y is n x od, row-major. */
static void gemm_block(const float *x, const float *w, float *y, long n, long id, long od, long o0,
                       long o1) {
  long o = o0;
  for (; o + 3 < o1; o += 4) {
    const float *w0 = w + o * id, *w1 = w0 + id, *w2 = w1 + id, *w3 = w2 + id;
    long r = 0;
    for (; r + 3 < n; r += 4) {
      const float *xa = x + r * id, *xb = xa + id, *xc = xb + id, *xd = xc + id;
      v4 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
      v4 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
      v4 c0 = {0}, c1 = {0}, c2 = {0}, c3 = {0};
      v4 d0 = {0}, d1 = {0}, d2 = {0}, d3 = {0};
      long k = 0;
      for (; k + 3 < id; k += 4) {
        v4 p0 = ld(w0 + k), p1 = ld(w1 + k), p2 = ld(w2 + k), p3 = ld(w3 + k);
        v4 xv = ld(xa + k);
        a0 += xv * p0; a1 += xv * p1; a2 += xv * p2; a3 += xv * p3;
        xv = ld(xb + k);
        b0 += xv * p0; b1 += xv * p1; b2 += xv * p2; b3 += xv * p3;
        xv = ld(xc + k);
        c0 += xv * p0; c1 += xv * p1; c2 += xv * p2; c3 += xv * p3;
        xv = ld(xd + k);
        d0 += xv * p0; d1 += xv * p1; d2 += xv * p2; d3 += xv * p3;
      }
      float s[16] = {hsum(a0), hsum(a1), hsum(a2), hsum(a3), hsum(b0), hsum(b1), hsum(b2), hsum(b3),
                     hsum(c0), hsum(c1), hsum(c2), hsum(c3), hsum(d0), hsum(d1), hsum(d2), hsum(d3)};
      for (; k < id; k++) {
        const float *xs[4] = {xa, xb, xc, xd};
        const float *ws[4] = {w0, w1, w2, w3};
        for (int i = 0; i < 4; i++)
          for (int j = 0; j < 4; j++) s[i * 4 + j] += xs[i][k] * ws[j][k];
      }
      for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) y[(r + i) * od + o + j] = s[i * 4 + j];
    }
    for (; r < n; r++) {
      const float *xr = x + r * id;
      y[r * od + o] = dot(xr, w0, id);
      y[r * od + o + 1] = dot(xr, w1, id);
      y[r * od + o + 2] = dot(xr, w2, id);
      y[r * od + o + 3] = dot(xr, w3, id);
    }
  }
  for (; o < o1; o++)
    for (long r = 0; r < n; r++) y[r * od + o] = dot(x + r * id, w + o * id, id);
}

typedef struct {
  const float *x, *w;
  float *y;
  long n, id, od, o0, o1;
} gemm_job;

static void *gemm_worker(void *arg) {
  gemm_job *j = (gemm_job *)arg;
  gemm_block(j->x, j->w, j->y, j->n, j->id, j->od, j->o0, j->o1);
  return NULL;
}

static void gemm_portable(const float *x, const float *w, float *y, long n, long id, long od,
                          long threads) {
  if (threads < 1) threads = 1;
  if (threads > 64) threads = 64;
  if (threads == 1 || od < 256) {
    gemm_block(x, w, y, n, id, od, 0, od);
    return;
  }
  long chunk = ((od / 4 + threads - 1) / threads) * 4;
  pthread_t tid[64];
  gemm_job jobs[64];
  int started[64];
  long t = 0;
  for (long o0 = 0; o0 < od; o0 += chunk, t++) {
    long o1 = o0 + chunk < od ? o0 + chunk : od;
    jobs[t] = (gemm_job){x, w, y, n, id, od, o0, o1};
    started[t] = pthread_create(&tid[t], NULL, gemm_worker, &jobs[t]) == 0;
    if (!started[t]) gemm_worker(&jobs[t]);
  }
  for (long i = 0; i < t; i++)
    if (started[i]) pthread_join(tid[i], NULL);
}

/*
 * y[n x od] = x[n x id] . W^T, W float32 od x id row-major.
 * Returns 0, or -1 for an implementation this build does not have.
 */
long laya_linear(long impl, const double *x, const float *w, double *y, long n, long id, long od,
                 long threads) {
#ifndef LAYA_ACCELERATE
  if (impl == 1) return -1;
#endif
  if (impl != 0 && impl != 1) return -1;
  float *xf = (float *)malloc(sizeof(float) * (size_t)(n * id));
  float *yf = (float *)malloc(sizeof(float) * (size_t)(n * od));
  if (!xf || !yf) {
    free(xf);
    free(yf);
    return -2;
  }
  for (long i = 0; i < n * id; i++) xf[i] = (float)x[i];
#ifdef LAYA_ACCELERATE
  if (impl == 1)
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (__LAPACK_int)n, (__LAPACK_int)od,
                (__LAPACK_int)id, 1.0f, xf, (__LAPACK_int)id, w, (__LAPACK_int)id, 0.0f, yf,
                (__LAPACK_int)od);
  else
#endif
    gemm_portable(xf, w, yf, n, id, od, threads);
  for (long i = 0; i < n * od; i++) y[i] = (double)yf[i];
  free(xf);
  free(yf);
  return 0;
}

/*
 * Multi-head self-attention over a packed n x 3d [q | k | v] projection, the
 * same algorithm as Laya::Kernels.attention. Applies RoPE to q and k in place
 * when use_rope is set (cos / sin: positions x head_dim/2). window < 0 attends
 * everywhere, otherwise only to |i - j| <= window. out is n x d and is
 * overwritten.
 */
void laya_attention(double *qkv, long n, long d, long heads, long window, const double *cos_t,
                    const double *sin_t, long use_rope, double *out) {
  long hd = d / heads, row = 3 * d, half = hd / 2;
  if (use_rope) {
    for (long p = 0; p < n; p++)
      for (long part = 0; part < 2; part++)
        for (long h = 0; h < heads; h++) {
          double *v = qkv + p * row + part * d + h * hd;
          const double *c = cos_t + p * half, *s = sin_t + p * half;
          for (long j = 0; j < half; j++) {
            double a = v[j], b = v[half + j];
            v[j] = a * c[j] - b * s[j];
            v[half + j] = b * c[j] + a * s[j];
          }
        }
  }
  double scale = 1.0 / sqrt((double)hd);
  double *scores = (double *)malloc(sizeof(double) * (size_t)(n > 0 ? n : 1));
  memset(out, 0, sizeof(double) * (size_t)(n * d));
  for (long h = 0; h < heads; h++)
    for (long i = 0; i < n; i++) {
      const double *q = qkv + i * row + h * hd;
      long lo = 0, hi = n - 1;
      if (window >= 0) {
        lo = i - window < 0 ? 0 : i - window;
        hi = i + window > n - 1 ? n - 1 : i + window;
      }
      double m = -INFINITY;
      for (long j = lo; j <= hi; j++) {
        const double *k = qkv + j * row + d + h * hd;
        double s = 0.0;
        for (long t = 0; t < hd; t++) s += q[t] * k[t];
        s *= scale;
        scores[j] = s;
        if (s > m) m = s;
      }
      double sum = 0.0;
      for (long j = lo; j <= hi; j++) {
        scores[j] = exp(scores[j] - m);
        sum += scores[j];
      }
      double *o = out + i * d + h * hd;
      for (long j = lo; j <= hi; j++) {
        double pj = scores[j] / sum;
        const double *v = qkv + j * row + 2 * d + h * hd;
        for (long t = 0; t < hd; t++) o[t] += pj * v[t];
      }
    }
  free(scores);
}

/* out[r, j] = gelu(wi[r, j]) * wi[r, inter + j]: ModernBERT's GeGLU gate. */
void laya_gelu_gate(const double *wi, long n, long inter, double *out) {
  const double r2 = 0.70710678118654752440;
  for (long r = 0; r < n; r++)
    for (long j = 0; j < inter; j++) {
      double v = wi[r * 2 * inter + j];
      out[r * inter + j] = 0.5 * v * (1.0 + erf(v * r2)) * wi[r * 2 * inter + inter + j];
    }
}
