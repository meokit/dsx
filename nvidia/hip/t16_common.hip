// gfx1151 T16 single-row experts. SERVE uses stored tiles and per-expert
// pointers. The standalone probe can also exercise transposed weights and FP16
// decoding.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <hip/hip_runtime.h>
#include <vector>
using namespace std;
using u = unsigned;
using h = _Float16;
constexpr int D = 5120, I = 2304, P = 48;
#define CK(x)                                                                  \
  do {                                                                         \
    hipError_t r_ = (x);                                                       \
    if (r_) {                                                                  \
      fprintf(stderr, "%s %s\n", #x, hipGetErrorString(r_));                   \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)
template <class T> T *alloc(size_t n) {
  T *p;
  CK(hipMalloc(&p, n * sizeof(T)));
  return p;
}
__host__ __device__ int bytes(int q, int k, int n) {
  return q * k * n / 16 + 2 * (k + n);
}
__host__ __device__ int endbit(int q, int i) {
  return (i + 1) * (q / 2) + (q % 2) * ((i + 1) / 2);
}
__host__ __device__ float val(u st) {
  u p = (st * 0x3a2fu) & 65535;
  float b = 1024 + (p & 255) + (p >> 8);
#ifdef Q8
  return (b - 1024) * 0.0095672607421875f - 2.4375f;
#else
  return float(h(b * float(0x4e6) * 0x1p-17f + (-1566.f * 0x1p-7f)));
#endif
}
// Layout per output tile: planes of big-endian words over K tiles.
__global__ void repack(const u *src, u *dst, int q, int k, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int nw = 4 * q, kt = k / 16;
  if (i < n * k * q / 64)
    dst[(i / nw / kt * nw + i % nw) * kt + i / nw % kt] =
        __builtin_bswap32(src[i]);
  else if (i < bytes(q, k, n) / 4)
    dst[i] = src[i];
}
struct Group {
  const char *ptr[3];
  float weight[3];
};
#ifdef SERVE
using Matrix = Group;
#define MAT(i) base.ptr[i]
#define DOWN (GU ? 0 : 2 * bytes(Q - 1, D, I))
#define ROUTE base.weight[m]
#else
using Matrix = const char *;
#define MAT(i) (base + (i) * stride)
#define DOWN 0
#define ROUTE 0.125f
#endif
template <int Q, int K, int N, bool GU>
__global__ void gemv(Matrix base, const float *x, float *y, int stride) {
  int lane = threadIdx.x % 32,
      row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  int m = row / N, col = row % N;
  constexpr int KT = K / 16, NW = 4 * Q;
  const u *w = (const u *)(MAT(GU ? m / 2 : m) + DOWN +
                           (GU ? m % 2 * bytes(Q, K, N) : 0)) +
               (col / 16) * NW * KT;
  int t = (col % 16) * 16, start = (t * Q / 2 - 16 + 32 * NW) % (32 * NW);
  int j = start / 32, s = start % 32;
  float sums[4] = {};
#pragma unroll 2
  for (int z = lane; z < KT; z += 32) {
#ifdef STORED
    const u *p = w + z * NW;
    u a = __builtin_bswap32(p[j]), b = __builtin_bswap32(p[(j + 1) % NW]),
      c = __builtin_bswap32(p[(j + 2) % NW]);
#else
    u a = w[j * KT + z], b = w[((j + 1) % NW) * KT + z],
      c = w[((j + 2) % NW) * KT + z];
#endif
    u hi = (u)(((uint64_t(a) << 32) | b) >> (32 - s));
    u lo = (u)(((uint64_t(b) << 32) | c) >> (32 - s));
#pragma unroll
    for (int i = 0; i < 16; i++) {
      int e = endbit(Q, i);
      u st =
          e <= 16 ? hi >> (16 - e) : u(((uint64_t(hi) << 32) | lo) >> (48 - e));
      sums[i % 4] += val(st) * x[m * K + z * 16 + i];
    }
  }
  float sum = sums[0] + sums[1] + sums[2] + sums[3];
  for (int d = 16; d; d /= 2)
    sum += __shfl_xor(sum, d);
  if (!lane)
    y[row] = sum;
}
__device__ float had(float v, float *tmp) {
  int i = threadIdx.x;
  for (int b = 1; b < 128; b *= 2) {
    tmp[i] = v;
    __syncthreads();
    float o = tmp[i ^ b];
    __syncthreads();
    v = i & b ? o - v : v + o;
  }
  return v * 0.08838834764831845f;
}
__device__ float quant(float x, float *t) {
#ifdef Q8
  int i = threadIdx.x;
  float mx = fabsf(x);
  for (int j = 16; j; j >>= 1)
    mx = fmaxf(mx, __shfl_xor(mx, j));
  if (i % 32 == 0)
    t[i / 32] = mx;
  __syncthreads();
#pragma unroll
  for (int j = 0; j < 8; j++)
    mx = fmaxf(mx, t[j]);
  return mx > 0 ? rintf(x * (127.f / mx)) * (mx / 127.f) : 0;
#else
  return x;
#endif
}
template <int Q>
__global__ void pre(Matrix base, const float *x, float *y, int stride) {
  __shared__ float t[256];
  int i = blockIdx.x * 256 + threadIdx.x, m = i / D;
  auto scale =
      (const h *)(MAT(m / 2) + (m % 2) * bytes(Q, D, I) + Q * D * I / 16);
  y[i] = quant(had(x[i % D] * scale[i % D], t), t);
}
template <int Q>
__global__ void mid(Matrix base, const float *y, float *x, int stride) {
  __shared__ float t[256];
  int i = blockIdx.x * 256 + threadIdx.x, m = i / I, r = i % I;
  const char *p = MAT(m);
  auto g = (const h *)(p + Q * D * I / 16 + 2 * D);
  auto a = (const h *)(p + bytes(Q, D, I) + Q * D * I / 16 + 2 * D);
  auto b = (const h *)(p + 2 * bytes(Q, D, I) + (Q + 1) * D * I / 16);
  float v = fminf(10.f, had(y[2 * m * I + r], t) * g[r]);
  float z = fminf(10.f, fmaxf(-10.f, had(y[2 * m * I + I + r], t) * a[r]));
  float f = v / (1.f + expf(-v)) * z * ROUTE;
  u bits = __float_as_uint(f);
  f = __uint_as_float((bits + 32767 + ((bits >> 16) & 1)) & 0xffff0000);
  x[i] = quant(had(f * b[r], t), t);
}
template <int Q>
__global__ void post(Matrix base, const float *y, float *out, int stride) {
  __shared__ float t[256];
  int i = blockIdx.x * 256 + threadIdx.x, m = i / D;
  auto b =
      (const h *)(MAT(m) + 2 * bytes(Q, D, I) + (Q + 1) * D * I / 16 + 2 * I);
  out[i] = had(y[i], t) * b[i % D];
}
