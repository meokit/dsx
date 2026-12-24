// gfx1151 T16, signed/unsigned INT8 dot products. SERVE uses stored tiles and
// per-expert pointers. The standalone probe can also exercise transposed
// weights and FP16 decoding.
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
  const char *ptr[6];
  float weight[6];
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
template <int Q, int K, int N, bool GU, int B = 1, bool Tile16 = false, int Unroll = 2>
__device__ __forceinline__ void gemv_tile(Matrix base, const float *x, float *y,
                                          int stride, int tile, int xs = 0, int ys = 0) {
  // Eight lanes per row improve locality of the stored, untransposed tiles.
  constexpr int L = GU && Q == 4 ? 16 : 8;
  // Each group of L * 16 lanes owns a complete stored tile.
  // Adjacent lanes fetch neighboring columns from the same packed tile.
  int lane = Tile16 ? threadIdx.x / 16 % L : threadIdx.x % L;
  int row = Tile16 ? (tile * blockDim.x + threadIdx.x) / (16 * L) * 16 + threadIdx.x % 16
                   : (tile * blockDim.x + threadIdx.x) / L;
  int m = row / N, col = row % N;
  constexpr int KT = K / 16, NW = 4 * Q;
  const u *w = (const u *)(MAT(GU ? m / 2 : m) + DOWN +
                           (GU ? m % 2 * bytes(Q, K, N) : 0)) +
               (col / 16) * NW * KT;
  int t = (col % 16) * 16, start = (t * Q / 2 - 16 + 32 * NW) % (32 * NW);
  int j = start / 32, s = start % 32;
  float sum[B] = {};
#pragma unroll Unroll
  for (int z = lane; z < KT; z += L) {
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
    const float *xt = x + m * K + z;
    // Each state maps to two unsigned bytes. Pair two states per instruction
    // with signed, duplicated Q8 inputs and apply the affine bias once per
    // tile.
    int dot[B] = {};
#pragma unroll
    for (int i = 0; i < 16; i += 2) {
      int e = endbit(Q, i), f = endbit(Q, i + 1);
      uint64_t v = (uint64_t(hi) << 32) | lo;
#ifdef DSX_T16_PACK16
      // The codebook uses each product modulo 2^16. Preserve both
      // independent halves with a packed multiply on gfx1151.
      using v2s = unsigned short __attribute__((ext_vector_type(2)));
      v2s pair = {static_cast<unsigned short>(v >> (48 - e)),
                   static_cast<unsigned short>(v >> (48 - f))};
      u codes = __builtin_bit_cast(u, (pair * (v2s){0x3a2f,0x3a2f}));
#else
      u v0 = u(v >> (48 - e)) * 0x3a2fu, v1 = u(v >> (48 - f)) * 0x3a2fu;
      u codes = (v0 & 65535) | (v1 << 16);
#endif
#pragma unroll
      for (int r = 0; r < B; ++r)
        dot[r] = __builtin_amdgcn_sudot4(
            false, codes, true, __float_as_uint(xt[r * xs + i / 2 * KT]), dot[r], false);
    }
#pragma unroll
    for (int r = 0; r < B; ++r)
      sum[r] += (dot[r] * 0.0095672607421875f - xt[r * xs + 9 * KT] * 2.4375f) *
                xt[r * xs + 8 * KT];
  }
#pragma unroll
  for (int r = 0; r < B; ++r) {
    if constexpr (Tile16) {
      static_assert(L == 8 || L == 16);
      // Undo the transpose before the original reduction. All block lanes
      // participate and the second row cannot overwrite the first early.
      __shared__ float buf[256];
      __syncthreads();
      buf[threadIdx.x] = sum[r];
      __syncthreads();
      sum[r] = buf[threadIdx.x / (16 * L) * (16 * L) + (threadIdx.x % L) * 16 + threadIdx.x / L % 16];
    }
    for (int d = L / 2; d; d /= 2)
      sum[r] += __shfl_xor(sum[r], d);
    if (threadIdx.x % L == 0)
      y[r * ys + (tile * blockDim.x + threadIdx.x) / L] = sum[r];
  }
}
template <int Q, int K, int N, bool GU>
__global__ void gemv(Matrix base, const float *x, float *y, int stride) {
  gemv_tile<Q, K, N, GU>(base, x, y, stride, blockIdx.x);
}
__device__ float had(float v, float *tmp) {
  int i = threadIdx.x;

#pragma unroll
  for (int b = 1; b < 32; b *= 2) {
    float o = __shfl_xor(v, b, 32);
    v = i & b ? o - v : v + o;
  }
#ifdef DSX_PERSIST
  // Fetch all three neighbors once. Retain the original butterfly order.
  tmp[i] = v;
  __syncthreads();
  float x = tmp[i ^ 32], y = tmp[i ^ 64], z = tmp[i ^ 96];
  __syncthreads();
  float left = (i & 32) ? x - v : v + x;
  float right = (i & 32) ? z - y : y + z;
  v = (i & 64) ? right - left : left + right;
#else
  for (int b = 32; b < 128; b *= 2) {

    tmp[i] = v;
    __syncthreads();
    float o = tmp[i ^ b];
    __syncthreads();
    v = i & b ? o - v : v + o;
  }
#endif
  return v * 0.08838834764831845f;
}
// Store 8 duplicated byte pairs, scale and sum in planes of K/16.
// Each quantization block remains 256 values, as on the CPU.
template <int K>
__device__ void pack_act(float x, float *t, float *dst, int i) {
  int tid = threadIdx.x;
  float mx = fabsf(x);
  for (int j = 16; j; j >>= 1)
    mx = fmaxf(mx, __shfl_xor(mx, j));
  __syncthreads();
  if (!(tid % 32))
    t[tid / 32] = mx;
  __syncthreads();
#pragma unroll
  for (int j = 0; j < 8; j++)
    mx = fmaxf(mx, t[j]);
  int q = mx > 0 ? int(rintf(x * (127.f / mx))) : 0;
  u v = (q & 255) * 257u;
  u pair = v | (__shfl_xor(v, 1) << 16);
  int sum = q;
  for (int j = 8; j; j >>= 1)
    sum += __shfl_xor(sum, j);
  constexpr int KT = K / 16;
  float *p = dst + (i / K) * K + (i % K) / 16;
  if (!(tid & 1))
    p[(tid % 16 / 2) * KT] = __uint_as_float(pair);
  if (!(tid & 15)) {
    p[8 * KT] = mx / 127.f;
    p[9 * KT] = float(sum);
  }
}
template <int Q>
__device__ __forceinline__ void pre_tile(Matrix base, const float *x, float *y,
                                         int stride, int tile, float *t) {

  int i = tile * 256 + threadIdx.x, m = i / D;
  auto scale =
      (const h *)(MAT(m / 2) + (m % 2) * bytes(Q, D, I) + Q * D * I / 16);
  pack_act<D>(had(x[i % D] * scale[i % D], t), t, y, i);
}
template <int Q>
__global__ void pre(Matrix base, const float *x, float *y, int stride) {
  __shared__ float t[256];
  pre_tile<Q>(base, x, y, stride, blockIdx.x, t);
}
template <int Q>
__device__ __forceinline__ void mid_tile(Matrix base, const float *y, float *x,
                                         int stride, int tile, float *t) {

  int i = tile * 256 + threadIdx.x, m = i / I, r = i % I;
  const char *p = MAT(m);
  auto g = (const h *)(p + Q * D * I / 16 + 2 * D);
  auto a = (const h *)(p + bytes(Q, D, I) + Q * D * I / 16 + 2 * D);
  auto b = (const h *)(p + 2 * bytes(Q, D, I) + (Q + 1) * D * I / 16);
  float v = fminf(10.f, had(y[2 * m * I + r], t) * g[r]);
  float z = fminf(10.f, fmaxf(-10.f, had(y[2 * m * I + I + r], t) * a[r]));
  float f = v / (1.f + expf(-v)) * z * ROUTE;
  u bits = __float_as_uint(f);
  f = __uint_as_float((bits + 32767 + ((bits >> 16) & 1)) & 0xffff0000);
  pack_act<I>(had(f * b[r], t), t, x, i);
}
template <int Q>
__global__ void mid(Matrix base, const float *y, float *x, int stride) {
  __shared__ float t[256];
  mid_tile<Q>(base, y, x, stride, blockIdx.x, t);
}
template <int Q>
__device__ __forceinline__ void post_tile(Matrix base, const float *y,
                                          float *out, int stride, int tile,
                                          float *t) {

  int i = tile * 256 + threadIdx.x, m = i / D;
  auto b =
      (const h *)(MAT(m) + 2 * bytes(Q, D, I) + (Q + 1) * D * I / 16 + 2 * I);
  out[i] = had(y[i], t) * b[i % D];
}
template <int Q>
__global__ void post(Matrix base, const float *y, float *out, int stride) {
  __shared__ float t[256];
  post_tile<Q>(base, y, out, stride, blockIdx.x, t);
}
