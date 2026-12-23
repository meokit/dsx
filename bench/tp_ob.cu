// DSX TP O-B microbenchmark. From repo root:
// nvcc -std=c++17 -O3 -arch=sm_120a bench/tp_ob.cu -o /tmp/tp-ob && /tmp/tp-ob
// Rotate over >96 MiB. Compare FP32 outputs bitwise with production gemv_q8r1.
// W = warps per block, UN = outer loop unroll factor.
#include "../nvidia/src/kernels/dsx.cu"
#include <algorithm>
extern "C" __global__ void gemv_q8h1(const int8_t *__restrict__ qs, const float *__restrict__ x, float *__restrict__ y,
                                     int rows, int k, int T, int ldx, int ldy, const __half *__restrict__ d) {
  gemv_q8h_body<1, 4>(qs, x, y, rows, k, 1, ldx, ldy, d);
}
extern "C" __global__ void gemv_q8h1u2(const int8_t *__restrict__ qs, const float *__restrict__ x, float *__restrict__ y,
                                       int rows, int k, int T, int ldx, int ldy, const __half *__restrict__ d) {
  gemv_q8h_body<1, 2>(qs, x, y, rows, k, 1, ldx, ldy, d);
}
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s: %s\n", #x, cudaGetErrorString(e)); exit(1); } } while (0)
typedef void (*K)(const int8_t *, const float *, float *, int, int, int, int, int, const __half *);
template<int W,int UN> __global__ void fixed(const int8_t *__restrict__ qs, const float *__restrict__ x, float *__restrict__ y,
                                     int rows, int kk, int tt, int ld, int ldy, const __half *__restrict__ d) {
  int r = blockIdx.x * W + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  constexpr int TT=1, U=1, k=8192, T=1, ldx=k;
  const int8_t *qr = qs + (size_t)r * k;
  const __half *dr = d + (size_t)r * (k / 32);
  float acc[TT] = {0};
#pragma unroll UN
  for (int i0 = lane * 16; i0 < k; i0 += U * 512) {
    int4 raw[U];
    float scs[U];
#pragma unroll
    for (int u = 0; u < U; u++) {
      int i = i0 + u * 512;
      if (i < k) {
        raw[u] = __ldg((const int4 *)(qr + i));
        scs[u] = __half2float(dr[i / 32]);
      }
    }
#pragma unroll
    for (int u = 0; u < U; u++) {
      int i = i0 + u * 512;
      if (i < k) {
        const int8_t *q = (const int8_t *)&raw[u];
        float sc = scs[u];
        float w[16];
#pragma unroll
        for (int j = 0; j < 16; j++) w[j] = (float)q[j] * sc;
#pragma unroll
        for (int t = 0; t < TT; t++) {
          if (t < T) {
            const float4 *xp = (const float4 *)(x + (size_t)t * ldx + i);
            float4 a = xp[0], b = xp[1], c = xp[2], e = xp[3];
            acc[t] += w[0] * a.x + w[1] * a.y + w[2] * a.z + w[3] * a.w + w[4] * b.x + w[5] * b.y + w[6] * b.z + w[7] * b.w +
                      w[8] * c.x + w[9] * c.y + w[10] * c.z + w[11] * c.w + w[12] * e.x + w[13] * e.y + w[14] * e.z + w[15] * e.w;
          }
        }
      }
    }
  }
#pragma unroll
  for (int t = 0; t < TT; t++) {
    if (t < T) {
      float s = warp_sum(acc[t]);
      if (lane == 0) y[(size_t)t * ldy + r] = s;
    }
  }
}
int main() {
  struct S { const char *name; int rows, k; } shapes[] = {{"OB",2560,8192}};
  const int NS = 1;
  const char *kn[] = {"ref","u2","u4","w4u1","w4u2","w4u4","w4u8","w4u16","w2u4","w8u4","w1u4","w4u3"};
  K ks[] = {gemv_q8r1,gemv_q8h1u2,gemv_q8h1,fixed<4,1>,fixed<4,2>,fixed<4,4>,fixed<4,8>,fixed<4,16>,fixed<2,4>,fixed<8,4>,fixed<1,4>,fixed<4,3>};
  int warps[]={4,4,4,4,4,4,4,4,2,8,1,4};
  const int NK = 12, ROUNDS = 5, REPS = 300;
  cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
  int bad = 0;
  for (int si = 0; si < NS; si++) {
    auto &s = shapes[si];
    const size_t wb = (size_t)s.rows * s.k, db = (size_t)s.rows * (s.k / 32) * 2;
    const int pool = std::max(2, (int)((96ull << 20) / (wb + db)) + 2);
    int8_t *q; __half *d; float *x, *y[NK];
    CK(cudaMalloc(&q, wb * pool)); CK(cudaMalloc(&d, db * pool)); CK(cudaMalloc(&x, s.k * 4));
    for (int v = 0; v < NK; v++) CK(cudaMalloc(&y[v], s.rows * 4));
    std::vector<int8_t> hq(wb); for (auto &v : hq) v = (int8_t)(rand() % 255 - 127);
    std::vector<__half> hd(db / 2); for (auto &v : hd) v = __float2half(0.01f + (rand() % 100) * 1e-4f);
    std::vector<float> hx(s.k); for (auto &v : hx) v = (rand() % 2001) / 1000.f - 1.f;
    for (int p = 0; p < pool; p++) { CK(cudaMemcpy(q + wb * p, hq.data(), wb, cudaMemcpyHostToDevice)); CK(cudaMemcpy((char *)d + db * p, hd.data(), db, cudaMemcpyHostToDevice)); }
    CK(cudaMemcpy(x, hx.data(), s.k * 4, cudaMemcpyHostToDevice));
    auto run = [&](int v, int i) {
      const int8_t *qq = q + wb * (i % pool); const __half *dd = (const __half *)((char *)d + db * (i % pool));
      ks[v]<<<s.rows/warps[v], 32*warps[v]>>>(qq, x, y[v], s.rows, s.k, 1, s.k, s.rows, dd);
    };
    std::vector<float> t[NK];
    for (int i = 0; i < 4000; i++) run(i % NK, i);  // clocks up
    for (int r = 0; r < ROUNDS; r++)
      for (int v = 0; v < NK; v++) {
        cudaEventRecord(e0); for (int i = 0; i < REPS; i++) run(v, i); cudaEventRecord(e1); CK(cudaEventSynchronize(e1));
        float ms; cudaEventElapsedTime(&ms, e0, e1); t[v].push_back(ms / REPS);
      }
    // equality on the same weights (pool slot 0)
    for (int v = 0; v < NK; v++) run(v, 0);
    CK(cudaDeviceSynchronize());
    std::vector<float> a(s.rows), b(s.rows);
    CK(cudaMemcpy(a.data(), y[0], s.rows * 4, cudaMemcpyDeviceToHost));
    printf("%-22s", s.name);
    for (int v = 0; v < NK; v++) {
      std::sort(t[v].begin(), t[v].end());
      float ms = t[v][ROUNDS / 2];
      CK(cudaMemcpy(b.data(), y[v], s.rows * 4, cudaMemcpyDeviceToHost));
      int diff = 0; for (int i = 0; i < s.rows; i++) diff += memcmp(&a[i], &b[i], 4) != 0;
      bad += diff;
      printf("\n %s %6.1f us %4.0f GB/s%s", kn[v], ms * 1e3, (wb + db) / ms / 1e6, diff ? " DIFF" : "");
    }
    printf("\n");
    cudaFree(q); cudaFree(d); cudaFree(x); for (int v = 0; v < NK; v++) cudaFree(y[v]);
  }
  printf(bad ? "MISMATCH\n" : "all variants bit-identical to gemv_q8r1\n");
  return bad != 0;
}
