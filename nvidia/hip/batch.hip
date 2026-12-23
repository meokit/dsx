// Four-token sparse decode. Active pairs are contiguous in expert-major
// order. GEMV reads each T16 tile once for all rows selecting that expert.
#ifndef DSX_DOT4
#error "Batch requires DSX_DOT4"
#endif
namespace batch {
constexpr int M = 24;
struct Work {
  const char *ptr[M];
  int first[M], count[M];
  float wt[M];
  int row[M], expert[M];
};
static float *in, *tmp, *projected, *result;
static int jobs;
template <int Q, int Phase>
__global__ void transform(Work w, const float *src, float *dst) {
  __shared__ float t[256];
  int j = blockIdx.y;
  Group g{};
  g.ptr[0] = w.ptr[w.expert[j]];
  g.weight[0] = w.wt[j];
  if constexpr (Phase == 0)
    pre_tile<Q>(g, src + w.row[j] * D, dst + j * 2 * D, 0, blockIdx.x, t);
  else if constexpr (Phase == 1)
    mid_tile<Q>(g, src + j * 2 * I, dst + j * I, 0, blockIdx.x, t);
  else
    post_tile<Q>(g, src + j * D, dst + j * D, 0, blockIdx.x, t);
}
template <int Q, bool Gate, int B, bool Pair = false>
__device__ __forceinline__ void project(Group g, const float *src, float *dst,
                                        int j) {
  constexpr int X = Gate ? 2 * D : I, Y = Gate ? 2 * I : D;
  gemv_tile<Q, Gate ? D : I, Gate ? I : D, Gate, B, Pair && Gate && Q == 4>(g, src + j * X, dst + j * Y,
                                                    0, blockIdx.x, X, Y);
}
template <int Q, bool Gate, bool Single, bool Pair>
__global__ void grouped(Work w, const float *src, float *dst) {
  int e = blockIdx.y, j = w.first[e];
  Group g{};
  g.ptr[0] = w.ptr[e];
  if constexpr (Single) {
    project<Q, Gate, 1, Pair>(g, src, dst, j);
    return;
  }
  switch (w.count[e]) {
  case 1:
    project<Q, Gate, 1, Pair>(g, src, dst, j);
    break;
  case 2:
    project<Q, Gate, 2, Pair>(g, src, dst, j);
    break;
  case 3:
    if constexpr (!Pair) project<Q, Gate, 3>(g, src, dst, j);
    break;
  case 4:
    if constexpr (!Pair) project<Q, Gate, 4>(g, src, dst, j);
    break;
  }
}
template <int Q, bool Single, bool Pair = false>
void launch(Work w, int n, int k, int offset = 0) {
  transform<Q, 0><<<dim3(2 * D / 256, k), 256>>>(w, in, tmp);
  grouped<Q, true, Single, Pair>
      <<<dim3(2 * I / 16, n), Q == 4 ? 256 : 128>>>(w, tmp, projected);
  transform<Q, 1><<<dim3(I / 256, k), 256>>>(w, projected, tmp);
  grouped<Q + 1, false, Single, Pair><<<dim3(D / 16, n), 128>>>(w, tmp, projected);
  transform<Q, 2><<<dim3(D / 256, k), 256>>>(w, projected, result + offset * D);
}
} // namespace batch
extern "C" int dsx_batch_submit(int q, int n, int t, const char *const *ptr,
                                const float *weights, const float *src) {
  using namespace batch;
  if (jobs || n < 1 || n > M || t < 2 || t > 4 || (q != 3 && q != 4))
    return -1;
#ifdef DSX_PERSIST
  // Single producer. Release the cooperative grid before allocations or
  // device-wide waits. The next one-token submit restarts it lazily.
  dsx_pause();
#endif
  Work w{};
  int k = 0;
  for (int e = 0; e < n; e++) {
    w.ptr[e] = ptr[e];
    w.first[e] = k;
    for (int r = 0; r < t; r++) {
      float v = weights[e * t + r];
      if (!v)
        continue;
      if (k == M)
        return -1;
      w.expert[k] = e;
      w.wt[k] = v;
      w.row[k++] = r;
    }
    w.count[e] = k - w.first[e];
    if (!w.count[e])
      return -1;
  }
  if (!in) {
    CK(hipHostMalloc(&in, 4 * D * sizeof(float), hipHostMallocMapped));
    CK(hipHostMalloc(&result, M * D * sizeof(float), hipHostMallocMapped));
    tmp = alloc<float>(M * 2 * D);
    projected = alloc<float>(M * D);
  }
  memcpy(in, src, t * D * sizeof(float));
  jobs = k;
  for (int base = 0; base < n;) {
    int end = n > 16 ? std::min(base + 6, n) : n;
    int offset = w.first[base], stop = end == n ? k : w.first[end];
    Work part{};
    for (int i = base; i < end; ++i) {
      part.ptr[i - base] = w.ptr[i];
      part.first[i - base] = w.first[i] - offset;
      part.count[i - base] = w.count[i];
    }
    for (int i = offset; i < stop; ++i) {
      part.expert[i - offset] = w.expert[i] - base;
      part.row[i - offset] = w.row[i];
      part.wt[i - offset] = w.wt[i];
    }
    int m = end - base, pairs = stop - offset;
    if (t == 2) {
      if (q == 3) {
        if (m == pairs) launch<3, true, true>(part, m, pairs, offset);
        else launch<3, false, true>(part, m, pairs, offset);
      } else {
        if (m == pairs) launch<4, true, true>(part, m, pairs, offset);
        else launch<4, false, true>(part, m, pairs, offset);
      }
    } else if (q == 3) {
      if (m == pairs)
        launch<3, true>(part, m, pairs, offset);
      else
        launch<3, false>(part, m, pairs, offset);
    } else {
      if (m == pairs)
        launch<4, true>(part, m, pairs, offset);
      else
        launch<4, false>(part, m, pairs, offset);
    }
    if (end < n)
      CK(hipDeviceSynchronize());
    base = end;
  }
  return k;
}
extern "C" int dsx_batch_finish(float *dst) {
  using namespace batch;
  if (!jobs || hipDeviceSynchronize() != hipSuccess)
    return -1;
  memcpy(dst, result, jobs * D * sizeof(float));
  jobs = 0;
  return 0;
}
