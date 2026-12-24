// Up to sixteen tokens of sparse decode. Active pairs are contiguous in expert-major
// order. GEMV reads each T16 tile once for all rows selecting that expert.
#ifndef DSX_DOT4
#error "Batch requires DSX_DOT4"
#endif
namespace batch {
constexpr int M = 96;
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
template <int Q, bool Gate, int B, bool Pair = false, int Mode = 0>
__device__ __forceinline__ void project(Group g, const float *src, float *dst,
                                        int j) {
  constexpr int X = Gate ? 2 * D : I, Y = Gate ? 2 * I : D;
  gemv_tile<Q, Gate ? D : I, Gate ? I : D, Gate, B, Mode == 2 || (Pair && Gate && Q == 4), Mode == 1 ? 4 : Mode == 3 ? 1 : 2>(g, src + j * X, dst + j * Y,
                                                    0, blockIdx.x, X, Y);
}
template <int Q, bool Gate, bool Single, bool Pair, int Mode>
__global__ void grouped(Work w, const float *src, float *dst) {
  int e = blockIdx.y, j = w.first[e];
  Group g{};
  g.ptr[0] = w.ptr[e];
  if constexpr (Single) {
    project<Q, Gate, 1, Pair, Mode>(g, src, dst, j);
    return;
  }
  switch (w.count[e]) {
  case 1:
    project<Q, Gate, 1, Pair, Mode>(g, src, dst, j);
    break;
  case 2:
    project<Q, Gate, 2, Pair, Mode>(g, src, dst, j);
    break;
  case 3:
    if constexpr (!Pair) project<Q, Gate, 3, false, Mode>(g, src, dst, j);
    break;
  case 4:
    if constexpr (!Pair) project<Q, Gate, 4, false, Mode>(g, src, dst, j);
    break;
  }
}
// One block owns an output tile. Traverse only this token's pairs in
// router order and round each scaled Hadamard result before adding it.
struct Rows {
  int count[16], pair[16][6];
};
template <int Q>
__global__ void post_sum(Work w, Rows rows, const float *src, float *dst) {
  __shared__ float t[256];
  int row = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
  float sum = 0;
  for (int p = 0; p < rows.count[row]; ++p) {
    int j = rows.pair[row][p];
    const char *base = w.ptr[w.expert[j]];
    auto scale = (const h *)(base + 2 * bytes(Q, D, I) + (Q + 1) * D * I / 16 + 2 * I);
    volatile float value = had(src[j * D + i], t) * scale[i];
    sum += value;
  }
  dst[row * D + i] = sum;
}
template <int Q, bool Single, bool Pair = false, int Mode = 0>
void launch(Work w, int n, int k, int offset = 0, int reduce = 0) {
  transform<Q, 0><<<dim3(2 * D / 256, k), 256>>>(w, in, tmp);
  grouped<Q, true, Single, Pair, Mode>
      <<<dim3(2 * I / 16, n), Q == 4 ? 256 : 128>>>(w, tmp, projected);
  transform<Q, 1><<<dim3(I / 256, k), 256>>>(w, projected, tmp);
  grouped<Q + 1, false, Single, Pair, Mode><<<dim3(D / 16, n), 128>>>(w, tmp, projected);
  if (reduce) {
    Rows rows{};
    for (int j = 0; j < k; ++j) {
      int r = w.row[j];
      rows.pair[r][rows.count[r]++] = j;
    }
    post_sum<Q><<<dim3(D / 256, reduce), 256>>>(w, rows, projected, result);
  } else {
    transform<Q, 2><<<dim3(D / 256, k), 256>>>(w, projected, result + offset * D);
  }
}
#ifdef DSX_FUSED
// Keep pair-major intermediates but schedule GEMV tiles by expert so a
// single weight load feeds all rows hitting the same expert.
template <int Q, bool Gate, int B>
__device__ __forceinline__ void multi_tile(Group g, const float *src, float *dst,
                                           int j, int tile) {
  constexpr int X = Gate ? 2 * D : I, Y = Gate ? 2 * I : D;
  gemv_tile<Q, Gate ? D : I, Gate ? I : D, Gate, B>(
      g, src + j * X, dst + j * Y, 0, tile, X, Y);
}
template <int Q, bool Gate, int Max>
__device__ __forceinline__ void multi_project(const Work &w, int n,
                                              const float *src, float *dst) {
  constexpr int tiles = Gate ? 2 * I * (Q == 4 ? 16 : 8) / 256 : D * 8 / 256;
  for (int i = blockIdx.x; i < n * tiles; i += gridDim.x) {
    int e = i / tiles, j = w.first[e], tile = i % tiles;
    Group g{};
    g.ptr[0] = w.ptr[e];
    switch (w.count[e]) {
    case 1: multi_tile<Q, Gate, 1>(g, src, dst, j, tile); break;
    case 2: multi_tile<Q, Gate, 2>(g, src, dst, j, tile); break;
    case 3: if constexpr (Max >= 3) multi_tile<Q, Gate, 3>(g, src, dst, j, tile); break;
    case 4: if constexpr (Max >= 4) multi_tile<Q, Gate, 4>(g, src, dst, j, tile); break;
    }
  }
}
template <int Q, int Max>
__global__ void multi_grid(Work w, int n, int k, float *x, float *a, float *b, float *out) {
  __shared__ float t[256];
  auto grid = cg::this_grid();
  const int rank = blockIdx.x, step = gridDim.x;
  for (int i = rank; i < k * (2 * D / 256); i += step) {
    int j = i / (2 * D / 256);
    Group g{};
    g.ptr[0] = w.ptr[w.expert[j]];
    pre_tile<Q>(g, x + w.row[j] * D, a + j * 2 * D, 0, i % (2 * D / 256), t);
    __syncthreads();
  }
  grid.sync();
  multi_project<Q, true, Max>(w, n, a, b);
  grid.sync();
  for (int i = rank; i < k * (I / 256); i += step) {
    int j = i / (I / 256);
    Group g{};
    g.ptr[0] = w.ptr[w.expert[j]];
    g.weight[0] = w.wt[j];
    mid_tile<Q>(g, b + j * 2 * I, a + j * I, 0, i % (I / 256), t);
    __syncthreads();
  }
  grid.sync();
  multi_project<Q + 1, false, Max>(w, n, a, b);
  grid.sync();
  for (int i = rank; i < k * (D / 256); i += step) {
    int j = i / (D / 256);
    Group g{};
    g.ptr[0] = w.ptr[w.expert[j]];
    post_tile<Q>(g, b + j * D, out + j * D, 0, i % (D / 256), t);
    __syncthreads();
  }
}
template <int Q, int Max>
bool multi_launch(Work &w, int n, int k) {
  static const int cap = [] {
    int dev, blocks;
    hipDeviceProp_t p{};
    if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties(&p, dev) != hipSuccess ||
        !p.cooperativeLaunch || p.warpSize != 32 ||
        hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, multi_grid<Q, Max>, 256, 0) != hipSuccess)
      return 0;
    return blocks * p.multiProcessorCount;
  }();
  if (cap <= 0) return false;
  void *args[] = {&w, &n, &k, &in, &tmp, &projected, &result};
  return hipLaunchCooperativeKernel(multi_grid<Q, Max>, dim3(min(160, cap)),
                                    dim3(256), args, 0, nullptr) == hipSuccess;
}
#endif
} // namespace batch
static int submit_rows(bool reduce, int q, int n, int t, const char *const *ptr,
                                const float *weights, const float *src) {
  using namespace batch;
  if (jobs || n < 1 || n > M || t < 2 || t > 16 || (q != 3 && q != 4))
    return -1;
#ifdef DSX_PERSIST
  // Single producer. Release the cooperative grid before allocations or
  // device-wide waits. The next one-token submit restarts it lazily.
  dsx_pause();
#endif
  Work w{};
  int k = 0, groups = 0, per_row[16]{};
  for (int e = 0; e < n; e++) {
    int start = k;
    for (int r = 0; r < t; r++) {
      float v = weights[e * t + r];
      if (!v)
        continue;
      if (k == M || ++per_row[r] > 6)
        return -1;
      // Keep the existing 1..4-row GEMV specializations. Split a
      // hot expert after four uses without changing pair order.
      if ((k - start) % 4 == 0) {
        w.ptr[groups] = ptr[e];
        w.first[groups++] = k;
      }
      w.count[groups - 1]++;
      w.expert[k] = groups - 1;
      w.wt[k] = v;
      w.row[k++] = r;
    }
    if (start == k)
      return -1;
  }
  n = groups;
  if (!in) {
    CK(hipHostMalloc(&in, 16 * D * sizeof(float), hipHostMallocMapped));
    CK(hipHostMalloc(&result, M * D * sizeof(float), hipHostMallocMapped));
    tmp = alloc<float>(M * 2 * D);
    projected = alloc<float>(M * D);
  }
  memcpy(in, src, t * D * sizeof(float));
  if (reduce) {
    jobs = t;
    if (q == 3) {
      if (n == k) launch<3, true>(w, n, k, 0, t);
      else launch<3, false>(w, n, k, 0, t);
    } else {
      if (n == k) launch<4, true>(w, n, k, 0, t);
      else launch<4, false>(w, n, k, 0, t);
    }
    return t;
  }
  jobs = k;
#ifdef DSX_FUSED
  static const bool multi = getenv("DSX_HALO_MULTI4") && !strcmp(getenv("DSX_HALO_MULTI4"), "1");
  // The wider grid helps Q3 shared hits; Q4 shared hits favor
  // the staged kernel. Keep the low-latency single-pair case separate.
  if (multi && t == 4 && q == 3 && k > n && n <= 6 && (n > 1 || k == 4)) {
    bool pair = *std::max_element(w.count, w.count + n) <= 2;
    bool ok = pair ? multi_launch<3, 2>(w, n, k) : multi_launch<3, 4>(w, n, k);
    if (ok) return k;
  }
  // One pair per expert keeps group order identical to the staged path.
  // Shared hits retain the grouped kernel's weight reuse.
  static const bool fuse4 = getenv("DSX_HALO_FUSE4") && !strcmp(getenv("DSX_HALO_FUSE4"), "1");
  if (fuse4 && t == 4 && k == n && n <= 6) {
    Group g{};
    unsigned rows = 0;
    for (int i = 0; i < n; ++i) {
      g.ptr[i] = w.ptr[i];
      g.weight[i] = w.wt[i];
      rows |= static_cast<unsigned>(w.row[i]) << (2 * i);
    }
    bool ok = q == 3 ? dispatch_fused<3, true>(g, n, in, tmp, projected, result, rows)
                     : dispatch_fused<4, true>(g, n, in, tmp, projected, result, rows);
    if (ok) return k;
  }
#endif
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
    // For four independent sessions, specialize by format and reuse.
    // Modes select unroll 4, transposed lanes, or unroll 1 respectively.
    static const bool tune = getenv("DSX_HALO_TUNE4") && !strcmp(getenv("DSX_HALO_TUNE4"), "1");
    if (tune && t == 4 && q == 3 && m == pairs && m >= 2) {
      launch<3, true, false, 1>(part, m, pairs, offset);
    } else if (tune && t == 4 && q == 4 && m == pairs && m >= 4) {
      launch<4, true, false, 2>(part, m, pairs, offset);
    } else if (tune && t == 4 && pairs >= m + 3) {
      if (q == 3) launch<3, false, false, 3>(part, m, pairs, offset);
      else launch<4, false, false, 3>(part, m, pairs, offset);
    } else if (t == 2) {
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

extern "C" int dsx_batch_submit(int q, int n, int t, const char *const *ptr,
                                const float *weights, const float *src) {
  return submit_rows(false, q, n, t, ptr, weights, src);
}
extern "C" int dsx_batch_sum_submit(int q, int n, int t, const char *const *ptr,
                                    const float *weights, const float *src) {
  return submit_rows(true, q, n, t, ptr, weights, src);
}
