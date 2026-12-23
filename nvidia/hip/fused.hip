// Include after t16_dot.hip. No software grid barrier or unbounded spin.
#include <hip/hip_cooperative_groups.h>
namespace cg = cooperative_groups;
template <int Q, int E, bool Batch = false>
__global__ void expert_grid(Group g, unsigned rows, const float *x, float *a, float *b,
                            float *out) {
  __shared__ float tmp[256];
  auto grid = cg::this_grid();
  constexpr int GL = Q == 4 ? 16 : 8;
  const int rank = blockIdx.x, step = gridDim.x;
  for (int i = rank; i < E * 2 * D / 256; i += step) {
    // Each expert occupies 2*D preparation elements. The packed row
    // selector is uniform across the block and independent of the route.
    int e = i / (2 * D / 256);
    unsigned row = Batch ? (rows >> (2 * e)) & 3u : 0;
    pre_tile<Q>(g, x + row * D, a, 0, i, tmp);
    __syncthreads();
  }
  grid.sync();
  for (int i = rank; i < E * 2 * I * GL / 256; i += step)
    gemv_tile<Q, D, I, true>(g, a, b, 0, i);
  grid.sync();
  for (int i = rank; i < E * I / 256; i += step) {
    mid_tile<Q>(g, b, a, 0, i, tmp);
    __syncthreads();
  }
  grid.sync();
  for (int i = rank; i < E * D * 8 / 256; i += step)
    gemv_tile<Q + 1, I, D, false>(g, a, b, 0, i);
  grid.sync();
  for (int i = rank; i < E * D / 256; i += step) {
    post_tile<Q>(g, b, out, 0, i, tmp);
    __syncthreads();
  }
}
template <int Q, int E, bool Batch = false> int capacity() {
  hipDeviceProp_t p{};
  int dev = 0, blocks = 0;
  if (hipGetDevice(&dev) != hipSuccess ||
      hipGetDeviceProperties(&p, dev) != hipSuccess || !p.cooperativeLaunch ||
      p.warpSize != 32 ||
      hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, expert_grid<Q, E, Batch>,
                                                   256, 0) != hipSuccess)
    return 0;
  return blocks * p.multiProcessorCount;
}
template <int Q, int E, bool Batch = false>
bool launch_fused(Group &g, float *x, float *a, float *b, float *out, unsigned rows = 0) {
  static const int cap = capacity<Q, E, Batch>();
  if (cap <= 0)
    return false;
  int blocks = cap;
  if constexpr (Batch) {
    static const bool tune = getenv("DSX_HALO_MULTI4") && !strcmp(getenv("DSX_HALO_MULTI4"), "1");
    constexpr int target = Q == 3 ? (E >= 3 ? 160 : 80)
                                  : (E == 6 ? 96 : E >= 2 ? 120 : 80);
    blocks = min(tune ? target : 80, cap);
  }
  void *args[] = {&g, &rows, &x, &a, &b, &out};
  auto rc = hipLaunchCooperativeKernel(expert_grid<Q, E, Batch>, dim3(blocks),
                                       dim3(256), args, 0, nullptr);
  if (rc != hipSuccess)
    return false;
  return true;
}
template <int Q, bool Batch = false>
bool dispatch_fused(Group &g, int n, float *x, float *a, float *b, float *out, unsigned rows = 0) {
  switch (n) {
#define TRY(n)                                                                 \
  case n:                                                                      \
    return launch_fused<Q, n, Batch>(g, x, a, b, out, rows)
    TRY(1);
    TRY(2);
    TRY(3);
    TRY(4);
    TRY(5);
    TRY(6);
#undef TRY
  default:
    return false;
  }
}
