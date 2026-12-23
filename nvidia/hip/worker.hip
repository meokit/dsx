// Optional single-token HIP backend. Allocations live until the worker exits.
#define SERVE
#define Q8
#define STORED
#ifdef DSX_DOT4
#include "t16_dot.hip"
#ifdef DSX_FUSED
#include "fused.hip"
#endif
#else
#include "t16_common.hip"
#endif
static float *x, *a, *b, *out;
static int pending;
static int launched = 0;
#ifdef DSX_PERSIST
#include "persistent.hip"
#endif
extern "C" int dsx_launch_count() { return launched; }
template <int Q> void submit(Group g, int n) {
#ifdef DSX_DOT4
  constexpr int gate_lanes = Q == 4 ? 16 : 8, down_lanes = 8;
#else
  constexpr int gate_lanes = 32, down_lanes = 32;
#endif
  constexpr int tile = gate_lanes == 32 ? 4 : 16;
#ifdef DSX_FUSED
  if (dispatch_fused<Q>(g, n, x, a, b, out)) {
    launched = 1;
    return;
  }
#endif
  launched = 5;
  pre<Q><<<n * 2 * D / 256, 256>>>(g, x, a, 0);
  gemv<Q, D, I, true><<<n * 2 * I / tile, tile * gate_lanes>>>(g, a, b, 0);
  mid<Q><<<n * I / 256, 256>>>(g, b, a, 0);
  gemv<Q + 1, I, D, false><<<n * D / tile, tile * down_lanes>>>(g, a, b, 0);
  post<Q><<<n * D / 256, 256>>>(g, b, out, 0);
}
static void setup() {
  if (!x) {
    CK(hipHostMalloc(&x, 4 * D, hipHostMallocMapped));
    CK(hipHostMalloc(&out, 4 * D * 6, hipHostMallocMapped));
    a = alloc<float>(12 * D);
    b = alloc<float>(12 * D);
  }
}
extern "C" int dsx_register(const void *base, size_t size) {
  setup();
  void *host = const_cast<void *>(base), *device = nullptr;
  auto status = hipHostRegister(host, size, hipHostRegisterMapped);
  if (status != hipSuccess) {
    fprintf(stderr, "HIP register %zu: %s\n", size, hipGetErrorString(status));
    return -1;
  }
  if (hipHostGetDevicePointer(&device, host, 0) != hipSuccess || device != host) {
    hipHostUnregister(host);
    return -1;
  }
  return 0;
}
extern "C" void dsx_unregister(const void *base) {
  hipHostUnregister(const_cast<void *>(base));
}
extern "C" char *dsx_alloc(size_t size) {
  setup();
  char *p = nullptr;
  if (hipMallocManaged(&p, size, hipMemAttachGlobal) != hipSuccess)
    return nullptr;
  CK(hipMemAdvise(p, size, hipMemAdviseSetCoarseGrain, 0));
  return p;
}
extern "C" void dsx_submit(int q, int n, const char *const *ptr,
                           const float *weights, const float *in) {
  Group g{};
  if (n < 1 || n > int(sizeof(g.ptr) / sizeof(g.ptr[0])) ||
      (q != 3 && q != 4)) {
    pending = -1;
    return;
  }
  for (int i = 0; i < n; i++) {
    g.ptr[i] = ptr[i];
    g.weight[i] = weights[i];
  }
  memcpy(x, in, D * sizeof(float));
  pending = n;
#ifdef DSX_PERSIST
  if (enabled) {
    enqueue(g, q, n);
    return;
  }
#endif
  if (q == 3)
    submit<3>(g, n);
  else
    submit<4>(g, n);
}
extern "C" int dsx_finish(float *dst) {
  if (pending <= 0)
    return -1;
#ifdef DSX_PERSIST
  if (enabled) {
    if (!complete())
      return -1;
  } else
#endif
      if (hipDeviceSynchronize() != hipSuccess)
    return -1;
  memcpy(dst, out, D * sizeof(float) * pending);
  return 0;
}

#ifdef DSX_BATCH
#include "batch.hip"
#endif
