struct alignas(128) Command {
  unsigned seq;
  int n, q;
  Group g;
  alignas(128) unsigned done;
  unsigned down;
  int signal_down;
};
struct Args {
  Command *s;
  float *x, *a, *b, *out;
};
template <int Q, bool Small = false>
__device__ __forceinline__ void run(Args c, Group g, int n, float *t) {
  auto grid = cg::this_grid();
  const int rank = blockIdx.x, step = gridDim.x;
  constexpr int GL = Q == 4 ? 16 : 8;
  for (int i = rank; i < n * 2 * D / 256; i += step) {
    pre_tile<Q>(g, c.x, c.a, 0, i, t);
    __syncthreads();
  }
  grid.sync();
  for (int i = rank; i < n * 2 * I * GL / 256; i += step)
    gemv_tile<Q, D, I, true, 1, Small>(g, c.a, c.b, 0, i);
  grid.sync();
  for (int i = rank; i < n * I / 256; i += step) {
    mid_tile<Q>(g, c.b, c.a, 0, i, t);
    __syncthreads();
  }
  grid.sync();
  if (!rank && !threadIdx.x && c.s->signal_down)
    __hip_atomic_store(&c.s->down, c.s->seq, __ATOMIC_RELEASE,
                       __HIP_MEMORY_SCOPE_SYSTEM);
  for (int i = rank; i < n * D * 8 / 256; i += step)
    gemv_tile<Q + 1, I, D, false>(g, c.a, c.b, 0, i);
  grid.sync();
  for (int i = rank; i < n * D / 256; i += step) {
    post_tile<Q>(g, c.b, c.out, 0, i, t);
    __syncthreads();
  }
}
// Keep the two common batch sizes constant through tile loop unrolling.
// Larger batches share the general path to limit code size.
template <int Q>
__device__ __forceinline__ void dispatch_batch(Args c, Group g, int n, float *t) {
  if (n == 1)
    run<Q, true>(c, g, 1, t);
  else if (n == 2)
    run<Q, true>(c, g, 2, t);
  else
    run<Q>(c, g, n, t);
}
__global__ void persistent(Args c) {
  __shared__ float tmp[256];
  __shared__ volatile unsigned ticket;
  auto grid = cg::this_grid();
  unsigned seen = 0;
  for (;;) {
    // Only the leader polls host memory while idle. Other blocks wait on
    // the device barrier and acquire the published command once per batch.
    if (blockIdx.x == 0 && threadIdx.x == 0) {
      while (__hip_atomic_load(&c.s->seq, __ATOMIC_ACQUIRE,
                               __HIP_MEMORY_SCOPE_SYSTEM) == seen)
        __builtin_amdgcn_s_sleep(8);
    }
    grid.sync();
    if (!threadIdx.x)
      ticket = __hip_atomic_load(&c.s->seq, __ATOMIC_ACQUIRE,
                                 __HIP_MEMORY_SCOPE_SYSTEM);
    __syncthreads();
    seen = ticket;
    if (seen == ~0u)
      return;
    Group g = c.s->g;
    int n = c.s->n;
    if (c.s->q == 3)
      dispatch_batch<3>(c, g, n, tmp);
    else
      dispatch_batch<4>(c, g, n, tmp);
    if (blockIdx.x < n * D / 256)
      __threadfence_system();
    grid.sync();
    if (!blockIdx.x && !threadIdx.x)
      __hip_atomic_store(&c.s->done, seen, __ATOMIC_RELEASE,
                         __HIP_MEMORY_SCOPE_SYSTEM);
  }
}
// The single host producer does not publish another command until completion.
// Keep synchronous allocation and initialization outside the persistent epoch.
static Command *cmd;
static bool enabled, active;
static unsigned serial;
// Called only by the single submitter. A stalled grid still passes through
// complete() and its normal watchdog. Never reuse or release a pending slot.
static bool notify_down;
extern "C" void dsx_arm_down(int arm) { notify_down = arm != 0; }
extern "C" int dsx_wait_down() {
  if (!enabled || !active || pending <= 0 || !notify_down)
    return 0;
  auto start = chrono::steady_clock::now();
  unsigned spins = 0;
  while (__atomic_load_n(&cmd->down, __ATOMIC_ACQUIRE) != serial) {
    if (__atomic_load_n(&cmd->done, __ATOMIC_ACQUIRE) == serial)
      return 0;
    __builtin_ia32_pause();
    if (!(++spins & 4095) &&
        chrono::steady_clock::now() - start > chrono::milliseconds(2))
      return 0;
  }
  return 1;
}
static int blocks;
static hipStream_t service;
extern "C" int dsx_enable_persistent() {
  if (enabled)
    return 0;
  hipDeviceProp_t p{};
  int dev = 0, cap = 0;
  if (!x || hipGetDevice(&dev) != hipSuccess ||
      hipGetDeviceProperties(&p, dev) != hipSuccess || !p.cooperativeLaunch ||
      p.warpSize != 32 || strncmp(p.gcnArchName, "gfx1151", 7) ||
      hipOccupancyMaxActiveBlocksPerMultiprocessor(&cap, persistent, 256, 0) !=
          hipSuccess ||
      cap < 4)
    return -1;
  // On this Halo, 140 reported blocks did not all enter the first barrier.
  int requested = 80;
  if (const char *setting = getenv("DSX_HALO_BLOCKS")) {
    char *end = nullptr;
    const long n = strtol(setting, &end, 10);
    if (*end || (n != 40 && n != 60 && n != 72 && n != 80))
      return -1;
    requested = static_cast<int>(n);
  }
  blocks = min(requested, 4 * p.multiProcessorCount);
  if (hipHostMalloc(&cmd, sizeof(Command),
                    hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess)
    return -1;
  if (hipStreamCreateWithFlags(&service, hipStreamNonBlocking) != hipSuccess)
    return -1;
  enabled = true;
  return 0;
}
extern "C" void dsx_pause() {
  if (!active)
    return;
  __atomic_store_n(&cmd->seq, ~0u, __ATOMIC_RELEASE);
  CK(hipStreamSynchronize(service));
  active = false;
}
static void enqueue(Group g, int q, int n) {
  if (serial == ~0u - 1)
    dsx_pause();
  launched = 0;
  if (!active) {
    serial = 0;
    memset(cmd, 0, sizeof(Command));
    Args args{cmd, x, a, b, out};
    void *params[] = {&args};
    if (hipLaunchCooperativeKernel(persistent, dim3(blocks), dim3(256), params,
                                   0, service) != hipSuccess) {
      pending = -1;
      return;
    }
    active = true;
    launched = 1;
  }
  cmd->signal_down = notify_down;
  cmd->n = n;
  cmd->q = q;
  cmd->g = g;
  __atomic_store_n(&cmd->seq, ++serial, __ATOMIC_RELEASE);
}
static bool complete() {
  unsigned spins = 0;
  auto start = chrono::steady_clock::now();
  while (__atomic_load_n(&cmd->done, __ATOMIC_ACQUIRE) != serial) {
    __builtin_ia32_pause();
    if (!(++spins & 4095) &&
        chrono::steady_clock::now() - start > chrono::milliseconds(500)) {
      // The device may still own mapped buffers; never reuse them on failure.
      fprintf(stderr,
              "persistent GPU timeout; terminating peer for local fallback\n");
      _Exit(2);
    }
  }
  return true;
}
