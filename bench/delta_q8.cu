// nvcc -O3 -arch=sm_120 -I nvidia/src/kernels bench/delta_q8.cu -o delta_q8
// Compare a 16-token projection against two 8-token launches on the same data.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include "dsx.cu"

static void check_cuda(cudaError_t rc) {
    if (rc != cudaSuccess) {
        fprintf(stderr, "%s\n", cudaGetErrorString(rc));
        std::exit(1);
    }
}

template<class T> static T *managed(size_t count) {
    T *ptr;
    check_cuda(cudaMallocManaged(&ptr, count * sizeof(T)));
    return ptr;
}

static void compare_projection(int n, int k, bool oa = false) {
    const int ld = oa ? 8 * k : k;
    const int pitch = 2 * n;
    auto w = managed<int8_t>(n * k);
    auto d = managed<__half>(n * k / 32);
    auto x = managed<float>(16 * ld);
    auto ref = managed<float>(16 * pitch);
    auto out = managed<float>(16 * pitch);
    for (int i = 0; i < n * k; ++i) w[i] = (i * 37 + i / 313) % 255 - 127;
    for (int i = 0; i < n * k / 32; ++i) d[i] = float(i % 59 + 1) / 1024;
    for (int i = 0; i < 16 * ld; ++i) x[i] = (i % 251 - 120) * 0.013f;
    check_cuda(cudaMemset(ref, 0, 16 * pitch * sizeof(float)));
    check_cuda(cudaMemset(out, 0, 16 * pitch * sizeof(float)));
    cudaEvent_t start, stop;
    check_cuda(cudaEventCreate(&start));
    check_cuda(cudaEventCreate(&stop));
    for (bool wide : {false, true}) {
        auto run = [&]() {
            if (oa && wide) {
                gemv_q8r_oa_16<<<dim3(n / 4, 4), 128>>>(w, x, out, n / 4, k, ld, pitch, d);
            } else if (oa) {
                for (int j = 0; j < 4; ++j) {
                    int r = j * n / 4;
                    for (int t : {0, 8})
                        gemv_q8r_sk<<<n / 4, 128>>>(w + r * k, x + t * ld + j * k, ref + t * pitch + r,
                                                   n / 4, k, 8, ld, pitch, d + r * k / 32);
                }
            } else if (wide) {
                wide_q8_r4<<<n / 16, 128>>>(w, x, out, n, k, 16, ld, pitch, d);
            } else {
                for (int t : {0, 8})
                    gemv_q8r4<<<n / 16, 128>>>(w, x + t * ld, ref + t * pitch, n, k, 8, ld, pitch, d);
            }
        };
        for (int i = 0; i < 10; ++i) run();
        check_cuda(cudaEventRecord(start));
        for (int i = 0; i < 100; ++i) run();
        check_cuda(cudaEventRecord(stop));
        check_cuda(cudaEventSynchronize(stop));
        float ms;
        check_cuda(cudaEventElapsedTime(&ms, start, stop));
        printf("%s %d x %d %s %.2f us\n", oa ? "O-A" : "Q8", n, k, wide ? "16" : "8+8", ms * 10);
    }
    if (memcmp(ref, out, 16 * pitch * sizeof(float))) {
        fprintf(stderr, "projection mismatch\n");
        std::exit(2);
    }
    cudaFree(w); cudaFree(d); cudaFree(x); cudaFree(ref); cudaFree(out);
    cudaEventDestroy(start); cudaEventDestroy(stop);
}

int main() {
    compare_projection(1152, 5120);
    compare_projection(2560, 2304);
    compare_projection(5120, 8192);
    compare_projection(8192, 5120);
    compare_projection(4096, 4096, true);
}
