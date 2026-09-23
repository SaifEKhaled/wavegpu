// Achievable DRAM bandwidth, measured two ways:
//   copy:  b[i] = a[i]                       (1 read, 1 write)
//   triad: d[i] = a[i] + s*b[i] + c[i]       (3 reads, 1 write)
// The second has the same read/write mix as the wave update (p, p_prev,
// v^2 dt^2 in; p_next out), so it is the honest roofline ceiling for it.

#include <chrono>
#include <cstdio>
#include <vector>

#include "cuda_util.cuh"
#include "wave/cuda_tools.hpp"

namespace wave {
namespace {

__global__ void k_copy(const float4* __restrict__ a, float4* __restrict__ b, std::size_t n) {
    for (std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x; i < n;
         i += std::size_t(gridDim.x) * blockDim.x)
        b[i] = a[i];
}

__global__ void k_triad(const float4* __restrict__ a, const float4* __restrict__ b,
                        const float4* __restrict__ c, float4* __restrict__ d, float s,
                        std::size_t n) {
    for (std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x; i < n;
         i += std::size_t(gridDim.x) * blockDim.x) {
        const float4 x = a[i], y = b[i], z = c[i];
        d[i] = make_float4(x.x + s * y.x + z.x, x.y + s * y.y + z.y, x.z + s * y.z + z.z,
                           x.w + s * y.w + z.w);
    }
}

template <typename F>
double time_ms(F&& launch, int reps) {
    cudaEvent_t a, b;
    CUDA_CHECK(cudaEventCreate(&a));
    CUDA_CHECK(cudaEventCreate(&b));
    launch();  // warm-up
    CUDA_CHECK(cudaEventRecord(a));
    for (int r = 0; r < reps; ++r) launch();
    CUDA_CHECK(cudaEventRecord(b));
    CUDA_CHECK(cudaEventSynchronize(b));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return ms / reps;
}

}  // namespace

int cmd_bandwidth(const Args& args) {
    const std::size_t mb = static_cast<std::size_t>(args.integer("mb", 128));
    const std::size_t n4 = mb * 1024 * 1024 / sizeof(float4);
    const int reps = args.integer("reps", 20);

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    int mem_clock_khz = 0, bus_width = 0;
    cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, 0);
    cudaDeviceGetAttribute(&bus_width, cudaDevAttrGlobalMemoryBusWidth, 0);
    const double peak = 2.0 * mem_clock_khz * 1e3 * (bus_width / 8) / 1e9;
    std::printf("device: %s, %d SMs, L2 %.1f MB, theoretical DRAM %.0f GB/s\n", prop.name,
                prop.multiProcessorCount, prop.l2CacheSize / 1048576.0, peak);

    DeviceBuffer<float4> a(n4), b(n4), c(n4), d(n4);
    a.zero(); b.zero(); c.zero(); d.zero();
    const int threads = 256;
    const int blocks = prop.multiProcessorCount * 8;

    const double ms_copy = time_ms([&] { k_copy<<<blocks, threads>>>(a.get(), b.get(), n4); }, reps);
    const double ms_triad = time_ms(
        [&] { k_triad<<<blocks, threads>>>(a.get(), b.get(), c.get(), d.get(), 0.5f, n4); }, reps);
    CUDA_CHECK(cudaGetLastError());

    const double bytes = double(n4) * sizeof(float4);
    std::printf("copy   %.1f GB/s\n", 2 * bytes / ms_copy / 1e6);
    std::printf("triad  %.1f GB/s  (3 reads + 1 write, same mix as the wave update)\n",
                4 * bytes / ms_triad / 1e6);
    return 0;
}

}  // namespace wave
