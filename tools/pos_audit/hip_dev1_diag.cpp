#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
#include <chrono>
int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int dev = argc > 1 ? std::atoi(argv[1]) : 1;
    auto st = [](const char* tag, hipError_t e) {
        printf("%-28s err=%d (%s)\n", tag, (int)e, hipGetErrorString(e)); fflush(stdout);
    };
    st("hipInit", hipInit(0));
    st("hipSetDevice", hipSetDevice(dev));
    void* p = nullptr;
    st("hipMalloc 4K", hipMalloc(&p, 4096));
    st("hipMemsetAsync", hipMemsetAsync(p, 0x5A, 4096, 0));
    hipError_t q = hipStreamQuery(0);
    st("hipStreamQuery(default)", q);
    for (int i = 0; i < 3; ++i) {
        q = hipStreamQuery(0);
        printf("  query[%d]=%d\n", i, (int)q); fflush(stdout);
        if (q == hipSuccess) break;
    }
    char host[16] = {0};
    st("hipMemcpyDtoH 16B", hipMemcpyDtoH(host, p, 16));
    printf("  host[0]=0x%02X\n", (unsigned char)host[0]); fflush(stdout);
    st("hipDeviceSynchronize", hipDeviceSynchronize());
    st("hipFree", hipFree(p));
    printf("DONE\n");
    return 0;
}
