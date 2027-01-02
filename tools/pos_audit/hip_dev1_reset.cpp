#include <hip/hip_runtime.h>
#include <cstdio>
int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int dev = 1;
    hipSetDevice(dev);
    printf("[r] hipDevicePrimaryCtxGetState before\n"); fflush(stdout);
    unsigned int flags = 0; int active = 0;
    printf("[r] getstate err=%d flags=%u active=%d\n",
           (int)hipDevicePrimaryCtxGetState(dev, &flags, &active), flags, active); fflush(stdout);
    printf("[r] hipDevicePrimaryCtxRelease\n"); fflush(stdout);
    printf("[r] release err=%d\n", (int)hipDevicePrimaryCtxRelease(dev)); fflush(stdout);
    printf("[r] hipDevicePrimaryCtxReset\n"); fflush(stdout);
    printf("[r] reset err=%d\n", (int)hipDevicePrimaryCtxReset(dev)); fflush(stdout);
    printf("[r] hipDevicePrimaryCtxRetain\n"); fflush(stdout);
    hipCtx_t ctx = nullptr;
    printf("[r] retain err=%d\n", (int)hipDevicePrimaryCtxRetain(&ctx, dev)); fflush(stdout);
    void* p = nullptr;
    printf("[r] malloc err=%d\n", (int)hipMalloc(&p, 4096)); fflush(stdout);
    printf("[r] memset err=%d\n", (int)hipMemsetAsync(p, 0x5A, 4096, 0)); fflush(stdout);
    printf("[r] query=%d\n", (int)hipStreamQuery(0)); fflush(stdout);
    char h[16] = {0};
    printf("[r] memcpyDtoH err=%d\n", (int)hipMemcpyDtoH(h, p, 16)); fflush(stdout);
    printf("[r] host[0]=%02X\n", (unsigned char)h[0]); fflush(stdout);
    printf("[r] DONE\n");
    return 0;
}
