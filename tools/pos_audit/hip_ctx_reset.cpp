#include <hip/hip_runtime.h>
#include <cstdio>
int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int ndev = 0; hipGetDeviceCount(&ndev);
    printf("[reset] ndev=%d\n", ndev); fflush(stdout);
    for (int i = 0; i < ndev; ++i) {
        hipError_t e = hipDevicePrimaryCtxReset(i);
        printf("[reset] dev%d primaryCtxReset err=%d\n", i, (int)e); fflush(stdout);
    }
    return 0;
}
