#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <cstdio>
int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int ndev = 0;
    printf("[probe] hipGetDeviceCount ...\n"); fflush(stdout);
    hipError_t e = hipGetDeviceCount(&ndev);
    printf("[probe] ndev=%d err=%d\n", ndev, (int)e); fflush(stdout);
    for (int i = 0; i < ndev; ++i) {
        hipDeviceProp_t p{};
        e = hipGetDeviceProperties(&p, i);
        printf("[probe] dev%d prop err=%d integrated=%d mem=%zu name=%s\n", i, (int)e, p.integrated,
               p.totalGlobalMem, p.name); fflush(stdout);
    }
    int dev = 1;
    printf("[probe] hipSetDevice(%d) ...\n", dev); fflush(stdout);
    e = hipSetDevice(dev);
    printf("[probe] hipSetDevice err=%d\n", (int)e); fflush(stdout);
    void* ptr = nullptr;
    printf("[probe] hipMalloc ...\n"); fflush(stdout);
    e = hipMalloc(&ptr, 4096);
    printf("[probe] hipMalloc err=%d\n", (int)e); fflush(stdout);
    printf("[probe] hipMemset ...\n"); fflush(stdout);
    e = hipMemset(ptr, 0, 4096);
    printf("[probe] hipMemset err=%d\n", (int)e); fflush(stdout);
    printf("[probe] hipDeviceSynchronize ...\n"); fflush(stdout);
    e = hipDeviceSynchronize();
    printf("[probe] sync err=%d\n", (int)e); fflush(stdout);
    printf("[probe] rocblas_create_handle ...\n"); fflush(stdout);
    rocblas_handle h = nullptr;
    rocblas_status rs = rocblas_create_handle(&h);
    printf("[probe] rocblas_create_handle status=%d\n", (int)rs); fflush(stdout);
    if (h) rocblas_destroy_handle(h);
    if (ptr) hipFree(ptr);
    printf("[probe] DONE\n");
    return 0;
}
