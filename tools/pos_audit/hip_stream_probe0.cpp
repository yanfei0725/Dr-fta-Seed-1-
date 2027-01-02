#include <hip/hip_runtime.h>
#include <cstdio>
int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    hipSetDevice(0);
    hipStream_t st = nullptr;
    printf("[sp] hipStreamCreate ...\n"); fflush(stdout);
    hipError_t e = hipStreamCreateWithFlags(&st, hipStreamNonBlocking);
    printf("[sp] create err=%d\n", (int)e); fflush(stdout);
    void* p = nullptr;
    e = hipMalloc(&p, 4096);
    printf("[sp] malloc err=%d\n", (int)e); fflush(stdout);
    e = hipMemsetAsync(p, 0, 4096, st);
    printf("[sp] memsetAsync err=%d\n", (int)e); fflush(stdout);
    e = hipStreamSynchronize(st);
    printf("[sp] streamSync err=%d\n", (int)e); fflush(stdout);
    return 0;
}

