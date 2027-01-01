#include "kernels/kutil.h"
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

__global__ void k_sphere_project(const uint16_t* x, uint16_t* out, int64_t rows, float eps) {
    int64_t r = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; r < rows; r += stride) {
        float x0 = bf2f(x[r * 3 + 0]), x1 = bf2f(x[r * 3 + 1]), x2 = bf2f(x[r * 3 + 2]);
        float n = sqrtf(x0*x0 + x1*x1 + x2*x2) + eps;
        out[r * 3 + 0] = f2bf(x0 / n);
        out[r * 3 + 1] = f2bf(x1 / n);
        out[r * 3 + 2] = f2bf(x2 / n);
    }
}
__global__ void k_sphere_project_bwd(const uint16_t* dx_hat, const uint16_t* x_tilde, uint16_t* dx_tilde, int64_t rows, float eps) {
    int64_t r = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; r < rows; r += stride) {
        float x0 = bf2f(x_tilde[r * 3 + 0]), x1 = bf2f(x_tilde[r * 3 + 1]), x2 = bf2f(x_tilde[r * 3 + 2]);
        float d0 = bf2f(dx_hat[r * 3 + 0]), d1 = bf2f(dx_hat[r * 3 + 1]), d2 = bf2f(dx_hat[r * 3 + 2]);
        float rad = sqrtf(x0*x0 + x1*x1 + x2*x2);
        float n = rad + eps;
        float dot_dx_x = d0*x0 + d1*x1 + d2*x2;
        float inv = 1.0f / (rad * n); // dx_j = (dy_j - x_j*dot(dy,x)/(rad*n))/n
        dx_tilde[r * 3 + 0] = f2bf((d0 - x0 * dot_dx_x * inv) / n);
        dx_tilde[r * 3 + 1] = f2bf((d1 - x1 * dot_dx_x * inv) / n);
        dx_tilde[r * 3 + 2] = f2bf((d2 - x2 * dot_dx_x * inv) / n);
    }
}

__global__ void k_anchor_soft_assign(const uint16_t* x_hat, const float* anchors, uint16_t* s_fold, int32_t* hard_anchor,
                                     int64_t M, int G, float tau) {
    int64_t m = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; m < M; m += stride) {
        float x0 = bf2f(x_hat[m * 3 + 0]), x1 = bf2f(x_hat[m * 3 + 1]), x2 = bf2f(x_hat[m * 3 + 2]);
        float best_logit = -1e30f;
        int best_g = 0;
        for (int g = 0; g < G; ++g) {
            float a0 = anchors[g*3+0], a1 = anchors[g*3+1], a2 = anchors[g*3+2];
            float dx0 = x0 - a0, dx1 = x1 - a1, dx2 = x2 - a2;
            float lg = -tau * (dx0*dx0 + dx1*dx1 + dx2*dx2);
            if (lg > best_logit) { best_logit = lg; best_g = g; }
        }
        float ssum = 0.f;
        for (int g = 0; g < G; ++g) {
            float a0 = anchors[g*3+0], a1 = anchors[g*3+1], a2 = anchors[g*3+2];
            float dx0 = x0 - a0, dx1 = x1 - a1, dx2 = x2 - a2;
            float lg = -tau * (dx0*dx0 + dx1*dx1 + dx2*dx2);
            ssum += expf(lg - best_logit);
        }
        for (int g = 0; g < G; ++g) {
            float a0 = anchors[g*3+0], a1 = anchors[g*3+1], a2 = anchors[g*3+2];
            float dx0 = x0 - a0, dx1 = x1 - a1, dx2 = x2 - a2;
            float lg = -tau * (dx0*dx0 + dx1*dx1 + dx2*dx2);
            s_fold[m * G + g] = f2bf(expf(lg - best_logit) / ssum);
        }
        if (hard_anchor) hard_anchor[m] = best_g;
    }
}

__global__ void k_anchor_soft_assign_bwd(const uint16_t* ds_fold, const uint16_t* s_fold, const uint16_t* x_hat, const float* anchors,
                                         uint16_t* dx_hat, float* danchors, int64_t M, int G, float tau) {
    // One CTA of 64 threads per row m; G <= 64
    int64_t m = blockIdx.x;
    __shared__ float sdl[64];
    __shared__ float sred[64];
    int g = threadIdx.x;
    float x0 = 0.f, x1 = 0.f, x2 = 0.f;
    if (g < G) {
        x0 = bf2f(x_hat[m * 3 + 0]); x1 = bf2f(x_hat[m * 3 + 1]); x2 = bf2f(x_hat[m * 3 + 2]);
        sred[g] = bf2f(ds_fold[m * G + g]) * bf2f(s_fold[m * G + g]);
    } else sred[g] = 0.f;
    __syncthreads();
    // reduce dot over G
    for (int s = 32; s > 0; s >>= 1) {
        if (g < s) sred[g] += sred[g + s];
        __syncthreads();
    }
    float dot = sred[0];
    __syncthreads();
    if (g < G) {
        float sg = bf2f(s_fold[m * G + g]);
        float dsg = bf2f(ds_fold[m * G + g]);
        float dl = sg * (dsg - dot);
        sdl[g] = dl;
        float a0 = anchors[g*3+0], a1 = anchors[g*3+1], a2 = anchors[g*3+2];
        float da0 = 2.0f * tau * dl * (x0 - a0);
        float da1 = 2.0f * tau * dl * (x1 - a1);
        float da2 = 2.0f * tau * dl * (x2 - a2);
        atomicAdd(&danchors[g*3+0], da0);
        atomicAdd(&danchors[g*3+1], da1);
        atomicAdd(&danchors[g*3+2], da2);
    }
    __syncthreads();
    if (g < 3) {
        float acc = 0.f;
        float xv = (g == 0 ? x0 : (g == 1 ? x1 : x2));
        // compute x_hat component xv directly from pointer for all 3 threads
        xv = bf2f(x_hat[m * 3 + g]);
        for (int j = 0; j < G; ++j) {
            float av = anchors[j*3 + g];
            acc += sdl[j] * 2.0f * tau * (av - xv);
        }
        dx_hat[m * 3 + g] = f2bf(acc);
    }
}

} // namespace

extern "C" {
void sxpl_launch_sphere_project(const uint16_t* x, uint16_t* out, int64_t rows, float eps, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int blocks = (int)min((int64_t)4096, (rows + 255) / 256); if (blocks < 1) blocks = 1;
    k_sphere_project<<<blocks, 256, 0, st>>>(x, out, rows, eps);
}
void sxpl_launch_sphere_project_bwd(const uint16_t* dx_hat, const uint16_t* x_tilde, uint16_t* dx_tilde, int64_t rows, float eps, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int blocks = (int)min((int64_t)4096, (rows + 255) / 256); if (blocks < 1) blocks = 1;
    k_sphere_project_bwd<<<blocks, 256, 0, st>>>(dx_hat, x_tilde, dx_tilde, rows, eps);
}
void sxpl_launch_anchor_soft_assign(const uint16_t* x_hat, const float* anchors, uint16_t* s_fold, int32_t* hard_anchor,
                                    int64_t M, int G, float tau, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    int blocks = (int)min((int64_t)4096, (M + 255) / 256); if (blocks < 1) blocks = 1;
    k_anchor_soft_assign<<<blocks, 256, 0, st>>>(x_hat, anchors, s_fold, hard_anchor, M, G, tau);
}
void sxpl_launch_anchor_soft_assign_bwd(const uint16_t* ds_fold, const uint16_t* s_fold, const uint16_t* x_hat, const float* anchors,
                                        uint16_t* dx_hat, float* danchors, int64_t M, int G, float tau, hipStream_t st) {
    SXPL_LAUNCH_TICK();
    k_anchor_soft_assign_bwd<<<(int)M, 64, 0, st>>>(ds_fold, s_fold, x_hat, anchors, dx_hat, danchors, M, G, tau);
}
} // extern "C"
