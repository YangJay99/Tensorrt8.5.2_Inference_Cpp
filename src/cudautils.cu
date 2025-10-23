#include <cuda_runtime.h>
#include <stdint.h>

__global__ void normalize_uint16_to_float(const uint16_t* src, float* dst, size_t n, float div)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = static_cast<float>(src[idx]) / div;
}

extern "C" void launch_normalize_kernel(const uint16_t* src, float* dst, size_t n, float div, cudaStream_t stream)
{
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    normalize_uint16_to_float<<<blocks, threads, 0, stream>>>(src, dst, n, div);
}


__global__ void float_to_uint16(const float* src, uint16_t* dst, size_t n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = static_cast<uint16_t>(src[idx]);
}

extern "C" void launch_float_to_uint16_kernel(const float* src, uint16_t* dst, size_t n, cudaStream_t stream)
{
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    float_to_uint16<<<blocks, threads, 0, stream>>>(src, dst, n);
}


__global__ void mask_replace_kernel(
    const float* current_frame, const float* denoise_img, float* out,
    float threshold, int B, int C, int H, int W)
{
    int b = blockIdx.z;
    int h = blockIdx.y * blockDim.y + threadIdx.y;
    int w = blockIdx.x * blockDim.x + threadIdx.x;

    if (h >= H || w >= W) return;

    int strideHW = H * W;
    int strideCHW = C * strideHW;
    int base_idx = b * strideCHW + h * W + w;

    bool all_over = true;
    #pragma unroll
    for (int c = 0; c < C; ++c) {
        float val = current_frame[base_idx + c * strideHW];
        if (val < threshold) {
            all_over = false;
            break;
        }
    }

    #pragma unroll
    for (int c = 0; c < C; ++c) {
        int idx = base_idx + c * strideHW;
        out[idx] = all_over ? current_frame[idx] : denoise_img[idx];
    }
}

void launch_mask_replace(
    const float* current_frame, const float* denoise_img, float* out,
    float threshold, int B, int C, int H, int W, cudaStream_t stream)
{
    dim3 block(16, 16);
    dim3 grid((W + block.x - 1) / block.x,
              (H + block.y - 1) / block.y,
              B);
    mask_replace_kernel<<<grid, block, 0, stream>>>(
        current_frame, denoise_img, out, threshold, B, C, H, W);
}
