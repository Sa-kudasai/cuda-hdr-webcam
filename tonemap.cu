#include <cuda_runtime.h>
#include <math.h>

// Helper to calculate luminance from BGR
__device__ float getLuminance(float b, float g, float r) {
    return 0.0722f * b + 0.7152f * g + 0.2126f * r; 
}

__global__ void toneMapWebcamKernel(unsigned char* input, unsigned char* output, 
                                    int width, int height, 
                                    float exposure, float gamma, float saturation) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int idx = (y * width + x) * 3; // 3 channels: B, G, R

        // 1. Read BGR from memory and normalize to [0, 1]
        float b = input[idx] / 255.0f;
        float g = input[idx + 1] / 255.0f;
        float r = input[idx + 2] / 255.0f;

        // 2. Luminance & Exposure
        float lumIn = getLuminance(b, g, r);
        float lumExp = lumIn * exposure;

        // 3. Reinhard Tone Mapping (Compresses high values smoothly)
        float lumMapped = lumExp / (1.0f + lumExp);

        // 4. Re-apply color based on the new luminance
        float scale = (lumIn > 0.0001f) ? (lumMapped / lumIn) : 0.0f;
        float bMapped = b * scale;
        float gMapped = g * scale;
        float rMapped = r * scale;

        // 5. Saturation Boost
        bMapped = lumMapped + saturation * (bMapped - lumMapped);
        gMapped = lumMapped + saturation * (gMapped - lumMapped);
        rMapped = lumMapped + saturation * (rMapped - lumMapped);

        // 6. Gamma Correction (To look correct on modern monitors)
        float invGamma = 1.0f / gamma;
        bMapped = powf(fmaxf(0.0f, bMapped), invGamma);
        gMapped = powf(fmaxf(0.0f, gMapped), invGamma);
        rMapped = powf(fmaxf(0.0f, rMapped), invGamma);

        // 7. Clamp to [0, 255] and write back out
        output[idx]     = (unsigned char)fminf(fmaxf(bMapped * 255.0f, 0.0f), 255.0f);
        output[idx + 1] = (unsigned char)fminf(fmaxf(gMapped * 255.0f, 0.0f), 255.0f);
        output[idx + 2] = (unsigned char)fminf(fmaxf(rMapped * 255.0f, 0.0f), 255.0f);
    }
}

// Wrapper function to launch the kernel
extern "C" void launchToneMap(unsigned char* d_in, unsigned char* d_out, 
                              int width, int height, 
                              float exposure, float gamma, float saturation) {
    dim3 block(16, 16);
    dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
    
    toneMapWebcamKernel<<<grid, block>>>(d_in, d_out, width, height, exposure, gamma, saturation);
    cudaDeviceSynchronize();
}