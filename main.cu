#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include <iostream>
#include <vector>
#include <algorithm>
#include <chrono>
#include <cuda_runtime.h>

using namespace std;

__global__ void nlm_kernel(float4* __restrict__ output, int width, int height, int S, int P, float h_sq, cudaTextureObject_t texObj) {
    // 2D grid partitioning mapped to pixel coordinates (x, y)
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float pixel_sum_x = 0.0f;
    float pixel_sum_y = 0.0f;
    float pixel_sum_z = 0.0f;
    float weight_sum = 0.0f;

    for (int j = -S; j <= S; j++) { // 2S+1 iterations for search window height
        for (int i = -S; i <= S; i++) { // 2S+1 iterations for search window width
            int qy = y + j;
            int qx = x + i;

            // boundary check to temporarily ignore out of bounds targets
            if (qy < 0 || qy >= height || qx < 0 || qx >= width)
                continue;

            float dist_sq = 0.0f;
            int patch_count = 0;

            for (int pj = -P; pj <= P; pj++) { // 2P+1 iterations for patch height
                for (int pi = -P; pi <= P; pi++) { // 2P+1 iterations for patch width
                    // Fetching data using texture hardware (overlapping pixels hit the texture cache also handles out of bounds automatically)
                    float4 val_p = tex2D<float4>(texObj, x + pi + 0.5f, y + pj + 0.5f);
                    float4 val_q = tex2D<float4>(texObj, qx + pi + 0.5f, qy + pj + 0.5f);
                    
                    float diff_x = val_p.x - val_q.x;
                    float diff_y = val_p.y - val_q.y;
                    float diff_z = val_p.z - val_q.z;
                    
                    dist_sq += (diff_x * diff_x + diff_y * diff_y + diff_z * diff_z); // L2 distance squared
                    patch_count++;
                }
            }

            if (patch_count > 0) {
                dist_sq /= patch_count;
            }

            // Weight calculation
            float w = expf(-dist_sq / h_sq);

            float4 val_target = tex2D<float4>(texObj, qx + 0.5f, qy + 0.5f);
            pixel_sum_x += w * val_target.x;
            pixel_sum_y += w * val_target.y;
            pixel_sum_z += w * val_target.z;
            weight_sum += w;
        }
    }

    int center_idx = y * width + x;

    // Coalesced memory writes across neighboring threads within the standard warp
    if (weight_sum > 0.0f) {
        output[center_idx] = make_float4(pixel_sum_x / weight_sum, pixel_sum_y / weight_sum, pixel_sum_z / weight_sum, 1.0f);
    }
    else {
        output[center_idx] = tex2D<float4>(texObj, x + 0.5f, y + 0.5f);
    }
}

float4* NLM_MultiPass(float4* d_input, float4* d_output, int width, int height, int S, int P, float h, int num_passes) {
    float h_sq = h * h;

    dim3 blockSize(16, 16);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x, (height + blockSize.y - 1) / blockSize.y);

    cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc<float4>(); // 4 channels for RGBA

    float4* current_input = d_input;
    float4* current_output = d_output;

    for (int pass = 0; pass < num_passes; pass++) {
        // 2D CUDA Array for texture
        cudaArray_t cuArray;
        cudaMallocArray(&cuArray, &channelDesc, width, height);

        // Copy current input to 2D Array
        cudaMemcpy2DToArray(cuArray, 0, 0, current_input, width * sizeof(float4), width * sizeof(float4), height, cudaMemcpyDeviceToDevice);

        // Setup Texture Resource Descriptor pointing to CUDA Array
        cudaResourceDesc resDesc;
        memset(&resDesc, 0, sizeof(resDesc));
        resDesc.resType = cudaResourceTypeArray;
        resDesc.res.array.array = cuArray;

        // Texture Object Configuration Descriptor for hardware supported out of bounds
        cudaTextureDesc texDesc;
        memset(&texDesc, 0, sizeof(texDesc));
        texDesc.addressMode[0] = cudaAddressModeMirror; // Hardware mirroring for X
        texDesc.addressMode[1] = cudaAddressModeMirror; // Hardware mirroring for Y
        texDesc.filterMode = cudaFilterModePoint;
        texDesc.readMode = cudaReadModeElementType;
        texDesc.normalizedCoords = 0; // use unnormalized coordinates

        cudaTextureObject_t texObj = 0; // Texture Object handle
        cudaCreateTextureObject(&texObj, &resDesc, &texDesc, NULL); //

        // Kernel launch
        nlm_kernel<<<gridSize, blockSize>>>(current_output, width, height, S, P, h_sq, texObj);

        cudaDeviceSynchronize();
        cudaDestroyTextureObject(texObj);
        cudaFreeArray(cuArray);

        // Swap pointers for the next pass
        std::swap(current_input, current_output);
    }

    return current_input;
}

int main() {
    int width, height, channels;

    // 4 channels to fit float4 (as in gpu arch.)
    unsigned char* img = stbi_load("image.png", &width, &height, &channels, 4);

    if (img == nullptr) {
        std::cout << "Image couldnt be loaded." << std::endl;
        return -1;
    }

    std::cout << "Image loaded: " << width << "x" << height << " Original Channels: " << channels << std::endl;

    std::vector<float4> input(width * height);
    std::vector<float4> output(width * height);

    // normalizing to [0, 1] range for gpu
    for (int i = 0; i < width * height; i++) {
        input[i] = make_float4(img[i * 4 + 0] / 255.0f, img[i * 4 + 1] / 255.0f, img[i * 4 + 2] / 255.0f, img[i * 4 + 3] / 255.0f);
    }

    // Parameters
    int S = 7; // Search Window Size
    int P = 2; // Patch Size
    float h = 0.1f;  // Filtering Parameter (higher h means more smoothing)
    int numOfPasses = 2; // Multi pass count

    std::cout << "CUDA processing started." << std::endl;

    // Warm-up to initialize CUDA context (prevent initialization overhead from affecting timing)
    cudaFree(0);

    size_t bytes = width * height * sizeof(float4);
    float4 *d_input, *d_output;
    cudaMalloc(&d_input, bytes);
    cudaMalloc(&d_output, bytes);

    cudaMemcpy(d_input, input.data(), bytes, cudaMemcpyHostToDevice);

    cudaDeviceSynchronize();


    auto start_time = std::chrono::high_resolution_clock::now();

    float4* final_d_output = NLM_MultiPass(d_input, d_output, width, height, S, P, h, numOfPasses);

    auto end_time = std::chrono::high_resolution_clock::now();


    cudaMemcpy(output.data(), final_d_output, bytes, cudaMemcpyDeviceToHost);

    std::chrono::duration<double> elapsed = end_time - start_time;

    cudaFree(d_input);
    cudaFree(d_output);

    std::cout << "Processing completed on GPU. Elapsed time: " << elapsed.count() << " seconds." << std::endl;

    // Save
    std::vector<unsigned char> out_img(width * height * channels); // using original channels for saving
    for (int i = 0; i < width * height; i++) {
        out_img[i * channels + 0] = (unsigned char)(std::min(1.0f, std::max(0.0f, output[i].x)) * 255.0f);
        if (channels >= 2) out_img[i * channels + 1] = (unsigned char)(std::min(1.0f, std::max(0.0f, output[i].y)) * 255.0f);
        if (channels >= 3) out_img[i * channels + 2] = (unsigned char)(std::min(1.0f, std::max(0.0f, output[i].z)) * 255.0f);
        if (channels == 4) out_img[i * channels + 3] = (unsigned char)(std::min(1.0f, std::max(0.0f, output[i].w)) * 255.0f);
    }

    stbi_write_jpg("denoised_color_result_gpu.jpg", width, height, channels, out_img.data(), 90);

    stbi_image_free(img);
    return 0;
}