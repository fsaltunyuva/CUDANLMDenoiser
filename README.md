# CUDA Non-Local Means (NLM) Denoiser

Non-Local Means (NLM) Denoiser implementation on CUDA for the term project of the MMI713 (Applied Parallel Programming on GPU) course.

![Denoising Example](denoising_example.png)

*Denoising example for my [CUDA Path Tracer](https://github.com/fsaltunyuva/GPUNLMDenoiser) render with specified parameters.*

Non-Local Means (NLM) denoiser is proposed by [Buades et al.](https://ieeexplore.ieee.org/document/1467423) in 2005. It is an image denoising algorithm that works by averaging pixels based on their similarity, rather than just their spatial proximity. The NLM algorithm computes the denoised value of a pixel as a weighted average of all pixels in the image, where the weights are determined by the similarity between the pixel and its neighbors.

Algorithm consists of these parameters:
- **Search Window Radius (S)**: The radius of the search window around the target pixel. This defines the area in which the algorithm will look for similar pixels.

- **Patch Radius (P)**: The radius of the patch around each pixel. This defines the size of the neighborhood that will be compared for similarity.

- **Decay Parameter (h)**: A parameter that controls the degree of filtering. A larger value of h results in more aggressive smoothing, while a smaller value preserves more details.

I implemented the NLM denoiser on CUDA to investigate the speed up of the GPU version against the CPU version and also test against the OpenCV implementation (cv::cuda::fastNlMeansDenoisingColored). I implemented the same algorithm as I used in my CPU version with texture memory with hardware support for out of bounds checking (via `cudaAddressModeMirror`) and caching (via `tex2D<float4>`). 

I used [stb image library](https://github.com/nothings/stb) to save the rendered images in PNG format.