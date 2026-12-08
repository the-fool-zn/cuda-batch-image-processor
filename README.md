# CUDA Batch Image Processor - Gaussian Blur + Sobel Edge Detection
## Purpose
Process 200+ images on GPU: blur to remove noise, then Sobel edge detection.
Common in computer vision, medical imaging, autonomous driving.
## Algorithm / Kernels
1. GaussianBlurKernel - 1 thread per pixel, 3x3 kernel 1 2 1 / 2 4 2 / 1 2 1 / 16, clamped borders.
2. SobelKernel - 1 thread per pixel, Gx/Gy Sobel, magnitude sqrt(Gx^2+Gy^2).
Both use 2D grid/block 16x16. Host only does file I/O and launches.
## Data
PGM P5 grayscale, no external library. generate_data.py creates 200 synthetic 256x256 images with circles, gradients, noise. Replace input/ with real PGM (e.g. SIPI) - code unchanged.
## How to Build and Run
python3 generate_data.py --count 200 --size 256
nvcc -std=c++17 main.cu -o image_processor.exe
./image_processor.exe -i input -o output -n 200 -t 256
## Args
-i input_dir, -o output_dir, -n num_images, -t threads
## Files
main.cu, Makefile, run.sh, generate_data.py, results.txt
## Code Style
Google C++ Style Guide.
## Results
200 x 256x256 images in one execution. See results.txt and proof/ for before/after.
