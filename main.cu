#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <filesystem>
#include <chrono>
#include <algorithm>
#include <cuda_runtime.h>
namespace fs = std::filesystem;
bool ReadPgm(const std::string& path, std::vector<unsigned char>& img, int& w, int& h) {
    FILE* f = fopen(path.c_str(), "rb"); if (!f) return false;
    char magic[3] = {0}; fscanf(f, "%2s", magic);
    if (strcmp(magic, "P5") != 0) { fclose(f); return false; }
    int maxv = 0; fscanf(f, "%d %d %d", &w, &h, &maxv); fgetc(f);
    img.resize(w * h); fread(img.data(), 1, w * h, f); fclose(f); return true;
}
bool WritePgm(const std::string& path, const std::vector<unsigned char>& img, int w, int h) {
    FILE* f = fopen(path.c_str(), "wb"); if (!f) return false;
    fprintf(f, "P5\n%d %d\n255\n", w, h); fwrite(img.data(), 1, w * h, f); fclose(f); return true;
}
__global__ void GaussianBlurKernel(const unsigned char* in, unsigned char* out, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    const int k[3][3] = {{1,2,1},{2,4,2},{1,2,1}}; int sum = 0;
    for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) {
        int nx = min(max(x + dx, 0), w - 1); int ny = min(max(y + dy, 0), h - 1);
        sum += in[ny * w + nx] * k[dy + 1][dx + 1];
    }
    out[y * w + x] = (unsigned char)(sum / 16);
}
__global__ void SobelKernel(const unsigned char* in, unsigned char* out, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    if (x == 0 || y == 0 || x == w - 1 || y == h - 1) { out[y * w + x] = 0; return; }
    int gx = -in[(y-1)*w+x-1] - 2*in[y*w+x-1] - in[(y+1)*w+x-1] + in[(y-1)*w+x+1] + 2*in[y*w+x+1] + in[(y+1)*w+x+1];
    int gy = -in[(y-1)*w+x-1] - 2*in[(y-1)*w+x] - in[(y-1)*w+x+1] + in[(y+1)*w+x-1] + 2*in[(y+1)*w+x] + in[(y+1)*w+x+1];
    int mag = (int)sqrtf((float)(gx*gx + gy*gy)); out[y * w + x] = (unsigned char)min(mag, 255);
}
int main(int argc, char** argv) {
    std::string input_dir = "input", output_dir = "output"; int threads = 256; int max_images = 1000000;
    for (int i = 1; i < argc; i++) { std::string a = argv[i];
        if (a == "-i" && i+1 < argc) input_dir = argv[++i];
        else if (a == "-o" && i+1 < argc) output_dir = argv[++i];
        else if (a == "-t" && i+1 < argc) threads = atoi(argv[++i]);
        else if (a == "-n" && i+1 < argc) max_images = atoi(argv[++i]); }
    fs::create_directories(output_dir);
    std::vector<fs::path> files;
    for (auto& e : fs::directory_iterator(input_dir)) if (e.path().extension() == ".pgm") files.push_back(e.path());
    std::sort(files.begin(), files.end()); if ((int)files.size() > max_images) files.resize(max_images);
    printf("Found %zu PGM images in %s\n", files.size(), input_dir.c_str());
    dim3 block(16, 16); auto t0 = std::chrono::high_resolution_clock::now(); long total_pixels = 0;
    for (auto& p : files) {
        std::vector<unsigned char> h_in, h_blur, h_out; int w = 0, h = 0;
        if (!ReadPgm(p.string(), h_in, w, h)) continue;
        h_blur.resize(w*h); h_out.resize(w*h);
        unsigned char *d_in=nullptr, *d_blur=nullptr, *d_out=nullptr;
        cudaMalloc(&d_in, w*h); cudaMalloc(&d_blur, w*h); cudaMalloc(&d_out, w*h);
        cudaMemcpy(d_in, h_in.data(), w*h, cudaMemcpyHostToDevice);
        dim3 grid((w + block.x - 1)/block.x, (h + block.y - 1)/block.y);
        GaussianBlurKernel<<<grid, block>>>(d_in, d_blur, w, h);
        SobelKernel<<<grid, block>>>(d_blur, d_out, w, h);
        cudaDeviceSynchronize(); cudaMemcpy(h_out.data(), d_out, w*h, cudaMemcpyDeviceToHost);
        WritePgm((fs::path(output_dir) / p.filename()).string(), h_out, w, h);
        cudaFree(d_in); cudaFree(d_blur); cudaFree(d_out); total_pixels += (long)w * h;
        printf("Processed %s %dx%d\n", p.filename().string().c_str(), w, h);
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double secs = std::chrono::duration<double>(t1 - t0).count();
    printf("Done: %zu images, %ld pixels in %.3f sec = %.1f MPix/sec\n", files.size(), total_pixels, secs, total_pixels/secs/1e6);
    return 0;
}
