#include "aiisp_inference.h"
#include <chrono> 


extern "C" void launch_normalize_kernel(const uint16_t*, float*, size_t, float, cudaStream_t);
extern "C" void launch_float_to_uint16_kernel(const float*, uint16_t*, size_t, cudaStream_t);

AIISPInference::AIISPInference() {
}

AIISPInference::~AIISPInference() {
    release();
}


int AIISPInference::init(const char* engine_path, uint16_t* raw_in, uint16_t* raw_out) {

    if (g_trt) {
        std::cerr << "aiisp already initialized\n";
        return 1000;
    }
    g_trt = new TRTInfer();

    cudaMalloc(&input_dev_, rawSize_ * sizeof(float));
    cudaMalloc(&output_dev_, rawSize_ * sizeof(float));
    int ret = g_trt->init(std::string(engine_path), input_dev_, output_dev_);
    if (ret != 0) {
        std::cerr << "TRT init failed\n";
        delete g_trt;
        g_trt = nullptr;
        return ret;
    }

    CUDA_CHECK(cudaHostRegister(raw_in, rawSize_ * sizeof(uint16_t), cudaHostRegisterMapped));
    CUDA_CHECK(cudaHostGetDevicePointer(&raw_in_hostptr_, raw_in, 0));

    CUDA_CHECK(cudaHostRegister(raw_out, rawSize_ * sizeof(uint16_t), cudaHostRegisterMapped));
    CUDA_CHECK(cudaHostGetDevicePointer(&raw_out_hostptr_, raw_out, 0));

    return 0;
}

int AIISPInference::inference() {
    if (!g_trt) {
        std::cerr << "aiisp not initialized\n";
        return 2001;
    }

    auto start = std::chrono::high_resolution_clock::now();

    launch_normalize_kernel(raw_in_hostptr_, input_dev_, rawSize_, 1.0f, input_stream);
    cudaStreamSynchronize(input_stream);

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    std::cout << "Data Preprocess time: " << duration.count() << " ms" << std::endl;

    // run inference
    start = std::chrono::high_resolution_clock::now();
    int ret = g_trt->infer();
    if (ret != 0) {
        std::cerr << "TRT infer failed\n";
        return ret;
    }
    cudaStreamSynchronize(g_trt->get_stream());
    end = std::chrono::high_resolution_clock::now();
    duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    std::cout << "Inference time: " << duration.count() << " ms" << std::endl;


    start = std::chrono::high_resolution_clock::now();
    launch_float_to_uint16_kernel(output_dev_, raw_out_hostptr_, rawSize_, output_stream);
    cudaStreamSynchronize(output_stream);
    end = std::chrono::high_resolution_clock::now();
    duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    std::cout << "outData Preprocess time: " << duration.count() << " ms" << std::endl;

    return 0;
}

cudaStream_t AIISPInference::get_inference_stream() {
    return g_trt->get_stream();
}


cudaStream_t AIISPInference::get_input_stream() {
    return input_stream;
}

cudaStream_t AIISPInference::get_output_stream() {
    return output_stream;
}

void AIISPInference::release() {
    if (g_trt) {
        g_trt->destroy();
        delete g_trt;
        g_trt = nullptr;
    }
};
