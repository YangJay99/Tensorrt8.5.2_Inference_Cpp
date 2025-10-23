#include "tensorrt_inference.h"
#include <fstream>
#include <iostream>
#include <vector>
#include <string>
#include <cassert>
#include <chrono>

using namespace nvinfer1;

#define CUDA_CHECK(status) \
    do { cudaError_t err = status; if (err != cudaSuccess) { \
        std::cerr << "CUDA Error: " << cudaGetErrorString(err) << std::endl; return false; } } while(0)

class Logger : public ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity != Severity::kVERBOSE)
            std::cout << "[TensorRT] " << msg << std::endl;
    }
} gLogger;


inline static const char* dataTypeToString(nvinfer1::DataType dtype)
{
    switch (dtype)
    {
        case nvinfer1::DataType::kFLOAT: return "FP32";
        case nvinfer1::DataType::kHALF:  return "FP16";
        case nvinfer1::DataType::kINT8:  return "INT8";
        case nvinfer1::DataType::kINT32: return "INT32";
        case nvinfer1::DataType::kBOOL:  return "BOOL";
        case nvinfer1::DataType::kUINT8: return "UINT8"; 
        default: return "UNKNOWN";
    }
}

TRTInfer::TRTInfer() {
}

TRTInfer::~TRTInfer() {
    destroy();
}


int TRTInfer::init(const std::string& engineFile,
                    void* input_dev,
                    void* output_dev) {
    singleBytes_ = 3840*2160*4*sizeof(float);
    runtime_ = createInferRuntime(gLogger);
    if (!runtime_) {
        std::cerr << "Failed to create runtime\n";
        return 1001;
    }

    std::ifstream ifs(engineFile, std::ios::binary);
    if (!ifs) {
        std::cerr << "Failed to open engine file: " << engineFile << std::endl;
        return 1002;
    }
    ifs.seekg(0, std::ios::end);
    size_t fsize = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0, std::ios::beg);
    std::vector<char> data(fsize);
    ifs.read(data.data(), fsize);

    engine_ = runtime_->deserializeCudaEngine(data.data(), fsize);
    if (!engine_) {
        std::cerr << "Failed to deserialize engine\n";
        return 1003;
    }

    context_ = engine_->createExecutionContext();
    if (!context_) {
        std::cerr << "Failed to create execution context\n";
        return 1004;
    }

    CUDA_CHECK(cudaStreamCreate(&stream_));

    printf("------------------ Tensorrt model Input/Output Tensor Info ------------------ \n");
    int nbIOTensors = engine_->getNbIOTensors();
    for (int i = 0; i < nbIOTensors; ++i) {
        const char* name = engine_->getIOTensorName(i);
        if (name == nullptr) {
            fprintf(stderr, "Warning: Tensor index %d has no name\n", i);
            continue;
        }

        // 获取输入/输出模式
        nvinfer1::TensorIOMode mode = engine_->getTensorIOMode(name);
        const char* modeStr = (mode == nvinfer1::TensorIOMode::kINPUT) ? "Input" : "Output";

        // 获取TensorRT的Dims并转换为vector<int>
        nvinfer1::Dims dims = engine_->getTensorShape(name);
        nvinfer1::DataType dtype = engine_->getTensorDataType(name);
        std::vector<int> dimsVec;
        dimsVec.reserve(dims.nbDims);  // 预留空间，提升效率
        for (int d = 0; d < dims.nbDims; ++d) {
            dimsVec.push_back(dims.d[d]);  // 提取每个维度的值
        }
        // 打印张量信息
        std::cout << "Name: "<< name << "(" << modeStr << ")" << "\nDataType: "<< dataTypeToString(dtype) << "\nDims:  [";
        for (size_t j = 0; j < dimsVec.size(); ++j) {
            printf("%d", dimsVec[j]);
            if (j != dimsVec.size() - 1) {
                printf(",");
            }
        }
        printf("]\n");
    }
    printf("------------------------------------------------------------------------------------------ \n");
    context_->setTensorAddress("current_frame", input_dev);
    context_->setTensorAddress("denoise_img", output_dev);

    CUDA_CHECK(cudaMalloc(&fusion_dev, singleBytes_));
    // context_->setTensorAddress("pre_fusion", fusion_dev);
    context_->setTensorAddress("fusion_img", fusion_dev);


    std::cout << "Host memory mapped successfully. Zero-copy ready." << std::endl;
    return 0;
}

int TRTInfer::infer() {
    if (!context_) {
        std::cerr << "Failed to create execution context\n";
        return 2001;
    }
    context_->setTensorAddress("pre_fusion", fusion_dev);
    auto start = std::chrono::high_resolution_clock::now();

    if (!context_->enqueueV3(stream_)) {
        std::cerr << "enqueueV3 failed\n";
        return 2002;
    }

    // CUDA_CHECK(cudaStreamSynchronize(stream_));

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    std::cout << "Inference done. Total time: " << duration.count() << " ms" << std::endl;


    return 0;
}

cudaStream_t TRTInfer::get_stream(){
    return stream_;
}

void TRTInfer::destroy() {
    context_->destroy();
    engine_->destroy();
    runtime_->destroy();
    cudaStreamDestroy(stream_);
    cudaFree(fusion_dev);  
}
