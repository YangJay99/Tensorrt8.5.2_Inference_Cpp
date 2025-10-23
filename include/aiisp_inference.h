#pragma once
#include "tensorrt_inference.h"
#include "utils.h"
#include <cstddef>
#include <cstdint>
#include <vector>
#include <cstring>
#include <iostream>
#include <memory>
#include <algorithm>

class AIISPInference{
public:
    // 构造函数
    AIISPInference();

    // 析构函数
    ~AIISPInference();

    // 初始化（传入 TensorRT engine 路径）
    // 返回 0 表示成功
    int init(const char* engine_path, uint16_t* raw_in, uint16_t* raw_out);

    // 推理接口（外部仅见 raw 输入/输出指针）
    // 返回 0 表示成功
    int inference();

    // 获取推理流
    cudaStream_t get_inference_stream();

    // 获取输入流
    cudaStream_t get_input_stream();

    // 获取输出流
    cudaStream_t get_output_stream();

    // 释放（销毁内部资源）
    void release();

private:
    TRTInfer* g_trt=nullptr;
    int rawH = 2160;
    int rawW = 3840;
    size_t rawSize_ = static_cast<size_t>(rawH) * rawW;


    float* input_dev_ = nullptr;
    float* output_dev_ = nullptr;

    uint16_t* raw_in_hostptr_= nullptr;
    uint16_t* raw_out_hostptr_ = nullptr;

    cudaStream_t input_stream = nullptr;
    cudaStream_t output_stream = nullptr;
};

