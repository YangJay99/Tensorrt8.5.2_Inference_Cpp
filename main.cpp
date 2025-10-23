#include <iostream>
#include <filesystem>
#include <vector>
#include <string>
#include <algorithm>
#include <fstream>

#include "aiisp_inference.h"
#include "utils.h"

namespace fs = std::filesystem;

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cout << "Usage: " << argv[0] << " <engine_file> <input_raw_dir> <output_raw_dir>\n";
        return -1;
    }

    std::string enginePath = argv[1];
    std::string inputDir = argv[2];
    std::string outputDir = argv[3];

    // create output dir if not exist
    fs::create_directories(outputDir);


    // List raw files in inputDir (extension .raw)
    std::vector<fs::path> raws;
    for (auto &p : fs::directory_iterator(inputDir)) {
        if (p.is_regular_file()) {
            auto ext = p.path().extension().string();
            if (ext == ".raw") raws.push_back(p.path());
        }
    }

    
    if (raws.empty()) {
        std::cerr << "No .raw files found in " << inputDir << "\n";
        // aiisp_inference.release();
        return -1;
    }

    // sort by filename
    std::sort(raws.begin(), raws.end());

    // constants must match aiisp internal assumptions (rawH/rawW). If different, change aiisp_init interface and code.
    const int rawH = 2160;
    const int rawW = 3840;
    const size_t rawSize = static_cast<size_t>(rawH) * rawW;

    std::vector<uint16_t> inRaw(rawSize);
    std::vector<uint16_t> outRaw(rawSize);


    AIISPInference aiisp_inference;
    if (aiisp_inference.init(enginePath.c_str(), inRaw.data(), outRaw.data())) {
        std::cerr << "init failed\n";
        return -1;
    }

    for (size_t i = 0; i < raws.size(); ++i) {
        std::cout << "Processing " << raws[i] << " (" << i+1 << "/" << raws.size() << ")\n";
        // read file
        try {
            utils::readRawFileToBuffer(raws[i].string(), inRaw);
        } catch (const std::exception &e) {
            std::cerr << "Failed to read raw: " << e.what() << "\n";
            continue;
        }

        // Call aiisp inference: inputs and outputs are raw pointers
        auto start = std::chrono::high_resolution_clock::now();
        int ret = aiisp_inference.inference();
        if (ret != 0) {
            std::cerr << "inference failed for " << raws[i] << "\n";
            continue;
        }
        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
        std::cout << "All inference time: " << duration.count() << " ms\n";

        // save output to outputDir with same filename
        fs::path outPath = fs::path(outputDir) / raws[i].filename();
        try {
            utils::saveRawFile(outPath.string(), outRaw);
        } catch (const std::exception &e) {
            std::cerr << "Failed to save output raw: " << e.what() << "\n";
        }
    }

    aiisp_inference.release();
    std::cout << "All done.\n";
    return 0;
}
