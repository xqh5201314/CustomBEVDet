#pragma once

#include <NvInfer.h>
#include <cuda_runtime.h>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <vector>

namespace bev_quant {
namespace fs = std::filesystem;
using std::string;
using std::vector;

inline void check(bool ok, const string& message) {
    if (!ok) throw std::runtime_error(message);
}

inline void cudaCheck(cudaError_t rc) {
    check(rc == cudaSuccess, cudaGetErrorString(rc));
}

inline vector<char> read(const fs::path& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    check(f && f.tellg() > 0, "Cannot read " + path.string());
    vector<char> data(static_cast<size_t>(f.tellg()));
    f.seekg(0);
    check(bool(f.read(data.data(), data.size())), "Short file " + path.string());
    return data;
}

inline void write(const fs::path& path, const void* data, size_t bytes) {
    fs::path tmp = path.string() + ".tmp";
    std::ofstream f(tmp, std::ios::binary);
    f.write(static_cast<const char*>(data), bytes);
    f.close();
    check(bool(f), "Cannot write " + tmp.string());
    fs::rename(tmp, path);
}

// A calibration profile has one fixed shape. Zero-length intervals are ignored
// by every BEVPoolV2 kernel, so padding never overwrites the first occupied cell.
struct Batches {
    fs::path dir, cache;
    int points = 0, cells = 0, cursor = 0;
    bool reused = false, failed = false;
    YAML::Node rows;
    std::map<string, size_t> sizes;
    std::map<string, void*> gpu;
    vector<char> cacheBytes;

    Batches(const fs::path& root, const fs::path& path, int imageElements)
        : dir(root / "calib"), cache(path), rows(YAML::LoadFile((dir/"manifest.json").string())) {
        check(rows.IsSequence() && rows.size() > 0, "Empty calibration set");
        for (auto row : rows) {
            int p = row["points"].as<int>(), c = row["cells"].as<int>();
            check(p >= c && c > 0, "Invalid calibration shape");
            points = std::max(p, points);
            cells = std::max(c, cells);
        }
        sizes = {{"img", imageElements}, {"ranks_depth", points}, {"ranks_feat", points},
                 {"ranks_bev", points}, {"interval_starts", cells}, {"interval_lengths", cells}};
        if (fs::exists(cache)) cacheBytes = read(cache);
    }
    ~Batches() { for (auto& x : gpu) cudaFree(x.second); }

    bool next(void** ptrs, const char* const* names, int count) {
        if (cursor == int(rows.size())) return false;
        check(count == int(sizes.size()), "Unexpected input count");
        auto row = rows[cursor];
        auto d = dir / std::to_string(cursor);
        for (int i = 0; i < count; ++i) {
            string k(names[i]);
            size_t n = sizes.at(k);
            size_t expected = k == "img" ? n :
                row[k.find("ranks_") == 0 ? "points" : "cells"].as<size_t>();
            auto input = read(d / (k + (k == "img" ? ".f32" : ".i32")));
            check(input.size() == expected * 4 && expected <= n, "Calibration input size: " + k);
            input.resize(n * 4, 0);
            if (!gpu[k]) cudaCheck(cudaMalloc(&gpu[k], input.size()));
            cudaCheck(cudaMemcpy(gpu[k], input.data(), input.size(), cudaMemcpyHostToDevice));
            ptrs[i] = gpu[k];
        }
        std::cout << "calibration " << ++cursor << "/" << rows.size() << std::endl;
        return true;
    }
};

template<class Base>
class Calibrator final : public Base {
    Batches& batches;
public:
    explicit Calibrator(Batches& b) : batches(b) {}
    int getBatchSize() const noexcept override { return 1; }
    bool getBatch(void* bindings[], const char* names[], int count) noexcept override {
        try { return batches.next(bindings, names, count); }
        catch (const std::exception& e) {
            std::cerr << "Calibration failed: " << e.what() << '\n';
            batches.failed = true;
            return false;
        }
    }
    const void* readCalibrationCache(size_t& len) noexcept override {
        len = batches.cacheBytes.size();
        batches.reused = len > 0;
        return len ? batches.cacheBytes.data() : nullptr;
    }
    void writeCalibrationCache(const void* ptr, size_t len) noexcept override {
        try {
            check(len > 0 && !batches.failed && batches.cursor == int(batches.rows.size()),
                  "Incomplete calibration");
            write(batches.cache, ptr, len);
        } catch (const std::exception& e) {
            std::cerr << "Calibration cache failed: " << e.what() << '\n';
            batches.failed = true;
        }
    }
};
} // namespace bev_quant
