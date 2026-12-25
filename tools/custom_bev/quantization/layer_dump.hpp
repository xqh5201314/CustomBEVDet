#pragma once
#include "calibrator.hpp"
#include <regex>

namespace bev_quant {
using namespace nvinfer1;

// Only called on a separate diagnostic build. Exporting a tensor changes the
// optimizer's available fusions, so the original engine is evaluated separately.
inline void expose(INetworkDefinition& net, const fs::path& taps) {
    std::map<string, ITensor*> tensors;
    for (int i = 0; i < net.getNbLayers(); ++i) {
        auto layer = net.getLayer(i);
        for (int j = 0; j < layer->getNbOutputs(); ++j) {
            auto t = layer->getOutput(j);
            if (t && t->getName()) tensors.emplace(t->getName(), t);
        }
    }
    auto rows = YAML::LoadFile(taps.string());
    check(rows.IsSequence() && rows.size(), "Empty tap list");
    for (auto row : rows) {
        auto name = row["tensor"].as<string>();
        check(tensors.count(name), "TRT parser lost tensor " + name);
        auto t = tensors.at(name);
        if (t->isNetworkOutput()) continue;
        check(!t->isShapeTensor() && t->getType() == DataType::kFLOAT,
              "Unexpected activation " + name);
        net.markOutput(*t);
        t->setType(DataType::kFLOAT);
    }
}

// Consume the exact production input dump (including variable length ranks).
// Keep only one frame on device. All bindings must be linear and 32 bits.
inline int dump(ILogger& logger, const fs::path& plan, const fs::path& input, const fs::path& out) {
    auto bytes = read(plan);
    std::unique_ptr<IRuntime> rt(createInferRuntime(logger));
    check(bool(rt), "No runtime");
    std::unique_ptr<ICudaEngine> engine(rt->deserializeCudaEngine(bytes.data(), bytes.size()));
    check(bool(engine) && engine->getNbOptimizationProfiles() == 1, "Invalid engine");
    std::unique_ptr<IExecutionContext> ctx(engine->createExecutionContext());
    check(bool(ctx), "No execution context");
    vector<void*> ptr(engine->getNbBindings());
    vector<size_t> sizes(ptr.size());
    std::regex safe("[A-Za-z0-9_.-]+");
    YAML::Emitter shapes;
    shapes << YAML::Flow << YAML::DoubleQuoted << YAML::BeginMap;
    for (bool isInput : {true, false}) {
        for (int i = 0; i < engine->getNbBindings(); ++i) {
            if (isInput != engine->bindingIsInput(i)) continue;
            string k(engine->getBindingName(i));
            bool index = isInput && k != "img";
            check(std::regex_match(k, safe) && engine->getBindingFormat(i) == TensorFormat::kLINEAR &&
                  engine->getBindingDataType(i) == (index ? DataType::kINT32 : DataType::kFLOAT),
                  "Unexpected binding " + k);
            vector<char> data;
            if (isInput) {
                data = read(input / (k + (index ? ".i32" : ".f32")));
                if (index) {
                    Dims d{1, {int(data.size()/4)}};
                    check(ctx->setBindingDimensions(i, d), "Cannot set " + k);
                }
            }
            auto d = ctx->getBindingDimensions(i);
            check(d.nbDims > 0, "Invalid shape " + k);
            size_t n = 4;
            if (!isInput) shapes << YAML::Key << k << YAML::Value << YAML::BeginSeq;
            for (int j = 0; j < d.nbDims; ++j) {
                check(d.d[j] > 0, "Unresolved shape " + k);
                n *= d.d[j];
                if (!isInput) shapes << d.d[j];
            }
            sizes[i] = n;
            cudaCheck(cudaMalloc(&ptr[i], n));
            if (isInput) {
                check(data.size() == n, "Input size mismatch " + k);
                cudaCheck(cudaMemcpy(ptr[i], data.data(), n, cudaMemcpyHostToDevice));
            } else shapes << YAML::EndSeq;
        }
    }
    check(ctx->executeV2(ptr.data()), "Layer inference failed");
    fs::create_directories(out);
    for (int i = 0; i < engine->getNbBindings(); ++i) {
        if (!engine->bindingIsInput(i)) {
            vector<char> host(sizes[i]);
            cudaCheck(cudaMemcpy(host.data(), ptr[i], sizes[i], cudaMemcpyDeviceToHost));
            write(out / (string(engine->getBindingName(i)) + ".f32"), host.data(), host.size());
        }
        cudaCheck(cudaFree(ptr[i]));
    }
    shapes << YAML::EndMap;
    write(out / "shapes.json", shapes.c_str(), shapes.size());
    return 0;
}
} // namespace bev_quant
