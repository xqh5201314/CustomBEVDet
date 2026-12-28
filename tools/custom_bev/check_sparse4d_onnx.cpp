// Validate the TensorRT parser's resolved I/O against the Sparse4D runtime.
// Link the runtime library with --no-as-needed to register its DFA/DCNv2 plugins.
#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {
class Logger : public nvinfer1::ILogger {
    void log(Severity level, const char* text) noexcept override {
        if (level <= Severity::kERROR) std::cerr << text << '\n';
    }
};

struct Binding {
    std::string name;
    std::vector<std::int64_t> shape;
    nvinfer1::DataType type = nvinfer1::DataType::kFLOAT;
};

bool check(const nvinfer1::ITensor& tensor, const Binding& expected) {
    const auto dims = tensor.getDimensions();
    std::vector<std::int64_t> actual;
    for (int i = 0; i < dims.nbDims; ++i) actual.push_back(dims.d[i]);
    std::cout << tensor.getName() << (tensor.getType() == nvinfer1::DataType::kINT32 ? " int32" : " float");
    for (auto value : actual) std::cout << ' ' << value;
    std::cout << '\n';
    if (expected.name == tensor.getName() && expected.shape == actual && expected.type == tensor.getType())
        return true;
    std::cerr << "Unexpected name, dimensions or type for " << expected.name << '\n';
    return false;
}
}  // namespace

int main(int argc, char** argv) {
    const std::string variant = argc == 3 ? argv[1] : "";
    const bool h4 = variant == "v1_h4";
    const bool v1 = h4 || variant == "v1_h1";
    if (!v1 && variant != "v2" && variant != "v3") {
        std::cerr << "Usage: check_sparse4d_onnx {v1_h1|v1_h4|v2|v3} model.onnx\n";
        return 2;
    }
    Logger logger;
    std::unique_ptr<nvinfer1::IBuilder> builder(nvinfer1::createInferBuilder(logger));
    if (!builder) return 1;
    std::unique_ptr<nvinfer1::INetworkDefinition> network(builder->createNetworkV2(0));
    if (!network) return 1;
    std::unique_ptr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*network, logger));
    if (!parser || !parser->parseFromFile(argv[2], static_cast<int>(nvinfer1::ILogger::Severity::kERROR))) return 1;

    const auto i32 = nvinfer1::DataType::kINT32;
    std::vector<Binding> inputs{
        {"img", {6, 3, v1 ? 640 : 256, v1 ? 1600 : 704}}, {"lidar2img", {1, 6, 4, 4}},
        {"image_wh", {1, 6, 2}}, {"time_interval", {1}}};
    std::vector<Binding> outputs;
    if (h4) {
        inputs.insert(inputs.end(), {{"hist_feats", {3, 127500, 256}}, {"hist_lidar2img", {3, 6, 4, 4}},
                                     {"hist_T_cur2temp", {3, 4, 4}}, {"hist_time_intervals", {3}},
                                     {"hist_valid_mask", {3}, i32}});
        outputs.push_back({"curr_mc_ms_feat", {1, 127500, 256}});
    } else if (!v1) {
        inputs.insert(inputs.end(), {{"temp_instance_feature", {1, 600, 256}}, {"temp_anchor", {1, 600, 11}},
                                     {"mask", {1}, i32}, {"track_id", {1, 900}, i32}});
        outputs.push_back({"pred_instance_feature", {1, 900, 256}});
    }
    outputs.push_back({"pred_anchor", {1, 900, 11}});
    outputs.push_back({"pred_class_score", {1, 900, 10}});
    if (variant == "v3") outputs.push_back({"pred_quality_score", {1, 900, 2}});
    if (!v1) outputs.push_back({"pred_track_id", {1, 900}, i32});
    if (network->getNbInputs() != static_cast<int>(inputs.size()) ||
        network->getNbOutputs() != static_cast<int>(outputs.size())) {
        std::cerr << "Unexpected input/output count\n";
        return 1;
    }
    for (int i = 0; i < network->getNbInputs(); ++i)
        if (!check(*network->getInput(i), inputs[i])) return 1;
    for (int i = 0; i < network->getNbOutputs(); ++i)
        if (!check(*network->getOutput(i), outputs[i])) return 1;
    std::cout << variant << " passed TensorRT parsing, " << network->getNbLayers() << " layers\n";
}
