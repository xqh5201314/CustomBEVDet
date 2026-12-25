// TensorRT 8.5 single-frame builder. The public interface stays FP32 + INT32.
#include "calibrator.hpp"
#include "layer_dump.hpp"
#include <NvOnnxParser.h>
#include <cstring>
#include <set>

namespace bev_quant {
using namespace nvinfer1;

struct Logger final : ILogger {
    void log(Severity s, const char* msg) noexcept override {
        if (s <= Severity::kWARNING) std::cerr << msg << '\n';
    }
};

void profiles(IBuilder& builder, IBuilderConfig& cfg, INetworkDefinition& net,
              const YAML::Node& meta, Batches* batches) {
    auto profile = builder.createOptimizationProfile();
    auto fixed = batches ? builder.createOptimizationProfile() : nullptr;
    check(profile && (!batches || fixed), "Creating profiles failed");
    int pixels = (meta["input_size"][0].as<int>()/16) * (meta["input_size"][1].as<int>()/16);
    int points = int(meta["cameras"].size()) * meta["bins"].as<int>() * pixels;
    int cells = std::min(points, meta["dims"][0].as<int>() * meta["dims"][1].as<int>());
    check(net.getNbInputs() == 6, "Expected image + five index tensors");
    for (int i=0; i<net.getNbInputs(); ++i) {
        auto t = net.getInput(i);
        string key(t->getName());
        Dims d = t->getDimensions();
        if (key == "img") {
            check(t->getType() == DataType::kFLOAT && d.nbDims == 4, "Expected FP32 NCHW");
            continue;
        }
        check(t->getType() == DataType::kINT32 && d.nbDims == 1, "Index mismatch " + key);
        int upper = key.find("ranks_") == 0 ? points : cells;
        for (auto selector : {OptProfileSelector::kMIN, OptProfileSelector::kOPT, OptProfileSelector::kMAX}) {
            d.d[0] = selector == OptProfileSelector::kMIN ? 1 :
                (selector == OptProfileSelector::kMAX ? upper : (upper+1)/2);
            check(profile->setDimensions(key.c_str(), selector, d), "Profile " + key);
            if (fixed) {
                d.d[0] = int(batches->sizes.at(key));
                check(d.d[0] <= upper && fixed->setDimensions(key.c_str(), selector, d),
                      "Calibration profile " + key);
            }
        }
    }
    check(profile->isValid() && cfg.addOptimizationProfile(profile) >= 0, "Bad dynamic profile");
    if (fixed) check(fixed->isValid() && cfg.setCalibrationProfile(fixed), "Bad calibration profile");
}

void precision(INetworkDefinition& net, IBuilderConfig& cfg, const string& mode, const fs::path& root) {
    const bool native = mode == "int8_entropy" || mode == "int8_minmax";
    const bool explicitQ = mode == "int8_qdq";
    check(mode == "fp32" || mode == "fp16" || native || explicitQ, "Unknown precision");
    cfg.clearFlag(BuilderFlag::kTF32);
    if (mode != "fp32") cfg.setFlag(BuilderFlag::kFP16);
    if (native || explicitQ) cfg.setFlag(BuilderFlag::kINT8);
    if (mode != "fp32") cfg.setFlag(BuilderFlag::kPREFER_PRECISION_CONSTRAINTS);
    std::set<string> selected, seen;
    if (native) {
        auto include = YAML::LoadFile((root/"policy.json").string())["quantize"].as<vector<string>>();
        selected.insert(include.begin(), include.end());
    }
    int q = 0, dq = 0;
    for (int i=0; i<net.getNbLayers(); ++i) {
        auto layer = net.getLayer(i);
        const auto type = layer->getType();
        q += type == LayerType::kQUANTIZE;
        dq += type == LayerType::kDEQUANTIZE;
        // Even explicit W8A8 graphs can choose a half softmax and then widen its
        // rounded output to float. Keep the depth and class normalizations FP32.
        if (mode != "fp32" && type == LayerType::kSOFTMAX) {
            layer->setPrecision(DataType::kFLOAT);
            layer->setOutputType(0, DataType::kFLOAT);
        }
        if (!native || type != LayerType::kCONVOLUTION) continue;
        string name(layer->getName());
        if (selected.count(name)) {
            seen.insert(name);
        } else {
            layer->setPrecision(DataType::kHALF);
            auto output = layer->getOutput(0);
            if (!output->isNetworkOutput()) layer->setOutputType(0, DataType::kHALF);
            std::cout << "Prefer FP16: " << name << '\n';
        }
    }
    check(!native || (!selected.empty() && selected == seen), "Missing named INT8 candidates");
    check(explicitQ ? q && dq : !q && !dq, "Q/DQ mismatch for " + mode);
    std::cout << mode << " Q=" << q << " DQ=" << dq << " candidates=" << seen.size() << std::endl;
}

int build(const fs::path& root, const string& task, const string& mode, const fs::path& cache,
          const fs::path& taps = {}) {
    auto dir = root / mode / task;
    auto source = root / (mode=="int8_qdq" ? mode : "fp32") / task;
    auto meta = YAML::LoadFile((source/"model.json").string());
    check(meta["task"].as<string>() == task, "Task mismatch");
    Logger logger;
    std::unique_ptr<IBuilder> builder(createInferBuilder(logger));
    check(bool(builder), "No TensorRT builder");
    std::unique_ptr<INetworkDefinition> net(builder->createNetworkV2(
        1U << int(NetworkDefinitionCreationFlag::kEXPLICIT_BATCH)));
    check(bool(net), "No network");
    std::unique_ptr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*net, logger));
    check(parser && parser->parseFromFile((source/"model.onnx").c_str(), int(ILogger::Severity::kWARNING)),
          "Failed to parse ONNX");
    std::unique_ptr<Batches> batches;
    std::unique_ptr<IInt8Calibrator> calibration;
    std::unique_ptr<ITimingCache> timing;
    std::unique_ptr<IBuilderConfig> cfg(builder->createBuilderConfig());
    check(bool(cfg), "No builder config");
    const auto timingFile = root / "timing.cache";
    auto blob = fs::exists(timingFile) ? read(timingFile) : vector<char>{};
    timing.reset(cfg->createTimingCache(blob.empty() ? nullptr : blob.data(), blob.size()));
    if (!timing || !cfg->setTimingCache(*timing, false)) {
        // Different GPU or TensorRT version: discard the incompatible tactics.
        timing.reset(cfg->createTimingCache(nullptr, 0));
        check(timing && cfg->setTimingCache(*timing, false), "Timing cache init failed");
    }
    cfg->setAvgTimingIterations(1);
    cfg->setMemoryPoolLimit(MemoryPoolType::kWORKSPACE, 1ULL << 30);
    cfg->setProfilingVerbosity(ProfilingVerbosity::kDETAILED);
    precision(*net, *cfg, mode, root);
    if (!taps.empty()) expose(*net, taps);
    if (mode=="int8_entropy" || mode=="int8_minmax") {
        int img = int(meta["cameras"].size()) * 3 * meta["input_size"][0].as<int>()
            * meta["input_size"][1].as<int>();
        batches.reset(new Batches(root,cache,img));
        if (mode=="int8_entropy") calibration.reset(new Calibrator<IInt8EntropyCalibrator2>(*batches));
        else calibration.reset(new Calibrator<IInt8MinMaxCalibrator>(*batches));
        cfg->setInt8Calibrator(calibration.get());
    }
    profiles(*builder, *cfg, *net, meta, batches.get());
    std::unique_ptr<IHostMemory> plan(builder->buildSerializedNetwork(*net, *cfg));
    check(bool(plan), "Engine build failed");
    std::unique_ptr<IHostMemory> timings(timing->serialize());
    if (timings && timings->size()) write(timingFile, timings->data(), timings->size());
    if (batches) {
        check(!batches->failed && (batches->reused || batches->cursor == int(batches->rows.size())),
              "Incomplete calibration");
        std::cout << "Reused cache: " << batches->reused << std::endl;
    }
    std::unique_ptr<IRuntime> runtime(createInferRuntime(logger));
    check(bool(runtime), "No runtime");
    std::unique_ptr<ICudaEngine> engine(runtime->deserializeCudaEngine(plan->data(), plan->size()));
    check(bool(engine), "Engine reload failed");
    std::unique_ptr<IEngineInspector> inspector(engine->createEngineInspector());
    check(bool(inspector), "No engine inspector");
    const char* info = inspector->getEngineInformation(LayerInformationFormat::kJSON);
    check(info && *info, "Missing layer info");
    write(dir/"layers.json", info, std::strlen(info));
    write(dir/"model.engine", plan->data(), plan->size());
    std::cout << "Saved " << dir << " bytes=" << plan->size() << std::endl;
    return 0;
}
} // namespace bev_quant

int main(int argc, char** argv) try {
    if (argc == 5 && std::string(argv[1]) == "--dump") {
        bev_quant::Logger logger;
        return bev_quant::dump(logger, argv[2], argv[3], argv[4]);
    }
    bev_quant::check(argc==5 || argc==6, "Usage: build_engine ROOT TASK MODE CACHE [TAPS] | --dump PLAN INPUT OUTPUT");
    return bev_quant::build(argv[1],argv[2],argv[3],argv[4], argc==6 ? argv[5] : "");
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
