// Single-frame accuracy reference, independent of the optimized FlashOcc path.
#include "decode.hpp"
#include <NvInfer.h>
#include <cuda_runtime.h>
#include <iostream>
#include <memory>

namespace custom_bev {
using namespace nvinfer1;

struct Log final : ILogger {
    void log(Severity severity, const char* message) noexcept override {
        if (severity<=Severity::kWARNING) std::cerr << message << '\n';
    }
};

void cudaCheck(cudaError_t ret) {
    if (ret!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(ret));
}

struct DeviceBuffer {
    void* data = nullptr;
    size_t bytes = 0;
    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { if (data) cudaFree(data); }
    void* reserve(size_t n) {
        if (bytes<n) {
            if (data) cudaCheck(cudaFree(data));
            data = nullptr;
            cudaCheck(cudaMalloc(&data,n));
            bytes = n;
        }
        return data;
    }
};

class Runner {
    Log logger;
    std::unique_ptr<IRuntime> runtime{createInferRuntime(logger)};
    std::unique_ptr<ICudaEngine> engine;
    std::unique_ptr<IExecutionContext> context;
    std::map<string,DeviceBuffer> buffers;
    std::map<string,int> outputChannels;
    int ncams, h, w, nx, ny;

    int binding(const string& name, bool input, DataType type) const {
        const int i = engine->getBindingIndex(name.c_str());
        require(i>=0 && engine->bindingIsInput(i)==input && engine->getBindingDataType(i)==type
                && engine->getBindingFormat(i)==TensorFormat::kLINEAR, "Incompatible binding "+name);
        return i;
    }

public:
    Runner(const fs::path& dir, const Node& meta) {
        std::ifstream f(dir/"model.engine",std::ios::ate | std::ios::binary);
        const auto n = f.tellg();
        require(runtime && n>0,"Cannot open engine or initialize TensorRT");
        vector<char> bytes(static_cast<size_t>(n));
        f.seekg(0);
        require(bool(f.read(bytes.data(),n)),"Cannot read engine");
        engine.reset(runtime->deserializeCudaEngine(bytes.data(),bytes.size()));
        require(bool(engine),"Cannot deserialize engine. Check the plugin and TensorRT version");
        context.reset(engine->createExecutionContext());
        require(bool(context),"Cannot create execution context");
        ncams = int(meta["cameras"].size());
        h = meta["input_size"][0].as<int>();
        w = meta["input_size"][1].as<int>();
        nx = meta["dims"][0].as<int>();
        ny = meta["dims"][1].as<int>();
        if (meta["task"].as<string>()=="occ") outputChannels={{"probability",meta["dims"][2].as<int>()}};
        else outputChannels={{"reg",2},{"height",1},{"dim",3},{"rot",2},{"vel",2},
                             {"heatmap",int(meta["classes"].size())}};
        require(engine->getNbBindings()==6+int(outputChannels.size()),"Wrong engine or metadata");
        const auto d = engine->getBindingDimensions(binding("img",true,DataType::kFLOAT));
        require(d.nbDims==4 && d.d[0]==ncams && d.d[1]==3 && d.d[2]==h && d.d[3]==w,
                "Image shape mismatch");
    }

    Outputs infer(const Input& in) {
        vector<void*> ptr(engine->getNbBindings(),nullptr);
        auto upload = [&](const string& name, const auto& values, DataType type) {
            const int i = binding(name,true,type);
            if (name!="img") {
                Dims dims{};
                dims.nbDims=1;
                dims.d[0]=int(values.size());
                require(context->setBindingDimensions(i,dims),"Outside profile for "+name);
            }
            size_t n = values.size()*sizeof(values[0]);
            ptr[i] = buffers[name].reserve(n);
            cudaCheck(cudaMemcpy(ptr[i],values.data(),n,cudaMemcpyHostToDevice));
        };
        upload("img",in.img,DataType::kFLOAT);
        for (const auto& kv:in.indices) upload(kv.first,kv.second,DataType::kINT32);
        require(context->allInputDimensionsSpecified(),"Missing dynamic input size");
        Outputs outputs;
        for (const auto& [name,c]:outputChannels) {
            const int i = binding(name,false,DataType::kFLOAT);
            const auto d = context->getBindingDimensions(i);
            require(d.nbDims==4 && d.d[0]==1 && d.d[1]==c && d.d[2]==ny && d.d[3]==nx,
                    "Output layout differs for "+name);
            outputs[name].resize(size_t(c)*ny*nx);
            ptr[i] = buffers[name].reserve(outputs[name].size()*sizeof(float));
        }
        require(std::find(ptr.begin(),ptr.end(),nullptr)==ptr.end(),"Unbound engine input/output");
        require(context->executeV2(ptr.data()),"TensorRT inference failed");
        for (auto& [name,values]:outputs) {
            cudaCheck(cudaMemcpy(values.data(),buffers[name].data,values.size()*sizeof(float),
                                 cudaMemcpyDeviceToHost));
            require(std::all_of(values.begin(),values.end(),[](float v){return std::isfinite(v);}),
                    "Nonfinite output for "+name);
        }
        return outputs;
    }
};
} // namespace custom_bev

int main(int argc, char** argv) try {
    using namespace custom_bev;
    require((argc==5 || (argc==6 && string(argv[5])=="--dump")),
            "Usage: custom_infer MODEL_DIR DATA_ROOT SPLIT OUTPUT_DIR [--dump]");
    const fs::path model=argv[1], data=argv[2], output=argv[4];
    const string split=argv[3];
    const Node meta=YAML::LoadFile((model/"model.json").string());
    const Node frames=YAML::LoadFile((data/"frames.json").string());
    require(frames.IsSequence(),"frames.json must be a list");
    cv::setNumThreads(1);
    Runner runner(model,meta);
    const auto grid=model/"frustum.f32";
    const auto size=fs::file_size(grid);
    require(size%sizeof(float)==0,"Invalid frustum file");
    vector<float> frustum(size/sizeof(float));
    std::ifstream input(grid,std::ios::binary);
    require(bool(input.read(reinterpret_cast<char*>(frustum.data()),size)),"Cannot read model frustum");
    int index=0;
    for (const auto& frame:frames) {
        if (split!="all" && frame["split"].as<string>("train")!=split) continue;
        const auto dir=output/std::to_string(index);
        const Input in=prepare(data,frame,meta,frustum);
        const Outputs out=runner.infer(in);
        fs::create_directories(dir);
        savePredictions(out,meta,dir);
        if (argc==6) {
            dump(dir/"img.f32",in.img);
            for (const auto& [name,v]:in.indices) dump(dir/(name+".i32"),v);
            for (const auto& [name,v]:out)
                if (name!="probability") dump(dir/(name+".f32"),v);
        }
        auto stamp=openOutput(dir/"timestamp.txt");
        stamp << frame["timestamp"].as<string>() << '\n';
        stamp.close();
        std::cout << meta["task"].as<string>() << " frame " << index++ << "  "
                  << in.indices.at("ranks_bev").size() << " points, "
                  << in.indices.at("interval_starts").size() << " intervals\n";
    }
    require(index>0,"No frames for split "+split);
    return 0;
} catch (const std::exception& err) {
    std::cerr << err.what() << '\n';
    return 1;
}
