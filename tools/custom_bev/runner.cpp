// Single-frame accuracy reference, independent of the optimized FlashOcc path.
#include "decode.hpp"
#include <NvInfer.h>
#include <cuda_runtime.h>
#include <cstdint>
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
    int ncams, h, w, nx, ny, occClasses = 1;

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
        if (meta["task"].as<string>()=="occ") {
            occClasses = occChannels(meta);
            outputChannels={{"probability",meta["dims"][2].as<int>()}};
        }
        else outputChannels={{"reg",2},{"height",1},{"dim",3},{"rot",2},{"vel",2},
                             {"heatmap",int(meta["classes"].size())}};
        require(engine->getNbBindings()==6+int(outputChannels.size()),"Wrong engine or metadata");
        const auto d = engine->getBindingDimensions(binding("img",true,DataType::kFLOAT));
        require(d.nbDims==4 && d.d[0]==ncams && d.d[1]==3 && d.d[2]==h && d.d[3]==w,
                "Image shape mismatch");
    }

    size_t contextBytes() const { return engine->getDeviceMemorySize(); }

    size_t bufferBytes() const {
        size_t bytes = 0;
        for (const auto& kv : buffers) bytes += kv.second.bytes;
        return bytes;
    }

    Outputs infer(const Input& in, int warmup, int repeats, vector<double>& times,
                  FrameTiming* timing) {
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
        };
        upload("img",in.img,DataType::kFLOAT);
        for (const auto& kv:in.indices) upload(kv.first,kv.second,DataType::kINT32);
        require(context->allInputDimensionsSpecified(),"Missing dynamic input size");
        Outputs outputs;
        for (const auto& [name,c]:outputChannels) {
            const int i = binding(name,false,DataType::kFLOAT);
            const auto d = context->getBindingDimensions(i);
            const int k = occClasses==1 ? 1 : 2;
            require(d.nbDims==k+3 && d.d[0]==1 && (k==1 || d.d[1]==occClasses)
                    && d.d[k]==c && d.d[k+1]==ny && d.d[k+2]==nx,
                    "Output layout differs for "+name);
            outputs[name].resize(size_t(occClasses)*c*ny*nx);
            ptr[i] = buffers[name].reserve(outputs[name].size()*sizeof(float));
        }
        require(std::find(ptr.begin(),ptr.end(),nullptr)==ptr.end(),"Unbound engine input/output");
        // Measure from host inputs to host raw outputs. Exclude decode and disk I/O.
        const auto copy = [&](const string& name, const auto& values) {
            cudaCheck(cudaMemcpy(ptr[engine->getBindingIndex(name.c_str())],values.data(),
                                 values.size()*sizeof(values[0]),cudaMemcpyHostToDevice));
        };
        for (int i=-warmup; i<repeats; ++i) {
            const auto start = FrameTiming::Clock::now();
            if (timing) timing->finish(timing->setup,start);
            copy("img",in.img);
            for (const auto& kv:in.indices) copy(kv.first,kv.second);
            if (timing) {
                // A pageable H2D copy may return before the transfer is complete.
                cudaCheck(cudaStreamSynchronize(nullptr));
                timing->finish(timing->h2d);
            }
            require(context->executeV2(ptr.data()),"TensorRT inference failed");
            if (timing) timing->finish(timing->execute);
            for (auto& [name,values]:outputs)
                cudaCheck(cudaMemcpy(values.data(),buffers[name].data,values.size()*sizeof(float),
                                     cudaMemcpyDeviceToHost));
            const auto end = FrameTiming::Clock::now();
            if (timing) timing->finish(timing->d2h,end);
            else if (i>=0) times.push_back(milliseconds(end-start));
        }
        for (auto& [name,values]:outputs) {
            require(std::all_of(values.begin(),values.end(),[](float v){return std::isfinite(v);}),
                    "Nonfinite output for "+name);
        }
        return outputs;
    }
};

struct Sample {
    int repeat;
    size_t frame;
    std::int64_t timestamp;
    FrameTiming timing;
    size_t freeBytes, ioBytes;
};

void writeProfile(const fs::path& output, const vector<Sample>& samples, size_t total,
                  size_t initialFree, size_t loadedFree, size_t context) {
    auto memory = openOutput(output/"profile_memory.json");
    memory << "{\"total_bytes\":" << total << ",\"initial_free_bytes\":" << initialFree
           << ",\"loaded_free_bytes\":" << loadedFree << ",\"context_bytes\":" << context << "}\n";
    memory.close();
    auto csv = openOutput(output/"profile.csv");
    csv << "repeat,frame,timestamp,read_decode_ms,preprocess_ms,geometry_ms,setup_ms,"
           "h2d_ms,execute_ms,d2h_ms,postprocess_ms,inference_ms,e2e_ms,device_free_bytes,"
           "io_buffer_bytes\n" << std::setprecision(12);
    for (const auto& s : samples) {
        const auto& t = s.timing;
        csv << s.repeat << ',' << s.frame << ',' << s.timestamp;
        for (auto d : {t.readDecode,t.preprocess,t.geometry,t.setup,t.h2d,t.execute,t.d2h,
                       t.postprocess,t.inference(),t.e2e()})
            csv << ',' << milliseconds(d);
        csv << ',' << s.freeBytes << ',' << s.ioBytes << '\n';
    }
    csv.close();
}
} // namespace custom_bev

int main(int argc, char** argv) try {
    using namespace custom_bev;
    const bool prepareOnly=argc==7 && string(argv[5])=="--prepare";
    const bool bench=argc==8 && string(argv[5])=="--bench";
    const bool profile=argc==8 && string(argv[5])=="--profile";
    const bool measured=bench || profile;
    require(argc==5 || (argc==6 && string(argv[5])=="--dump") || prepareOnly || measured,
            "Usage: custom_infer MODEL_DIR DATA_ROOT SPLIT OUTPUT_DIR "
            "[--dump|--prepare N|--bench WARMUP REPEATS|--profile WARMUP REPEATS]");
    const int warmup=measured ? std::stoi(argv[6]) : 0, repeats=measured ? std::stoi(argv[7]) : 1;
    const int limit=prepareOnly ? std::stoi(argv[6]) : 0;
    require(warmup>=0 && repeats>0 && (!prepareOnly || (limit>0 && string(argv[3])=="train")),
            "Invalid benchmark arguments or calibration split");
    const fs::path model=argv[1], data=argv[2], output=argv[4];
    const string split=argv[3];
    const Node meta=YAML::LoadFile((model/"model.json").string());
    const Node frames=YAML::LoadFile((data/"frames.json").string());
    require(frames.IsSequence(),"frames.json must be a list");
    vector<Node> selected;
    for (const auto& frame:frames) {
        if (split!="all" && frame["split"].as<string>("train")!=split) continue;
        selected.push_back(frame);
        if (prepareOnly && int(selected.size())==limit) break;
    }
    require(!selected.empty(),"No frames for split "+split);
    cv::setNumThreads(1);
    // Sample outside the timed loop. This is device-wide free memory, not a process peak.
    size_t initialFree=0, loadedFree=0, totalMemory=0, maxDelta=0;
    if (measured) cudaCheck(cudaMemGetInfo(&initialFree, &totalMemory));
    std::unique_ptr<Runner> runner;
    if (!prepareOnly) runner=std::make_unique<Runner>(model,meta);
    if (profile) cudaCheck(cudaMemGetInfo(&loadedFree, &totalMemory));
    vector<double> times;
    vector<Sample> samples;
    const auto grid=model/"frustum.f32";
    const auto size=fs::file_size(grid);
    require(size%sizeof(float)==0,"Invalid frustum file");
    vector<float> frustum(size/sizeof(float));
    std::ifstream input(grid,std::ios::binary);
    require(bool(input.read(reinterpret_cast<char*>(frustum.data()),size)),"Cannot read model frustum");
    // --bench reuses a frame's prepared tensors. --profile reruns the entire
    // split, including image and calibration reads, for every warmup and repeat.
    const int passes=profile ? repeats : 1;
    for (int pass=profile ? -warmup : 0; pass<passes; ++pass) {
        for (size_t index=0; index<selected.size(); ++index) {
            const auto& frame=selected[index];
            FrameTiming elapsed;
            FrameTiming* timing=profile ? &elapsed : nullptr;
            const Input in=prepare(data,frame,meta,frustum,timing);
            Outputs out;
            Predictions predictions;
            if (runner) {
                out=runner->infer(in,bench ? warmup : 0,bench ? repeats : 1,times,timing);
                predictions=postprocess(out,meta);
                if (timing) timing->finish(timing->postprocess);
            }
            if (measured && pass>=0) {
                size_t freeNow;
                cudaCheck(cudaMemGetInfo(&freeNow, &totalMemory));
                if (initialFree>freeNow) maxDelta=std::max(maxDelta, initialFree-freeNow);
                if (profile) {
                    samples.push_back({pass,index,frame["timestamp"].as<std::int64_t>(),elapsed,
                                       freeNow,runner->bufferBytes()});
                    times.push_back(milliseconds(elapsed.inference()));
                }
            }
            if (pass+1!=passes) continue;
            const auto dir=output/std::to_string(index);
            fs::create_directories(dir);
            if (runner) savePredictions(out,meta,dir,predictions);
            if (argc>5) {
                dump(dir/"img.f32",in.img);
                for (const auto& [name,v]:in.indices) dump(dir/(name+".i32"),v);
                for (const auto& [name,v]:out)
                    if (name!="probability") dump(dir/(name+".f32"),v);
            }
            auto stamp=openOutput(dir/"timestamp.txt");
            stamp << frame["timestamp"].as<string>() << '\n';
            stamp.close();
            std::cout << meta["task"].as<string>() << " frame " << index << "  "
                      << in.indices.at("ranks_bev").size() << " points, "
                      << in.indices.at("interval_starts").size() << " intervals\n";
        }
    }
    if (measured) {
        auto memory=openOutput(output/"device_delta_bytes.txt");
        memory << maxDelta << '\n';
        memory.close();
        auto file=openOutput(output/"timing_ms.txt");
        for (double ms: times) file << std::setprecision(12) << ms << '\n';
        file.close();
        if (profile)
            writeProfile(output,samples,totalMemory,initialFree,loadedFree,runner->contextBytes());
    }
    return 0;
} catch (const std::exception& err) {
    std::cerr << err.what() << '\n';
    return 1;
}
