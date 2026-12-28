#pragma once

#include "inputs.hpp"
#include <fstream>
#include <iomanip>

namespace custom_bev {
using Outputs = std::map<string,vector<float>>;

inline std::ofstream openOutput(const fs::path& path) {
    std::ofstream file;
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.open(path, std::ios::binary);
    return file;
}

template<class T>
void dump(const fs::path& path, const vector<T>& data) {
    auto f = openOutput(path);
    f.write(reinterpret_cast<const char*>(data.data()),data.size()*sizeof(T));
    f.close();
}

struct Box {
    int label;
    float score, x, y, z, length, width, height, yaw, vx, vy;
};

inline vector<Box> decode(const Outputs& out, const Node& meta) {
    const int w = meta["dims"][0].as<int>(), h = meta["dims"][1].as<int>(), cells = w*h;
    const float threshold = meta["threshold"].as<float>();
    const float nms = meta["nms_distance_squared"].as<float>();
    const size_t cap = meta["max_boxes"].as<size_t>();
    const auto pc = meta["pc_range"].as<vector<float>>();
    const float step = meta["step"].as<float>();
    const auto &heat = out.at("heatmap"), &reg = out.at("reg"), &dim = out.at("dim");
    const auto &rot = out.at("rot"), &vel = out.at("vel"), &z = out.at("height");
    require(heat.size() == cells * meta["classes"].size() && reg.size()==2u*cells &&
            dim.size()==3u*cells && rot.size()==2u*cells && vel.size()==2u*cells &&
            z.size()==size_t(cells), "Unexpected CenterHead shape");
    // Descending (FP32 score, flattened class/y/x index) through top K and NMS.
    // Round sigmoid once to FP32, as in the Python head, including at the cutoff.
    vector<std::pair<float,int>> peaks;
    for (size_t i=0; i<heat.size(); ++i) {
        const float score = static_cast<float>(1.0/(1.0+std::exp(-double(heat[i]))));
        if (score>threshold) peaks.emplace_back(score,int(i));
    }
    const auto k = std::min(meta["topk"].as<size_t>(),peaks.size());
    std::partial_sort(peaks.begin(),peaks.begin()+k,peaks.end(),std::greater<>());
    vector<Box> kept;
    for (size_t j=0; j<k && kept.size()<cap; ++j) {
        const auto [score, idx] = peaks[j];
        const int p = idx%cells;
        const float x = (p%w+reg[p])*step+pc[0], y = (p/w+reg[p+cells])*step+pc[1];
        if (x<pc[0] || x>pc[3] || y<pc[1] || y>pc[4] || z[p]<pc[2] || z[p]>pc[5]) continue;
        // MMDetection3D 0.17.1 applies circle NMS across all classes of a task.
        if (std::any_of(kept.begin(),kept.end(),[&](const Box& b){
            return (b.x-x)*(b.x-x)+(b.y-y)*(b.y-y)<=nms;
        })) continue;
        constexpr float pi = 3.14159265358979323846f;
        float yaw = -std::atan2(rot[p],rot[p+cells])-pi/2;
        if (yaw < -pi) yaw += 2*pi;
        // The raw head already predicts gravity center z. Only MMDet's box
        // object temporarily changes z to bottom center.
        const float l = std::exp(dim[p+cells]), width = std::exp(dim[p]), height = std::exp(dim[p+2*cells]);
        require(std::isfinite(l+width+height), "Invalid decoded dimensions");
        kept.push_back({idx/cells,score,x,y,z[p],l,width,height,yaw,vel[p],vel[p+cells]});
    }
    return kept;
}

inline int occChannels(const Node& meta) {
    if (!meta["occ_mode"] || meta["occ_mode"].as<string>()=="binary") return 1;
    if (meta["occ_mode"].as<string>()=="semantic") {
        const vector<string> categories{
            "others","barrier","bicycle","bus","car","construction_vehicle","motorcycle",
            "pedestrian","traffic_cone","trailer","truck","driveable_surface","other_flat",
            "sidewalk","terrain","manmade","vegetation","free"};
        require(meta["occ_classes"].as<vector<string>>()==categories &&
                meta["free_id"].as<int>()==17, "Unsupported semantic OCC class order");
        return 18;
    }
    require(meta["occ_mode"].as<string>()=="three" &&
            meta["occ_classes"].as<vector<string>>()==vector<string>{"free","ground","obstacle"},
            "Unsupported OCC class order");
    return 3;
}

struct Predictions {
    vector<Box> boxes;
    vector<uint8_t> labels;
};

inline Predictions postprocess(const Outputs& out, const Node& meta) {
    Predictions predictions;
    if (meta["task"].as<string>() == "occ") {
        const auto& prob = out.at("probability");
        const auto dims = meta["dims"].as<vector<int>>();
        const size_t cells = size_t(dims.at(0))*dims.at(1)*dims.at(2);
        const int channels = occChannels(meta);
        require(prob.size()==cells*channels, "Wrong occupancy volume");
        auto& labels = predictions.labels;
        labels.resize(cells);
        for (float p : prob) require(p>=0 && p<=1, "Expected an occupancy probability");
        if (channels==1) {
            const float threshold = meta["threshold"].as<float>();
            for (size_t i=0; i<cells; ++i) labels[i] = prob[i]>=threshold;
        } else {
            for (size_t i=0; i<cells; ++i) {
                float sum = prob[i];
                for (int c=1; c<channels; ++c) {
                    sum += prob[c*cells+i];
                    if (prob[c*cells+i] > prob[labels[i]*cells+i]) labels[i]=c;
                }
                require(std::abs(sum-1.f)<1.e-4f, "Invalid categorical probabilities");
            }
        }
    } else {
        predictions.boxes = decode(out,meta);
    }
    return predictions;
}

inline void savePredictions(const Outputs& out, const Node& meta, const fs::path& dir,
                            const Predictions& predictions) {
    if (meta["task"].as<string>() == "occ") {
        dump(dir/"occupied.u8",predictions.labels);
        dump(dir/"probability.f32",out.at("probability"));
        return;
    }
    const bool yaw = meta["supervised"]["yaw"].as<bool>();
    const bool velocity = meta["supervised"]["velocity"].as<bool>();
    auto f = openOutput(dir/"boxes.csv");
    f << "label,score,x,y,z,length,width,height,yaw,vx,vy\n" << std::setprecision(9);
    for (const Box& b : predictions.boxes) {
        f << b.label << ',' << b.score << ',' << b.x << ',' << b.y << ',' << b.z << ','
          << b.length << ',' << b.width << ',' << b.height << ',';
        if (yaw) f << b.yaw;
        f << ',';
        if (velocity) f << b.vx;
        f << ',';
        if (velocity) f << b.vy;
        f << '\n';
    }
    f.close();
}

inline void savePredictions(const Outputs& out, const Node& meta, const fs::path& dir) {
    savePredictions(out,meta,dir,postprocess(out,meta));
}
} // namespace custom_bev
