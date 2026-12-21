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
    // Global top K over all (class, y, x), equivalent to top K per class then global K.
    vector<std::pair<float,int>> peaks;
    for (size_t i=0; i<heat.size(); ++i) {
        const float score = 1.f/(1.f+std::exp(-heat[i]));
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

inline void savePredictions(const Outputs& out, const Node& meta, const fs::path& dir) {
    if (meta["task"].as<string>() == "occ") {
        const auto& prob = out.at("probability");
        const auto dims = meta["dims"].as<vector<int>>();
        require(prob.size()==size_t(dims.at(0))*dims.at(1)*dims.at(2), "Wrong occupancy volume");
        const float threshold = meta["threshold"].as<float>();
        vector<uint8_t> labels;
        for (float p : prob) {
            require(p>=0 && p<=1, "Expected an occupancy probability");
            labels.push_back(p>=threshold);
        }
        dump(dir/"occupied.u8",labels);
        dump(dir/"probability.f32",prob);
        return;
    }
    const bool yaw = meta["supervised"]["yaw"].as<bool>();
    const bool velocity = meta["supervised"]["velocity"].as<bool>();
    auto f = openOutput(dir/"boxes.csv");
    f << "label,score,x,y,z,length,width,height,yaw,vx,vy\n" << std::setprecision(9);
    for (const Box& b : decode(out,meta)) {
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
} // namespace custom_bev
