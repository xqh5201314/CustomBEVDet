#pragma once

#include "timing.hpp"
#include <Eigen/Dense>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace custom_bev {
namespace fs = std::filesystem;
using std::string;
using std::vector;
using YAML::Node;

inline void require(bool ok, const string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

template<int N>
Eigen::Matrix<double, N, N> matrix(const Node& array) {
    Eigen::Matrix<double, N, N> m;
    require(array.size() == N, "Wrong calibration matrix height");
    for (int i = 0; i < N; ++i) {
        require(array[i].size() == N, "Wrong calibration matrix width");
        for (int j = 0; j < N; ++j) m(i,j) = array[i][j].as<double>();
    }
    require(m.allFinite(), "Nonfinite calibration matrix");
    return m;
}

inline Eigen::Matrix4d pose(const Node& sensor) {
    auto r = sensor["rotation"].as<vector<double>>();
    auto t = sensor["translation"].as<vector<double>>();
    require(r.size() == 4 && t.size() == 3, "Expected wxyz and xyz");
    Eigen::Quaterniond q(r[0], r[1], r[2], r[3]);
    require(std::abs(q.norm()-1) < 0.01, "Invalid quaternion");
    Eigen::Matrix4d out = Eigen::Matrix4d::Identity();
    out.topLeftCorner<3,3>() = q.normalized().toRotationMatrix();
    out.topRightCorner<3,1>() = Eigen::Vector3d(t[0], t[1], t[2]);
    return out;
}

inline Eigen::Matrix4d rigid(const Eigen::Matrix4d& m) {
    Eigen::Matrix3d r = m.topLeftCorner<3,3>();
    require(m.allFinite() && (m.row(3)-Eigen::RowVector4d(0,0,0,1)).norm() < 1.e-5
            && std::abs(r.determinant()-1) < .002
            && (r.transpose()*r-Eigen::Matrix3d::Identity()).cwiseAbs().maxCoeff() < .002,
            "Invalid rigid transform");
    return m;
}

inline Eigen::Matrix4d cameraToGrid(const Node& calib, const Node& cam) {
    const bool ego = calib["lidar2ego"].IsDefined();
    require(int(cam["cam2lidar"].IsDefined()) + int(cam["lidar2cam"].IsDefined()) +
            int(cam["cam2ego"].IsDefined()) <= 1, "Ambiguous extrinsic");
    Eigen::Matrix4d toGrid = Eigen::Matrix4d::Identity();
    if (ego) toGrid = rigid(matrix<4>(calib["lidar2ego"]));
    if (cam["cam2ego"]) {
        require(ego, "cam2ego requires lidar2ego");
        return rigid(matrix<4>(cam["cam2ego"]));
    }
    Eigen::Matrix4d m;
    if (cam["cam2lidar"]) m = matrix<4>(cam["cam2lidar"]);
    else if (cam["lidar2cam"]) m = matrix<4>(cam["lidar2cam"]).inverse();
    else m = pose(calib["LIDAR_TOP"]).inverse() * pose(cam);
    return toGrid * rigid(m);
}

struct Input {
    vector<float> img;  // [camera, RGB, height, width]
    std::map<string,vector<int>> indices;
};

inline Input prepare(const fs::path& root, const Node& frame, const Node& meta,
                     const vector<float>& frustum, FrameTiming* timing = nullptr) {
    const auto names = meta["cameras"].as<vector<string>>();
    const auto pc = meta["pc_range"].as<vector<float>>();
    const int h = meta["input_size"][0].as<int>(), w = meta["input_size"][1].as<int>();
    const int nx = meta["dims"][0].as<int>(), ny = meta["dims"][1].as<int>();
    const int fh = h/16, fw = w/16, bins = meta["bins"].as<int>();
    const float step = meta["step"].as<float>();
    require(h >= 32 && w >= 32 && h%32 == 0 && w%32 == 0 && nx > 0 && ny > 0
            && bins > 0 && step > 0 && pc.size() == 6, "Invalid model geometry");
    require(frame["cams"].size()==names.size(), "Camera set differs from training");
    require(frustum.size()==size_t(bins)*fh*fw*3, "Frustum size differs from model");
    struct Point { int depth, feature, cell; };
    vector<Point> points;
    Input in;
    in.img.resize(names.size()*3*h*w);
    if (timing) timing->finish(timing->preprocess);
    const Node file = YAML::LoadFile((root/frame["calib"].as<string>("calib.json")).string());
    const Node calib = file["by_timestamp"] ? file["by_timestamp"][frame["timestamp"].as<string>()] : file;
    require(calib.IsDefined(), "Missing calibration for this timestamp");
    const string coordinate = calib["lidar2ego"] ? "ego" : "lidar";
    require(coordinate == meta["coordinate_frame"].as<string>("lidar"), "Calibration/grid frame mismatch");
    for (size_t n=0; n<names.size(); ++n) {
        const Node camera = calib[names[n]];
        const auto path = root/frame["cams"][names[n]].as<string>();
        if (timing) timing->finish(timing->geometry);
        cv::Mat img = cv::imread(path.string(), cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);
        require(!img.empty(), "Cannot decode "+path.string());
        if (timing) timing->finish(timing->readDecode);
        const double sx = double(w)/img.cols, sy = double(h)/img.rows;
        cv::Mat resized;
        cv::resize(img, resized, cv::Size(w,h), 0, 0, cv::INTER_LINEAR);
        constexpr float mean[] = {123.675f,116.28f,103.53f}, stdev[] = {58.395f,57.12f,57.375f};
        for (int y=0; y<h; ++y) {
            const auto* row = resized.ptr<cv::Vec3b>(y);
            for (int x=0; x<w; ++x)
                for (int c=0; c<3; ++c)
                    in.img[((n*3+c)*h+y)*w+x] = (float(row[x][2-c])-mean[c])/stdev[c];
        }
        if (timing) timing->finish(timing->preprocess);
        Eigen::Matrix3d affine;
        affine << sx,0,(sx-1)*.5, 0,sy,(sy-1)*.5, 0,0,1;
        const Eigen::Matrix3f k = (affine*matrix<3>(camera["camera_intrinsic"])).cast<float>();
        require(k(0,0)>0 && k(1,1)>0 && std::abs(k.determinant())>1.e-8
                && (k.row(2)-Eigen::RowVector3f(0,0,1)).norm()<1.e-5, "Invalid pinhole intrinsics");
        const Eigen::Matrix4f m = cameraToGrid(calib,camera).cast<float>();
        Eigen::Matrix3f inv;
        if (k(0,1)==0 && k(1,0)==0 && k(2,0)==0 && k(2,1)==0 && k(2,2)==1) {
            // Match the reciprocal and multiply order in the FP32 torch inverse.
            inv.setIdentity();
            for (int a=0; a<2; ++a) {
                inv(a,a) = 1.f/k(a,a);
                inv(a,2) = -k(a,2)*inv(a,a);
            }
        } else {
            inv = k.inverse();
        }
        Eigen::Matrix3f proj;
        for (int a=0; a<3; ++a) for (int b=0; b<3; ++b)
            proj(a,b)=m(a,0)*inv(0,b)+m(a,1)*inv(1,b)+m(a,2)*inv(2,b);
        const float scale = 1.f/step;
        for (int d=0; d<bins; ++d) {
            for (int v=0; v<fh; ++v) for (int u=0; u<fw; ++u) {
                const float* q = &frustum[3*((d*fh+v)*fw+u)];
                // The large CUDA matmul accumulates from the first coordinate
                // to the last with FMA, then adds the translation separately.
                Eigen::Vector3f p;
                for (int a=0; a<3; ++a)
                    p[a] = std::fma(q[2],proj(a,2),std::fma(q[1],proj(a,1),q[0]*proj(a,0)))+m(a,3);
                if (!(p.x()>=pc[0] && p.y()>=pc[1] && p.z()>=pc[2] &&
                      p.x()<pc[3] && p.y()<pc[4] && p.z()<pc[5])) continue;
                const int x = int(std::floor((p.x()-pc[0])*scale));
                const int y = int(std::floor((p.y()-pc[1])*scale));
                if (x<0 || x>=nx || y<0 || y>=ny) continue;
                const int pix = v*fw+u;
                points.push_back({(int(n)*bins+d)*fh*fw+pix,int(n)*fh*fw+pix,y*nx+x});
            }
        }
    }
    require(!points.empty(), "No frustum points within BEV grid");
    std::stable_sort(points.begin(),points.end(),[](Point a, Point b){ return a.cell<b.cell; });
    auto &rd = in.indices["ranks_depth"], &rf = in.indices["ranks_feat"], &rb = in.indices["ranks_bev"];
    auto &starts = in.indices["interval_starts"], &lengths = in.indices["interval_lengths"];
    for (auto p:points) {
        if (rb.empty() || rb.back()!=p.cell) {
            starts.push_back(int(rb.size()));
            lengths.push_back(0);
        }
        ++lengths.back();
        rd.push_back(p.depth);
        rf.push_back(p.feature);
        rb.push_back(p.cell);
    }
    if (timing) timing->finish(timing->geometry);
    return in;
}
} // namespace custom_bev
