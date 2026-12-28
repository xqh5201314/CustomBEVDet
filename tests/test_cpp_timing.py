"""Exercise the frame timing boundaries and OCC outputs without a GPU."""

from pathlib import Path
import shlex
import shutil
import struct
import subprocess

import pytest


def test_profiled_inputs_and_occ_postprocess(tmp_path):
    if not shutil.which('g++') or not shutil.which('pkg-config'):
        pytest.skip('C++ compiler and pkg-config required')
    for cv in ('opencv4', 'opencv'):
        flags = subprocess.run(
            ['pkg-config', '--cflags', '--libs', cv, 'eigen3', 'yaml-cpp'],
            capture_output=True,
            text=True,
        )
        if not flags.returncode:
            break
    else:
        pytest.skip('OpenCV, Eigen and yaml-cpp development files required')

    (tmp_path / 'sample.ppm').write_bytes(b'P6\n32 32\n255\n' + b'\xff\x00\x00' * 1024)
    (tmp_path / 'calib.json').write_text(
        '{"cam":{"camera_intrinsic":[[1,0,0],[0,1,0],[0,0,1]],'
        '"cam2lidar":[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]}}'
    )
    (tmp_path / 'vehicle.json').write_text(
        '{"by_timestamp":{"123":{"lidar2ego":[[1,0,0,1],[0,1,0,0],[0,0,1,0],[0,0,0,1]],'
        '"cam":{"camera_intrinsic":[[1,0,0],[0,1,0],[0,0,1]],'
        '"cam2lidar":[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]}}}}'
    )
    src = tmp_path / 'profile.cpp'
    src.write_text("""
#include "decode.hpp"
using namespace custom_bev;

int main() {
    const auto frame = YAML::Load("{cams: {cam: sample.ppm}}");
    const auto meta = YAML::Load("{task: occ, dims: [2,2,1], pc_range: [0,0,0,2,2,2], "
                                 "step: 1, bins: 1, cameras: [cam], input_size: [32,32], "
                                 "occ_mode: three, occ_classes: [free,ground,obstacle]}");
    const vector<float> grid = {0,0,1, 1,0,1, 0,1,1, 1,1,1};
    const Input plain = prepare(".",frame,meta,grid);
    const auto record = YAML::Load("{timestamp: 123, calib: vehicle.json, cams: {cam: sample.ppm}}");
    auto vehicle = YAML::Clone(meta);
    vehicle["coordinate_frame"] = "ego";
    const auto shifted = prepare(".",record,vehicle,grid);
    require(shifted.indices.at("ranks_bev")==vector<int>{1,3}, "Missing or double Ego transform");
    bool rejected = false;
    try { prepare(".",record,meta,grid); } catch(const std::runtime_error&) { rejected = true; }
    require(rejected, "Accepted an Ego calibration with a LiDAR model");
    FrameTiming t;
    const Input measured = prepare(".",frame,meta,grid,&t);
    require(t.readDecode.count()>0 && t.preprocess.count()>0 && t.geometry.count()>0,
            "Missing preparation stage");
    require(t.readDecode+t.preprocess+t.geometry==t.e2e(), "Unaccounted preparation time");
    require(measured.img==plain.img && measured.indices==plain.indices, "Input drift");

    const Outputs out = {{"probability",{1,0,0,0, 0,1,0,.5f, 0,0,1,.5f}}};
    const auto result = postprocess(out,meta);
    t.finish(t.postprocess);
    require(t.readDecode+t.preprocess+t.geometry+t.postprocess==t.e2e(), "Missing CPU time");
    require(!fs::exists("occupied.u8") && !fs::exists("probability.f32"), "Premature dump");
    savePredictions(out,meta,".",result);
}
""")
    exe = tmp_path / 'profile'
    include = Path(__file__).resolve().parents[1] / 'tools/custom_bev'
    subprocess.run(
        [
            'g++',
            '-std=c++17',
            '-ffp-contract=off',
            '-I',
            include,
            src,
            *shlex.split(flags.stdout),
            '-o',
            exe,
        ],
        check=True,
    )
    subprocess.run([exe], cwd=tmp_path, check=True)
    assert (tmp_path / 'occupied.u8').read_bytes() == bytes([0, 1, 2, 1])
    assert (tmp_path / 'probability.f32').read_bytes() == struct.pack(
        '12f',
        1,
        0,
        0,
        0,
        0,
        1,
        0,
        0.5,
        0,
        0,
        1,
        0.5,
    )
