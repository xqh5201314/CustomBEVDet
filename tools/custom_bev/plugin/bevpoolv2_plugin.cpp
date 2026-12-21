/*
 * Copyright (c) 2021-2023, NVIDIA CORPORATION. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// CustomBEVDet: standalone build without the parent project's common.h.
#include "bevpoolv2_plugin.h"
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

// /* customTRTBEVPoolV2的核函数接口部分 */
void bev_pool_v2(int c, int n_intervals, const float* depth, const float* feat,
    const int* ranks_depth, const int* ranks_feat, const int* ranks_bev,
    const int* interval_starts, const int* interval_lengths, float* out, cudaStream_t stream);
void bev_pool_v2_fp16(int c, int n_intervals, const __half* depth, const __half* feat,
    const int* ranks_depth, const int* ranks_feat, const int* ranks_bev,
    const int* interval_starts, const int* interval_lengths, __half* out, cudaStream_t stream);
void bev_pool_v2_set_zero(int n_points, float* out, cudaStream_t stream);


namespace nvinfer1
{

/********************注册PluginCreator*****************************/
REGISTER_TENSORRT_PLUGIN(TRTBEVPoolV2Creator);


/*********************静态变量的申明*******************************/
// class TRTBEVPoolV2Creator
PluginFieldCollection    TRTBEVPoolV2Creator::fc_ {};
std::vector<PluginField> TRTBEVPoolV2Creator::attr_;


// class TRTBEVPoolV2
TRTBEVPoolV2::TRTBEVPoolV2(const std::string &name, int output_height, int output_width, int output_z):
    name_(name){
    m_.output_height = output_height;
    m_.output_width = output_width;
    m_.output_z = output_z;
}

TRTBEVPoolV2::TRTBEVPoolV2(const std::string &name, const void *buffer, size_t length):
    name_(name){
    memcpy(&m_, buffer, sizeof(m_));
}

TRTBEVPoolV2::~TRTBEVPoolV2(){
}

IPluginV2DynamicExt *TRTBEVPoolV2::clone() const noexcept {
    auto p = new TRTBEVPoolV2(name_, &m_, sizeof(m_));
    p->setPluginNamespace(namespace_.c_str());
    return p;
}

int32_t TRTBEVPoolV2::getNbOutputs() const noexcept {
    return 1;
}

DataType TRTBEVPoolV2::getOutputDataType(int32_t index, DataType const *inputTypes,
                                                                int32_t nbInputs) const noexcept {
    (void)index;
    (void)nbInputs;
    return inputTypes[0];
}

DimsExprs TRTBEVPoolV2::getOutputDimensions(int32_t outputIndex, const DimsExprs *inputs,
                                        int32_t nbInputs, IExprBuilder &exprBuilder) noexcept {
    (void)outputIndex;
    (void)nbInputs;
    // input[0] == depth
    // input[1] == feat ([N, H, W, C] or [B, N, H, W, C])
    DimsExprs ret;
    const IDimensionExpr *c_dim = inputs[1].d[inputs[1].nbDims - 1];
    if (m_.output_z > 1) {
        // 3D voxel feature for BEVDetOCC-3D: [1, output_z, output_height, output_width, C]
        // Matches ranks_bev = z * (H * W) + y * W + x
        ret.nbDims = 5;
        ret.d[0] = exprBuilder.constant(1);
        ret.d[1] = exprBuilder.constant(m_.output_z);
        ret.d[2] = exprBuilder.constant(m_.output_height);
        ret.d[3] = exprBuilder.constant(m_.output_width);
        ret.d[4] = c_dim;
    } else {
        // Flattened 2D BEV feature for FlashOCC: [1, output_height, output_width, C]
        ret.nbDims = 4;
        ret.d[0] = exprBuilder.constant(1);
        ret.d[1] = exprBuilder.constant(m_.output_height);
        ret.d[2] = exprBuilder.constant(m_.output_width);
        ret.d[3] = c_dim;
    }
    return ret;
}

bool TRTBEVPoolV2::supportsFormatCombination(int32_t pos, const PluginTensorDesc *inOut,
                                                    int32_t nbInputs, int32_t nbOutputs) noexcept {
    // // depth
    // if(pos == 0){
    //     return (inOut[pos].type == DataType::kFLOAT || inOut[pos].type == DataType::kHALF) &&
    //              inOut[pos].format == TensorFormat::kLINEAR;
    // }
    // else if(pos == 1){ // feat
    //     return inOut[0].type == inOut[1].type && inOut[pos].format == TensorFormat::kLINEAR;
    // }
    // else if(pos == 7){ // out
    //     return (inOut[pos].type == DataType::kFLOAT || inOut[pos].type == DataType::kHALF) &&
    //             inOut[pos].format == TensorFormat::kLINEAR;
    // }
    // else{
    //     return inOut[pos].type == DataType::kINT32 && inOut[pos].format == TensorFormat::kLINEAR;
    // }
    // return false;

    // input[0] == depth->kFLOAT
    // input[1] == feat->kFLOAT
    // input[2] == ranks_depth->kINT32
    // input[3] == ranks_feat->kINT32
    // input[4] == ranks_bev->kINT32
    // input[5] == interval_starts->kINT32
    // input[6] == interval_lengths->kINT32
    // output[0] == bev_feat->kFLOAT
    if (pos == 0) {
        return (inOut[pos].type == DataType::kHALF || inOut[pos].type == DataType::kFLOAT) &&
               inOut[pos].format == TensorFormat::kLINEAR;
    } else if (pos == 1 || pos == 7) {
        return (inOut[pos].type == inOut[0].type &&
                inOut[pos].format == TensorFormat::kLINEAR);
    } else {
        return (inOut[pos].type == DataType::kINT32 &&
                inOut[pos].format == TensorFormat::kLINEAR);
    }

}

void TRTBEVPoolV2::configurePlugin(const DynamicPluginTensorDesc *in, int32_t nbInputs,
                                    const DynamicPluginTensorDesc *out, int32_t nbOutputs) noexcept {
    // ASSERT(nbInputs == 7);
    // ASSERT(nbOutputs == 1);
    return;
}

size_t TRTBEVPoolV2::getWorkspaceSize(const PluginTensorDesc *inputs, int32_t nbInputs,
                                const PluginTensorDesc *outputs, int32_t nbOutputs) const noexcept {
    return 0;
}

int TRTBEVPoolV2::enqueue(const nvinfer1::PluginTensorDesc *inputDesc,
                            const nvinfer1::PluginTensorDesc *outputDesc, const void *const *inputs,
                            void *const *outputs, void *workSpace,
                            cudaStream_t stream) noexcept {
    (void)workSpace;
    nvinfer1::Dims feat_dims = inputDesc[1].dims; // [N, H, W, C] or [B, N, H, W, C]
    nvinfer1::Dims interval_dims = inputDesc[5].dims; // [n_intervals]
    nvinfer1::Dims out_dims = outputDesc[0].dims; // [1, H, W, C] or [1, Z, H, W, C]
    auto data_type = inputDesc[0].type;
    size_t num_points = 1;
    for (int d = 0; d < out_dims.nbDims; ++d) {
        num_points *= static_cast<size_t>(out_dims.d[d]);
    }
    int c = feat_dims.d[feat_dims.nbDims - 1];

    switch (data_type) {
        case nvinfer1::DataType::kFLOAT:
            cudaMemsetAsync(outputs[0], 0, num_points * sizeof(float), stream);
            bev_pool_v2(c, interval_dims.d[0], (const float *)inputs[0], (const float *)inputs[1],
            (const int *)inputs[2], (const int *)inputs[3], (const int *)inputs[4], (const int *)inputs[5],(const int *)inputs[6], (float *)outputs[0],
            stream);
            break;
        case nvinfer1::DataType::kHALF:
            cudaMemsetAsync(outputs[0], 0, num_points * sizeof(__half), stream);
            bev_pool_v2_fp16(c, interval_dims.d[0], (const __half *)inputs[0], (const __half *)inputs[1],
            (const int *)inputs[2], (const int *)inputs[3], (const int *)inputs[4], (const int *)inputs[5],(const int *)inputs[6], (__half *)outputs[0],
            stream);
            break;
        default:
            return 1;
            break;
    }

  return 0;
}

void TRTBEVPoolV2::destroy() noexcept {
    delete this;
    return;
}

int32_t TRTBEVPoolV2::initialize() noexcept {
    return 0;
}

void TRTBEVPoolV2::terminate() noexcept {
    return;
}

size_t TRTBEVPoolV2::getSerializationSize() const noexcept {
    return sizeof(m_);
}

void TRTBEVPoolV2::serialize(void *buffer) const noexcept {
    memcpy(buffer, &m_, sizeof(m_));
    return;
}

void TRTBEVPoolV2::setPluginNamespace(const char *pluginNamespace) noexcept {
    namespace_ = pluginNamespace;
    return;
}

const char *TRTBEVPoolV2::getPluginNamespace() const noexcept {
    return namespace_.c_str();
}

const char *TRTBEVPoolV2::getPluginType() const noexcept {
    return TRTBEVPoolV2_PLUGIN_NAME;
}

const char *TRTBEVPoolV2::getPluginVersion() const noexcept {
    return TRTBEVPoolV2_PLUGIN_VERSION;
}

void TRTBEVPoolV2::attachToContext(cudnnContext *contextCudnn, cublasContext *contextCublas,
                                                        IGpuAllocator *gpuAllocator) noexcept {
    return;
}

void TRTBEVPoolV2::detachFromContext() noexcept {
    return;
}

TRTBEVPoolV2Creator::TRTBEVPoolV2Creator() {
    attr_.clear();
    attr_.emplace_back(PluginField("output_height", nullptr, PluginFieldType::kINT32, 1));
    attr_.emplace_back(PluginField("output_width", nullptr, PluginFieldType::kINT32, 1));
    attr_.emplace_back(PluginField("output_z", nullptr, PluginFieldType::kINT32, 1));


    fc_.nbFields = attr_.size();
    fc_.fields   = attr_.data();
}

TRTBEVPoolV2Creator::~TRTBEVPoolV2Creator() {
}


IPluginV2DynamicExt *TRTBEVPoolV2Creator::createPlugin(const char *name,
                                    const PluginFieldCollection *fc) noexcept {
    const PluginField *fields = fc->fields;

    int output_height = -1;
    int output_width = -1;
    int output_z = -1;

    for (int i = 0; i < fc->nbFields; ++i){
        if(std::string(fc->fields[i].name) == std::string("output_height")){
            output_height = *reinterpret_cast<const int *>(fc->fields[i].data);
        }
        else if(std::string(fc->fields[i].name) == std::string("output_width")){
            output_width = *reinterpret_cast<const int *>(fc->fields[i].data);
        }
        else if(std::string(fc->fields[i].name) == std::string("output_z")){
            output_z = *reinterpret_cast<const int *>(fc->fields[i].data);
        }
    }
    TRTBEVPoolV2 *pObj = new TRTBEVPoolV2(name, output_height, output_width, output_z);
    pObj->setPluginNamespace(namespace_.c_str());
    return pObj;
}

IPluginV2DynamicExt *TRTBEVPoolV2Creator::deserializePlugin(const char *name,
                                        const void *serialData, size_t serialLength) noexcept {
    TRTBEVPoolV2 *pObj = new TRTBEVPoolV2(name, serialData, serialLength);
    pObj->setPluginNamespace(namespace_.c_str());
    return pObj;
}

void TRTBEVPoolV2Creator::setPluginNamespace(const char *pluginNamespace) noexcept {
    namespace_ = pluginNamespace;
    return;
}

const char *TRTBEVPoolV2Creator::getPluginNamespace() const noexcept {
    return namespace_.c_str();
}

const char *TRTBEVPoolV2Creator::getPluginName() const noexcept {
    return TRTBEVPoolV2_PLUGIN_NAME;
}

const char *TRTBEVPoolV2Creator::getPluginVersion() const noexcept {
    return TRTBEVPoolV2_PLUGIN_VERSION;
}

const PluginFieldCollection *TRTBEVPoolV2Creator::getFieldNames() noexcept {
    return &fc_;
}


} // namespace nvinfer1
