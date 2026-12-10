#pragma once
// Copyright (c) 2026, DeepGEMM Ascend contributors.
// 临时TileXR适配通道描述；不是Hcomm ChannelEntity，队列和注册由TileXR持有。
#include <cstdint>
namespace deep_gemm::ep64_dispatch {
struct TileXRChannel {
    uint64_t info;
    uint64_t remote_base;
    uint64_t bytes;
    uint32_t peer;
    uint32_t qp;
};
static_assert(sizeof(TileXRChannel) == 32);

}
