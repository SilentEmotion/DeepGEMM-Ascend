#pragma once
// Copyright (c) 2026, DeepGEMM Ascend contributors.
// 临时TileXR适配通道描述；不是Hcomm ChannelEntity，队列和注册由TileXR持有。
#include <cstdint>
#include <deep_gemm/common.hpp>
namespace deep_gemm::ep64_dispatch {
struct TileXRChannel {
    uint64_t info;
    uint64_t remote_base;  // Remote registration VA, used only by URMA WQEs.
    uint64_t bytes;
    uint32_t peer;
    uint32_t qp;
    uint64_t peer_memory_base;  // VA mapped into the sender, used by control stores.
};
static_assert(sizeof(TileXRChannel) == 40);

constexpr uint32_t kTileXRQueueOwners = 32;
constexpr __aicore__ uint32_t tilexr_peer_owner(uint32_t peer) { return peer % kTileXRQueueOwners; }

}
