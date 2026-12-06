#pragma once

#include <deep_gemm/common.hpp>

namespace deep_gemm::urma {

constexpr uint32_t kCombineOwners = 32;
constexpr uint32_t kCombineQpsPerOwner = 2;
constexpr uint32_t kCombineRanksPerServer = 8;

// EP32/EP64 use eight contiguous ranks per server.
__aicore__ constexpr bool combine_uses_mte(uint32_t rank, uint32_t peer) {
    return rank / kCombineRanksPerServer == peer / kCombineRanksPerServer;
}

// Each server contains two ranks using each of the four interleaved core groups.
__aicore__ constexpr uint32_t combine_lane(uint32_t core, uint32_t rank) {
    return core % 4 == rank % 4 ? 1 : 0;
}

__aicore__ constexpr uint32_t combine_channels_per_lane(uint32_t num_ranks) {
    return num_ranks - 1 > kCombineOwners ? num_ranks - 1 : kCombineOwners;
}

__aicore__ constexpr uint32_t combine_channel(uint32_t owner, uint32_t lane, uint32_t num_ranks) {
    return lane * combine_channels_per_lane(num_ranks) + owner;
}

} // namespace deep_gemm::urma
