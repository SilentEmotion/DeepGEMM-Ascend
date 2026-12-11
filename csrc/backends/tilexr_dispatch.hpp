#pragma once
// Copyright (c) 2026, DeepGEMM Ascend contributors.
// 临时Dispatch适配桥：只查询TileXR持有的域和UDMA信息，不创建HCCL域。
#include <dlfcn.h>
#include <deep_gemm/ep64_dispatch/tilexr_channel.hpp>
namespace deep_gemm {
// PR2的memory-domain/MTE内存映射；不创建UDMA队列或HCCL域。
static std::vector<int64_t> tilexr_mte_domain(uint64_t library, uint64_t communicator,
                                             uint64_t bytes, uint32_t rank) {
    struct MemoryPrefix {
        int rank, local_rank, ranks, local_ranks;
        uint32_t flags;
        uint8_t* peers[256];
    };
    using Query = int(*)(void*, void**);
    const auto query = reinterpret_cast<Query>(dlsym(reinterpret_cast<void*>(library), "TileXRGetCommArgsHost"));
    DJ_HOST_ASSERT(query != nullptr);
    void* raw = nullptr;
    DJ_HOST_ASSERT(query(reinterpret_cast<void*>(communicator), &raw) == 0 and raw != nullptr);
    const auto args = static_cast<MemoryPrefix*>(raw);
    DJ_HOST_ASSERT(args->rank == rank and (args->ranks == 8 or args->ranks == 16 or args->ranks == 64));
    std::vector<int64_t> peers;
    for (uint32_t peer = 0; peer < static_cast<uint32_t>(args->ranks); ++peer) {
        DJ_HOST_ASSERT(args->peers[peer] != nullptr);
        peers.push_back(reinterpret_cast<int64_t>(args->peers[peer]) + 4 * 1024 * 1024);
    }
    DJ_ACL_CHECK(aclrtMemset(reinterpret_cast<void*>(peers[rank]), bytes, 0, bytes));
    return peers;
}
static py::dict tilexr_dispatch_domain(uint64_t library, uint64_t communicator, uint64_t bytes, uint32_t rank) {
    struct CommPrefix {
        int rank, local_rank, ranks, local_ranks;
        uint32_t flags;
        uint8_t* peers[256];
        uint8_t* credits[256];
        int64_t counts[256 * 256];
        int64_t dfx[50];
        uint8_t* dump;
        int32_t magics[256];
        uint64_t ffts;
        uint8_t* udma;
        uint8_t* registry;
        uint8_t* sdma;
        uint8_t* udma_fullmesh;
        uint64_t registration_generation;
        uint64_t peer_mem_bytes;
        int32_t comm_domain;
        uint32_t reserved0;
    };
    using Query = int(*)(void*, void**);
    const auto query = reinterpret_cast<Query>(dlsym(reinterpret_cast<void*>(library), "TileXRGetCommArgsHost"));
    DJ_HOST_ASSERT(query != nullptr);
    void* raw = nullptr;
    DJ_HOST_ASSERT(query(reinterpret_cast<void*>(communicator), &raw) == 0 and raw != nullptr);
    const auto args = static_cast<CommPrefix*>(raw);
    DJ_HOST_ASSERT(args->rank == rank and (args->ranks == 16 or args->ranks == 64) and args->udma != nullptr,
                   "TileXR Dispatch needs EP16/64 and initialized UDMA queues");
    const auto world = static_cast<uint32_t>(args->ranks);
    constexpr int64_t payload_offset = 4 * 1024 * 1024;
    std::vector<int64_t> peers;
    for (uint32_t r = 0; r < world; ++r) {
        DJ_HOST_ASSERT(args->peers[r] != nullptr);
        peers.push_back(reinterpret_cast<int64_t>(args->peers[r]) + payload_offset);
    }
    std::vector<ep64_dispatch::TileXRChannel> descriptions;
    struct Info { uint32_t count; uint64_t sq, rq, scq, rcq, mem; };
    struct RemoteMemory { bool valid; uint32_t jetty:2; uint8_t hint; uint32_t tpn, tid, token, len; uint64_t addr, eid; };
    Info info{};
    DJ_ACL_CHECK(aclrtMemcpy(&info, sizeof(info), args->udma, sizeof(info), ACL_MEMCPY_DEVICE_TO_HOST));
    DJ_HOST_ASSERT(info.count >= 64 and info.mem != 0,
                   "TileXR unified domain needs 64 shared QPs");

    struct FullmeshView {
        uint32_t magic, version, slot_count, connected_count, local_rank, valid_peer_mask, registration_ready, reserved;
        uint64_t registration_generation, info;
    };
    FullmeshView fullmesh{};
    DJ_HOST_ASSERT(args->udma_fullmesh != nullptr,
                   "TileXR unified domain needs the FullMesh view");
    DJ_ACL_CHECK(aclrtMemcpy(&fullmesh, sizeof(fullmesh), args->udma_fullmesh,
                             sizeof(fullmesh), ACL_MEMCPY_DEVICE_TO_HOST));
    DJ_HOST_ASSERT(fullmesh.magic == 0x5458464dU and fullmesh.version == 1U and
                   fullmesh.info != 0 and fullmesh.slot_count == 8 and
                   fullmesh.connected_count + 1 == 8 and fullmesh.registration_ready != 0,
                   "TileXR FullMesh view is incomplete");
    Info full_info{};
    DJ_ACL_CHECK(aclrtMemcpy(&full_info, sizeof(full_info), reinterpret_cast<void*>(fullmesh.info),
                             sizeof(full_info), ACL_MEMCPY_DEVICE_TO_HOST));
    DJ_HOST_ASSERT(full_info.count >= 8 and full_info.mem != 0,
                   "TileXR FullMesh metadata is incomplete");

    const auto same_server = [rank](uint32_t peer) {
        return peer / 8 == rank / 8;
    };
    const auto shared_qp = [rank](uint32_t peer) {
        const uint32_t core = ep64_dispatch::tilexr_peer_owner(peer);
        return rank % 4 == core % 4 ? 32U + core : core;
    };
    const auto append_channel = [&](std::vector<ep64_dispatch::TileXRChannel>& out, uint32_t peer) {
        if (peer == rank) {
            out.push_back({});
            return;
        }
        RemoteMemory remote{};
        const bool local = same_server(peer);
        const uint32_t qp = local ? peer % 8 : shared_qp(peer);
        const uint64_t base = local ? full_info.mem : info.mem;
        const uint32_t count = local ? full_info.count : info.count;
        const uint64_t info_ptr = local ? fullmesh.info : reinterpret_cast<uint64_t>(args->udma);
        const auto remote_ptr = reinterpret_cast<void*>(base + (peer * count + qp) * sizeof(RemoteMemory));
        DJ_ACL_CHECK(aclrtMemcpy(&remote, sizeof(remote), remote_ptr, sizeof(remote), ACL_MEMCPY_DEVICE_TO_HOST));
        DJ_HOST_ASSERT(remote.addr != 0 and bytes + payload_offset <= remote.len,
                       "TileXR remote registration does not cover unified payload workspace");
        out.push_back({info_ptr, remote.addr + payload_offset, bytes, peer, qp,
                       static_cast<uint64_t>(peers[peer])});
    };
    for (uint32_t peer = 0; peer < world; ++peer)
        append_channel(descriptions, peer);
    int32_t device_idx;
    DJ_ACL_CHECK(aclrtGetDevice(&device_idx));
    const auto options = torch::TensorOptions().dtype(torch::kInt8).device(c10::Device(c10::DeviceType::PrivateUse1, device_idx));
    auto descriptors = torch::empty({static_cast<int64_t>(descriptions.size() * sizeof(ep64_dispatch::TileXRChannel))}, options);
    DJ_ACL_CHECK(aclrtMemcpy(descriptors.data_ptr(), descriptors.nbytes(), descriptions.data(), descriptors.nbytes(), ACL_MEMCPY_HOST_TO_DEVICE));
    std::vector<int64_t> pointers;
    for (uint32_t i = 0; i < descriptions.size(); ++i)
        pointers.push_back(reinterpret_cast<int64_t>(descriptors.data_ptr()) + i * sizeof(ep64_dispatch::TileXRChannel));
    auto channels = torch::tensor(pointers, torch::TensorOptions().dtype(torch::kInt64)).to(c10::Device(c10::DeviceType::PrivateUse1, device_idx));
    DJ_ACL_CHECK(aclrtMemset(reinterpret_cast<void*>(peers[rank]), bytes, 0, bytes));
    py::dict result;
    result["peers"] = peers;
    result["descriptors"] = descriptors;
    result["channels"] = channels;
    // Dispatch and Combine use the same destination routing table. The phase
    // decides when a descriptor is used; it does not select another QP range.
    std::vector<ep64_dispatch::TileXRChannel> combine;
    for (uint32_t peer = 0; peer < world; ++peer)
        append_channel(combine, peer);
    auto combine_descriptors = torch::empty({static_cast<int64_t>(combine.size() * sizeof(ep64_dispatch::TileXRChannel))}, options);
    DJ_ACL_CHECK(aclrtMemcpy(combine_descriptors.data_ptr(), combine_descriptors.nbytes(), combine.data(),
                            combine_descriptors.nbytes(), ACL_MEMCPY_HOST_TO_DEVICE));
    result["combine_descriptors"] = combine_descriptors;
    return result;
}
}
