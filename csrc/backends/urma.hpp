#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include <hccl/hccl_rank_graph.h>
#include <hccl/hccl_res.h>
#include <hcomm/hcomm_res.h>
#include <hcomm/hcomm_channel.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <deep_jit/backend/ascend/driver.hpp>
#include <deep_gemm/comm/combine_qp_layout.hpp>

#define DG_HCOMM_CHECK(cmd) \
do { \
    const auto dg_hcomm_status = (cmd); \
    DJ_HOST_ASSERT(static_cast<int>(dg_hcomm_status) == 0, "{} failed: {}", #cmd, static_cast<int>(dg_hcomm_status)); \
} while (0)

#include "urma_topology.hpp"

namespace deep_gemm {

// Two endpoints select the 6-port and 2-port Clos paths. Ordinary channels
// create independent SQs, so each core owns one queue on each path.
struct UrmaChannels {
    struct EndpointResource {
        EndpointHandle endpoint = nullptr;
        HcommMemHandle memory = nullptr;
    };
    struct Bootstrap {
        EndpointDesc descriptor{};
        uint32_t port = 0;
    };

    std::vector<EndpointResource> endpoints;
    std::vector<ChannelHandle> channels;
    std::vector<std::string> names;
    void* device_channels = nullptr;

    UrmaChannels(HcclComm comm, void* buffer, uint64_t num_bytes, uint32_t rank_idx,
                 uint32_t num_ranks, uint32_t num_jetties, const std::string& buffer_name) {
        try {
            initialize(comm, buffer, num_bytes, rank_idx, num_ranks, num_jetties, buffer_name);
        } catch (...) {
            release();
            throw;
        }
    }

    UrmaChannels(const UrmaChannels&) = delete;
    UrmaChannels& operator=(const UrmaChannels&) = delete;

    ~UrmaChannels() { release(); }

private:
    template <typename T>
    static std::vector<T> all_gather(HcclComm comm, const std::vector<T>& local, uint32_t num_ranks) {
        const size_t local_bytes = local.size() * sizeof(T);
        const size_t gathered_bytes = local_bytes * num_ranks;
        struct Storage {
            void* pointer = nullptr;
            ~Storage() { if (pointer != nullptr) aclrtFree(pointer); }
        } storage;
        DJ_ACL_CHECK(aclrtMalloc(&storage.pointer, gathered_bytes + local_bytes, ACL_MEM_MALLOC_NORMAL_ONLY));
        const auto send = static_cast<uint8_t*>(storage.pointer) + gathered_bytes;
        DJ_ACL_CHECK(aclrtMemcpy(send, local_bytes, local.data(), local_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
        const auto stream = c10_npu::getCurrentNPUStream();
        DG_HCOMM_CHECK(HcclAllGather(send, storage.pointer, local_bytes, HCCL_DATA_TYPE_UINT8, comm, stream));
        DJ_ACL_CHECK(aclrtSynchronizeStream(stream));
        std::vector<T> gathered(local.size() * num_ranks);
        DJ_ACL_CHECK(aclrtMemcpy(gathered.data(), gathered_bytes, storage.pointer, gathered_bytes, ACL_MEMCPY_DEVICE_TO_HOST));
        return gathered;
    }

    void initialize(HcclComm comm, void* buffer, uint64_t num_bytes, uint32_t rank_idx,
                    uint32_t num_ranks, uint32_t /*num_jetties*/, const std::string& buffer_name) {
        if (num_ranks == 1)
            return;
        constexpr uint32_t kNumLanes = urma::kCombineQpsPerOwner;
        const auto routes = urma_topology::discover(comm, rank_idx, num_ranks);
        endpoints.resize(kNumLanes);
        std::vector<Bootstrap> local(kNumLanes);
        CommMem region{};
        region.type = COMM_MEM_TYPE_DEVICE;
        region.addr = buffer;
        region.size = num_bytes;
        for (uint32_t lane = 0; lane < kNumLanes; ++lane) {
            const uint32_t kind = lane == 0 ? 1 : 0;  // Original 6-port path, then added 2-port path.
            auto& resource = endpoints[lane];
            auto& info = local[lane];
            info.descriptor = routes.local[kind];
            DG_HCOMM_CHECK(HcommEndpointCreate(&info.descriptor, &resource.endpoint));
            DG_HCOMM_CHECK(HcommMemReg(resource.endpoint, buffer_name.c_str(), &region, &resource.memory));
            DG_HCOMM_CHECK(HcommEndpointGetListenPort(resource.endpoint, &info.port));
            DJ_HOST_ASSERT(info.port > 0 and info.port <= UINT16_MAX, "Invalid Hcomm endpoint port {}", info.port);
        }
        const auto all = all_gather(comm, local, num_ranks);
        const uint32_t num_peers = num_ranks - 1;
        const uint32_t channels_per_lane = urma::combine_channels_per_lane(num_ranks);
        const uint32_t num_extra_channels = channels_per_lane % num_peers;
        const uint32_t num_groups = (channels_per_lane + num_peers - 1) / num_peers;
        channels.resize(static_cast<size_t>(kNumLanes) * channels_per_lane, 0);
        names.resize(channels.size());
        for (uint32_t lane = 0; lane < kNumLanes; ++lane) {
            std::vector<HcommChannelDesc> descriptors(channels_per_lane);
            DG_HCOMM_CHECK(HcommChannelDescInit(descriptors.data(), channels_per_lane));
            uint32_t channel_slot = 0;
            for (uint32_t group = 0; group < num_groups; ++group) {
                for (uint32_t peer = 0; peer < num_ranks; ++peer) {
                    if (peer == rank_idx)
                        continue;
                    // Match the old symmetric partial group when fewer than 32 peers exist.
                    const uint32_t distance = (peer + num_ranks - rank_idx) % num_ranks;
                    if (group + 1 == num_groups and num_extra_channels != 0 and
                        std::min(distance, num_ranks - distance) > num_extra_channels / 2 and
                        not (num_extra_channels % 2 != 0 and distance == num_ranks / 2))
                        continue;
                    const auto& remote = all[static_cast<size_t>(peer) * kNumLanes + lane];
                    const auto& own = local[lane];
                    const size_t channel_idx = static_cast<size_t>(lane) * channels_per_lane + channel_slot;
                    auto& name = names[channel_idx];
                    name = buffer_name + "/" + std::to_string(std::min(rank_idx, peer)) + "-" +
                           std::to_string(std::max(rank_idx, peer)) + "/" + std::to_string(lane) +
                           "/" + std::to_string(group);
                    DJ_HOST_ASSERT(name.size() <= HCOMM_CHANNEL_NAME_MAX_LEN);
                    auto& descriptor = descriptors[channel_slot++];
                    descriptor.remoteEndpoint = remote.descriptor;
                    descriptor.notifyNum = 0;
                    descriptor.memHandles = &endpoints[lane].memory;
                    descriptor.memHandleNum = 1;
                    descriptor.channelName = name.c_str();
                    descriptor.role = rank_idx < peer ? HCOMM_SOCKET_ROLE_SERVER : HCOMM_SOCKET_ROLE_CLIENT;
                    descriptor.port = rank_idx < peer ? own.port : remote.port;
                }
            }
            DG_HCOMM_CHECK(HcommChannelCreate(endpoints[lane].endpoint, COMM_ENGINE_AIV,
                                             descriptors.data(), channels_per_lane,
                                             channels.data() + static_cast<size_t>(lane) * channels_per_lane));
        }
        std::vector<int32_t> statuses(channels.size(), 1);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(300);
        while (true) {
            const auto result = HcommChannelGetStatus(channels.data(), static_cast<uint32_t>(channels.size()), statuses.data());
            if (result != HCCL_E_AGAIN)
                DG_HCOMM_CHECK(result);
            if (result == 0) {
                bool ready = true;
                for (const auto status: statuses) {
                    DJ_HOST_ASSERT(status == 0 or status == 1, "URMA channel status {}", status);
                    ready &= status == 0;
                }
                if (ready)
                    break;
            }
            DJ_HOST_ASSERT(std::chrono::steady_clock::now() < deadline, "URMA channels did not connect");
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        // Device table is [lane][channel]. Each core takes its own SQ, while the
        // first complete peer group supplies per-destination address and TP fields.
        static_assert(sizeof(ChannelHandle) == sizeof(uint64_t));
        const size_t num_table_bytes = channels.size() * sizeof(ChannelHandle);
        DJ_ACL_CHECK(aclrtMalloc(&device_channels, num_table_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        DJ_ACL_CHECK(aclrtMemcpy(device_channels, num_table_bytes, channels.data(), num_table_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    }

    void release() noexcept {
        if (device_channels != nullptr) {
            aclrtFree(device_channels);
            device_channels = nullptr;
        }
        channels.erase(std::remove(channels.begin(), channels.end(), ChannelHandle{0}), channels.end());
        if (not channels.empty())
            HcommChannelDestroy(channels.data(), static_cast<uint32_t>(channels.size()));
        channels.clear();
        for (auto& resource: endpoints) {
            if (resource.memory != nullptr)
                HcommMemUnreg(resource.endpoint, resource.memory);
            if (resource.endpoint != nullptr)
                HcommEndpointDestroy(resource.endpoint);
        }
        endpoints.clear();
    }
};

} // namespace deep_gemm
