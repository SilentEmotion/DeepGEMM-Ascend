#pragma once
// Copyright (c) 2026, DeepGEMM Ascend contributors.
// 复用TileXR队列描述和CQ协议；ASC C提交路径使用固定事件7，不创建TPipe。
#include <deep_gemm/ep64_dispatch/tilexr_queue.hpp>

namespace deep_gemm::ep64_dispatch::urma {
inline constexpr uint32_t kDispatchWriteWorkspaceAlignment = 32;
inline constexpr uint32_t kDispatchWriteWorkspaceBytes = 512;
class TokenWriter {
    __ubuf__ uint8_t* scratch_ = nullptr;
    static __aicore__ __gm__ TileXRChannel* descriptor(uint64_t channel) {
        return reinterpret_cast<__gm__ TileXRChannel*>(channel);
    }
    static __aicore__ __gm__ TileXR::UDMAInfo* info(uint64_t channel) {
        return reinterpret_cast<__gm__ TileXR::UDMAInfo*>(descriptor(channel)->info);
    }
    static __aicore__ void publish_control(uint64_t channel, uint64_t dst,
                                           __gm__ const uint64_t* value) {
        const auto d = descriptor(channel);
        asc_sync_data_barrier(DSB_DDR);
        asc_store_dev(reinterpret_cast<__gm__ uint64_t*>(d->peer_memory_base + dst),
                      asc_load_dev(const_cast<__gm__ uint64_t*>(value)));
    }
    __aicore__ int32_t post(uint64_t channel, uint64_t offset, __gm__ const void* source, uint64_t bytes) {
        if (scratch_ == nullptr or channel == 0 or source == nullptr) return -1;
        const auto d = descriptor(channel);
        if (bytes == 0 or offset > d->bytes or bytes > d->bytes - offset) return -1;
        const auto queue = unified_wq(info(channel), d->peer, d->qp);
        TileXR::UDMADeviceQueueState state;
        const auto remote = reinterpret_cast<__gm__ uint8_t*>(d->remote_base + offset);
        const auto local = reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ void*>(source));
        constexpr auto flag = TileXR::TILEXR_UDMA_SQE_FLAG_ORDERED_COMPLETION;
        auto status = TileXR::UDMAValidatePostSend<TileXR::UDMAOpcode::WRITE>(
            info(channel), remote, local, d->qp, bytes, flag, queue, state);
        if (status == TileXR::TILEXR_UDMA_STATUS_SQ_FULL) {
            status = unified_poll_until(info(channel), d->peer, d->qp, state.Load(queue->headAddr));
            if (status != 0) return static_cast<int32_t>(status);
            status = TileXR::UDMAValidatePostSend<TileXR::UDMAOpcode::WRITE>(
                info(channel), remote, local, d->qp, bytes, flag, queue, state);
        }
        if (status != 0) return static_cast<int32_t>(status);
        const auto head = state.Load(queue->headAddr);
        TileXR::UDMAClearWqeScratch(scratch_, TileXR::TILEXR_UDMA_WQE_BB_BYTES);
        TileXR::UDMAFillSqeCtx<TileXR::UDMAOpcode::WRITE>(
            reinterpret_cast<__ubuf__ TileXR::UDMASqeCtx*>(scratch_), remote,
            unified_remote_mem(info(channel), d->peer, d->qp), head, flag);
        TileXR::UDMAFillSgeCtx(reinterpret_cast<__ubuf__ TileXR::UDMASgeCtx*>(scratch_ + sizeof(TileXR::UDMASqeCtx)),
                             bytes, local, queue->localTokenId);
        // WQE在UB组装，经MTE3发布；事件7与融合kernel的kCommDone(3)隔离。
        asc_sync_data_barrier(DSB_UB);
        const auto destination = reinterpret_cast<__gm__ uint8_t*>(queue->bufAddr +
            static_cast<uint64_t>(head % queue->depth) * TileXR::TILEXR_UDMA_WQE_BB_BYTES);
        constexpr PipeEvent<PIPE_S, PIPE_MTE3> prepared{7};
        constexpr PipeEvent<PIPE_MTE3, PIPE_S> published{7};
        notify<PIPE_S, PIPE_MTE3>(prepared);
        wait<PIPE_S, PIPE_MTE3>(prepared);
        constexpr auto wqe_bytes = TileXR::TILEXR_UDMA_WQE_BB_BYTES;
        asc_copy_ub2gm_align(destination, scratch_, 1, wqe_bytes,
                            static_cast<asc_store_l2_cache_mode>(12), wqe_bytes, wqe_bytes);
        notify<PIPE_MTE3, PIPE_S>(published);
        wait<PIPE_MTE3, PIPE_S>(published);
        state.Store(queue->headAddr, head + 1);
        state.Store(queue->wqeCntAddr, state.Load(queue->wqeCntAddr) + 1);
        TileXR::UDMARingDoorbell(head + 1, queue);
        return 0;
    }
public:
    struct BatchTicket { uint32_t cq_end; uint32_t sq_end; };
    __aicore__ int32_t init(__ubuf__ uint8_t* scratch, uint32_t bytes) {
        if (bytes < kDispatchWriteWorkspaceBytes or reinterpret_cast<uintptr_t>(scratch) % 32 != 0) return -1;
        scratch_ = scratch; return 0;
    }
    __aicore__ bool can_track_pending_batches(uint64_t channel, uint32_t) const {
        return scratch_ != nullptr and channel != 0;
    }
    __aicore__ BatchTicket batch_ticket(uint64_t channel) const {
        const auto d = descriptor(channel);
        const auto q = unified_wq(info(channel), d->peer, d->qp);
        return {0, asc_load_dev(reinterpret_cast<__gm__ uint32_t*>(q->headAddr))};
    }
    template <bool kMergedPayload = false>
    __aicore__ int32_t poll_batch(uint64_t channel, BatchTicket ticket) const {
        const auto d = descriptor(channel);
        const auto status = unified_poll_until(info(channel), d->peer, d->qp, ticket.sq_end);
        return status == 0 ? 1 : -1;
    }
    __aicore__ int32_t drain_window(uint64_t channel) const {
        return poll_batch(channel, batch_ticket(channel)) == 1 ? 0 : -1;
    }
    __aicore__ int32_t post_contiguous_batch(uint64_t channel, uint64_t dst, uint64_t ready_dst,
            __gm__ const uint8_t* payload, uint64_t bytes, __gm__ const uint64_t* ready) {
        const auto status = post(channel, dst, payload, bytes);
        if (status != 0) return status;
        const auto ticket = batch_ticket(channel);
        const auto drained = unified_poll_until(info(channel), descriptor(channel)->peer,
                                                descriptor(channel)->qp, ticket.sq_end);
        if (drained != 0) return static_cast<int32_t>(drained);
        publish_control(channel, ready_dst, ready);
        return 0;
    }
    __aicore__ int32_t post_merged_batch(uint64_t channel, uint64_t dst, uint64_t ready_dst,
            __gm__ const uint32_t* map, uint64_t map_bytes, __gm__ const uint8_t* tokens, uint64_t token_bytes,
            __gm__ const int16_t* scales, uint64_t scale_count, __gm__ const uint64_t* ready) {
        auto status = post(channel, dst, map, map_bytes);
        if (status == 0) status = post(channel, dst + map_bytes, tokens, token_bytes);
        if (status == 0) status = post(channel, dst + map_bytes + token_bytes, scales, scale_count * 2);
        if (status != 0) return status;
        const auto ticket = batch_ticket(channel);
        const auto drained = unified_poll_until(info(channel), descriptor(channel)->peer,
                                                descriptor(channel)->qp, ticket.sq_end);
        if (drained != 0) return static_cast<int32_t>(drained);
        publish_control(channel, ready_dst, ready);
        return 0;
    }
    __aicore__ int32_t write_batch(uint64_t channel, uint64_t token_dst, uint64_t scale_dst, uint64_t map_dst,
            __gm__ const uint8_t* tokens, uint32_t token_bytes, __gm__ const int16_t* scales, uint32_t scale_count,
            __gm__ const uint32_t* map, uint32_t map_count) {
        auto status = post(channel, token_dst, tokens, token_bytes);
        if (status == 0) status = post(channel, scale_dst, scales, scale_count * 2);
        if (status == 0) status = post(channel, map_dst, map, map_count * 4);
        return status == 0 ? drain_window(channel) : status;
    }
    __aicore__ int32_t post_window_batch(uint64_t channel, uint64_t token_dst, uint64_t scale_dst, uint64_t map_dst,
            uint64_t ready_dst, __gm__ const uint8_t* tokens, uint64_t token_bytes,
            __gm__ const int16_t* scales, uint64_t scale_count, __gm__ const uint32_t* map, uint64_t map_count,
            __gm__ const uint64_t* ready) {
        auto status = post(channel, token_dst, tokens, token_bytes);
        if (status == 0) status = post(channel, scale_dst, scales, scale_count * 2);
        if (status == 0) status = post(channel, map_dst, map, map_count * 4);
        if (status != 0) return status;
        const auto ticket = batch_ticket(channel);
        const auto drained = unified_poll_until(info(channel), descriptor(channel)->peer,
                                                descriptor(channel)->qp, ticket.sq_end);
        if (drained != 0) return static_cast<int32_t>(drained);
        publish_control(channel, ready_dst, ready);
        return 0;
    }
};
}
