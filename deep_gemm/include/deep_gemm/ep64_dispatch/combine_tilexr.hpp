#pragma once
// Copyright (c) 2026, DeepGEMM Ascend contributors.
// Combine 批次接口的 TileXR 队列适配；与 Dispatch 共用目的 rank 路由表。
// WQE 经 MTE3 发布，逐行请求 CQE 并按完成数回收。
#include <deep_gemm/ascend.hpp>
#include <deep_gemm/ep64_dispatch/tilexr_queue.hpp>

namespace deep_gemm::ep64_dispatch::tilexr_combine {
constexpr uint32_t kWqeBytes = 64, kBatchRows = 64;
constexpr PipeEvent<PIPE_MTE3, PIPE_S> kWqeDone{6};
constexpr PipeEvent<PIPE_S, PIPE_MTE3> kWqeReady{6};
struct State {
    uint32_t head, committed_head, start_head, completions, completed, sq_depth, cq_depth;
};

class Jetty {
    __gm__ TileXRChannel* peers_;
    __gm__ TileXR::UDMAInfo* info_;
    __gm__ TileXR::UDMAWQCtx* queue_;
    __ubuf__ uint8_t* scratch_;
    uint32_t rank_, qp_, stage_head_;
    uint32_t peer_;
public:
    __ubuf__ State* state;
    uint32_t num_written_wqes = 0;
    __aicore__ Jetty(__ubuf__ State* s, __ubuf__ uint8_t* scratch, __gm__ TileXRChannel* peers,
                     uint32_t rank, uint32_t core): peers_(peers), scratch_(scratch), rank_(rank), qp_(0), state(s) {
        uint32_t first = 2U * core + 1U;
        if (first >= rank || peers[first].bytes == 0)
            first = rank == 0 ? 1U : 0U;
        peer_ = peers[first].peer;
        info_ = reinterpret_cast<__gm__ TileXR::UDMAInfo*>(peers[first].info);
        qp_ = peers[first].qp;
        queue_ = unified_wq(info_, peer_, qp_);
        const auto cq = unified_cq(info_, peer_, qp_);
        TileXR::UDMADeviceQueueState device;
        state->head = state->committed_head = state->start_head = device.Load(queue_->headAddr);
        state->completions = state->completed = device.Load(cq->tailAddr);
        state->sq_depth = queue_->depth;
        state->cq_depth = cq->depth;
        notify<PIPE_MTE3, PIPE_S>(kWqeDone);
    }
    __aicore__ bool has_peer(uint32_t peer) const { return peer != rank_ && peers_[peer].bytes != 0; }
    __aicore__ void begin_stage(uint32_t head) {
        wait<PIPE_MTE3, PIPE_S>(kWqeDone);
        stage_head_ = head;
        num_written_wqes = 0;
    }
    __aicore__ uint32_t write_at(uint32_t head, uint32_t peer, uint64_t offset, __gm__ const void* src, uint32_t bytes) {
        assert(has_peer(peer) && offset <= peers_[peer].bytes && bytes <= peers_[peer].bytes - offset);
        assert(num_written_wqes < kBatchRows);
        auto wqe = scratch_ + num_written_wqes * kWqeBytes;
        TileXR::UDMAClearWqeScratch(wqe, kWqeBytes);
        const auto descriptor = &peers_[peer];
        info_ = reinterpret_cast<__gm__ TileXR::UDMAInfo*>(descriptor->info);
        peer_ = descriptor->peer;
        qp_ = descriptor->qp;
        queue_ = unified_wq(info_, peer_, qp_);
        TileXR::UDMAFillSqeCtx<TileXR::UDMAOpcode::WRITE>(reinterpret_cast<__ubuf__ TileXR::UDMASqeCtx*>(wqe),
            reinterpret_cast<__gm__ uint8_t*>(descriptor->remote_base + offset),
            unified_remote_mem(info_, peer_, qp_), head, TileXR::TILEXR_UDMA_SQE_FLAG_ORDERED_COMPLETION);
        TileXR::UDMAFillSgeCtx(reinterpret_cast<__ubuf__ TileXR::UDMASgeCtx*>(wqe + sizeof(TileXR::UDMASqeCtx)),
            bytes, reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ void*>(src)), queue_->localTokenId);
        ++num_written_wqes;
        return head + 1;
    }
    // 当前写者逐行请求CQE，因此完成数按行累加；批次checkpoint须另配SQ frontier回收。
    __aicore__ void checkpoint_last_write() { state->completions += num_written_wqes; }
    __aicore__ void flush_stage() {
        asc_sync_data_barrier(DSB_UB);
        notify<PIPE_S, PIPE_MTE3>(kWqeReady);
        wait<PIPE_S, PIPE_MTE3>(kWqeReady);
        const uint32_t slot = stage_head_ % state->sq_depth;
        const uint32_t first = min(num_written_wqes, state->sq_depth - slot);
        asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(queue_->bufAddr + uint64_t{slot} * kWqeBytes),
            scratch_, 1, first * kWqeBytes, static_cast<asc_store_l2_cache_mode>(12), first * kWqeBytes, first * kWqeBytes);
        if (first != num_written_wqes) {
            const auto bytes = (num_written_wqes - first) * kWqeBytes;
            asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(queue_->bufAddr), scratch_ + first * kWqeBytes,
                1, bytes, static_cast<asc_store_l2_cache_mode>(12), bytes, bytes);
        }
        notify<PIPE_MTE3, PIPE_S>(kWqeDone);
        num_written_wqes = 0;
    }
    __aicore__ void commit() {
        if (state->head == state->committed_head) return;
        TileXR::UDMADeviceQueueState device;
        device.Store(queue_->headAddr, state->head);
        device.Store(queue_->wqeCntAddr, device.Load(queue_->wqeCntAddr) + state->head - state->committed_head);
        TileXR::UDMARingDoorbell(state->head, queue_);
        state->committed_head = state->head;
    }
    __aicore__ uint32_t poll() {
        if (state->completed != state->completions) {
            const auto status = unified_poll_until(info_, peer_, qp_, state->completions);
            assert(status == 0);
            state->completed = state->completions;
        }
        return state->completed;
    }
    __aicore__ void close() { wait<PIPE_MTE3, PIPE_S>(kWqeDone); }
};
}
