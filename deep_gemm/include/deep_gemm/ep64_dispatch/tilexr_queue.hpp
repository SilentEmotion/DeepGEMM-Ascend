#pragma once
// Copyright (c) 2026, DeepGEMM Ascend contributors.
// 设备端按目的 rank 索引 TileXR 队列和注册信息，并按目标 SQ frontier 回收 CQ。
#include <deep_gemm/ep64_dispatch/tilexr_channel.hpp>
#include <tilexr/comm/udma/device/api.h>

namespace deep_gemm::ep64_dispatch {
// Match the fixed TileXR SDK's 128-QP limit and rank-major UDMAInfo image.
// Different peer entries can point to the same physical SQ/CQ counters.
constexpr uint32_t kUnifiedMaxQpCount = 128;

__aicore__ inline __gm__ TileXR::UDMAWQCtx* unified_wq(
        __gm__ TileXR::UDMAInfo* info, uint32_t peer, uint32_t qp) {
    return info != nullptr && qp < info->qpNum && info->qpNum <= kUnifiedMaxQpCount
        ? reinterpret_cast<__gm__ TileXR::UDMAWQCtx*>(info->sqPtr +
            (static_cast<uint64_t>(peer) * info->qpNum + qp) * sizeof(TileXR::UDMAWQCtx))
        : nullptr;
}

__aicore__ inline __gm__ TileXR::UDMACQCtx* unified_cq(
        __gm__ TileXR::UDMAInfo* info, uint32_t peer, uint32_t qp) {
    return info != nullptr && qp < info->qpNum && info->qpNum <= kUnifiedMaxQpCount
        ? reinterpret_cast<__gm__ TileXR::UDMACQCtx*>(info->scqPtr +
            (static_cast<uint64_t>(peer) * info->qpNum + qp) * sizeof(TileXR::UDMACQCtx))
        : nullptr;
}

__aicore__ inline __gm__ TileXR::UDMAMemInfo* unified_remote_mem(
        __gm__ TileXR::UDMAInfo* info, uint32_t peer, uint32_t qp) {
    return info != nullptr && qp < info->qpNum && info->qpNum <= kUnifiedMaxQpCount
        ? reinterpret_cast<__gm__ TileXR::UDMAMemInfo*>(info->memPtr +
            (static_cast<uint64_t>(peer) * info->qpNum + qp) * sizeof(TileXR::UDMAMemInfo))
        : nullptr;
}

__aicore__ inline uint32_t unified_poll_until(
        __gm__ TileXR::UDMAInfo* info, uint32_t peer, uint32_t qp, uint32_t target) {
    auto* cq = unified_cq(info, peer, qp);
    auto* wq = unified_wq(info, peer, qp);
    if (cq == nullptr || wq == nullptr || cq->bufAddr == 0 || wq->bufAddr == 0 ||
        cq->tailAddr == 0 || wq->tailAddr == 0)
        return TileXR::TILEXR_UDMA_STATUS_INVALID;
    uint32_t cq_tail = ld_dev(reinterpret_cast<__gm__ uint32_t*>(cq->tailAddr), 0);
    uint32_t sq_tail = ld_dev(reinterpret_cast<__gm__ uint32_t*>(wq->tailAddr), 0);
    // Dispatch can already have retired a preceding Combine target on this SQ.
    // Outstanding work is bounded by the SQ depth, so signed subtraction also
    // handles uint32_t cursor wrap without consuming a later batch's CQEs.
    while (static_cast<int32_t>(target - sq_tail) > 0) {
        auto* cqe = reinterpret_cast<__gm__ TileXR::UDMACqeCtx*>(
            cq->bufAddr + (1U << cq->baseBkShift) * (cq_tail & (TileXR::TILEXR_UDMA_CQ_DEPTH - 1U)));
        const bool owner = ((cq_tail / TileXR::TILEXR_UDMA_CQ_DEPTH) & 1U) != 0;
        uint32_t tries = 0;
        while ((owner ^ (cqe->owner != 0)) == 0 && tries++ < TileXR::TILEXR_UDMA_MAX_RETRY_TIMES)
            TileXR::UDMACleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(cqe), sizeof(*cqe));
        if (tries >= TileXR::TILEXR_UDMA_MAX_RETRY_TIMES)
            return TileXR::TILEXR_UDMA_STATUS_CQ_TIMEOUT;
        if (cqe->status != 0 || cqe->substatus != 0)
            return (static_cast<uint32_t>(cqe->status) << 8) | cqe->substatus;
        const uint32_t tail_index = sq_tail % wq->depth;
        const uint32_t completed_index = cqe->entryIdx % wq->depth;
        const uint32_t completed_bb =
            (completed_index + wq->depth - tail_index) % wq->depth + 1U;
        if (completed_bb > TileXR::TILEXR_UDMA_MAX_SQE_BB_NUM)
            return TileXR::TILEXR_UDMA_STATUS_INVALID;
        sq_tail += completed_bb;
        ++cq_tail;
        TileXR::UDMAPollCQUpdateInfo(cq_tail, sq_tail, cq, wq);
    }
    return TileXR::TILEXR_UDMA_STATUS_SUCCESS;
}
}
