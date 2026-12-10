#include <deep_gemm/scheduler/mega_moe.hpp>
#include <deep_gemm/ep64_dispatch/scheduler.hpp>

#include <array>
#include <cassert>
#include <vector>

namespace native = deep_gemm::mega_moe;
namespace urma = deep_gemm::ep64_dispatch;

constexpr native::layout::Workspace kNative{{64, 384, 1, 4096, 6, 5120, 2304}};
constexpr urma::layout::Workspace kUrma{{64, 384, 1, 4096, 6, 5120, 2304}};
static_assert(native::layout::BLOCK_M == 128 && urma::layout::BLOCK_M == 128);
static_assert(native::layout::BLOCK_K == 256 && urma::layout::BLOCK_K == 256);
static_assert(native::layout::BLOCK_M / native::layout::kNumEpilogueStages == 64);
static_assert(urma::layout::BLOCK_M / urma::layout::kNumEpilogueStages == 64);
static_assert(native::layout::kNumFastSrcSlotsPerExpert == 4096);
static_assert(urma::layout::kNumFastSrcSlotsPerExpert == 4096);
static_assert(kNative.config.num_ring_rows == 6144 && kUrma.config.num_ring_rows == 6144);
static_assert(kNative.config.num_max_shared_m_blocks == 32 && kUrma.config.num_max_shared_m_blocks == 32);
static_assert(urma::layout::dispatch_expert_chunk_ordinal(1, 4095) == 512);

template <const auto& kWorkspace, bool kLowLatency, typename Cursor>
static void test_expert_rows() {
    std::array<std::vector<uint32_t>, 16> expected{{
        {}, {1}, {15}, {16}, {17}, {63}, {64}, {65}, {127}, {128},
        {80, 49}, {128, 127}, {128, 128}, {96, 96, 65},
        std::vector<uint32_t>(32, 128), std::vector<uint32_t>(32, 128)}};
    expected[14].back() = 127;  // 4095 rows; the final case has 4096 rows.
    // Include empty experts before, between and after two copies of each case.
    for (const auto& rows : expected) {
        uint32_t tokens = 0;
        for (uint32_t n : rows)
            tokens += n;
        assert(kWorkspace.config.template get_routed_m_blocks<kLowLatency>(tokens) == rows.size());
        std::vector<uint8_t> gm(kWorkspace.expert_src_m_stride.offset);
        for (uint32_t expert : {1u, 3u})
            for (uint32_t source = 0; source < 64; ++source)
                *kWorkspace.expert_src_m_end.get_ptr(gm.data(), expert * kWorkspace.config.src_m_end_gm_stride + source) = tokens;
        Cursor cursor;
        uint32_t block = 0;
        for (uint32_t expert : {1u, 3u}) {
            uint32_t begin = 0;
            for (uint32_t n : rows) {
                uint32_t actual_begin;
                assert(cursor.advance_to(gm.data(), block++, &actual_begin) == n);
                assert(cursor.local_expert_idx == expert && actual_begin == begin);
                begin += n;
            }
            assert(begin == tokens);
        }
    }
}

template <bool kLowLatency>
static void test_tasks() {
    // Two shared blocks (129 tokens) and 13 routed blocks must reach both GEMMs once.
    const std::array<uint32_t, 4> sizes{13 * 18, 13 * 20, 2 * 18, 2 * 20};
    std::array<std::vector<uint32_t>, 4> native_seen, urma_seen;
    for (size_t phase = 0; phase < sizes.size(); ++phase) {
        native_seen[phase].resize(sizes[phase]);
        urma_seen[phase].resize(sizes[phase]);
    }
    for (uint32_t core = 0; core < deep_gemm::kNumAICores; ++core) {
        native::sched::LinearTaskState native_state;
        urma::sched::LinearTaskState urma_state;
        while (true) {
            native::sched::BlockPhase phase;
            const auto task = native::sched::take_linear_task<kNative, kLowLatency>(129, 13, native_state, core, phase);
            if (phase == native::sched::BlockPhase::kDone)
                break;
            const auto p = static_cast<uint32_t>(phase) - 1;
            assert(p < sizes.size() && task < sizes[p]);
            ++native_seen[p][task];
        }
        while (true) {
            urma::sched::BlockPhase phase;
            const auto task = urma::sched::take_linear_task<kUrma, kLowLatency>(129, 13, urma_state, core, phase);
            if (phase == urma::sched::BlockPhase::kDone)
                break;
            const auto p = static_cast<uint32_t>(phase) - 1;
            assert(p < sizes.size() && task < sizes[p]);
            ++urma_seen[p][task];
        }
    }
    for (size_t phase = 0; phase < sizes.size(); ++phase)
        for (uint32_t task = 0; task < sizes[phase]; ++task)
            assert(native_seen[phase][task] == 1 && urma_seen[phase][task] == 1);
}

int main() {
    test_expert_rows<kNative, false, native::sched::ExpertCursor<kNative, false>>();
    test_expert_rows<kNative, true, native::sched::ExpertCursor<kNative, true>>();
    test_expert_rows<kUrma, false, urma::sched::ExpertCursor<kUrma, false>>();
    test_expert_rows<kUrma, true, urma::sched::ExpertCursor<kUrma, true>>();
    test_tasks<false>();
    test_tasks<true>();
}
