#include <deep_gemm/ep64_dispatch/scheduler.hpp>

#include <array>
#include <cassert>
#include <set>
#include <vector>

namespace layout = deep_gemm::ep64_dispatch::layout;
namespace sched = deep_gemm::ep64_dispatch::sched;
constexpr layout::Workspace v5{{64, 384, 1, 1024, 6, 5120, 2304, layout::PodUnionSync::kV5}};
constexpr layout::Workspace off{{64, 384, 1, 1024, 6, 5120, 2304}};

template <const auto& workspace>
void check_weight_schedule(uint8_t* buffer) {
    std::array<std::vector<unsigned>, 2> coverage{
        std::vector<unsigned>(24 * 18), std::vector<unsigned>(24 * 20)};
    for (uint32_t core = 0; core < 32; ++core) {
        sched::LinearTaskState state{{0, 0, ~0u, ~0u}};
        if constexpr (workspace.config.pod_union_fixed_m)
            state.pod.task_base[2] = state.pod.task_base[3] = ~0u;
        for (uint32_t step = 0; step < 1000; ++step) {
            sched::BlockPhase phase;
            const auto task = sched::take_linear_task<workspace, true>(1024, 24, state, core, phase, true, buffer);
            if (phase == sched::BlockPhase::kDone) break;
            assert(phase == sched::BlockPhase::kLinear1 || phase == sched::BlockPhase::kLinear2);
            const auto index = phase == sched::BlockPhase::kLinear1 ? 0 : 1;
            assert(task < coverage[index].size());
            ++coverage[index][task];
            assert(step < 999);
        }
    }
    for (const auto& layer : coverage)
        for (auto count : layer) assert(count == 1);
}

int main() {
    std::vector<uint8_t> memory(v5.expert_src_m_stride.offset);
    *v5.pod_v4_schedule_ready.get_ptr(memory.data()) = layout::kPodLagSchedule;
    for (uint32_t block = 0; block < 24; ++block)
        *v5.pod_v4_segments.get_ptr(memory.data(), block) = block < 12 ? 12 : (1u << 24) | 24;
    for (uint32_t expert = 0; expert < 6; ++expert)
        for (uint32_t source = 0; source < 64; ++source)
            *v5.expert_src_m_end.get_ptr(memory.data(), expert * v5.config.src_m_end_gm_stride + source) = (source + 1) * 16;
    for (uint32_t rank : {0u, 31u, 32u, 63u}) {
        sched::ExpertCursor<v5, true> cursor{.rank_idx = rank};
        std::set<std::array<uint32_t, 3>> rows;
        for (uint32_t block = 0; block < 24; ++block) {
            uint32_t begin;
            const auto valid = cursor.advance_to(memory.data(), block, &begin);
            assert(valid == 256);
            const auto expected_group = (rank / 32) ^ (block >= 12);
            assert(cursor.first_src_rank == expected_group * 32);
            std::array<uint32_t, 32> counts;
            counts.fill(16);
            for (uint32_t core = 0; core < 32; ++core)
                for (uint32_t row = core; row < valid; row += 32) {
                    const auto source = layout::dispatch_source_round_row(counts.data(), 32, 16, begin + row);
                    assert(source.rank < 32 && source.slot < 16);
                    const auto inserted = rows.insert({cursor.local_expert_idx, cursor.first_src_rank + source.rank, source.slot});
                    assert(inserted.second);
                }
        }
        assert(rows.size() == 6144);
    }
    check_weight_schedule<v5>(memory.data());
    check_weight_schedule<off>(nullptr);
    const auto d1 = layout::get_pod_lag_limits(layout::PodLagPhase::kD1, 12, 24);
    const auto d2 = layout::get_pod_lag_limits(layout::PodLagPhase::kD2, 12, 24);
    const auto c1 = layout::get_pod_lag_limits(layout::PodLagPhase::kC1, 12, 24);
    const auto c2 = layout::get_pod_lag_limits(layout::PodLagPhase::kC2, 12, 24);
    assert(d1.pull == 12 && d1.push == 12 && d2.pull == 24 && d2.push == 0);
    assert(c1.pull == 24 && c1.push == 12 && c2.pull == 24 && c2.push == 24);
}
