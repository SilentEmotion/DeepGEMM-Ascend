#include <deep_gemm/comm/combine_qp_layout.hpp>

#include <array>
#include <cassert>
#include <numeric>

using namespace deep_gemm::urma;

static void check_case(uint32_t world, uint32_t tokens) {
    constexpr uint32_t experts = 384, topk = 6, block_m = 256;
    const uint32_t source_rows = tokens * topk / experts;
    const uint32_t expert_rows = source_rows * world;
    const uint32_t blocks = expert_rows / block_m;
    assert(tokens * topk % experts == 0 && expert_rows % block_m == 0 && blocks <= 2);
    uint32_t stride = (expert_rows + world - 1) / world;
    while (std::gcd(stride, expert_rows) != 1)
        ++stride;

    std::array<std::array<std::array<uint32_t, 2>, 64>, 2> received{};
    for (uint32_t rank = 0; rank < world; ++rank) {
        uint32_t two_port_cores = 0;
        std::array<std::array<uint32_t, 2>, 64> sent{};
        std::array<uint32_t, 64> mte{};
        for (uint32_t core = 0; core < kCombineOwners; ++core) {
            const uint32_t lane = combine_lane(core, rank);
            assert(lane < 2);
            two_port_cores += lane == 1;
            const auto channel = combine_channel(core, lane, world);
            assert(channel < kCombineQpsPerOwner * combine_channels_per_lane(world));
        }
        assert(two_port_cores == 8);

        for (uint32_t block = 0; block < blocks; ++block) {
            std::array<uint32_t, block_m> deliveries{};
            for (uint32_t core = 0; core < kCombineOwners; ++core)
                for (uint32_t row = core; row < block_m; row += kCombineOwners) {
                    ++deliveries[row];
                    const uint32_t peer = ((block * block_m + row) * stride % expert_rows) / source_rows;
                    assert(combine_uses_mte(rank, peer) == (rank / 8 == peer / 8));
                    if (rank / 8 == peer / 8) {
                        ++mte[peer];
                    } else {
                        const uint32_t lane = combine_lane(core, rank);
                        ++sent[peer][lane];
                        ++received[block][peer][lane];
                    }
                }
            for (auto count : deliveries)
                assert(count == 1);
        }
        for (uint32_t peer = 0; peer < world; ++peer) {
            if (rank / 8 == peer / 8) {
                assert(mte[peer] == source_rows);
                assert(sent[peer][0] == 0 && sent[peer][1] == 0);
            } else {
                assert(mte[peer] == 0);
                assert(sent[peer][1] == source_rows / 4);
                assert(sent[peer][0] == source_rows * 3 / 4);
            }
        }
    }
    for (uint32_t block = 0; block < blocks; ++block)
        for (uint32_t peer = 0; peer < world; ++peer)
            assert(received[block][peer][0] == 3 * received[block][peer][1]);

    // Each remote server contains two sources using each core on the 2-port path.
    for (uint32_t core = 0; core < kCombineOwners; ++core)
        for (uint32_t server = 0; server < world / 8; ++server) {
            uint32_t selected = 0;
            for (uint32_t rank = server * 8; rank < server * 8 + 8; ++rank)
                selected += combine_lane(core, rank) == 1;
            assert(selected == 2);
        }
}

int main() {
    check_case(32, 1024);
    check_case(64, 256);
}
