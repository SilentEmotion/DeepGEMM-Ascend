#pragma once

#include <array>
#include <cstdint>

namespace deep_gemm::urma_topology {

struct Routes {
    std::array<EndpointDesc, 2> local{};
};

// Use HCCL's native Clos graph and endpoint aggregation coefficients. The
// endpoint index, EID spelling, and graph link order are not bandwidth selectors.
inline Routes discover(HcclComm comm, uint32_t rank_idx, uint32_t num_ranks) {
    uint32_t* layers = nullptr;
    uint32_t num_layers = 0;
    DG_HCOMM_CHECK(HcclRankGraphGetLayers(comm, &layers, &num_layers));
    Routes routes;
    std::array<bool, 2> local_found{};
    for (uint32_t peer = 0; peer < num_ranks; ++peer) {
        if (peer == rank_idx)
            continue;
        for (uint32_t layer_idx = 0; layer_idx < num_layers; ++layer_idx) {
            CommTopo topology{};
            DG_HCOMM_CHECK(HcclRankGraphGetTopoTypeByLayer(comm, layers[layer_idx], &topology));
            if (topology != COMM_TOPO_CLOS)
                continue;
            CommLink* links = nullptr;
            uint32_t num_links = 0;
            DG_HCOMM_CHECK(HcclRankGraphGetLinks(comm, layers[layer_idx], rank_idx, peer, &links, &num_links));
            for (uint32_t idx = 0; idx < num_links; ++idx) {
                const auto& link = links[idx];
                if (link.linkAttr.linkProtocol != COMM_PROTOCOL_UBC_CTP)
                    continue;
                EndpointAttrBwCoeff local_width = 0;
                DG_HCOMM_CHECK(HcclRankGraphGetEndpointInfo(comm, rank_idx, &link.srcEndpointDesc,
                                                          ENDPOINT_ATTR_BW_COEFF, sizeof(local_width), &local_width));
                if (local_width != 2 and local_width != 6)
                    continue;
                const uint32_t kind = local_width == 2 ? 0 : 1;
                if (local_found[kind])
                    continue;
                routes.local[kind] = link.srcEndpointDesc;
                local_found[kind] = true;
                if (local_found[0] and local_found[1])
                    return routes;
            }
        }
    }
    DJ_HOST_ASSERT(local_found[0] and local_found[1],
                   "Combine URMA requires both 2-port and 6-port Clos endpoints");
    return routes;
}

} // namespace deep_gemm::urma_topology
