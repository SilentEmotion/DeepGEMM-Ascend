#pragma once
// Copyright (c) 2026, DeepGEMM Ascend contributors.
// 在 deep_gemm::mega_moe 命名空间内、SymmBuffer 定义后包含。

static void register_tilexr_clock(py::module_& m) {
    m.def("_tilexr_clock_mailboxes", [](const SymmBuffer& owner, uint64_t offset, uint64_t bytes) {
        const auto world = owner.buffer_ptrs.size();
        TORCH_CHECK(owner.allocation == nullptr,
                    "clock mailbox borrowing requires a TileXR-owned buffer");
        TORCH_CHECK((world == 8 || world == 16 || world == 32 || world == 64) && offset % alignof(clock_align::Mailbox) == 0 &&
                    bytes == world * sizeof(clock_align::Mailbox) &&
                    offset <= owner.buffer.nbytes() && bytes <= owner.buffer.nbytes() - offset,
                    "clock mailboxes must occupy an aligned, dedicated region inside the TileXR buffer");
        const auto local = reinterpret_cast<int64_t>(owner.buffer.data_ptr());
        const auto found = std::find(owner.buffer_ptrs.begin(), owner.buffer_ptrs.end(), local);
        TORCH_CHECK(found != owner.buffer_ptrs.end(), "TileXR local buffer is missing from peer mappings");
        const auto rank = static_cast<uint32_t>(found - owner.buffer_ptrs.begin());
        std::vector<int64_t> peers;
        peers.reserve(world);
        for (const auto pointer : owner.buffer_ptrs) {
            TORCH_CHECK(pointer > 0 && offset <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max() - pointer),
                        "invalid TileXR mailbox peer mapping");
            peers.push_back(pointer + static_cast<int64_t>(offset));
        }
        const c10::DeviceGuard guard(owner.buffer.device());
        return std::make_unique<SymmBuffer>(rank, peers, static_cast<int64_t>(bytes),
            reinterpret_cast<uint64_t>(owner.tilexr_channels), owner.tilexr_include, 0);
    }, py::arg("owner"), py::arg("offset"), py::arg("bytes"), py::keep_alive<0, 1>());
}
