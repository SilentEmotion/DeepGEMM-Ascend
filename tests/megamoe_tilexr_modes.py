# Copyright (c) 2026, DeepGEMM Ascend contributors.
"""裁剪模式的输入准备、单次被测调用和独立结果核对；准备不计入event区间。"""

MODES = {
    'dispatch': ('dispatch',),
    'combine': ('combine',),
    'no-combine': ('dispatch', 'gmm'),
    'no-dispatch': ('gmm', 'combine'),
    'dispatch-combine': ('dispatch', 'combine'),
    'no-dispatch-combine': ('gmm',),
    'full': ('dispatch', 'gmm', 'combine'),
}


def expected_combine_urma_rows(all_counts, rank, num_local_experts):
    selection = slice(rank * num_local_experts, (rank + 1) * num_local_experts)
    return sum(int(row[selection].sum()) for source, row in enumerate(all_counts) if source != rank)


def run_mode(domain, group, args, config, weights, shared_weights, tokens, phase_trace=None,
             *, native_timer=None, clock=None, warmup=True, measure_combine=False, replay=None):
    from contextlib import nullcontext
    import hashlib
    import torch
    import deep_gemm

    e, capacity, k, h, i, shared, clamp = config
    mode = args.op_mode
    phases = MODES[mode]
    use_urma = domain.combine_urma
    run_dispatch, run_gmm, run_combine = (name in phases for name in ('dispatch', 'gmm', 'combine'))
    control = domain.control
    validate_routed = run_gmm and not run_combine
    state = deep_gemm._C._tilexr_stage_views(domain.handle, e, capacity, k, h, i, shared)
    block_m = state['block_m']
    inputs = domain.slice_inputs(domain.handle)
    rank, world = group.rank(), group.size()
    shared_blocks = (tokens + block_m - 1) // block_m if shared else 0

    def launch(which, output, stats, urma, before=None):
        deep_gemm._C.fp8_fp4_mega_moe(output, *weights, *shared_weights, stats, domain.handle,
            domain.handle.buffer_ptrs, rank, capacity, e, k, h, i, shared,
            (1, 1, 32), 'swiglu', clamp, True, None, None, True,
            native_timer if which == mode else None, urma, 0, before, False,
            phase_trace if which == mode else None, which)

    # collect窗口内输入不变；共享参考避免每个正式轮次重做full和大规模Gloo回收。
    # 正确性三轮更换输入时不传replay，仍分别准备并精确校验。
    result = None
    # 独立正确性调用先触发JIT，再记录event；full准备始终在event之外。
    for measured in ((False, True) if warmup else (True,)):
        if replay:
            (reference, counts, blocks, indices, expected_metadata, expected_x, expected_sf,
             expected_route_weights, local_delivery) = replay['prepared']
        else:
            reference = torch.empty((tokens, h), dtype=torch.bfloat16, device='npu')
            launch('full', reference, torch.zeros(e // world, dtype=torch.int32, device='npu'), use_urma)
            torch.npu.synchronize()
            counts = state['prefixes'][:, world - 1].cpu().tolist()
            blocks = sum((count + block_m - 1) // block_m for count in counts)
            overflow = torch.tensor([int(blocks > state['ring_blocks'])], dtype=torch.int32)
            control.all_reduce(overflow, 'max')
            if overflow.item():
                raise ValueError('裁剪模式准备数据超过ring容量，不能重放已被覆盖的输入；需增大ring后再验证')
            # 对拍以同一Dispatch/GMM产生的有效数据为参考；不冒充独立数学参考。
            # metadata VF的原子slot顺序可变化；只比较有效行，并按源rank/route排序。
            valid_rows = []
            block_base = 0
            for count in counts:
                nblocks, fracs = (count + block_m - 1) // block_m, (count + 15) // 16
                remaining = count
                for block in range(nblocks):
                    rows = min(remaining, (fracs // nblocks + int(block < fracs % nblocks)) * 16)
                    valid_rows.extend(range((block_base + block) * block_m, (block_base + block) * block_m + rows))
                    remaining -= rows
                block_base += nblocks
            indices = torch.tensor(valid_rows, dtype=torch.int64)
            expected_metadata, expected_order = state['source_metadata'].cpu()[indices].sort()
            assert expected_metadata.unique().numel() == len(indices), '准备数据的源route不唯一'
            expected_x = inputs[8].cpu().view(torch.uint8)[indices][expected_order]
            expected_sf = inputs[9].cpu()[indices][expected_order]
            expected_route_weights = state['route_weights'].cpu()[indices][expected_order]
            # 仅保留本rank的真实送达参考；区间外组合MTE Combine验证生产结果，
            # 不经CPU tensor all-gather收集所有rank的大矩阵。
            local_delivery = state['combine_input'].cpu() if validate_routed else None
            if replay is not None:
                replay['prepared'] = (reference, counts, blocks, indices, expected_metadata, expected_x, expected_sf,
                                      expected_route_weights, local_delivery)
        shared_output = state['combine_input'][k * capacity:k * capacity + (tokens if shared else 0)]
        # 清毒避免被测阶段漏写时误用准备full留下的数据。
        if run_dispatch:
            inputs[8].view(torch.uint8).fill_(255)
            inputs[9].fill_(1234)
            state['source_metadata'].fill_(-1)
        if run_gmm:
            state['routed_output'].fill_(float('nan'))
            shared_output.fill_(float('nan'))
        if not run_gmm:
            state['routed_output'].fill_(1)
            state['combine_input'].zero_()  # 模拟专家返回每route全1，shared输出为0。
            if shared:
                state['progress'][2, 0, 0, 0] = min(shared_blocks * (h // 256), 32)
        if not run_dispatch:
            state['count'].fill_(min(e // world, 32) * (1 << 24) + blocks)
            state['progress'][0, shared_blocks:shared_blocks + blocks, :, 0].fill_(8)
        stats = torch.zeros(e // world, dtype=torch.int32, device='npu')
        if phase_trace is not None:
            phase_trace.zero_()
        if native_timer is not None:
            native_timer.zero_()
        output = torch.full_like(reference, float('nan'))
        torch.npu.synchronize()
        control.barrier()
        start = torch.npu.Event(enable_timing=True) if measured else None
        end = torch.npu.Event(enable_timing=True) if measured else None
        with (clock.launch(mode) if clock else nullcontext(({}, lambda: None))) as (alignment, before):
            # native callback在JIT之后执行，避免首次编译耗尽clock放行窗口或进入event区间。
            def ready():
                before()
                if measured: start.record()
            launch(mode, output, stats, use_urma and run_combine, before=ready)
            if measured: end.record()
            torch.npu.synchronize()
        metadata, order = state['source_metadata'].cpu()[indices].sort()
        torch.testing.assert_close(metadata, expected_metadata, rtol=0, atol=0)
        torch.testing.assert_close(state['route_weights'].cpu()[indices][order], expected_route_weights, rtol=0, atol=0)
        torch.testing.assert_close(inputs[8].cpu().view(torch.uint8)[indices][order], expected_x, rtol=0, atol=0)
        torch.testing.assert_close(inputs[9].cpu()[indices][order], expected_sf, rtol=0, atol=0)
        torch.testing.assert_close(stats.cpu(), torch.tensor(counts if run_dispatch else [0] * (e // world), dtype=torch.int32))
        if run_combine:
            expected = reference if run_gmm else torch.full_like(output, k)
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
        else:
            assert torch.isnan(output.float()).all(), 'no-combine不得执行最终Combine reduction'
            if validate_routed:
                produced = state['routed_output'].cpu()[indices][order]
                actual_shared = shared_output.cpu()
                verified = replay.get('verified') if replay is not None else None
                if verified is None:
                    # 首次结果经独立MTE Combine真实送达；先汇合，避免其他rank
                    # 仍在Dispatch/GMM时准备新控制。所有验证调用均在event之后。
                    control.barrier()
                    state['count'].fill_(min(e // world, 32) * (1 << 24) + blocks)
                    state['progress'][0, shared_blocks:shared_blocks + blocks, :, 0].fill_(8)
                    if shared:
                        state['progress'][2, 0, 0, 0] = min(shared_blocks * (h // 256), 32)
                    for route in range(k):
                        state['combine_input'][route * capacity:route * capacity + tokens].fill_(float('nan'))
                    composed = torch.full_like(reference, float('nan'))
                    torch.npu.synchronize()
                    control.barrier()
                    launch('combine', composed, torch.zeros_like(stats), False)
                    torch.npu.synchronize()
                    delivery = state['combine_input'].cpu()
                    for route in range(k):
                        selected = slice(route * capacity, route * capacity + tokens)
                        torch.testing.assert_close(delivery[selected], local_delivery[selected], rtol=0, atol=0)
                    torch.testing.assert_close(composed.cpu(), reference.cpu(), rtol=0, atol=0)
                    # 冻结窗口首次建立已验证的逐route/shared参考，后续每轮仍
                    # 清毒并逐项精确比对，不在每轮额外执行Combine。
                    if replay is not None:
                        replay['verified'] = (produced, actual_shared)
                else:
                    torch.testing.assert_close(produced, verified[0], rtol=0, atol=0)
                    torch.testing.assert_close(actual_shared, verified[1], rtol=0, atol=0)
                assert torch.isfinite(actual_shared.float()).all(), 'shared GMM输出必须全部有限'
        rows = domain.handle.combine_urma_rows.cpu().tolist() if use_urma and run_combine else None
        if rows is not None:
            routes = inputs[2][:tokens].cpu()
            local_counts = torch.bincount(routes.flatten(), minlength=e).to(torch.int32)
            all_counts = control.all_gather(local_counts)
            expected_rows = expected_combine_urma_rows(all_counts, rank, e // world)
            assert sum(rows) == expected_rows, (rank, rows, expected_rows)
        if measured:
            result = dict(op_mode=mode, executed_stages=list(phases), correctness='PASS',
                          preparation='full-outside-measurement', duration_us=start.elapsed_time(end) * 1000,
                          urma_rows=rows, output_reference=(
                              'full-route-delivery-via-mte-combine' if validate_routed else 'full') if run_gmm else 'per-route-ones')
            result['clock_alignment'] = alignment or None
            if run_gmm:
                result['reference_output_sha256'] = hashlib.sha256(
                    reference.cpu().view(torch.int16).numpy().tobytes()).hexdigest()
            if measure_combine:
                from deep_gemm.mega.timer import collect_combine_sample
                result['combine'] = collect_combine_sample(native_timer, rank)
        if not run_combine:
            # 裁掉Combine也裁掉了全peer退休等待；完成本轮检查后才能让其他rank
            # 准备下一轮full、改写源输入或重用fast metadata。汇合不计入event。
            control.barrier()
    return result
