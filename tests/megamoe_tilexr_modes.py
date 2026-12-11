# Copyright (c) 2026, DeepGEMM Ascend contributors.
"""裁剪模式的输入准备、单次被测调用和最终输出核对；准备及补齐阶段不计入event区间。"""

MODES = {
    'dispatch': ('dispatch',),
    'combine': ('combine',),
    'no-combine': ('dispatch', 'gmm'),
    'no-dispatch': ('gmm', 'combine'),
    'dispatch-combine': ('dispatch', 'combine'),
    'no-dispatch-combine': ('gmm',),
    'full': ('dispatch', 'gmm', 'combine'),
}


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
    state = deep_gemm._C._tilexr_stage_views(domain.handle, e, capacity, k, h, i, shared)
    block_m = state['block_m']
    inputs = domain.slice_inputs(domain.handle)
    rank, world = group.rank(), group.size()
    shared_blocks = (tokens + block_m - 1) // block_m if shared else 0

    def launch(which, output, urma, before=None):
        deep_gemm._C.fp8_fp4_mega_moe(output, *weights, *shared_weights, None, domain.handle,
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
            reference, blocks = replay['prepared']
        else:
            reference = torch.empty((tokens, h), dtype=torch.bfloat16, device='npu')
            launch('full', reference, use_urma)
            torch.npu.synchronize()
            counts = state['prefixes'][:, world - 1].cpu().tolist()
            blocks = sum((count + block_m - 1) // block_m for count in counts)
            overflow = torch.tensor([int(blocks > state['ring_blocks'])], dtype=torch.int32)
            control.all_reduce(overflow, 'max')
            if overflow.item():
                raise ValueError('裁剪模式准备数据超过ring容量，不能重放已被覆盖的输入；需增大ring后再验证')
            if replay is not None:
                replay['prepared'] = (reference, blocks)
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
            launch(mode, output, use_urma and run_combine, before=ready)
            if measured: end.record()
            torch.npu.synchronize()
        if run_combine:
            expected = reference if run_gmm else torch.full_like(output, k)
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
        else:
            # 在计时区间外补齐缺失阶段，仅比较最终输出。
            control.barrier()
            state['count'].fill_(min(e // world, 32) * (1 << 24) + blocks)
            state['progress'][0, shared_blocks:shared_blocks + blocks, :, 0].fill_(8)
            if shared and run_gmm:
                state['progress'][2, 0, 0, 0] = min(shared_blocks * (h // 256), 32)
            # 清除准备 full 的旧返回值，让漏写通过最终输出暴露。
            for route in range(k):
                state['combine_input'][route * capacity:route * capacity + tokens].fill_(float('nan'))
            composed = torch.full_like(reference, float('nan'))
            torch.npu.synchronize()
            control.barrier()
            launch('combine' if run_gmm else 'no-dispatch', composed, False)
            torch.npu.synchronize()
            torch.testing.assert_close(composed.cpu(), reference.cpu(), rtol=0, atol=0)
        if measured:
            result = dict(op_mode=mode, executed_stages=list(phases), correctness='PASS',
                          preparation='full-outside-measurement', duration_us=start.elapsed_time(end) * 1000,
                          output_reference=(
                              'full-via-mte-completion' if not run_combine else
                              'full' if run_gmm else 'per-route-ones'))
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
