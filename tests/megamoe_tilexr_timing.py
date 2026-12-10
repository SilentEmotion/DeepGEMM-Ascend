# Copyright (c) 2026, DeepGEMM Ascend contributors.
"""TileXR七模式的独立clock、原生GM timer、phase trace与正式event采样。"""
from contextlib import nullcontext


class TileXRTiming:
    def __init__(self, domain, args, rank, config, weights, shared_weights, tokens):
        self.domain, self.args, self.rank = domain, args, rank
        self.config, self.weights, self.shared_weights, self.tokens = config, weights, shared_weights, tokens
        self.alignments = []
        self.timer = None
        if args.timer_dir is not None:
            from deep_gemm.mega.timer import allocate_timer
            self.timer = allocate_timer('npu')

    def raw_full(self, output, stats, urma, *, timer=None, phase=None, before=None):
        import deep_gemm
        e, capacity, k, h, i, shared, clamp = self.config
        deep_gemm._C.fp8_fp4_mega_moe(output, *self.weights, *self.shared_weights, stats, self.domain.handle,
            self.domain.handle.buffer_ptrs, self.rank, capacity, e, k, h, i, shared,
            (1, 1, 32), 'swiglu', clamp, True, None, None, True, timer, urma, 0, before, False, phase, 'full')

    def clock_context(self):
        clock = self.domain.clock
        return clock.launch(self.args.op_mode) if clock else nullcontext(({}, lambda: None))

    def full(self, output, stats, urma, *, timer=None, phase=None):
        with self.clock_context() as (alignment, before):
            self.raw_full(output, stats, urma, timer=timer, phase=phase, before=before)
        if alignment:
            self.alignments.append(alignment)

    def partial(self, *, timer=None, phase=None, warmup=False, combine=False, replay=None):
        from megamoe_tilexr_modes import run_mode
        result = run_mode(self.domain, self.domain.group, self.args, self.config, self.weights,
                          self.shared_weights, self.tokens, phase_trace=phase, native_timer=timer,
                          clock=self.domain.clock, warmup=warmup, measure_combine=combine, replay=replay)
        if result['clock_alignment']:
            self.alignments.append(result['clock_alignment'])
        return result

    def collect(self, index, reference):
        import torch
        import deep_gemm
        from megamoe_tilexr_measure import sample_launch, WARMUPS, ITERATIONS, TIMING
        e, capacity, k, h, i, shared, clamp = self.config
        args, rank = self.args, self.rank
        replay = {} if args.op_mode != 'full' else None
        case = f'case{index:03d}_bs{self.tokens}'
        result = dict(clock_align=bool(self.domain.clock), clock_alignment=self.alignments,
                      timer=None, phase_trace=None, measurement=None,
                      block_m=deep_gemm._C._mega_moe_block_m,
                      store_block_m=deep_gemm._C._mega_moe_store_block_m,
                      block_k=deep_gemm._C._mega_moe_block_k)
        want_phase = args.dispatch_phase_dir is not None
        project_native_phase = want_phase and not args.dispatch_urma_write
        phase = (torch.zeros(deep_gemm._C.get_dispatch_phase_trace_shape(4096), dtype=torch.int64, device='npu')
                 if want_phase and not project_native_phase else None)
        capture_timer = self.timer
        if project_native_phase and capture_timer is None:
            from deep_gemm.mega.timer import allocate_timer
            # 仅用于独立trace launch；正式timer0采样始终传self.timer=None。
            capture_timer = allocate_timer('npu')

        def capture(native, trace):
            if native is not None:
                native.zero_()
            if args.op_mode != 'full':
                return self.partial(timer=native, phase=trace, replay=replay)
            output = torch.empty((self.tokens, h), dtype=torch.bfloat16, device='npu')
            stats = torch.zeros(e // self.domain.group.size(), dtype=torch.int32, device='npu')
            self.full(output, stats, self.domain.combine_urma, timer=native, phase=trace)
            torch.npu.synchronize()
            torch.testing.assert_close(output.cpu(), reference, rtol=0, atol=0)
            return None

        if capture_timer is not None or phase is not None:
            if self.timer is not None:
                for _ in range(args.timer_warmups):
                    capture(self.timer, None)
            capture(capture_timer, phase)
            if self.timer is not None:
                from deep_gemm.mega.timer import export_trace, TIMER_PROTOCOL_VERSION
                directory = args.timer_dir / case
                alignment = self.alignments[-1] if self.domain.clock else None
                events = export_trace(self.timer.cpu().numpy(), directory, rank=rank, clock_alignment=alignment)
                result['timer'] = dict(protocol=TIMER_PROTOCOL_VERSION, events=events,
                    warmups=args.timer_warmups, trace_launch=args.timer_warmups + 1,
                    directory=case, csv=f'rank{rank:04d}_timer.csv', json=f'rank{rank:04d}_timer.json')
            if want_phase:
                from megamoe_tilexr_trace import export_trace, export_native_trace
                destination = args.dispatch_phase_dir / case / f'rank{rank:04d}_dispatch_phase.npy'
                alignment = self.alignments[-1] if self.domain.clock else None
                result['phase_trace'] = (export_native_trace(capture_timer.cpu().numpy(), destination,
                    args.op_mode, rank, clock_alignment=alignment) if project_native_phase else
                    export_trace(phase, destination, args.op_mode, clock_alignment=alignment))
        capture_timer = phase = None

        if args.measure_timer:
            combine_samples = []
            if args.op_mode == 'full':
                def prepare():
                    if self.timer is not None:
                        self.timer.zero_()
                    output = torch.empty((self.tokens, h), dtype=torch.bfloat16, device='npu')
                    # 与原生性能入口一致：正式采样不更新可选累计统计。
                    stats = None
                    self.domain.control.barrier()
                    cm = self.clock_context()
                    alignment, before = cm.__enter__()
                    return output, stats, cm, alignment, before

                def launch(context, ready):
                    self.raw_full(context[0], context[1], self.domain.combine_urma, timer=self.timer, before=ready)

                def after(context, _):
                    context[2].__exit__(None, None, None)
                    if context[3]:
                        self.alignments.append(context[3])
                    torch.testing.assert_close(context[0].cpu(), reference, rtol=0, atol=0)
                    if args.measure_combine:
                        from deep_gemm.mega.timer import collect_combine_sample
                        combine_samples.append(collect_combine_sample(self.timer, rank))

                measurement = sample_launch(launch, prepare=prepare, before_launch=lambda context: context[4](),
                                            after_launch=after, defer_ready=True)
                if args.measure_combine:
                    combine_samples = combine_samples[WARMUPS:]
            else:
                samples = []
                for iteration in range(WARMUPS + ITERATIONS):
                    row = self.partial(timer=self.timer, combine=args.measure_combine, replay=replay)
                    if iteration >= WARMUPS:
                        samples.append(dict(iteration=iteration - WARMUPS + 1, duration_us=row['duration_us']))
                        if args.measure_combine:
                            combine_samples.append(row['combine'])
                measurement = dict(timing=TIMING, warmups=WARMUPS, measured=ITERATIONS, samples=samples)
            measurement.update(timer=bool(self.timer is not None), clock_align=bool(self.domain.clock))
            result['measurement'] = measurement
            if args.measure_combine:
                result['combine_measurement'] = dict(timing='native_gm_timer_combine_envelope', warmups=WARMUPS,
                    measured=ITERATIONS, samples=[dict(iteration=i + 1, duration_us=row['combine_envelope_us'])
                                                 for i, row in enumerate(combine_samples)])
        return result
