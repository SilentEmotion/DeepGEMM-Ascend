# Copyright (c) 2026, DeepGEMM Ascend contributors.
# 临时PR16迁移验证：TileXR域分配/UDMA，原Dispatch与PR2 URMA v0 Combine调度。
import ctypes as ct
import hashlib
from pathlib import Path
import os


class DispatchDomain:
    def __init__(self, group, prefix, include, config, domain, combine_urma, *, clock_align=False, lead_us=200000,
                 allocation_capacity=0):
        import deep_gemm
        import torch
        self.comm = ct.c_void_p()
        self.library = ct.CDLL(str(prefix / 'lib64/libtile-comm.so'), mode=ct.RTLD_GLOBAL)
        self.library.TileXRCommDestroy.argtypes = [ct.c_void_p]
        self.library.TileXRCommInitRankWithSharedQpDomain.argtypes = [ct.c_int, ct.c_int, ct.c_int, ct.POINTER(ct.c_void_p)]
        self.group, self.handle = group, None
        self.combine_urma = combine_urma
        self.descriptors = self.channels = None
        self.combine_descriptors = None
        self.clock = self.mailboxes = self.control = None
        self._closed = False
        from megamoe_domains import workspace_layout, close_after_error
        self.bytes, self.slice_inputs, prime, self.allocation_capacity = workspace_layout(
            group, config, allocation_capacity, dispatch=True)
        sector = deep_gemm._C._clock_align_mailbox_bytes
        mailbox_offset = (self.bytes + sector - 1) // sector * sector
        mailbox_bytes = group.size() * sector
        if clock_align:
            self.bytes = mailbox_offset + mailbox_bytes
        # Both phases use the same destination-indexed route table. TileXR
        # creates 32 six-port and 32 two-port shared QPs plus FullMesh QPs.
        os.environ['TILEXR_ENABLE_UDMA'] = '1'
        os.environ['TILEXR_UDMA_SHARED_QP_COUNT'] = '64'
        os.environ['TILEXR_UDMA_SHARED_QP_SIX_PORT_COUNT'] = '32'
        os.environ['TILEXR_UDMA_USE_PEER_MEM'] = '1'
        try:
            status = self.library.TileXRCommInitRankWithSharedQpDomain(domain, group.size(), group.rank(), ct.byref(self.comm))
            if status: raise RuntimeError(f'TileXR shared QP domain init failed: {status}')
            from megamoe_tilexr_control import TileXRHostControl
            self.control = TileXRHostControl(self)
            bridge = deep_gemm._C._tilexr_dispatch_domain(self.library._handle, self.comm.value, self.bytes, group.rank())
            self.descriptors, self.channels = bridge['descriptors'], bridge['channels']
            self.combine_descriptors = bridge['combine_descriptors']
            self.handle = deep_gemm._C._tilexr_dispatch_buffer(
                group.rank(), bridge['peers'], self.bytes, self.channels.data_ptr(), str(include),
                self.combine_descriptors.data_ptr() if combine_urma else 0)
            prime(self.handle)
            self.buffer = self.handle.buffer
            if clock_align:
                from deep_gemm.mega.clock_align import ClockAlign
                self.mailboxes = deep_gemm._C._tilexr_clock_mailboxes(self.handle, mailbox_offset, mailbox_bytes)
                self.clock = ClockAlign(group, lead_us, mailboxes=self.mailboxes,
                                        host_all_gather=self.control.gather_ints)
            torch.npu.synchronize()
            self.control.barrier()
        except BaseException as error:
            close_after_error(self, error)
            raise

    def close(self):
        if self._closed: return
        import torch
        torch.npu.synchronize()
        self.clock = self.mailboxes = self.control = None
        self.handle = None
        self.buffer = None
        self.descriptors = self.channels = None
        self.combine_descriptors = None
        if self.comm.value:
            status = self.library.TileXRCommDestroy(self.comm)
            if status: raise RuntimeError(f'TileXR domain destroy failed: {status}')
            self.comm = ct.c_void_p()
        self._closed = True

    def __enter__(self): return self
    def __exit__(self, kind, error, traceback):
        if error is not None:
            # 原始Python错误必须早于TileXR/Gloo收尾输出，避免对端断连掩盖首错。
            import traceback as traceback_module
            traceback_module.print_exception(kind, error, traceback)
        try:
            self.close()
        except BaseException as cleanup_error:
            if error is None: raise
            error.add_note(f'TileXR Dispatch收尾失败，保留原错误与资源: {cleanup_error}')
            error.resources = self
        return False


def test(local_rank, args, *, control_group=None, native_group=None):
    from datetime import timedelta
    import json
    import socket
    import torch
    import torch.distributed as dist
    import deep_gemm
    from test_mega_moe import make_npu_fp4, make_npu_fp8, make_topk, check_output

    if args.samples_dir is None:
        args.samples_dir = args.timer_dir

    world = int(os.environ.get('WORLD_SIZE', '1')) * args.num_processes
    rank = int(os.environ.get('RANK', '0')) * args.num_processes + local_rank
    from megamoe_tilexr import validate_topology
    validate_topology(world, args.num_processes, args.dispatch_urma_write)
    torch.npu.set_device(local_rank)
    address, port = socket.gethostbyname(os.environ['MASTER_ADDR']), int(os.environ['MASTER_PORT'])
    os.environ['TILEXR_COMM_ID'] = f'{address}:{port}'
    native = args.comm_backend == 'hccl'
    owns_group = control_group is None and native
    if control_group is None:
        if native:
            dist.init_process_group('hccl', init_method=f'tcp://{address}:{port}', rank=rank, world_size=world,
                                    timeout=timedelta(seconds=180))
            group = native_group = dist.group.WORLD
        else:
            from megamoe_tilexr_control import RankInfo
            group = RankInfo(rank, world)
    else:
        group = control_group
    records = []
    owns_native_group = native and native_group is None
    if native:
        from megamoe_domains import NativeDomain as Domain
    elif args.dispatch_urma_write:
        Domain = DispatchDomain
    else:
        from megamoe_domains import MteDomain as Domain
    dispatch_backend = 'native-mte' if native else ('tilexr-udma-write' if args.dispatch_urma_write else 'tilexr-mte')
    allocation_capacity = max(getattr(args, 'allocation_capacity', 0),
        *(max(config[3], 1) if config[5] is None else config[5] for config in args.configs))
    try:
        if owns_native_group:
            native_group = dist.new_group(backend='hccl')
        for index, original in enumerate(args.configs):
            from megamoe_tilexr import dispatch_combine_policy
            combine_urma = dispatch_combine_policy(args, original, world)
            (h, i), e, k, tokens, shared, capacity, clamp = original
            capacity = max(tokens, 1) if capacity is None else capacity
            weights = deep_gemm.transform_weights_for_mega_moe(
                make_npu_fp4((e // world, 2 * i, h), 20000 + rank),
                make_npu_fp4((e // world, h, i), 21000 + rank))
            shared_weights = (None, None)
            if shared:
                shared_weights = deep_gemm.transform_weights_for_mega_moe(
                    make_npu_fp8((2 * shared * i, h), 24000), make_npu_fp8((h, shared * i), 25000))
            with Domain(group, args.tilexr_install, args.tilexr_source / 'include' if args.tilexr_source else None,
                                (e, capacity, k, h, i, shared), args.tilexr_domain + index, combine_urma,
                                clock_align=args.clock_align, lead_us=args.clock_align_lead_us,
                                allocation_capacity=allocation_capacity,
                                **({'hccl_group': native_group} if native else {})) as domain:
                validation_control = domain.control.backend
                from megamoe_tilexr_timing import TileXRTiming
                timing = TileXRTiming(domain, args, rank, (e, capacity, k, h, i, shared, clamp), weights, shared_weights, tokens)
                views = domain.slice_inputs(domain.handle)
                progress_blocks = deep_gemm._C._tilexr_stage_views(
                    domain.handle, e, capacity, k, h, i, shared)['progress'].shape[1]
                stats = torch.zeros(e // world, dtype=torch.int32, device='npu')
                reference_stats = torch.zeros_like(stats)
                counts = torch.zeros(e, dtype=torch.int32)
                references = {}
                mode_records = []
                for iteration in range(args.tilexr_rounds):
                    seed = iteration % 2
                    x, sf = make_npu_fp8((tokens, h), 22000 + seed + rank)
                    routes, scores = make_topk(tokens, k, e, 23000 + seed + rank,
                        routing=args.routing, routing_seed=seed, num_ranks=world, rank_idx=rank)
                    for destination, value in zip(views[:4], (x, sf, routes, scores)): destination[:tokens].copy_(value)
                    if args.op_mode != 'full':
                        mode_records.append(timing.partial(warmup=True))
                        continue
                    y = torch.empty((tokens, h), dtype=torch.bfloat16, device='npu')
                    timing.full(y, stats, combine_urma)
                    torch.npu.synchronize()
                    actual = y.cpu()
                    sent_rows = domain.handle.combine_urma_rows.cpu().tolist() if combine_urma else None
                    if combine_urma:
                        expected = torch.empty_like(y)
                        deep_gemm._C.fp8_fp4_mega_moe(expected, *weights, *shared_weights, reference_stats, domain.handle,
                            domain.handle.buffer_ptrs, rank, capacity, e, k, h, i, shared,
                            (1, 1, 32), 'swiglu', clamp, True, None, None, True, None, False, 0, None, False, None)
                        torch.npu.synchronize()
                        torch.testing.assert_close(actual, expected.cpu(), rtol=0, atol=0)
                        assert min(sent_rows) >= 0
                    assert torch.isfinite(actual.float()).all()
                    if seed in references: check_output(actual, references[seed])
                    else: references[seed] = actual
                    local_counts = torch.bincount(routes.cpu().flatten(), minlength=e).to(torch.int32)
                    if combine_urma:
                        source_counts = domain.control.all_gather(local_counts)
                        local_experts = slice(rank * (e // world), (rank + 1) * (e // world))
                        # TileXR 的同 server 非自身行也经 FullMesh 发送；原生路径只统计跨 server。
                        expected_sent = sum(int(row[local_experts].sum()) for source, row in enumerate(source_counts)
                                            if source != rank and
                                            (not native or source // args.num_processes != rank // args.num_processes))
                        assert sum(sent_rows) == expected_sent, (rank, sent_rows, expected_sent)
                    domain.control.all_reduce(local_counts)
                    counts += local_counts
                    torch.testing.assert_close(stats.cpu(), counts.reshape(world, -1)[rank], rtol=0, atol=0)
                instrumentation = timing.collect(index, actual if args.op_mode == 'full' else None)
                # borrowed views必须在销毁TileXR owner前释放。
                views = destination = None
            if mode_records:
                record = dict(rank=rank, world_size=world, tokens_per_rank=tokens, op_mode=args.op_mode,
                    dispatch=dispatch_backend, combine=('native-urma-v0' if native else 'tilexr-urma-v0') if combine_urma else 'mte',
                    rounds=args.tilexr_rounds, samples=mode_records, correctness='PASS', cleanup_completed=True)
                record['validation_control'] = validation_control
                record['torch_process_group_initialized'] = dist.is_initialized()
                record.update(instrumentation)
                record['allocation_capacity'] = allocation_capacity
                record['workspace_progress_blocks'] = progress_blocks
                records.append(record)
                print(json.dumps(record), flush=True)
                continue
            record = dict(rank=rank, world_size=world, tokens_per_rank=tokens, op_mode='full',
                          dispatch=dispatch_backend, combine=('native-urma-v0' if native else 'tilexr-urma-v0') if combine_urma else 'mte', rounds=args.tilexr_rounds,
                          mte_combine_reference='PASS' if combine_urma else 'NOT_RUN', urma_rows=sent_rows,
                          finite_output='PASS', repeated_output='PASS', expert_counts='PASS', cleanup_completed=True)
            record['output_sha256'] = hashlib.sha256(actual.view(torch.int16).numpy().tobytes()).hexdigest()
            record['validation_control'] = validation_control
            record['torch_process_group_initialized'] = dist.is_initialized()
            record.update(instrumentation)
            record['allocation_capacity'] = allocation_capacity
            record['workspace_progress_blocks'] = progress_blocks
            records.append(record)
            print(json.dumps(record), flush=True)
        args.samples_dir.mkdir(parents=True, exist_ok=True)
        (args.samples_dir / f'rank{rank:04d}_tilexr_dispatch.json').write_text(json.dumps(records, indent=2))
    except BaseException:
        # 先保留本rank首错；随后PG销毁/对端断连可能产生次生Gloo错误。
        import traceback
        traceback.print_exc()
        raise
    finally:
        if owns_native_group and native_group is not None:
            dist.destroy_process_group(native_group)
        if owns_group:
            dist.destroy_process_group(group)
