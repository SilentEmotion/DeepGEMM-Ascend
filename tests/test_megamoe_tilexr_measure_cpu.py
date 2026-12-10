# Copyright (c) 2026, DeepGEMM Ascend contributors.
"""不访问NPU，核对区间边界、轮数与跨rank配对统计。"""
import unittest
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from megamoe_tilexr_measure import sample_launch, summarize_rank_samples, TIMING


class MeasurementContract(unittest.TestCase):
    def test_mte_phase_capture_does_not_enable_formal_timer_zero(self):
        from megamoe_tilexr_timing import TileXRTiming
        temporary = SimpleNamespace(zero_=lambda: None)
        temporary.cpu = lambda: temporary
        temporary.numpy = lambda: 'raw-trace'
        torch = ModuleType('torch')
        torch.distributed = ModuleType('torch.distributed')
        deep_gemm = ModuleType('deep_gemm')
        deep_gemm._C = SimpleNamespace(_mega_moe_block_m=128,
            _mega_moe_store_block_m=64, _mega_moe_block_k=256)
        timer = ModuleType('deep_gemm.mega.timer')
        timer.allocate_timer = lambda device: temporary
        launches = []
        timing = TileXRTiming.__new__(TileXRTiming)
        timing.timer, timing.tokens, timing.rank, timing.alignments = None, 32, 0, []
        timing.domain = SimpleNamespace(clock=None)
        timing.config = (384, 32, 6, 5120, 2304, 1, 10)
        def partial(**kwargs):
            launches.append(kwargs['timer'])
            return dict(duration_us=10, clock_alignment={})
        timing.partial = partial
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, {
                'torch': torch, 'torch.distributed': torch.distributed, 'deep_gemm': deep_gemm,
                'deep_gemm.mega.timer': timer}):
            timing.args = SimpleNamespace(op_mode='no-dispatch-combine', dispatch_phase_dir=Path(tmp),
                dispatch_urma_write=False, timer_warmups=10, measure_timer=True, measure_combine=False)
            with patch('megamoe_tilexr_trace.export_native_trace', return_value={'source': 'native_gm_timer_projection'}):
                result = timing.collect(0, None)
        self.assertIs(launches[0], temporary)
        self.assertEqual(launches[1:], [None] * 40)
        self.assertIsNone(timing.timer)
        self.assertFalse(result['measurement']['timer'])
        self.assertIsNone(result['timer'])
        self.assertEqual((result['block_m'], result['store_block_m'], result['block_k']), (128, 64, 256))

    def test_native_ready_excludes_first_jit_from_clock_and_event(self):
        operations = []
        class Event:
            def record(self): operations.append('event')
            def elapsed_time(self, other): return .001
        def launch(context, ready):
            operations.append('jit')
            ready()
            operations.append('kernel')
        sample_launch(launch, before_launch=lambda _: operations.append('clock'), defer_ready=True,
                      warmups=0, iterations=1, event_factory=Event, synchronize=lambda: operations.append('sync'))
        self.assertEqual(operations, ['jit', 'clock', 'event', 'kernel', 'event', 'sync'])
        with self.assertRaisesRegex(RuntimeError, '未调用'):
            sample_launch(lambda context, ready: None, defer_ready=True, warmups=0, iterations=1,
                          event_factory=Event, synchronize=lambda: None)

    def test_preparation_and_clock_are_outside_event_interval(self):
        operations = []

        class Event:
            def record(self): operations.append('event')
            def elapsed_time(self, end): return .125

        def prepare():
            operations.append('prepare')
            return 'context'

        def clock(context):
            self.assertEqual(context, 'context')
            operations.append('clock')

        def launch(context):
            self.assertEqual(context, 'context')
            operations.append('kernel')

        result = sample_launch(launch, prepare=prepare, before_launch=clock,
                               synchronize=lambda: operations.append('sync'), event_factory=Event)
        self.assertEqual(operations[:40], ['prepare', 'clock', 'kernel', 'sync'] * 10)
        self.assertEqual(operations[40:], ['prepare', 'clock', 'event', 'kernel', 'event', 'sync'] * 30)
        self.assertEqual(result['timing'], TIMING)
        self.assertEqual(result['samples'], [dict(iteration=i, duration_us=125) for i in range(1, 31)])

    @staticmethod
    def record(offset):
        return dict(timing=TIMING, warmups=10, measured=30,
                    samples=[dict(iteration=i, duration_us=i + offset) for i in range(1, 31)])

    def test_statistics_pair_same_iteration_instead_of_pooled_extremes(self):
        summary = summarize_rank_samples({0: self.record(0), 1: self.record(100)}, 2)
        self.assertEqual(summary['all_rank_duration_us']['count'], 60)
        self.assertEqual(summary['all_rank_duration_us']['range'], 129)
        self.assertEqual(summary['rank_range_us']['min'], 100)
        self.assertEqual(summary['rank_range_us']['max'], 100)
        self.assertEqual(summary['slowest_rank_us']['min'], 101)
        self.assertEqual(summary['slowest_rank_us']['max'], 130)
        self.assertEqual(summary['slowest_rank_us']['p50'], 115.5)
        self.assertAlmostEqual(summary['slowest_rank_us']['p95'], 128.55)
        self.assertAlmostEqual(summary['slowest_rank_us']['p99'], 129.71)

    def test_missing_rank_mismatched_iterations_or_measurement_type_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'rank 集合'):
            summarize_rank_samples({0: self.record(0)}, 2)
        for corruption in ('missing', 'reorder', 'duplicate', 'pmu', 'nonfinite', 'warmups'):
            records = {0: self.record(0), 1: self.record(1)}
            bad = records[1]
            if corruption == 'missing': bad['samples'].pop()
            elif corruption == 'reorder': bad['samples'].reverse()
            elif corruption == 'duplicate': bad['samples'][1]['iteration'] = 1
            elif corruption == 'pmu': bad['timing'] = 'task_pmu'
            elif corruption == 'nonfinite': bad['samples'][0]['duration_us'] = float('nan')
            else: bad['warmups'] = 0
            with self.subTest(corruption=corruption), self.assertRaises(ValueError):
                summarize_rank_samples(records, 2)


if __name__ == '__main__':
    unittest.main()
