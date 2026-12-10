# Copyright (c) 2026, DeepGEMM Ascend contributors.
"""检查 PC 启动参数传递和逐轮 rank 最大值统计，不创建 NPU context。"""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/run_tilexr_benchmark.py'


class BenchmarkContract(unittest.TestCase):
    def test_requested_shape_is_forwarded_to_all_four_workers(self):
        result = subprocess.run([sys.executable, str(SCRIPT), '--hosts', 'node0', 'node1', 'node2', 'node3',
            '--repo', '/work/dg', '--tilexr-source', '/work/tilexr', '--tilexr-install', '/work/install',
            '--container', 'test', '--bs', '512', '--num-experts', '192', '--warmups', '2', '--iterations', '7',
            '--remote-run-dir', '/work/runs', '--output', '/unused', '--dry-run'], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        configs = json.loads(result.stdout)
        self.assertEqual(len(configs), 4)
        for node, config in enumerate(configs):
            command = config['command']
            for key, value in (('--num-experts', '192'), ('--num-tokens', '512'),
                               ('--measurement-warmups', '2'), ('--measurement-iterations', '7')):
                self.assertEqual(command[command.index(key) + 1], value)
            self.assertEqual(config['env']['WORLD_SIZE'], '4')
            self.assertEqual(config['env']['RANK'], str(node))
            self.assertIn('--dispatch-urma-write', command)

    def test_average_pairs_the_maximum_of_each_round(self):
        spec = importlib.util.spec_from_file_location('tilexr_pc_benchmark', SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        args = SimpleNamespace(hosts=['node0', 'node1', 'node2', 'node3'], local_ranks=8, bs=512,
                               combine_policy='urma-v0', dispatch_urma=True, op_mode='full', warmups=2, iterations=2)
        records = []
        for rank in range(32):
            samples = [100.0 + rank, 200.0 - rank]
            records.append(dict(rank=rank, world_size=32, tokens_per_rank=512, op_mode='full',
                cleanup_completed=True, combine='tilexr-urma-v0', dispatch='tilexr-udma-write',
                validation_control='tilexr-bootstrap', torch_process_group_initialized=False,
                finite_output='PASS', repeated_output='PASS', expert_counts='PASS', mte_combine_reference='PASS',
                measurement=dict(timing='npu_stream_event', warmups=2, measured=2, timer=False, clock_align=False,
                    samples=[dict(iteration=index + 1, duration_us=value) for index, value in enumerate(samples)])))
        summary = module.summarize(args, [dict(records=records)])
        self.assertEqual(summary['round_max_us'], [131, 200])
        self.assertEqual(summary['mean_of_round_max_us'], 165.5)
        self.assertEqual(summary['slowest_rank'], 0)
        self.assertEqual(summary['slowest_host'], 'node0')


if __name__ == '__main__':
    unittest.main()
