"""检查准备输入按expert分别补齐，且拒绝被ring覆盖的路由。"""
import importlib.util
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

spec = importlib.util.spec_from_file_location('no_dispatch',
    Path(__file__).resolve().parents[1] / 'deep_gemm/mega/no_dispatch.py')
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)


class NoDispatchTests(unittest.TestCase):
    def test_new_allocation_initializes_hccl_before_peer_registration(self):
        source = Path(__file__).resolve().parents[1] / 'deep_gemm/mega/inference.py'
        cls = next(n for n in ast.parse(source.read_text(encoding='utf-8')).body
                   if isinstance(n, ast.ClassDef) and n.name == 'SymmBuffer')
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '__init__')
        for arg in method.args.args + method.args.kwonlyargs:
            arg.annotation = None
        method.returns = None
        events = []
        allocation = SimpleNamespace(nbytes=256)
        def register(*args):
            events.append('register')
            return SimpleNamespace(buffer=allocation)
        group = SimpleNamespace(size=lambda: 2, rank=lambda: 0,
            _get_backend=lambda device: SimpleNamespace(get_hccl_comm_name=lambda rank: 'group'))
        scope = dict(torch=SimpleNamespace(int32=object(), device=lambda *args: 'npu',
            zeros=lambda *args, **kwargs: object(),
            npu=SimpleNamespace(current_device=lambda: 0, synchronize=lambda: events.append('sync'))),
            dist=SimpleNamespace(all_reduce=lambda *args, **kwargs: events.append('collective'),
                                 barrier=lambda *args: events.append('barrier')),
            _C=SimpleNamespace(SymmBuffer=register,
                get_symm_buffer_size_for_mega_moe=lambda *args: (256, lambda handle: (None,) * 13)))
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), 'exec'), scope)
        owner = SimpleNamespace()
        scope['__init__'](owner, group, 384, 32, 6, 5120, 2304)
        owner.dispatch_urma_write = owner._dispatch_urma_write
        self.assertLess(events.index('collective'), events.index('register'))
        self.assertEqual(events[:2], ['collective', 'sync'])
        events.clear()
        scope['__init__'](SimpleNamespace(), group, 384, 32, 6, 5120, 2304, base=owner)
        self.assertEqual(events, [])

    def test_each_expert_has_its_own_tail_block(self):
        self.assertEqual(replay.replay_block_count([1, 127, 128, 129, 0], 5, 128), 5)

    def test_empty_rank_has_no_routed_blocks(self):
        self.assertEqual(replay.replay_block_count([0] * 24, 48, 128), 0)

    def test_exact_capacity_and_overflow(self):
        self.assertEqual(replay.replay_block_count([128] * 48, 48, 128), 48)
        with self.assertRaisesRegex(ValueError, 'blocks=49.*capacity=48'):
            replay.replay_block_count([128] * 49, 48, 128)

    def test_default_ep16_to_ep64_balanced_shapes_fit(self):
        for ranks in (16, 32, 64):
            for tokens in (32, 64, 128, 256, 512, 1024):
                counts = [tokens * 6 * ranks // 384] * (384 // ranks)
                self.assertLessEqual(replay.replay_block_count(counts, 48, 128), 48)


if __name__ == '__main__':
    unittest.main()
