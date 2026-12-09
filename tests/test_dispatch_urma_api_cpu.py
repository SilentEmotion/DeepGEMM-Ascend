import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch


class DispatchUrmaApiTest(unittest.TestCase):
    def setUp(self):
        package = ModuleType("stub_deep_gemm")
        package.__path__ = []
        mega = ModuleType("stub_deep_gemm.mega")
        mega.__path__ = []
        torch = ModuleType("torch")
        torch.__path__ = []
        dist = ModuleType("torch.distributed")
        torch.Tensor, dist.ProcessGroup = object, object
        self.output = SimpleNamespace(size=lambda _: 32)
        torch.device = lambda *args: 'npu'
        torch.zeros = Mock()
        torch.int32 = object()
        torch.npu = SimpleNamespace(synchronize=Mock(), current_device=lambda: 0)
        dist.barrier = Mock()
        dist.all_reduce = Mock()
        handle = SimpleNamespace(buffer=SimpleNamespace(nbytes=256), buffer_ptrs=[0] * 64,
                                 prepare_combine_urma=Mock(return_value=object()))
        self.native = package._C = SimpleNamespace(
            _mega_moe_block_n=256,
            SymmBuffer=Mock(return_value=handle),
            get_symm_buffer_size_for_mega_moe=Mock(return_value=(256, lambda _: [None] * 13)),
            fp8_fp4_mega_moe=Mock(),
            get_dry_run=lambda: False,
        )
        source = Path(__file__).resolve().parents[1] / "deep_gemm" / "mega" / "inference.py"
        spec = importlib.util.spec_from_file_location("stub_deep_gemm.mega.inference", source)
        self.interface = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"stub_deep_gemm": package, "stub_deep_gemm.mega": mega,
                                      "torch": torch, "torch.distributed": dist}):
            spec.loader.exec_module(self.interface)
        self.group = SimpleNamespace(
            rank=lambda: 0, size=lambda: 64,
            _get_backend=lambda _: SimpleNamespace(get_hccl_comm_name=lambda _: "test"),
        )

    def make_buffer(self, **kwargs):
        return self.interface.SymmBuffer(self.group, 384, 1024, 6, 5120, 2304, 1, **kwargs)

    def test_default_and_explicit_mode_forward_to_native(self):
        self.make_buffer()
        self.assertIs(self.native.get_symm_buffer_size_for_mega_moe.call_args.args[-1], False)
        self.assertIs(self.native.SymmBuffer.call_args.args[-1], False)
        self.make_buffer(dispatch_urma_write=True)
        self.assertEqual(self.native.get_symm_buffer_size_for_mega_moe.call_args.args[-2:], (0, True))
        self.assertIs(self.native.SymmBuffer.call_args.args[-1], True)

    def test_views_inherit_owner_and_reject_conflicting_mode(self):
        base = self.make_buffer(dispatch_urma_write=True)
        view = self.make_buffer(base=base)
        self.assertTrue(view.dispatch_urma_write)
        self.assertIs(view.handle, base.handle)
        self.assertEqual(self.native.SymmBuffer.call_count, 1)
        with self.assertRaisesRegex(ValueError, "match the base"):
            self.make_buffer(base=base, dispatch_urma_write=False)

    def test_enabled_mode_requires_ep64_without_pod_union(self):
        with self.assertRaisesRegex(ValueError, "POD Union"):
            self.make_buffer(dispatch_urma_write=True, union_port_ids=[r // 8 for r in range(64)])
        self.group.size = lambda: 32
        with self.assertRaisesRegex(ValueError, "EP64"):
            self.make_buffer(dispatch_urma_write=True)
        self.native.SymmBuffer.assert_not_called()

    def test_trace_does_not_change_normal_forward_or_enable_combine(self):
        base = self.make_buffer(dispatch_urma_write=True)
        run = self.interface.fp8_fp4_mega_moe
        with self.assertRaisesRegex(ValueError, "low_latency=True"):
            run(object(), (), (), base)
        with self.assertRaisesRegex(ValueError, "Combine MTE"):
            run(object(), (), (), base, low_latency=True, combine_urma=True)
        with self.assertRaisesRegex(ValueError, "timer"):
            run(object(), (), (), base, low_latency=True, timer=object())
        self.native.fp8_fp4_mega_moe.assert_not_called()
        trace = object()
        run(self.output, (), (), base, low_latency=True, dispatch_phase_trace=trace)
        self.assertIs(self.native.fp8_fp4_mega_moe.call_args.args[-1], trace)

    def test_ordinary_timer_remains_supported(self):
        base = self.make_buffer()
        timer = object()
        self.interface.fp8_fp4_mega_moe(self.output, (), (), base, timer=timer)
        self.assertEqual(self.native.fp8_fp4_mega_moe.call_args.args[-6:], (timer, False, 0, None, False, None))
        with self.assertRaisesRegex(ValueError, "requires Dispatch URMA WRITE"):
            self.interface.fp8_fp4_mega_moe(object(), (), (), base, dispatch_phase_trace=object())

    def test_flash_v5_dispatch_prepares_independent_combine_and_forwards_mode(self):
        ports = [rank // 8 for rank in range(64)]
        owner = self.make_buffer(dispatch_urma_write=True, union_sync='v5', union_port_ids=ports)
        view = self.make_buffer(base=owner)
        self.assertEqual(self.native.get_symm_buffer_size_for_mega_moe.call_args.args[-2:], (5, True))
        rows = owner.prepare_combine_urma(ports)
        self.assertIs(rows, owner.handle.prepare_combine_urma.return_value)
        owner.handle.prepare_combine_urma.assert_called_once_with(ports, 0)
        output = SimpleNamespace(size=lambda _: 1024)
        self.interface.fp8_fp4_mega_moe(output, (), (), view, low_latency=True, combine_urma=True)
        self.assertEqual(self.native.fp8_fp4_mega_moe.call_args.args[-5:], (True, 5, None, False, None))
        self.assertIs(view.handle, owner.handle)
        self.assertEqual(self.native.SymmBuffer.call_count, 1)

    def test_dispatch_v5_rejects_partial_batch_and_mte_combine(self):
        owner = self.make_buffer(dispatch_urma_write=True, union_sync='v5',
                                 union_port_ids=[rank // 8 for rank in range(64)])
        with self.assertRaisesRegex(ValueError, 'URMA Combine and BS1024'):
            self.interface.fp8_fp4_mega_moe(self.output, (), (), owner, low_latency=True, combine_urma=True)
        with self.assertRaisesRegex(ValueError, 'URMA Combine and BS1024'):
            self.interface.fp8_fp4_mega_moe(SimpleNamespace(size=lambda _: 1024), (), (), owner, low_latency=True)
        self.native.fp8_fp4_mega_moe.assert_not_called()


if __name__ == "__main__":
    unittest.main()
