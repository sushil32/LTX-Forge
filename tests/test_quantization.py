import unittest

from ltx_forge.io import torch
from ltx_forge.quantization import dequantize_record, quantize_tensor


@unittest.skipIf(torch is None, "torch is not installed")
class QuantizationTests(unittest.TestCase):
    def test_int4_roundtrip_stays_close(self):
        tensor = torch.tensor(
            [[-1.5, -0.75, 0.0, 1.2], [0.3, -0.1, 2.8, -3.2]],
            dtype=torch.float32,
        )
        record = quantize_tensor(
            name="blocks.0.attn.to_q.weight",
            tensor=tensor,
            precision="int4",
            role="attention",
            config=type("Config", (), {"per_channel": True, "channel_axis": 0})(),
        )

        restored = dequantize_record(record)
        self.assertEqual(tuple(restored.shape), tuple(tensor.shape))
        self.assertLess((restored - tensor).abs().max().item(), 0.6)

    def test_int8_roundtrip_stays_close(self):
        tensor = torch.randn(8, 8, dtype=torch.float32)
        record = quantize_tensor(
            name="blocks.0.attn.to_q.weight",
            tensor=tensor,
            precision="int8",
            role="attention",
            config=type("Config", (), {"per_channel": True, "channel_axis": 0})(),
        )

        restored = dequantize_record(record)
        self.assertLess((restored - tensor).abs().max().item(), 0.1)


if __name__ == "__main__":
    unittest.main()
