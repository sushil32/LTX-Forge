import unittest

from ltx_forge.io import torch
from ltx_forge.lora import merge_lora_weights


@unittest.skipIf(torch is None, "torch is not installed")
class LoRAMergeTests(unittest.TestCase):
    def test_merges_linear_lora_into_target_weight(self):
        base = {"linear.weight": torch.zeros((2, 3), dtype=torch.float32)}
        lora = {
            "linear.lora_A.weight": torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float32),
            "linear.lora_B.weight": torch.tensor([[2.0], [4.0]], dtype=torch.float32),
            "linear.alpha": torch.tensor(1.0),
        }

        merged, summary = merge_lora_weights(base, lora)

        expected = torch.tensor([[2.0, 4.0, 6.0], [4.0, 8.0, 12.0]], dtype=torch.float32)
        self.assertTrue(torch.allclose(merged["linear.weight"], expected))
        self.assertEqual(summary.merged_pairs, 1)
        self.assertEqual(summary.skipped_pairs, 0)


if __name__ == "__main__":
    unittest.main()
